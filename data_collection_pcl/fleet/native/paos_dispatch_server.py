"""Local PhyAgentOS service for A42 scheduling and onboard image interpretation.

Run with the PhyAgentOS Core Python environment. The Isaac process uses the
stdlib-only Unix socket client in paos_policy and retains its original router.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time

from PhyAgentOS.agent.loop import AgentLoop
from PhyAgentOS.agent.tools.base import Tool
from PhyAgentOS.bus.events import InboundMessage
from PhyAgentOS.bus.queue import MessageBus
from PhyAgentOS.providers.base import GenerationSettings
from PhyAgentOS.providers.openai_codex_provider import OpenAICodexProvider

from paos_policy import MAX_MESSAGE

FIELDS = ("task_name", "required_skill", "candidate_robots", "selected_robot",
          "selected_skill", "target", "rationale", "memory_update")
LESSON = ("agent_id", "operation", "target_object", "conclusion", "recommended_agent")
STR = {"type": "string"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode()


def object_schema(keys, overrides=None):
    properties = {k: STR for k in keys}
    properties.update(overrides or {})
    return {"type": "object", "properties": properties,
            "required": list(keys), "additionalProperties": False}


class SubmitDispatch(Tool):
    name = "submit_a42_dispatch"
    description = "Submit exactly one A42 scheduling proposal to the existing native scheduler for validation."
    parameters = object_schema(FIELDS, {
        "candidate_robots": {"type": "array", "items": STR, "minItems": 1},
        "memory_update": {"anyOf": [object_schema(LESSON), {"type": "null"}]},
    })

    def __init__(self):
        self.decision = None
        self.calls = 0

    async def execute(self, **decision):
        self.calls += 1
        if self.decision is not None:
            return "Error: A proposal was already submitted this turn."
        if set(decision) != set(FIELDS):
            return "Error: Provide exactly the eight A42 decision fields."
        self.decision = decision
        return "Proposal captured. The A42 scheduler will validate it against the current observation."


class DecisionMissing(ValueError):
    pass


def make_agent(args, workspace):
    provider = OpenAICodexProvider(default_model=args.model)
    provider.generation = GenerationSettings(reasoning_effort=args.effort)
    workspace.mkdir(parents=True, exist_ok=True)
    core = AgentLoop(bus=MessageBus(), provider=provider, workspace=workspace,
                     max_iterations=4, context_window_tokens=131072, restrict_to_workspace=True)
    for tool in core.tools.tool_names:
        core.tools.unregister(tool)
    return core


class A42Service:
    def __init__(self, args):
        self.args = args
        self.scheduler = make_agent(args, args.workspace / "dispatch")
        self.submission = SubmitDispatch()
        self.scheduler.tools.register(self.submission)
        self.vision = None
        self.sequence = 0
        self.lock = asyncio.Lock()

    def append_trace(self, row):
        with (self.args.workspace / "paos_calls.jsonl").open("ab") as stream:
            stream.write(encode(row) + b"\n")

    async def dispatch(self, request, row):
        state = request.get("observation")
        contract = request.get("contract")
        if not isinstance(state, dict) or not isinstance(contract, str) or not 1 <= len(contract) <= 20000:
            raise ValueError("Invalid A42 scheduling input")
        self.submission.decision = None
        self.submission.calls = 0
        prompt = (
            "你负责 A42 的下一步调度。读当前契约和最新观测，严格使用其八个字段。"
            "当前观测是本轮事实，先前会话中的选择只作历史。"
            "决定后调用 submit_a42_dispatch 一次，保持校验要求中的中文句式和英文技能键。\n\n"
            + contract + "\n\n当前观测\n" + encode(state).decode()
        )
        row["contract_sha256"] = sha256(contract.encode()).hexdigest()
        row["observation_sha256"] = sha256(encode(state)).hexdigest()
        row["tool"] = SubmitDispatch.name
        answer = await self.scheduler.process_direct(
            prompt, session_key=f"cli:{request['episode']}", chat_id=request["episode"],
        )
        row["tool_calls"] = self.submission.calls
        if self.submission.calls != 1 or self.submission.decision is None:
            provider_error = answer.strip() if answer else ""
            if provider_error.startswith(("Authentication failed", "Provider error")):
                raise RuntimeError(provider_error[:160])
            raise DecisionMissing("Submit exactly one proposal through submit_a42_dispatch")
        return self.submission.decision

    async def inspect(self, request, row):
        question = request.get("prompt")
        if not isinstance(question, str) or not 1 <= len(question) <= 10000:
            raise ValueError("Invalid corridor inspection prompt")
        image = base64.b64decode(request["image"], validate=True)
        digest = sha256(image).hexdigest()
        if not image.startswith(b"\x89PNG\r\n\x1a\n") or digest != request["image_sha256"]:
            raise ValueError("Corridor image could not be verified")
        if self.vision is None:
            self.vision = make_agent(self.args, self.args.workspace / "vision")
        image_path = self.args.workspace / "vision" / (digest + ".png")
        image_path.write_bytes(image)
        row["image_sha256"] = digest
        inbound = InboundMessage(channel="cli", sender_id="user",
                                 chat_id=f"{request['episode']}-vision-{row['sequence']}",
                                 content=question, media=[str(image_path)])
        result = await self.vision._process_message(inbound)
        if result is None or not result.content:
            raise RuntimeError("PhyAgentOS vision returned no observation")
        text = result.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(text)

    async def handle(self, reader, writer):
        try:
            data = await asyncio.wait_for(reader.readline(), timeout=6)
            request = json.loads(data)
            if (not isinstance(request, dict) or request.get("action") not in ("dispatch", "inspect")
                    or request.get("model") != self.args.model
                    or not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", str(request.get("episode")))):
                raise ValueError("Unknown A42 PhyAgentOS request")
        except (ValueError, TimeoutError):
            response = {"ok": False, "error": "Invalid A42 PhyAgentOS request"}
        else:
            async with self.lock:
                self.sequence += 1
                row = dict(sequence=self.sequence, episode=request["episode"], model=self.args.model,
                           effort=self.args.effort, action=request["action"])
                started = time.monotonic()
                try:
                    action = self.dispatch if request["action"] == "dispatch" else self.inspect
                    result = await asyncio.wait_for(action(request, row), timeout=175)
                except DecisionMissing as exc:
                    response = dict(ok=False, error=str(exc), retryable=True)
                except Exception as exc:
                    response = dict(ok=False, error=f"A42 PhyAgentOS {request['action']} failed ({type(exc).__name__})")
                    row["detail"] = str(exc)[:220] if isinstance(exc,(ValueError,RuntimeError)) else type(exc).__name__
                else:
                    response = dict(ok=True, result=result)
                self.append_trace({**row, **response, "elapsed_s": round(time.monotonic()-started, 3)})
        try:
            writer.write(encode(response) + b"\n")
            await writer.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()


async def serve(args):
    if not args.socket.parent.is_dir() or args.socket.parent.stat().st_mode & 0o077:
        raise ValueError("Put the socket in a private directory created by mktemp -d")
    args.workspace.mkdir(parents=True, exist_ok=True)
    service = A42Service(args)
    server = await asyncio.start_unix_server(service.handle, path=str(args.socket), limit=MAX_MESSAGE)
    try:
        async with server:
            args.config.write_bytes(encode({"socket": str(args.socket), "model": args.model}) + b"\n")
            print(f"A42 PhyAgentOS ready {args.model} {args.effort}", flush=True)
            await server.serve_forever()
    finally:
        args.socket.unlink(missing_ok=True)
        await service.scheduler.close_mcp()
        if service.vision:
            await service.vision.close_mcp()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", default="high", choices=("low","medium","high","xhigh"))
    args = parser.parse_args()
    if not args.socket.is_absolute() or args.socket.exists() or args.config.exists():
        parser.error("Use fresh absolute socket and config output paths")
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
