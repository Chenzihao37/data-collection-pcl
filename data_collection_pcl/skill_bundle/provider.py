"""A42 provider: real Dora/Forge Endpoint Wire to the existing private action API."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
from a42_adapter.contracts import MAX_ACTION_MS, SCENE_BACKENDS, tool_spec, tools_for_backend
from a42_adapter.team_plan import CATALOG_TOOL, catalog
from dora import Node
from forge_tool.dora import DoraToolEndpointBinding, tool_envelope_to_message
from forge_tool.endpoint import (
    EndpointStatus,
    ToolAccepted,
    ToolControlResponse,
    ToolEndpointDescriptor,
    ToolEndpointError,
    ToolError,
    ToolEvent,
    ToolExecutionStatus,
    ToolOperationDescriptor,
    ToolResult,
    ToolResultResponse,
)
from forge_tool.handler import ToolEndpointHandler
from forge_tool.wire import (
    TOOL_ENDPOINT_PROTOCOL,
    make_endpoint_status_envelope,
    make_registration_envelope,
    make_unregister_envelope,
)

TERMINAL = {"completed", "failed", "cancelled", "unknown"}


class PrivateAPI:
    def __init__(self, port):
        self.fault = None
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=3.0, trust_env=False
        )

    async def request(self, method, path, body=None):
        response = (
            await self.client.request(method, path, json=body)
            if body is not None
            else await self.client.request(method, path)
        )
        data = response.json()
        if response.is_error or data.get("ok") is not True:
            error = data.get("error", {})
            raise ToolEndpointError(
                ToolError(
                    code="A42_" + str(error.get("code", "BACKEND_ERROR")).upper(),
                    message=str(error.get("message", error)),
                    retryable=False,
                )
            )
        return data["data"]


def execution_result(record):
    result = record["result"]
    error = None
    if result["status"] in ("failed", "unknown"):
        error = ToolError("A42_EXECUTION_FAILED", str(result.get("error") or result["status"]))
    return ToolResult(status=result["status"], outputs=result.get("outputs", {}), error=error)


class StateQuery:
    def __init__(self, api):
        self.api = api

    async def query(self, request, context):
        if request.arguments:
            raise ToolEndpointError(
                ToolError("A42_INVALID_ARGUMENTS", "get_state takes no arguments")
            )
        value = await self.api.request(
            "POST", "/tools/a42.cart/get_state:invoke", {"arguments": {}}
        )
        if self.api.fault:
            value["response"].update(ready=False, provider_fault=self.api.fault)
        return ToolResult(status="succeeded", outputs=value["response"])


class TaskCatalogQuery:
    async def query(self, request, context):
        if request.arguments:
            raise ToolEndpointError(ToolError("A42_INVALID_ARGUMENTS", "list_tasks takes no arguments"))
        return ToolResult(status="succeeded", outputs=catalog())


class ActionProxy:
    def __init__(self, api, tool_id):
        self.api, self.tool_id = api, tool_id
        self.executions = {}
        self.monitors = set()

    def ident(self, key):
        return self.executions[(key.invocation_id, key.attempt_id)]

    async def start(self, request, context, events):
        print("A42_PROVIDER_START " + self.tool_id + " " + context.invocation_id, flush=True)
        if self.api.fault:
            raise ToolEndpointError(ToolError("A42_PROVIDER_UNCERTAIN", self.api.fault))
        limit = MAX_ACTION_MS.get(self.tool_id, 180000)
        timeout = (
            limit
            if context.deadline_ms is None
            else context.deadline_ms - round(time.time() * 1000)
        )
        if timeout < 100:
            raise ToolEndpointError(
                ToolError("A42_DEADLINE_EXCEEDED", "No execution budget remains")
            )
        try:
            value = await self.api.request(
                "POST",
                f"/tools/{self.tool_id}:invoke",
                dict(
                    arguments=dict(request.arguments),
                    timeout_ms=min(timeout, limit),
                    caller_id=f"{context.invocation_id}/{context.attempt_id}",
                ),
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            # A lost admission response does not prove that motion was rejected.
            # Do not retry or report failure as though the robot never moved.
            self.api.fault = "Private admission outcome is unknown: " + type(exc).__name__
            self.executions[(context.invocation_id, context.attempt_id)] = None
            return ToolAccepted(details={"admission_outcome": "unknown"})
        print("A42_PROVIDER_ADMITTED " + self.tool_id + " " + str(value), flush=True)
        self.executions[(context.invocation_id, context.attempt_id)] = value["invocation_id"]
        task = asyncio.create_task(self.monitor(context.execution_key, events))
        self.monitors.add(task)
        task.add_done_callback(self.monitors.discard)
        return ToolAccepted(details={"private_invocation_id": value["invocation_id"]})

    async def monitor(self, key, events):
        while True:
            try:
                record = await self.api.request("GET", "/invocations/" + self.ident(key))
            except httpx.TimeoutException:
                # Composing linked USD can briefly stall the local HTTP thread.
                await asyncio.sleep(0.25)
                continue
            if record["phase"] in TERMINAL:
                kind = {
                    "completed": "executor_completed",
                    "failed": "executor_failed",
                    "cancelled": "cancelled",
                    "unknown": "executor_failed",
                }[record["phase"]]
                # Unknown is recovered through status/result, never reported as failed.
                if record["phase"] != "unknown":
                    await events.emit(
                        ToolEvent(type=kind, data={"private_invocation_id": self.ident(key)})
                    )
                return
            await asyncio.sleep(0.05)

    async def cancel(self, key, reason=None):
        if self.ident(key) is None:
            return ToolControlResponse(
                command="cancel",
                status="rejected",
                error=ToolError("A42_STOP_UNCONFIRMED", "Private execution identity is unknown"),
            )
        value = await self.api.request("POST", "/invocations/" + self.ident(key) + "/cancel", {})
        return ToolControlResponse(command="cancel", status="accepted", details=value)

    async def status(self, key):
        if self.ident(key) is None:
            return ToolExecutionStatus(
                phase="unknown", error=ToolError("A42_ADMISSION_UNKNOWN", self.api.fault)
            )
        record = await self.api.request("GET", "/invocations/" + self.ident(key))
        phase = "accepted" if record["phase"] == "queued" else record["phase"]
        error = None
        if phase in ("failed", "unknown"):
            error = ToolError(
                "A42_EXECUTION_FAILED", str((record.get("result") or {}).get("error") or phase)
            )
        return ToolExecutionStatus(phase=phase, error=error)

    async def result(self, key):
        if (key.invocation_id, key.attempt_id) not in self.executions:
            return ToolResultResponse(status="not_found")
        if self.ident(key) is None:
            return ToolResultResponse(
                status="available",
                result=ToolResult(
                    status="unknown",
                    outputs={"stopped": False},
                    error=ToolError("A42_ADMISSION_UNKNOWN", self.api.fault),
                ),
            )
        record = await self.api.request("GET", "/invocations/" + self.ident(key))
        if record["result"] is None:
            return ToolResultResponse(status="pending")
        return ToolResultResponse(status="available", result=execution_result(record))


def native_command(profile, output, port, *, contact_pick=False, scene_pick=False):
    source = Path(__file__).resolve().parent
    config_file = Path(os.environ["A42_NATIVE_CONFIG"]).resolve(strict=True)
    config = json.loads(config_file.read_text())
    for key in (
        "project",
        "source_root",
        "recording",
        "isaacsim",
        "python_env",
        "output",
        "candidate",
        "legacy_runtime",
        "og_python_env",
    ):
        if key in config:
            value = Path(config[key]).expanduser()
            config[key] = str((config_file.parent / value).resolve())
    config.update(port=port, host="127.0.0.1", output=str(output / "native_runs"))
    path = output / "private_config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    python_env = config["og_python_env"] if profile in {"r1pro", "team"} else config["python_env"]
    env = dict(
        HOME=str(Path.home()),
        USER=os.environ.get("USER", "user"),
        LANG="C.UTF-8",
        PATH=python_env + "/bin:/usr/bin:/bin",
        PYTHONPATH=str(source),
        ISAAC_SIM_ROOT=config["isaacsim"],
        CONDA_PREFIX=python_env,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        GIT_PYTHON_REFRESH="quiet",
    )
    # Preserve the real Core process ownership marker across SDK environment setup.
    for key, value in os.environ.items():
        if key.startswith("PAOS_"):
            env[key] = value
    arguments = [
        "-B",
        "-m",
        "a42_adapter",
        "serve",
        "--backend",
        profile,
        "--config",
        str(path),
        "--run-name",
        "native",
        "--max-runtime-seconds",
        "10800",
    ]
    if contact_pick:
        arguments.append("--contact-pick")
    if scene_pick:
        arguments.append("--scene-pick")
        env["ISAAC_SCENE_DEPLOYMENT"] = (
            os.environ.get("A42_SCENE_INPUT_CONFIG") or os.environ["ISAAC_SCENE_DEPLOYMENT"]
        )
    if profile == "team" and os.environ.get("A42_TEAM_PYTHON_DEPS"):
        env["PYTHONPATH"] += os.pathsep + os.environ["A42_TEAM_PYTHON_DEPS"]
    if profile in {"r1pro", "team"}:
        env.update(
            PYTHONEXE=python_env + "/bin/python",
            OMNIGIBSON_HEADLESS="1",
            OMNIGIBSON_DATA_PATH=config["source_root"] + "/og51_datasets",
            TORCH_COMPILE_DISABLE="1",
        )
        return ["bash", config["isaacsim"] + "/python.sh", *arguments], env
    return [
        "bash",
        "-c",
        'set -e; set +u; source "$ISAAC_SIM_ROOT/setup_conda_env.sh"; set -u; exec python "$@"',
        "a42-native",
        *arguments,
    ], env


async def run(args):
    if args.mode == "native" and args.profile == "team" and os.environ.get("A42_TEAM_PRIVATE_PORT"):
        args.private_port = int(os.environ["A42_TEAM_PRIVATE_PORT"])
    root = Path(__file__).resolve().parent
    output = Path(os.environ["A42_RUN_ROOT"]) / (
        args.mode + "-" + args.profile + "-" + uuid.uuid4().hex[:12]
    )
    output.mkdir(parents=True, exist_ok=False)
    if args.mode == "demo":
        command = [
            sys.executable,
            "-B",
            str(root / "demo_worker.py"),
            "--profile",
            args.profile,
            "--port",
            str(args.private_port),
            "--output",
            str(output / "plant"),
        ]
        environment = os.environ.copy()
    else:
        command, environment = native_command(args.profile, output, args.private_port,
                                              contact_pick=args.contact_pick, scene_pick=args.scene_pick)
    with (output / "private_backend.log").open("wb") as log:
        child = subprocess.Popen(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    api = PrivateAPI(args.private_port)
    node = None
    proxies = []
    try:
        node = Node()
        deadline = time.monotonic() + (30 if args.mode == "demo" else 600)
        while True:
            if child.poll() is not None:
                raise RuntimeError("Private backend exited: " + str(output / "private_backend.log"))
            try:
                health = await api.request("GET", "/health")
                if health["ready"]:
                    break
            except (httpx.HTTPError, ToolEndpointError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("Private backend readiness deadline")
            await asyncio.sleep(0.1)
        instance = "a42-provider-" + uuid.uuid4().hex
        endpoint_id = "a42." + args.profile
        kind = f"isaac-{args.profile}-only"
        if args.scene_pick:
            kind = SCENE_BACKENDS[args.profile]
        tools = sorted(tools_for_backend(kind, contact_pick=args.contact_pick))
        operations = []
        implementations = {}
        for tool in tools:
            spec = tool_spec(tool)
            operations.append(
                ToolOperationDescriptor(
                    name=spec["operation"],
                    semantics=spec["semantics"],
                    cancellable=spec["semantics"] == "action",
                    status_supported=spec["semantics"] == "action",
                    max_concurrency=1,
                )
            )
            if spec["semantics"] == "action":
                implementation = ActionProxy(api, tool)
                proxies.append(implementation)
            else:
                implementation = TaskCatalogQuery() if tool == CATALOG_TOOL else StateQuery(api)
            implementations[spec["operation"]] = implementation
        descriptor = ToolEndpointDescriptor(
            protocol_version=TOOL_ENDPOINT_PROTOCOL,
            endpoint_id=endpoint_id,
            operations=tuple(operations),
        )
        handler = ToolEndpointHandler(
            descriptor, endpoint_instance_id=instance, operations=implementations
        )

        async def publish(batch):
            node.send_output("to_gateway", batch)

        binding = DoraToolEndpointBinding(handler, event_sink=publish)
        last_registration = 0.0
        while True:
            if child.poll() is not None:
                raise RuntimeError("Private backend was lost")
            if time.monotonic() - last_registration >= 2.0:
                envelope = make_registration_envelope(
                    descriptor,
                    endpoint_instance_id=instance,
                    request_id="register-" + uuid.uuid4().hex,
                )
                node.send_output("to_gateway", tool_envelope_to_message(envelope).to_arrow())
                try:
                    health = await api.request("GET", "/health")
                except (httpx.TimeoutException, httpx.NetworkError):
                    # Renew registration while USD composition blocks local health
                    # reads. New actions wait for the private backend to respond.
                    health = {"ready": False, "busy": any(proxy.monitors for proxy in proxies)}
                status = EndpointStatus(
                    endpoint_id=endpoint_id,
                    state="ready" if health["ready"] and not api.fault else "unavailable",
                    active_invocations=int(health["busy"]),
                    details=dict(
                        execution_mode=args.mode,
                        physics_validated=False if args.mode == "demo" else None,
                    ),
                )
                node.send_output(
                    "to_gateway",
                    tool_envelope_to_message(
                        make_endpoint_status_envelope(status, endpoint_instance_id=instance)
                    ).to_arrow(),
                )
                last_registration = time.monotonic()
                (output / "provider.json").write_text(
                    json.dumps(
                        dict(
                            profile=args.profile,
                            mode=args.mode,
                            endpoint_id=endpoint_id,
                            instance_id=instance,
                            private_pid=child.pid,
                            ready=health["ready"],
                            output=str(output),
                            physics_validated=False if args.mode == "demo" else None,
                        )
                    )
                    + "\n"
                )
            event = await asyncio.to_thread(node.next)
            if event is None or event.get("type") == "STOP":
                break
            if event.get("type") == "INPUT" and event.get("id") == "from_gateway":
                from forge_msgs import ToolMessage
                from forge_tool.dora import tool_message_to_envelope

                envelope = tool_message_to_envelope(ToolMessage.from_arrow(event["value"]))
                with (output / "wire_requests.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                type=envelope.message_type,
                                invocation_id=envelope.invocation_id,
                                operation=envelope.operation,
                                request_id=envelope.request_id,
                            )
                        )
                        + "\n"
                    )
                if envelope.message_type == "endpoint.registry.response":
                    if envelope.payload.get("status") != "accepted":
                        raise RuntimeError(
                            "Gateway rejected provider registration: " + str(envelope.payload)
                        )
                    continue
                for batch in await binding.dispatch_input(event["value"]):
                    node.send_output("to_gateway", batch)
    finally:
        if node is not None:
            try:
                envelope = make_unregister_envelope(
                    endpoint_id="a42." + args.profile,
                    endpoint_instance_id=instance,
                    request_id="unregister-" + uuid.uuid4().hex,
                )
                node.send_output("to_gateway", tool_envelope_to_message(envelope).to_arrow())
            except Exception:
                pass
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                await asyncio.to_thread(child.wait, 15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                await asyncio.to_thread(child.wait, 5)
        for proxy in proxies:
            for task in proxy.monitors:
                task.cancel()
        await api.client.aclose()
        (output / "provider_shutdown.json").write_text(
            json.dumps(
                dict(
                    child_returncode=child.returncode,
                    child_exited=child.poll() is not None,
                    execution_mode=args.mode,
                )
            )
            + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("demo", "native"), required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--private-port", type=int, default=19144)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--contact-pick", action="store_true")
    variants.add_argument("--scene-pick", action="store_true")
    args = parser.parse_args()
    if args.contact_pick and args.mode != "native":
        parser.error("Contact pick/place requires native mode")
    if args.scene_pick and (args.mode != "native" or args.profile not in SCENE_BACKENDS):
        parser.error("Scene pick requires a supported native robot")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
