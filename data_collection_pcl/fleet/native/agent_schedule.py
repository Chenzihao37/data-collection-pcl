"""Plan and validate constrained A42 schedules without importing Isaac or an SDK.

Only the delivery's Flow compiler is reused. AI2-THOR's state checker and worker
are deliberately replaced by A42 contracts and the existing native controllers.
"""
import argparse
import ast
from copy import deepcopy
import datetime
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import time
from urllib import error, request

try:
    from .vendor.multiagentos.flow_language import compile_flow
except ImportError:
    from vendor.multiagentos.flow_language import compile_flow

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
SCHEMA = "a42.agent-flow.v1"
LIMIT = 131072
# ID 5 is a logical coordinator, never a physical robot or a free actuator.
SKILLS = {
    "InspectPatrol": (1, 1), "InspectReview": (2, 5),
    "CartDock": (3, 2), "DockReview": (4, 5),
    "RaiseHands": (5, 3), "ApproachEast": (6, 3),
    "ApproachSouth": (7, 3), "AlignPickup": (8, 3),
    "PickupReview": (9, 5), "PickAndTuck": (10, 3),
    "PlaceOnWork": (11, 3), "AssemblyEntry": (12, 5),
    "NativeAssembly": (None, 3),
    "PostReady": (115, 5), "ApproachProduct": (116, 3),
    "PickProduct": (117, 3), "ReloadAndYield": (118, 3),
    "Transit119": (119, 5), "ReceiveProduct": (120, 4),
    "UnloadProduct": (121, 4),
    "CartNorth": (119, 2), "FinishedPrepare": (119, 4),
    "AssemblyReturn": (119, 3),
}
PRE = tuple(list(SKILLS)[:12])
POST = ("PostReady", "ApproachProduct", "PickProduct", "ReloadAndYield",
        "Transit119", "ReceiveProduct", "UnloadProduct")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def source_paths():
    """Inputs that can change plan meaning, including the pinned upstream compiler."""
    return sorted([p for p in ROOT.iterdir() if p.suffix in (".py", ".sh")]
                  + [ROOT / "agent_contract.md"]
                  + [p for p in (ROOT / "vendor").rglob("*")
                     if p.is_file() and p.suffix != ".pyc"]
                  + [WORKSPACE / "evidence" / name for name in
                     ("gate1_geometry_certificate.json", "gate3_post_geometry_certificate.json")])


def fingerprint():
    return {str(p.relative_to(WORKSPACE)): digest(p.read_bytes()) for p in source_paths()}


def context(mode="workflow", through=12, skip_dog=False, tail_end="stay"):
    if mode not in ("workflow", "post", "tail119") or type(through) is not int or through not in (7, 12, 121):
        raise ValueError("Unsupported native mode or cutoff")
    if type(skip_dog) is not bool or tail_end not in ("stay", "clearing", "shelf"):
        raise ValueError("Invalid skip-dog or tail destination")
    if mode != "workflow" and (through != 121 or skip_dog):
        raise ValueError("Preset modes require cutoff 121 and no skip-dog flag")
    if mode == "workflow" and through == 121 and skip_dog:
        raise ValueError("Full workflow requires inspection actions")
    return dict(mode=mode, through_action=through, skip_dog=skip_dog, tail_end=tail_end)


def phases(ctx):
    if ctx != context(ctx["mode"], ctx["through_action"], ctx["skip_dog"], ctx["tail_end"]):
        raise ValueError("Unexpected scheduling context fields")
    result = {}
    if ctx["mode"] == "workflow":
        result["pre"] = list(PRE[2 if ctx["skip_dog"] else 0:min(12, ctx["through_action"])])
        if ctx["through_action"] == 121:
            result["assembly"] = ["NativeAssembly"]
    if ctx["through_action"] == 121:
        result["post"] = list(POST[4:] if ctx["mode"] == "tail119" else POST)
        result["transit119"] = ["CartNorth", "FinishedPrepare"]
        if ctx["tail_end"] != "stay":
            result["transit119"].append("AssemblyReturn")
    return result


def leaf(skill):
    return dict(skill=skill, robot=SKILLS[skill][1], package=skill)


def reference_flows(ctx):
    return {phase: {"parallel" if phase == "transit119" else "sequence": [leaf(s) for s in skills]}
            for phase, skills in phases(ctx).items()}


def strict_json(data):
    if len(data) > LIMIT:
        raise ValueError("Schedule exceeds 128 KiB")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON field: " + key)
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError("Non-finite JSON value: " + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid_constant)


def validate_flows(flows, ctx):
    required = phases(ctx)
    if not isinstance(flows, dict) or set(flows) != set(required):
        raise ValueError("Exactly these phases are required: " + repr(list(required)))
    compiled = {}
    for phase, skills in required.items():
        actions, _ = compile_flow(flows[phase], exposed_tools=skills, check_parallel_robots=True)
        names = [a["tool"] for a in actions]
        if len(names) != len(skills) or set(names) != set(skills):
            raise ValueError(phase + ": every required skill must appear exactly once")
        ancestors = {}
        for a in actions:
            name, aid = a["tool"], a["action_id"]
            if a["robot_ids"] != [SKILLS[name][1]] or a["work_package_id"] != name or a["arguments"]:
                raise ValueError(phase + ": forbidden robot, package or motion arguments for " + name)
            prior = set(a["depends_on"])
            for dep in a["depends_on"]:
                prior.update(ancestors[dep])
            ancestors[aid] = prior
        by_name = {a["tool"]: a for a in actions}
        if phase == "transit119":
            if any(a["depends_on"] for a in actions):
                raise ValueError("transit119 requires independent jobs at the same action boundary")
        else:
            for first, second in zip(skills, skills[1:]):
                if by_name[first]["action_id"] not in ancestors[by_name[second]["action_id"]]:
                    raise ValueError(phase + ": missing mandatory order " + first + " -> " + second)
        compiled[phase] = actions
    return compiled


def seal(flows, ctx, provenance):
    validate_flows(flows, ctx)
    return dict(schema=SCHEMA, context=ctx, flows=deepcopy(flows),
                source_sha256=fingerprint(), provenance=provenance)


def validate_plan(plan, expected_context=None):
    if not isinstance(plan, dict) or set(plan) != {"schema", "context", "flows", "source_sha256", "provenance"}:
        raise ValueError("Invalid schedule envelope")
    if plan["schema"] != SCHEMA or (expected_context is not None and plan["context"] != expected_context):
        raise ValueError("Schedule mode/cutoff/inspection/tail differs from this launch")
    if plan["source_sha256"] != fingerprint():
        raise ValueError("Schedule sources or geometry changed; regenerate and revalidate the plan")
    provenance = plan["provenance"]
    if not isinstance(provenance, dict) or provenance.get("kind") not in ("model", "reference", "candidate", "fallback"):
        raise ValueError("Schedule must disclose its provenance")
    return validate_flows(plan["flows"], plan["context"])


def load_plan(path, expected_context=None):
    plan = strict_json(Path(path).read_bytes())
    return plan, validate_plan(plan, expected_context)


def planning_payload(ctx):
    required = phases(ctx)
    return dict(task="A42 native inspection, raw transport, assembly and product delivery",
                context=ctx, robots={1: "aliengo", 2: "zm_robot", 3: "assembly", 4: "finished", 5: "logical coordinator"},
                required_phases={p: [leaf(s) for s in skills] for p, skills in required.items()},
                mandatory_sequence={p: skills for p, skills in required.items() if p != "transit119"},
                transit119="All required jobs independent; native return interlock remains mandatory",
                execution="One native clock at 240 Hz; A42 measured guards own all physical success decisions")


def read_env(path=None, *, use_environment=True):
    """Read only literal provider settings; never source a colleague's shell file."""
    values = {}
    allowed = {"LLM_API_KEY", "LLM_API_BASE", "LLM_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL"}
    if path:
        for line in Path(path).read_text().splitlines():
            line = line.strip().removeprefix("export ")
            if "=" not in line:
                continue
            key, raw = line.split("=", 1)
            if key.strip() in allowed:
                try:
                    value = ast.literal_eval(raw.strip())
                except (SyntaxError, ValueError):
                    raise ValueError(f"{key.strip()} must be a quoted literal string") from None
                if not isinstance(value, str):
                    raise ValueError("Provider configuration must use quoted literal strings")
                values[key.strip()] = value
    if use_environment:
        values.update({k: os.environ[k] for k in allowed if k in os.environ})
    return values


def provider_parameters(settings):
    key = settings.get("LLM_API_KEY") or settings.get("OPENAI_API_KEY")
    model = settings.get("LLM_MODEL")
    base = settings.get("LLM_API_BASE") or settings.get("OPENAI_BASE_URL")
    if not key or not model or not base:
        raise ValueError("Configure LLM_API_KEY, LLM_API_BASE and LLM_MODEL (or --env-file)")
    if not base.startswith("https://"):
        raise ValueError("Model endpoint must use HTTPS")
    return key, model, base


def complete(messages, settings, *, timeout=60):
    key, model, base = provider_parameters(settings)
    body = json.dumps(dict(model=model, messages=messages, temperature=0,
                           max_tokens=4096, response_format={"type": "json_object"})).encode()
    req = request.Request(base.rstrip("/") + "/chat/completions", body,
                          {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=timeout) as response:
            data = response.read(2 * 1024 * 1024 + 1)
        if len(data) > 2 * 1024 * 1024:
            raise ValueError("Model response too large")
        payload = json.loads(data)
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Model output truncated")
        return choice["message"]["content"]
    except error.HTTPError as exc:
        raise RuntimeError("Model HTTP status " + str(exc.code)) from None
    except (error.URLError, TimeoutError, ConnectionError, HTTPException):
        raise RuntimeError("Model endpoint unavailable or timed out") from None


def model_plan(ctx, settings, *, attempts=3, timeout=60, fallback=False, completion=None):
    if type(attempts) is not int or not 1 <= attempts <= 4 or not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError("Use 1..4 attempts and a timeout in (0,120] seconds")
    completion = completion or complete
    messages = [{"role": "system", "content": "You are in whole-flow mode. Follow that section of the manual.\n\n"
                 + (ROOT / "agent_contract.md").read_text()},
                {"role": "user", "content": json.dumps(planning_payload(ctx))}]
    records = []
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        raw = None
        try:
            raw = completion(messages, settings, timeout=timeout)
            candidate = strict_json(raw)
            if not isinstance(candidate, dict) or set(candidate) - {"flows", "rationale"} or "flows" not in candidate:
                raise ValueError("Return exactly flows and optional rationale")
            validate_flows(candidate["flows"], ctx)
            records.append(dict(attempt=attempt, accepted=True, elapsed_s=time.monotonic()-started,
                                response_sha256=digest(raw.encode())))
            return seal(candidate["flows"], ctx, dict(kind="model", model=settings.get("LLM_MODEL"),
                        attempts=records, rationale=str(candidate.get("rationale", ""))[:2000]))
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            # Provider errors never include headers or a provider response body.
            message = str(exc)[:800] if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
            records.append(dict(attempt=attempt, accepted=False, error=message,
                                elapsed_s=time.monotonic()-started))
            if raw is not None:
                messages.append({"role": "assistant", "content": raw[:LIMIT]})
            messages.append({"role": "user", "content": json.dumps({"validation_feedback": message,
                             "instruction": "Return the COMPLETE corrected flows; keep all hard constraints."})})
    if fallback:
        return seal(reference_flows(ctx), ctx, dict(kind="fallback", model=settings.get("LLM_MODEL"), attempts=records))
    raise RuntimeError("Agent planning rejected; no native execution started: " + json.dumps(records))


def write_plan(path, plan):
    validate_plan(plan)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "validate"))
    parser.add_argument("--mode", choices=("workflow", "post", "tail119"), default="workflow")
    parser.add_argument("--through-action", type=int, choices=(7, 12, 121))
    parser.add_argument("--skip-dog", action="store_true")
    parser.add_argument("--tail-end", choices=("stay", "clearing", "shelf"), default="stay")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--reference", action="store_true", help="Offline baseline; explicitly NOT an agent result")
    parser.add_argument("--candidate", type=Path, help="Validate supplied flows without calling a model")
    parser.add_argument("--fallback", action="store_true", help="Disclose certified-graph fallback after planning rejection")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.command == "validate":
        if not args.plan:
            parser.error("validate requires --plan")
        plan, compiled = load_plan(args.plan)
        print(json.dumps(dict(valid=True, context=plan["context"], provenance=plan["provenance"],
                              phases={k: len(v) for k, v in compiled.items()}), ensure_ascii=False))
        return
    if not args.output or (args.reference and args.candidate):
        parser.error("plan requires --output; use only one of --reference and --candidate")
    ctx = context(args.mode, args.through_action or (12 if args.mode == "workflow" else 121), args.skip_dog, args.tail_end)
    if args.reference:
        plan = seal(reference_flows(ctx), ctx, dict(kind="reference"))
    elif args.candidate:
        candidate = strict_json(args.candidate.read_bytes())
        plan = seal(candidate["flows"], ctx, dict(kind="candidate", file_sha256=digest(args.candidate.read_bytes())))
    else:
        plan = model_plan(ctx, read_env(args.env_file), attempts=args.attempts, timeout=args.timeout, fallback=args.fallback)
    plan["provenance"]["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_plan(args.output, plan)
    print(json.dumps(dict(valid=True, path=str(args.output.resolve()), context=ctx,
                          provenance=plan["provenance"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
