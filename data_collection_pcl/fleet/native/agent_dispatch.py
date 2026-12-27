"""Dispatch checked model selections or a sealed Flow to A42's native skills."""
import json
from pathlib import Path
import time

if __package__:
    from .agent_schedule import ROOT, SKILLS, complete, context, digest, load_plan, phases, provider_parameters, read_env, strict_json
else:
    from agent_schedule import ROOT, SKILLS, complete, context, digest, load_plan, phases, provider_parameters, read_env, strict_json


class AgentDispatcher:
    def __init__(self, flow, path=None, *, agent_env=None):
        self.flow = flow
        revision = flow.report["trajectory_revision"]
        self.context = context(revision["mode"], revision["through_action"], revision["skip_dog"], revision["tail_end"])
        self.live = agent_env is not None
        if self.live:
            if path is not None:
                raise ValueError("Choose either step-by-step scheduling or a sealed plan")
            self.settings = read_env(agent_env, use_environment=False)
            _, model, _ = provider_parameters(self.settings)
            handbook = (ROOT / "agent_contract.md").read_bytes()
            self.system_prompt = "你正在使用逐步调度模式。按手册的逐步调度章节回答。\n\n" + handbook.decode()
            self.skills = phases(self.context)
            provenance = dict(kind="model", model=model, handbook_sha256=digest(handbook))
            (flow.out / "agent_contract.md").write_bytes(handbook)
        else:
            plan, compiled = load_plan(path, self.context)
            self.skills = {phase: [action["tool"] for action in actions] for phase, actions in compiled.items()}
            provenance = plan["provenance"]
            (flow.out / "agent_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
            (flow.out / "agent_compiled.json").write_text(json.dumps(compiled, indent=2) + "\n")
        self.states = dict.fromkeys(self.skills, "pending")
        self.serial_phases = [phase for phase in self.skills if phase != "transit119"]
        self.journal = flow.out / "agent_events.jsonl"
        self.report = flow.report["agent_scheduling"] = dict(
            schema="a42.agent-execution.v1", status="ready", provenance=provenance,
            phases=self.states, completed_skills=[],
            one_native_clock=True, physical_success_requires_native_audits=True,
            mock_vqa_preserved=True, contact_force_grasp_validated=False)
        if self.live:
            self.report.update(mode="next_skill", decisions=[])
        else:
            self.report["plan_sha256"] = digest(Path(path).read_bytes())
        self.event("validated", mode="next_skill" if self.live else "sealed_flow")

    def choose_next(self, phase, expected):
        actions = self.flow.report.get("actions", [])
        tray = self.flow.tray
        completed = self.report["completed_skills"]
        payload = dict(
            mode="next_skill", run_context=self.context, phase=phase,
            phase_skills=sorted(self.skills[phase]), completed_skills=completed,
            last_native_action={k: actions[-1].get(k) for k in ("id", "status")} if actions else None,
            native_state=dict(tray_owner=tray.owner, assembled=bool(tray.assembled),
                              holders=self.flow.fleet.check_holder()),
        )
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        self.event("decision_requested", phase=phase, completed_skills=completed)
        for attempt in (1, 2):
            started = time.monotonic()
            selected = None
            try:
                reply = strict_json(complete(messages, self.settings))
                if isinstance(reply, dict) and set(reply) == {"skill"} and isinstance(reply["skill"], str):
                    selected = reply["skill"]
                    if selected not in self.skills[phase]:
                        selected = None
                    reason = "sequence" if selected else "unavailable_skill"
                else:
                    reason = "invalid_response_shape"
            except (ValueError, TypeError, RecursionError):
                reason = "invalid_response"
            except (RuntimeError, KeyError, IndexError):
                reason = "provider_error"
            accepted = selected == expected
            entry = dict(phase=phase, attempt=attempt, selected=selected, accepted=accepted,
                         physics_step=self.flow.r.budget.steps, elapsed_s=time.monotonic() - started)
            if not accepted:
                entry["reason"] = reason
            self.report["decisions"].append(entry)
            self.event("decision", **{k: v for k, v in entry.items() if k != "physics_step"})
            if accepted:
                return selected
            messages.append({"role": "user", "content": json.dumps(dict(
                validation_feedback=reason, rejected_skill=selected,
                instruction="核对手册、当前阶段和最后一个已完成技能，重新选择唯一的下一步。"
            ), ensure_ascii=False)})
        raise RuntimeError(f"Agent did not select a valid next skill in {phase} after two attempts")

    def event(self, kind, **extra):
        row = dict(event=kind, physics_step=self.flow.r.budget.steps, **extra)
        with self.journal.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def fail(self, exc):
        self.report["status"] = "failed"
        errors = []
        for name, stop in [("zm_robot", lambda: self.flow.r.stop("zm_robot"))] + [
                (role, lambda robot=robot: robot._velocity(0., 0.))
                for role, robot in self.flow.fleet.robots.items()]:
            try:
                stop()
            except Exception as stop_error:
                errors.append(dict(robot=name, error=type(stop_error).__name__))
        self.event("failed", error=type(exc).__name__, stop_errors=errors)
        self.flow.save()

    def begin(self, phase):
        if self.report["status"] == "failed" or self.states.get(phase) != "pending":
            raise RuntimeError("Schedule phase cannot start: " + phase)
        if phase == "transit119":
            if self.states.get("post") != "running":
                raise RuntimeError("Transit119 must run inside the post phase")
        else:
            prior = self.serial_phases[:self.serial_phases.index(phase)]
            if any(self.states[p] != "passed" for p in prior):
                raise RuntimeError("Earlier native schedule phase has not passed")
        self.states[phase] = "running"
        self.report["status"] = "executing"
        self.event("phase_started", phase=phase)

    def run_phase(self, phase, operations):
        """Operations contain native action wrappers, never code supplied by the model."""
        try:
            if set(operations) != set(self.skills[phase]):
                raise RuntimeError("Native operation bindings differ from the skill contract")
            self.begin(phase)
            for expected in self.skills[phase]:
                name = self.choose_next(phase, expected) if self.live else expected
                self.event("skill_started", phase=phase, skill=name, robot_ids=[SKILLS[name][1]])
                operations[name]()
                # Native action wrappers raise on failure. Never apply symbolic
                # state effects or trust the model to mark a skill successful.
                self.report["completed_skills"].append(name)
                self.event("skill_passed", phase=phase, skill=name)
            self.states[phase] = "passed"
            self.event("phase_passed", phase=phase)
            self.flow.save()
        except BaseException as exc:
            self.states[phase] = "failed"
            self.fail(exc)
            raise

    def declare_transit(self, clock, bindings):
        """Use the compiled parallel graph and fixed native resource/ready contracts."""
        self.begin("transit119")
        if set(bindings) != set(self.skills["transit119"]):
            raise RuntimeError("Native transit bindings differ from the checked plan")
        jobs = {}
        for skill in self.skills["transit119"]:
            name, function, resources, ready = bindings[skill]
            jobs[skill] = clock.spawn(name, function, logical_action_id=119, resources=resources, ready=ready)
        self.event("parallel_declared", skills=list(jobs))
        return jobs

    def finish_transit(self, jobs):
        if self.states.get("transit119") != "running" or any(j.state != "passed" for j in jobs.values()):
            raise RuntimeError("Native parallel jobs have not all passed")
        self.states["transit119"] = "passed"
        self.event("phase_passed", phase="transit119", jobs={name: dict(start_step=j.start_step, end_step=j.end_step)
                                                              for name, j in jobs.items()})

    def assert_complete(self):
        if any(state != "passed" for state in self.states.values()):
            raise RuntimeError("Incomplete agent schedule")
        self.report["status"] = "executed"
        self.event("schedule_executed")


def dispatch_actions(flow, phase, operations, invoke):
    """Run native action wrappers under the selected scheduler and keep their receipts."""
    dispatcher = getattr(flow, "agent_scheduler", None)
    if dispatcher is None:
        for aid, operation in operations:
            invoke(aid, operation)
        return
    by_id = {aid: (name, robot) for name, (aid, robot) in SKILLS.items()
             if name not in ("CartNorth", "FinishedPrepare", "AssemblyReturn")}
    dispatcher.run_phase(phase, {by_id[aid][0]: lambda aid=aid, op=op: invoke(aid, op)
                                for aid, op in operations})
