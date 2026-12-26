"""Receipt-driven two-level scheduling, independent of replay, PhysX and the LLM client."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
import random
from time import sleep
from typing import Protocol

if __package__:
    from .agent_schedule import complete, provider_parameters, read_env, strict_json
    from .a42_workflow import DETAILED_TASKS as COARSE_TASKS_25, Task
    from .rsi_execution import Action, Observation, Receipt, RecordingWithR1ProFailureExecutor, SkillExecutor
    from .rsi_memory import ExperienceMemory, JSON, TRAY_CLASS, encode, utc_now
    from .rsi_scene import (ASSEMBLY, FINISHED, R1, INSPECTION_SKILLS, INSPECTION_CLASS, AgentRoster, TRAY_GRASP_TASKS,
                            build_agents_snapshot, eligible_agents)
else:
    from agent_schedule import complete, provider_parameters, read_env, strict_json
    from a42_workflow import DETAILED_TASKS as COARSE_TASKS_25, Task
    from rsi_execution import Action, Observation, Receipt, RecordingWithR1ProFailureExecutor, SkillExecutor
    from rsi_memory import ExperienceMemory, JSON, TRAY_CLASS, encode, utc_now
    from rsi_scene import (ASSEMBLY, FINISHED, R1, INSPECTION_SKILLS, INSPECTION_CLASS, AgentRoster, TRAY_GRASP_TASKS,
                           build_agents_snapshot, eligible_agents)


def format_lift_mm(metres: float) -> str:
    """Round display values only. Receipts retain full-precision SI measurements."""
    return f"{metres * 1000:.3f} mm"


class DecisionPolicy(Protocol):
    provider: str

    def decide(self, payload: JSON) -> JSON: ...


class ModelPolicy:
    provider = "model"

    def __init__(self, env: Path, contract: str | None = None):
        self.settings = read_env(env, use_environment=False)
        self.model = provider_parameters(self.settings)[1]
        self.contract = contract if contract is not None else Path(__file__).with_name("rsi_contract.md").read_text(encoding="utf-8")

    def decide(self, payload: JSON) -> JSON:
        messages = [{"role": "system", "content": self.contract},
                    {"role": "user", "content": encode(payload).decode()}]
        return strict_json(self._complete_with_retry(messages, complete))

    def _complete_with_retry(self, messages, transport=complete):
        backoffs = (2.0, 5.0, 10.0)
        transient_errors = {"Model endpoint unavailable or timed out"}
        transient_errors.update(f"Model HTTP status {code}" for code in (429, 500, 502, 503, 504))
        for attempt in range(len(backoffs) + 1):
            try:
                return transport(messages, self.settings, timeout=120)
            except RuntimeError as exc:
                if str(exc) not in transient_errors or attempt == len(backoffs):
                    raise
                sleep(backoffs[attempt])


class DecisionRejected(ValueError):
    pass


def target_object(task: Task) -> str:
    if task.key == "inspect":
        return INSPECTION_CLASS
    if task.key in TRAY_GRASP_TASKS:
        return TRAY_GRASP_TASKS[task.key][0]
    return task.key


def candidate(task: Task, owner: str | None = None) -> JSON:
    agents = eligible_agents(task.key)
    if task.key in ("handoff_workcell", "load_product") and owner:
        agents = (owner,)
    item = dict(task.choice, eligible_agents=list(agents), target_object=target_object(task))
    if task.key in TRAY_GRASP_TASKS:
        item["object_class"] = TRAY_CLASS
    elif task.key == "inspect":
        item.update(operation="corridor_inspection", object_class=INSPECTION_CLASS)
    return item


def check_response(reply: JSON, payload: JSON) -> JSON:
    """Validate the wire schema and bindings to the offered task, robot and receipt."""
    coarse = payload["level"] == "coarse"
    required = {"task_id", "assessment", "memory_update"} if coarse else {"action_id", "assessment"}
    optional = {"assigned_agent"} if coarse else set()
    if not isinstance(reply, dict) or not required <= reply.keys() <= required | optional:
        raise DecisionRejected("Response fields differ from the decision schema")
    assessment = reply["assessment"]
    if (not isinstance(assessment, str) or not 1 <= len(assessment.strip()) <= (100 if coarse else 90)
            or not any("\u3400" <= ch <= "\u9fff" for ch in assessment)):
        raise DecisionRejected("Provide a concise Chinese assessment within the character limit")
    if not coarse:
        selected = reply["action_id"]
        if type(selected) not in (int, str) or selected not in [c["action_id"] for c in payload["action_candidates"]]:
            raise DecisionRejected("Choose an offered action_id with the indicated JSON type")
        return reply
    selected = next((c for c in payload["task_candidates"] if c["task_id"] == reply["task_id"]), None)
    if selected is None:
        raise DecisionRejected("Choose an offered task_id")
    agents = selected["eligible_agents"]
    agent = reply.get("assigned_agent", agents[0] if len(agents) == 1 else None)
    if agent not in agents or next(a for a in payload["agents"] if a["agent_id"] == agent)["status"] == "busy":
        raise DecisionRejected("Choose an available eligible agent")
    if selected["task_id"] == "pick_raw" and payload.get("aligned_pickup_agent") not in (None, agent):
        raise DecisionRejected("The pickup stance is occupied by the aligned robot")
    failure = payload.get("failure_feedback")
    lesson = reply["memory_update"]
    if failure is None:
        if lesson is not None:
            raise DecisionRejected("A new lesson needs a current physical failure receipt")
    else:
        if agent == failure["agent_id"]:
            raise DecisionRejected("Reassign this failed operation to an alternative robot")
        if not isinstance(lesson, dict) or set(lesson) != {"agent_id", "target_object", "conclusion", "recommended_agent"}:
            raise DecisionRejected("Distill the failure receipt into the specified memory_update")
        robot = next(a for a in payload["agents"] if a["agent_id"] == agent)
        if (lesson["agent_id"] != failure["agent_id"]
                or lesson["target_object"] != failure["measured_feedback"].get("object_class", selected["target_object"])
                or lesson["recommended_agent"] not in (agent, robot.get("family", agent))
                or not isinstance(lesson["conclusion"], str) or not 1 <= len(lesson["conclusion"].strip()) <= 200):
            raise DecisionRejected("Ground the lesson in the failed robot, object class and alternative assignment")
    return dict(reply, assigned_agent=agent)


class RSIScheduler:
    def __init__(self, actions: Sequence[Action], executor: SkillExecutor, policy: DecisionPolicy,
                 memory: ExperienceMemory, episode_id: str, *, roster: AgentRoster | None = None,
                 emit: Callable[[JSON], None] = lambda entry: None, inspect_seed: int | None = None):
        ids = [i for t in COARSE_TASKS_25 for i in range(t.first_action, t.last_action+1)]
        if ids != list(range(1, 122)) or [a.id for a in actions] != ids:
            raise ValueError("The scheduler requires the complete ordered A42 action catalog")
        self.actions = list(actions)
        self.executor = executor
        self.policy = policy
        self.memory = memory
        self.episode_id = episode_id
        self.roster = roster or AgentRoster()
        self.emit = emit
        self.inspector = None
        if inspect_seed is None and policy.provider == "model":
            inspect_seed = random.SystemRandom().getrandbits(32)
        self.inspection_hint = None
        if inspect_seed is not None:
            order = list(INSPECTION_SKILLS)
            random.Random(inspect_seed).shuffle(order)
            self.inspection_hint = dict(dispatch_nonce=inspect_seed, rotation_order=order)
        self.completed: list[str] = []
        self.fine_count = 0
        self.halted = False
        self.choices: dict[str, list[list[str]]] = {}
        self.aligned: str | None = None
        self.holder: str | None = None
        self.rejected_coarse: set[str] = set()
        self.last_receipt: JSON | None = None
        self.failure: JSON | None = None
        self.start_memory_sha256 = memory.file_sha256
        self.prior_learning = any(l["agent_id"] == R1 and l["target_object"] == TRAY_CLASS
                                  and l["episode_id"] != episode_id for l in memory.learned_lessons)
        prior_grasps = {(r["agent_id"], r["status"]) for r in memory.execution_records
                        if r["episode_id"] != episode_id and r["measured_feedback"].get("object_class") == TRAY_CLASS
                        and r["measured_feedback"].get("operation") == "tray_grasp"}
        self.prior_learning &= {(R1, "failed"), (ASSEMBLY, "passed")} <= prior_grasps
        self.grasp_receipts: list[Receipt] = []
        self.recoveries: list[tuple[str, str, str]] = []
        self.lesson_count = 0

    def _event(self, kind: str, step: int, **fields) -> None:
        self.emit(dict(event=kind, episode_id=self.episode_id, provider=self.policy.provider,
                       timestamp_utc=utc_now(), physics_step=step, **fields))

    def _decision(self, level: str, task: Task, expected: int | str, **fields) -> JSON:
        correction = None
        for _ in range(3):
            obs = self.executor.observe()
            agents = self.roster.snapshot(obs.environment_state, live_poses=obs.live_poses)
            if level == "fine":
                # An accepted coarse assignment reserves its robot until the task releases it.
                assigned = next(a for a in agents if a["agent_id"] == fields["assigned_agent"])
                assigned["status"] = "busy"
            payload = dict(level=level, episode_id=self.episode_id, physics_step=obs.physics_step,
                           environment_state=obs.environment_state, agents=agents,
                           experience_memory=self.memory.to_prompt_payload(), last_receipt=self.last_receipt,
                           completed_tasks=list(self.completed), **fields)
            if task.key == "inspect" and self.inspection_hint is not None:
                payload["inspection_dispatch_hint"] = self.inspection_hint
            if correction:
                payload["validation_feedback"] = correction
            reply = None
            try:
                reply = self.policy.decide(payload)
                decision = check_response(reply, payload)
                if decision["task_id" if level == "coarse" else "action_id"] != expected:
                    raise DecisionRejected("Selection is out of sequence at the current workflow boundary")
            except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                # Never serialize transport bodies, request headers or provider configuration.
                if level == "coarse":
                    self.rejected_coarse.add(task.key)
                correction = str(exc) if isinstance(exc, DecisionRejected) else "Invalid JSON reply or provider unavailable"
                self._event(level + "_decision", obs.physics_step, task_id=task.key, input=payload,
                            decision=reply, accepted=False, reason=correction)
                continue
            self._event(level + "_decision", obs.physics_step, task_id=task.key, input=payload,
                        decision=decision, accepted=True)
            return decision
        raise RuntimeError(f"No valid {level} decision at {task.key}: {correction}")

    def _save_receipt(self, task: Task, receipt: Receipt) -> None:
        fields = asdict(receipt)
        record = self.memory.record_execution(episode_id=self.episode_id, step_index=self.fine_count+1,
            task_id=task.key, skill=receipt.skill, agent_id=receipt.agent_id, target_object=target_object(task),
            status=receipt.status, failure_code=receipt.failure_code, failure_summary=receipt.failure_summary,
            measured_feedback=dict(receipt.measured_feedback, source=receipt.source,
                                   physics_step_start=receipt.physics_step_start, physics_step_end=receipt.physics_step_end),
            provider=self.policy.provider)
        self.last_receipt = fields
        self._event("failure_receipt" if receipt.status == "failed" else "execution_receipt",
                    receipt.physics_step_end, task_id=task.key, receipt=fields, step_index=record["step_index"])
        if receipt.measured_feedback.get("operation") == "tray_grasp":
            self.grasp_receipts.append(receipt)

    def _record_result(self, task: Task, receipt: Receipt) -> None:
        if receipt.status == "passed":
            self._save_receipt(task, receipt)
            return
        if task.key in TRAY_GRASP_TASKS:
            self.choices.setdefault(task.key, []).append([receipt.agent_id, "failed"])
        # A disk/journal error must not strand a failed manipulator in the aisle.
        try:
            self._save_receipt(task, receipt)
        finally:
            for recovery in self.executor.recover(receipt):
                self._save_receipt(task, recovery)
                if recovery.status != "passed":
                    raise RuntimeError("Executor could not clear the failed assignment")

    def _choose_agent(self, task: Task) -> str:
        # Keep other statically eligible agents visible at pick_raw. Physically continuing
        # a successful alignment requires the gripper already occupying the stance.
        tasks = [task] if self.failure else [t for t in COARSE_TASKS_25 if t.key not in self.completed]
        candidates = [candidate(t, self.holder if t == task else None) for t in tasks]
        if task.key == "inspect" and self.inspection_hint is not None:
            candidates[0]["eligible_agents"] = self.inspection_hint["rotation_order"].copy()
        decision = self._decision("coarse", task, task.key, task_candidates=candidates,
                                  aligned_pickup_agent=self.aligned, failure_feedback=self.failure)
        agent = decision["assigned_agent"]
        if self.failure:
            step = self.executor.observe().physics_step
            lesson = self.memory.add_lesson(episode_id=self.episode_id, source_task_id=task.key,
                                            provider=self.policy.provider, operation=self.failure["measured_feedback"].get("operation"),
                                            **decision["memory_update"])
            self.lesson_count += 1
            self._event("memory_update", step, task_id=task.key, lesson=lesson)
            self._event("recovery_reassignment", step, task_id=task.key, from_agent=self.failure["agent_id"],
                        assigned_agent=agent, lesson_id=lesson["lesson_id"])
        return agent

    def _perform(self, task: Task, agent: str) -> Receipt | None:
        for skill in self.executor.preparation_skills(task, agent):
            self._decision("fine", task, skill, active_task=task.choice, assigned_agent=agent,
                           action_candidates=[dict(action_id=skill, skill=skill)])
            receipt = self.executor.execute_preparation(skill, task, agent)
            if receipt.skill != skill or receipt.agent_id != agent or receipt.action_id is not None:
                raise ValueError("Preparation receipt differs from the requested skill")
            self._record_result(task, receipt)
            if receipt.status == "failed":
                return receipt
        while self.fine_count < task.last_action:
            remaining = self.actions[self.fine_count:task.last_action]
            if task.key == "inspect":
                remaining = [replace(a, label=INSPECTION_SKILLS[agent]) if a.id == 1 else a for a in remaining]
            action = remaining[0]
            self._decision("fine", task, action.id, active_task=task.choice, assigned_agent=agent,
                           action_candidates=[dict(action_id=a.id, skill=a.label) for a in remaining])
            receipt = self.executor.execute(action, task, agent)
            if receipt.action_id != action.id or receipt.agent_id != agent:
                raise ValueError("Execution receipt differs from the dispatched action or robot")
            if action.id == 1:
                receipt = replace(receipt, measured_feedback=dict(receipt.measured_feedback,
                                  operation="corridor_inspection", object_class=INSPECTION_CLASS))
            if action.id in (10, 117, 120):
                receipt = replace(receipt, measured_feedback=dict(receipt.measured_feedback,
                                  operation="tray_grasp", object_class=TRAY_CLASS))
            self._record_result(task, receipt)
            if receipt.status == "failed":
                return receipt
            self.fine_count += 1
        return None

    @staticmethod
    def _matches(scene: JSON, conditions: JSON, carrier: str | None) -> bool:
        for key, value in conditions.items():
            if key == "tray_owner" and value == "assembly_quanta" and carrier:
                # G4 uses the legacy owner name. A native alternative reports its own ID.
                owners = (ASSEMBLY, "assembly_quanta") if carrier == ASSEMBLY else (carrier,)
                if scene.get(key) not in owners:
                    return False
            elif scene.get(key) != value:
                return False
        return True

    def _run_task(self, task: Task) -> None:
        initial = self.executor.observe().environment_state
        if not self._matches(initial, task.entry_state, self.holder):
            raise RuntimeError(f"Scene does not satisfy entry conditions for {task.key}")
        self.failure = None
        # A failed canonical action stays at the cursor, even after earlier actions committed.
        for _ in eligible_agents(task.key):
            agent = self._choose_agent(task)
            before = self.executor.observe().environment_state
            failed = self._perform(task, agent)
            if failed:
                observed = self.executor.observe().environment_state
                if (not failed.retry_safe or before["tray_owner"] != observed["tray_owner"]
                        or failed.measured_feedback.get("tray_undisturbed") is False):
                    raise RuntimeError(f"Executor stopped at {task.key}: {failed.failure_code}")
                self.failure = asdict(failed)
                if task.key == "pick_raw":
                    self.aligned = None
                continue
            scene = self.executor.observe().environment_state
            if not self._matches(scene, task.completion_state, agent):
                raise RuntimeError(f"Final receipt does not satisfy completion conditions for {task.key}")
            if task.key in TRAY_GRASP_TASKS:
                self.choices.setdefault(task.key, []).append([agent, "passed"])
            if self.failure:
                self.recoveries.append((task.key, self.failure["agent_id"], agent))
            if task.key == "align_raw_pickup":
                self.aligned = agent
            if task.key in ("pick_raw", "pick_product"):
                self.holder = agent
            elif task.key in ("handoff_workcell", "load_product"):
                self.holder = None
            if task.key == "inspect":
                self.inspector = agent
            self.completed.append(task.key)
            self.failure = None
            return
        raise RuntimeError(f"No successful reassignment for {task.key}")

    def run(self, through_action: int = 121) -> JSON:
        if through_action not in (2, 4, 12, 121):
            raise ValueError("Choose through_action 2, 4, 12 or 121")
        if self.halted:
            raise RuntimeError("This episode stopped at an uncommitted physical boundary")
        try:
            for task in COARSE_TASKS_25:
                if task.last_action <= through_action and task.key not in self.completed:
                    self._run_task(task)
        except BaseException:
            self.halted = True
            raise
        return self.summary(through_action)

    def summary(self, through_action: int) -> JSON:
        choices = self.choices
        full = self.fine_count == 121 and len(self.completed) == 25
        product_direct = (choices.get("pick_product") == [[ASSEMBLY, "passed"]]
                          and choices.get("unload_product") == [[FINISHED, "passed"]])
        raw_direct = choices.get("pick_raw") == [[ASSEMBLY, "passed"]]
        raw_recovered = choices.get("align_raw_pickup") == [[R1, "failed"], [ASSEMBLY, "passed"]]
        raw_lift = any(r.action_id == 10 and r.agent_id == ASSEMBLY and r.status == "passed"
                       for r in self.grasp_receipts)
        first_choices = self.rejected_coarse.isdisjoint(TRAY_GRASP_TASKS)
        attempts = [r for r in self.grasp_receipts if r.agent_id == R1]
        return dict(provider=self.policy.provider, episode_id=self.episode_id, through_action=through_action,
            inspection_agent=self.inspector, inspection_dispatch_hint=self.inspection_hint,
            coarse_tasks_completed=len(self.completed), fine_actions_completed=self.fine_count,
            r1pro_attempts=len(attempts), r1pro_failures=sum(r.status == "failed" for r in attempts),
            t1_quanta_recoveries=sum(a == R1 and b in (ASSEMBLY, FINISHED) and (key != "align_raw_pickup" or raw_lift)
                                     for key, a, b in self.recoveries),
            tray_task_agent_choices=choices, rsi_memory_lessons_count=len(self.memory.learned_lessons),
            rsi_intra_episode_verified=bool(full and product_direct and raw_direct and raw_recovered
                                             and self.lesson_count and raw_lift and first_choices
                                             and len(attempts) == 1 and attempts[0].status == "failed"),
            rsi_cross_episode_verified=bool(full and product_direct and raw_direct and self.prior_learning
                and choices.get("align_raw_pickup") == [[ASSEMBLY, "passed"]] and raw_lift and first_choices and not attempts),
            initial_memory_file_sha256=self.start_memory_sha256, memory_file_sha256=self.memory.file_sha256,
            final_environment_state=self.executor.observe().environment_state)
