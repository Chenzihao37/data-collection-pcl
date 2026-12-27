"""Executor boundary shared by the offline recording adapter and native controllers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from math import cos, sin
from typing import Iterable, Sequence

if __package__:
    from .a42_workflow import Task, apply_receipt, initial_context
    from .rsi_memory import JSON, TRAY_CLASS
    from .rsi_scene import ASSEMBLY, CART, DOG, FINISHED, R1, R1_STANDBY, TRAY_GRASP_TASKS, DEFAULT_AGENTS, WORKCELL, INSPECTION_SKILLS, STATION_SERVICE_AREAS
else:
    from a42_workflow import Task, apply_receipt, initial_context
    from rsi_memory import JSON, TRAY_CLASS
    from rsi_scene import ASSEMBLY, CART, DOG, FINISHED, R1, R1_STANDBY, TRAY_GRASP_TASKS, DEFAULT_AGENTS, WORKCELL, INSPECTION_SKILLS, STATION_SERVICE_AREAS


@dataclass(frozen=True)
class Action:
    id: int
    label: str
    stage: str


@dataclass(frozen=True)
class Observation:
    physics_step: int
    environment_state: JSON
    live_poses: JSON


@dataclass(frozen=True)
class Receipt:
    skill: str
    agent_id: str
    status: str
    physics_step_start: int
    physics_step_end: int
    source: str
    measured_feedback: JSON = field(default_factory=dict)
    failure_code: str | None = None
    failure_summary: str | None = None
    action_id: int | None = None
    # Issued by the executor only when the current action can safely be reassigned.
    retry_safe: bool = False

    def __post_init__(self) -> None:
        if (self.status not in ("passed", "failed") or type(self.physics_step_start) is not int
                or type(self.physics_step_end) is not int or not 0 <= self.physics_step_start <= self.physics_step_end):
            raise ValueError("Invalid execution receipt or physics interval")
        if self.status == "failed" and not (self.failure_code and self.failure_summary):
            raise ValueError("Failed execution must include a physical diagnostic")
        if self.status == "passed" and (self.failure_code or self.failure_summary or self.retry_safe):
            raise ValueError("Failure diagnostics belong to failed receipts")


class SkillExecutor(ABC):
    """Interface for Spec 012 and replay.

    observe() returns a detached boundary snapshot in world metres. execute() dispatches
    the assigned robot and returns its measured end state on the same 240 Hz clock.
    Optional preparation runs before the next uncommitted action. For a successful
    alternative gripper, consume the equivalent logical gate exactly once and expose
    its real owner in observe(). Never replay a measured handoff on a different robot.
    Return a failed Receipt for physical failure, with retry_safe only if recovery
    restores an undisturbed, retryable boundary. recover() owns the automatic retreat.
    """

    service_areas = {}

    @abstractmethod
    def observe(self) -> Observation: ...

    @abstractmethod
    def execute(self, action: Action, task: Task, agent_id: str) -> Receipt: ...

    def preparation_skills(self, task: Task, agent_id: str) -> Sequence[str]:
        return ()

    def execute_preparation(self, skill: str, task: Task, agent_id: str) -> Receipt:
        raise ValueError("Unknown preparation skill")

    def recover(self, failure: Receipt) -> Iterable[Receipt]:
        """Perform any required clearance/retreat before releasing the task boundary."""
        return ()


def recorded_telemetry(report: JSON) -> dict[int, JSON]:
    """Compact measured endpoints and actual lift heights from the G4 report."""
    results = {a["id"]: a["result"] for a in report["actions"]}
    poses: dict[int, JSON] = {}

    def position(aid: int, agent: str, zone: str, xy: Sequence[float]) -> None:
        poses.setdefault(aid, {}).setdefault("poses", {})[agent] = dict(zone=zone, position_xy=list(xy[:2]))

    def withdrawal(aid: int, xy_yaw: Sequence[float], distance: float) -> None:
        x, y, yaw = xy_yaw
        position(aid, ASSEMBLY, "workcell_approach", (x + distance*cos(yaw), y + distance*sin(yaw)))

    position(1, DOG, "inspection_standby", results[1]["final_xy"])
    position(3, CART, "inbound_dock", results[3]["navigation"]["final_xyz"])
    for aid, key, zone in ((6, "measured_end_xy", "east_aisle"), (7, "measured_end_xy", "inbound_pickup"),
                           (8, "measured_xy", "inbound_pickup")):
        position(aid, ASSEMBLY, zone, results[aid][key])
    withdrawal(11, results[11]["legs"][-1]["end_xy_yaw"],
               results[11]["empty_withdrawal"]["measured_projected_distance_m"])
    position(116, ASSEMBLY, "workcell_pickup", results[116]["endpoint"]["xy_yaw"])
    withdrawal(117, results[116]["endpoint"]["xy_yaw"], results[117]["pick"]["base_withdrawal"]["measured_projected_distance_m"])
    position(118, ASSEMBLY, "west_yield", results[118]["yield_pose"]["xy_yaw"])
    position(119, CART, "receiving_dock", results[119]["cart"]["final_xyz"])
    position(119, ASSEMBLY, "clearing", results[119]["assembly"]["arrival"]["xy_yaw"])
    position(119, FINISHED, "receiving_dock", results[119]["staging"]["base_xyz"])
    position(120, FINISHED, "receiving_pickup", results[120]["endpoint"]["xy_yaw"])
    for aid, grasp in ((10, results[10]), (117, results[117]["pick"]["pick"]), (120, results[120]["pick"])):
        poses.setdefault(aid, {})["feedback"] = dict(operation="tray_grasp", object_class=TRAY_CLASS,
            measured_tray_lift_m=grasp["measured_lift_m"], contact_force_grasp_validated=False)
    return poses


# The recording provenance is independent of the scheduler's eligible-agent ordering.
RECORDED_AGENTS = {**DEFAULT_AGENTS, "inspect": DOG, "align_raw_pickup": ASSEMBLY, "pick_raw": ASSEMBLY,
                   "pick_product": ASSEMBLY, "unload_product": FINISHED}


class RecordingWithR1ProFailureExecutor(SkillExecutor):
    """Consume validated G4 receipts. Inserted simulated ticks never alter source ticks."""

    service_areas = STATION_SERVICE_AREAS

    def __init__(self, rows: Sequence[JSON], telemetry: dict[int, JSON]):
        self.rows = {r["id"]: r for r in rows}
        self.telemetry = telemetry
        self.scene = initial_context()["scene_state"]
        self.poses: JSON = {}
        self.step = self.rows[1]["start"]
        self.offset = 0
        self.cursor = 1
        self.cart_patrolled = False

    def observe(self) -> Observation:
        return Observation(self.step, deepcopy(self.scene), deepcopy(self.poses))

    def preparation_skills(self, task: Task, agent_id: str) -> Sequence[str]:
        if agent_id == R1 and task.key in TRAY_GRASP_TASKS:
            return ("r1pro_approach_dock", "r1pro_attempt_grasp_tray")
        return ()

    def _simulation(self, ticks: int, skill: str, status: str, feedback: JSON, **details) -> Receipt:
        start = self.step
        self.step += ticks
        self.offset += ticks
        return Receipt(skill, R1, status, start, self.step, "simulated_r1pro", feedback, **details)

    def execute_preparation(self, skill: str, task: Task, agent_id: str) -> Receipt:
        if skill not in self.preparation_skills(task, agent_id):
            raise ValueError("Unknown replay preparation")
        if skill == "r1pro_approach_dock":
            zone, xy = {"raw_optical_tray": ("inbound_east_approach", [2.18, -1.25]),
                        "finished_optical_tray": ("workcell_approach", [0.34, 0.30])}[TRAY_GRASP_TASKS[task.key][0]]
            if task.key == "unload_product":
                cart = self.poses[CART]["position_xy"]
                zone, xy = "receiving_east_approach", [cart[0]+0.70, cart[1]]
            self.poses[R1] = dict(zone=zone, position_xy=xy, status="busy")
            return self._simulation(240, skill, "passed", dict(position_xy=xy))
        return self._simulation(120, skill, "failed", dict(operation="tray_grasp", object_class=TRAY_CLASS,
            measured_tray_lift_m=0.002, max_jaw_opening_m=0.10, tray_span_m=0.48, tray_undisturbed=True,
            tray_owner=self.scene["tray_owner"]), failure_code="tray_grasp_lift_failed_jaw_aperture_and_slip",
            failure_summary="夹爪开口不足，试提升时打滑，托盘仍由原支承承载。", retry_safe=True)

    def recover(self, failure: Receipt) -> Iterable[Receipt]:
        if failure.agent_id == R1:
            self.poses[R1] = dict(zone="inbound_east_standby", position_xy=list(R1_STANDBY), status="retreated")
            yield self._simulation(240, "r1pro_retreat_standby", "passed", dict(
                cleared_pickup_aisle=True, tray_owner=self.scene["tray_owner"], position_xy=list(R1_STANDBY)))

    def execute(self, action: Action, task: Task, agent_id: str) -> Receipt:
        # These source rows were recorded on a specific robot. The alternative
        # preparation receipts have independent provenance and no source action ID.
        recorded_agent = RECORDED_AGENTS.get(task.key, WORKCELL)
        inspection = task.key == "inspect" and (agent_id in INSPECTION_SKILLS or agent_id == CART)
        if self.cursor != action.id or (not inspection and
                (self.rows[action.id]["label"] != action.label or agent_id != recorded_agent)):
            raise ValueError("No matching certified action receipt for this dispatch")
        row = self.rows[action.id]
        from_checkpoint = action.id == 3 and self.cart_patrolled
        self.scene = apply_receipt(self.scene, row, action.stage)
        data = self.telemetry.get(action.id, {})
        substitute_patrol = inspection and agent_id != DOG
        if not substitute_patrol:
            self.poses.update(data.get("poses", {}))
        if R1 in self.poses and self.poses[R1]["status"] == "retreated":
            self.poses[R1]["status"] = "idle"
        stop = row["end"] + self.offset
        self.cursor += 1
        # Action 113 is followed by a 300-tick native handoff before Action 114.
        # Observe the next decision at its recorded start, keeping this receipt exact.
        self.step = self.rows[self.cursor]["start"] + self.offset if self.cursor in self.rows else stop
        feedback = dict(data.get("feedback", {}), source_step_start=row["start"], source_step_end=row["end"])
        if substitute_patrol:
            feedback = dict(returned_home=agent_id != CART, review=action.id == 2, timing_source="G4_reference_interval")
            if agent_id == CART:
                self.cart_patrolled = True
                self.poses[CART] = dict(zone="inspection_checkpoint",position_xy=[1.48,-3.10])
                feedback.update(checkpoint_reached=True,position_xy=[1.48,-3.10])
        source = "certified_recording"
        if substitute_patrol:
            source = "simulated_inspection"
        elif from_checkpoint:
            # G4 supplies the dock endpoint and reference duration. Its cart
            # originally departed from spawn, not from the inspection checkpoint.
            source = "simulated_checkpoint_continuation"
            feedback.update(start_zone="inspection_checkpoint",timing_source="G4_reference_interval")
        return Receipt(action.label, agent_id, row["status"], row["start"]+self.offset, stop,
                       source, feedback, action_id=action.id)
