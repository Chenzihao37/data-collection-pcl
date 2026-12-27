"""A42 robot roster. Distances use world XY base poses and the active pickup stance."""
from __future__ import annotations

from math import dist, isfinite

if __package__:
    from .rsi_memory import JSON
else:
    from rsi_memory import JSON

R1 = "r1pro"
ASSEMBLY = "t1_quanta_assembly"
FINISHED = "t1_quanta_finished"
CART = "zm_cart"
DOG = "aliengo"
WORKCELL = "workcell_dual_franka"
STATION_SERVICE_AREAS = {ASSEMBLY: ("inbound","workcell"), FINISHED: ("receiving",), WORKCELL: ("workcell",)}
WORK_PICKUP = (-0.36, 1.22)
# Spec 011's synthetic replay uses its original fixture. Native episodes read the
# certified bay and report the measured base coordinates at every boundary.
R1_STANDBY = (2.63, -0.30)


def certified_standby(certificate: JSON) -> JSON:
    x, y, _ = certificate["r1pro_standby_xy_yaw"]
    return dict(position_xy=[x, y], zone="inbound_standby", status="idle")

# Replay defaults are the G4 layout plus Spec 011's R1Pro standby.
INITIAL = {
    R1: ("Galaxea R1Pro 移动双臂机器人", "inbound_east_standby", R1_STANDBY),
    ASSEMBLY: ("量子一号 T1Quanta 装配机器人", "assembly_alcove", (-0.22, 1.48)),
    FINISHED: ("量子一号 T1Quanta 接收机器人", "receiving_dock", (1.48, 6.94)),
    CART: ("运输小车", "origin", (1.48, -4.65)),
    DOG: ("巡检机器狗", "inspection_lane", (3.85, -1.06)),
    WORKCELL: ("工作台双臂", "workcell", (-0.36, 0.3)),
}
QUANTA = dict(wide_span_dual_arm_tray_gripper=True, vertical_lift_mast=True, mobile_base=True)
HARDWARE = {
    R1: dict(dual_7dof_arms=True, parallel_jaw_grippers=True, max_jaw_opening_m=0.10,
             holonomic_base=True, optical_tray_grasp_status="untested"),
    ASSEMBLY: QUANTA, FINISHED: QUANTA, CART: dict(mobile_tray_deck=True),
    DOG: dict(inspection=True), WORKCELL: dict(fixed_dual_arms=True),
}
TRAY_GRASP_TASKS = {
    "align_raw_pickup": ("raw_optical_tray", (R1, ASSEMBLY)),
    "pick_raw": ("raw_optical_tray", (R1, ASSEMBLY)),
    "pick_product": ("finished_optical_tray", (R1, ASSEMBLY)),
    "unload_product": ("finished_optical_tray", (R1, FINISHED)),
}
INSPECTION_SKILLS = {DOG: "aliengo_inspect_corridor", R1: "r1pro_inspect_corridor",
                     ASSEMBLY: "assembly_inspect_corridor"}
INSPECTION_CLASS = "inbound_corridor"
INSPECTION_SENSORS = {
    DOG: ("quadruped", ["forward_camera"]),
    R1: ("holonomic_base", ["zed_stereo_camera", "realsense_depth_camera"]),
    ASSEMBLY: ("mobile_base", ["head_camera"]),
}
DEFAULT_AGENTS = {"dock_material": CART, "handoff_workcell": ASSEMBLY,
                  "load_product": ASSEMBLY, "transport_product": CART}


def eligible_agents(task_id: str) -> tuple[str, ...]:
    if task_id == "inspect":
        return tuple(INSPECTION_SKILLS)
    if task_id in TRAY_GRASP_TASKS:
        return TRAY_GRASP_TASKS[task_id][1]
    return (DEFAULT_AGENTS.get(task_id, WORKCELL),)


def build_agents_snapshot(scene_state: JSON, r1pro_state: JSON | None = None,
                          live_poses: JSON | None = None) -> list[JSON]:
    """live_poses maps each agent to {position_xy, zone, status} or a world XY pair.

    active_tray_pickup_xy overrides the base alignment target for a measured scene.
    Standby after retreat is available for later assignments. Hardware ratings are
    static; only the experience payload describes prior execution outcomes.
    """
    poses = dict(live_poses or {})
    if r1pro_state:
        base = poses.get(R1, {})
        if not isinstance(base, dict):
            base = dict(position_xy=base)
        poses[R1] = {**base, **r1pro_state}
    cart_zone = scene_state.get("cart_location", "origin")
    cart_xy = {"origin": INITIAL[CART][2], "inbound_dock": (1.48, -1.25),
               "receiving_dock": (1.48, 6.1)}[cart_zone]
    rows = []
    for agent_id, (name, zone, xy) in INITIAL.items():
        if agent_id == CART:
            zone, xy = cart_zone, cart_xy
        observation = poses.get(agent_id, {})
        if not isinstance(observation, dict):
            observation = dict(position_xy=observation)
        xy = list(observation.get("position_xy", xy))
        status = observation.get("status", "idle")
        if len(xy) != 2 or not all(isfinite(v) for v in xy) or status not in ("idle", "busy", "retreated"):
            raise ValueError(f"Invalid pose or status for {agent_id}")
        row = dict(agent_id=agent_id, name=name, zone=observation.get("zone", zone),
                   position_xy=xy, status=status, hardware_capabilities=HARDWARE[agent_id].copy())
        if agent_id in INSPECTION_SENSORS:
            mobility, sensors = INSPECTION_SENSORS[agent_id]
            row.update(inspection_capable=True, inspection_sensors=list(sensors), mobility=mobility)
        if agent_id in (R1, ASSEMBLY, FINISHED):
            row.update(tray_grasp_verified="unknown" if agent_id == R1 else "nominal",
                       family=R1 if agent_id == R1 else "t1_quanta")
        rows.append(row)
    positions = {r["agent_id"]: r["position_xy"] for r in rows}
    owner = scene_state.get("tray_owner", "cart")
    if owner == "cart":
        cx, cy = positions[CART]
        target = (cx, cy + (0.90 if cart_zone == "receiving_dock" else 0.95))
    else:
        target = {"assembly_quanta": positions[ASSEMBLY], "receiver_quanta": positions[FINISHED],
                  "work": WORK_PICKUP, "receiving_stand": positions[FINISHED]}.get(owner, positions.get(owner))
    target = scene_state.get("active_tray_pickup_xy", target)
    if target is None or len(target) != 2 or not all(isfinite(v) for v in target):
        raise ValueError("Missing active pickup stance")
    for row in rows:
        row["distance_to_active_tray_m"] = round(dist(row["position_xy"], target), 3)
    return rows


class AgentRoster:
    def snapshot(self, scene_state: JSON, r1pro_state: JSON | None = None,
                 live_poses: JSON | None = None) -> list[JSON]:
        return build_agents_snapshot(scene_state, r1pro_state, live_poses)
