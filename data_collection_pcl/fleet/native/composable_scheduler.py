"""Compose an abstract operation from the observed production state and independent fleet capabilities."""
from __future__ import annotations

from collections import Counter, namedtuple
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from .a42_workflow import DETAILED_TASKS
    from .rsi_execution import Action, Receipt, SkillExecutor
    from .rsi_memory import ExperienceMemory, JSON, TRAY_CLASS, utc_now
    from .rsi_scene import ASSEMBLY, CART, DOG, FINISHED, R1, WORKCELL, INSPECTION_SKILLS, build_agents_snapshot
    from .agent_schedule import complete, strict_json
    from .rsi_scheduler import ModelPolicy, format_lift_mm
else:
    from a42_workflow import DETAILED_TASKS
    from rsi_execution import Action, Receipt, SkillExecutor
    from rsi_memory import ExperienceMemory, JSON, TRAY_CLASS, utc_now
    from rsi_scene import ASSEMBLY, CART, DOG, FINISHED, R1, WORKCELL, INSPECTION_SKILLS, build_agents_snapshot
    from agent_schedule import complete, strict_json
    from rsi_scheduler import ModelPolicy, format_lift_mm

PIPERGO2 = "pipergo2"
ROBOT_CAPABILITIES = {
    ASSEMBLY: ["carry_tray", "patrol"], FINISHED: ["carry_tray"], R1: ["carry_tray", "patrol"],
    DOG: ["patrol"], CART: ["transport_cargo", "patrol"], WORKCELL: ["assemble"],
}
NAMES = {ASSEMBLY:"量子一号-1", FINISHED:"量子一号-2", R1:"R1Pro", DOG:"机器狗", CART:"移动小车", WORKCELL:"双臂机械臂"}
MORPHOLOGY = {
    ASSEMBLY: "轮式移动底盘、宽跨距双臂夹具与升降立柱、头部相机",
    FINISHED: "轮式移动底盘、宽跨距双臂夹具与升降立柱、头部相机",
    R1: "全向移动底盘、双7轴机械臂、平行夹爪（最大开度0.10 m）、双目与深度相机",
    DOG: "四足移动底盘、前向相机", CART: "轮式电动载台", WORKCELL: "固定工位双机械臂",
}
ZONES = {
    "inspection_lane":"east_corridor", "assembly_alcove":"west_bay", "inbound_standby":"southeast_bay",
    "inbound_east_standby":"southeast_bay", "origin":"south_lane", "inbound_dock":"central_dock",
    "receiving_dock":"north_station", "workcell":"west_table", "inspection_checkpoint":"corridor_checkpoint",
    "inspection_standby":"east_bay", "workcell_approach":"west_table_approach", "workcell_pickup":"west_table_edge",
    "inbound_pickup":"central_dock_edge", "receiving_pickup":"north_station_edge",
    "inbound_east_approach":"central_east_approach", "receiving_east_approach":"north_east_approach",
    "southeast_outer_bay":"southeast_outer_bay", "debris_zone":"corridor_debris_zone",
}
SKILL_NAMES = {"patrol":"巡检", "transport_cargo":"载货", "carry_tray":"搬运", "assemble":"装配"}
REGISTRY = {r: dict(name=NAMES[r], morphology=MORPHOLOGY[r], skills=skills) for r,skills in ROBOT_CAPABILITIES.items()}
# Normalize old free-text lessons only in the prompt copy.
LEGACY_NAMES = {
    r"清障机器狗|清障狗": "四足机械臂",
    r"量子一号\s*(?:·|T1Quanta)\s*装配(?:机器人)?|装配机器人": NAMES[ASSEMBLY],
    r"量子一号\s*(?:·|T1Quanta)\s*接收(?:机器人)?|接收机器人": NAMES[FINISHED],
    r"巡检机器狗|巡检狗": NAMES[DOG], r"运输小?车": NAMES[CART], r"工作台双臂": NAMES[WORKCELL],
    r"RSI": "迭代经验",
}


def neutral_text(value):
    for pattern, replacement in LEGACY_NAMES.items():
        value = re.sub(pattern, replacement, value, flags=re.I)
    return value

PATROLLERS = tuple(robot for robot,skills in ROBOT_CAPABILITIES.items() if "patrol" in skills)
PATROL_CONTROLLERS = {**INSPECTION_SKILLS, CART:"cart_inspect_corridor"}


@dataclass(frozen=True)
class Target:
    skill: str
    name: str
    area: str
    requires: JSON
    confirms: JSON
    object_class: str
    # An executor-local implementation span. A policy never receives the catalog.
    first: int
    last: int


TARGETS = {
    "inbound_corridor": Target("patrol","通道巡检","inbound",dict(corridor_released=False),
                               dict(corridor_released=True),"inbound_corridor",1,2),
    "receiving_dock": Target("transport_cargo","成品送站","receiving",
                             dict(tray_owner="cart",cart_location="inbound_dock",assembly_quanta_yielded=True,tray_contents="finished_product"),
                             dict(cart_location="receiving_dock",receiver_ready=True),TRAY_CLASS,119,119),
    "raw_tray_to_work": Target("carry_tray","原料搬运上台","inbound",
                               dict(tray_owner="cart",cart_location="inbound_dock",tray_contents="raw_parts",corridor_released=True),
                               dict(tray_owner="work",workcell_entry_passed=True),TRAY_CLASS,5,12),
    "finished_tray_to_stand": Target("carry_tray","成品交付","receiving",
                                     dict(tray_owner="cart",cart_location="receiving_dock",receiver_ready=True,tray_contents="finished_product"),
                                     dict(delivered=True,tray_owner="receiving_stand"),TRAY_CLASS,120,121),
    "workcell_assembly": Target("assemble","双臂装配","workcell",
                                dict(tray_owner="work",workcell_entry_passed=True,tray_contents="raw_parts",workcell_verified=False),
                                dict(workcell_verified=True,tray_contents="finished_product"),"optical_module",13,114),
    "inbound_dock": Target("transport_cargo","来料进站","inbound",
                           dict(tray_owner="cart",cart_location="origin",corridor_released=True,tray_contents="raw_parts"),
                           dict(cart_location="inbound_dock"),TRAY_CLASS,3,4),
    "finished_tray_to_cart": Target("carry_tray","成品回装","workcell",
                                    dict(tray_owner="work",workcell_verified=True,tray_contents="finished_product"),
                                    dict(tray_owner="cart",assembly_quanta_yielded=True),TRAY_CLASS,115,118),
}
SKILL_DESCRIPTIONS = {
    "patrol":"巡查目标通道并确认安全，完成放行复核。",
    "transport_cargo":"保持货物在运输平台上，驶入并确认指定站点。",
    "carry_tray":"抓取光学托盘，在原支承、工作台及接收台之间完成交接。",
    "assemble":"在工作台上完成光学模组的双臂装配并核验成品。",
}
SKILL_LIBRARY = {skill:dict(name=name,description=SKILL_DESCRIPTIONS[skill],targets={
    key:dict(description=t.name,area=t.area,requires=t.requires,confirms=t.confirms)
    for key,t in TARGETS.items() if t.skill==skill}) for skill,name in SKILL_NAMES.items()}
GOALS = {2:("完成开局通道巡检放行","inbound_corridor"),4:("完成开局巡检及来料进站","inbound_dock"),
         12:("完成开局巡检、来料进站及原料搬运上台","raw_tray_to_work"),
         121:("完成原料进料巡检、来料运输、原料搬运上台、双臂装配及成品交付","finished_tray_to_stand")}
ENV_KEYS = {k for target in TARGETS.values() for k in (*target.requires,*target.confirms)}
TASK_FOR_ACTION = {i:t for t in DETAILED_TASKS for i in range(t.first_action,t.last_action+1)}
ALIASES = {"corridor_inspection":"patrol", "tray_grasp":"carry_tray"}
DECISION_KEYS = set("task_name required_skill candidate_robots selected_robot selected_skill target rationale memory_update".split())
DISPLAY_RATIO = re.compile(r"\d+\s*/\s*\d+|/\s*(?:25|121|12)(?!\d)")


FleetProfile = namedtuple("FleetProfile", "names morphology capabilities skill_names registry targets skill_library goals patrollers")


CENTRAL_GOAL = "巡查中央通道并确认通行条件，安全完成来料进站与原料托盘上台"
DISCOVERY = "central_corridor_discovery"
RECOVERY = "central_corridor_beams"
CENTRAL_PHASES = (DISCOVERY, RECOVERY, "inbound_corridor")
VERIFICATION_OBJECTIVE = "沿中央通道全程巡查，确认路面无散落障碍物阻塞、满足安全通行条件后放行"
HANDOFF_HALF_TICKS = 300


def central_state():
    return dict(corridor_debris_status="unknown", corridor_debris_detected=None,
                corridor_debris_cleared=False, corridor_released=False, detected_debris=[],
                corridor_access_owner=None, patroller_returned_home=False, discovery_patroller=None, corridor_verified=False)


def verified_baskets(parts):
    """Check identities as well as the all-corner containment and rest flags."""
    return (isinstance(parts, list) and len(parts) == 3 and all(
        isinstance(row, dict) and row.get("name") == f"part_{i}" and row.get("destination_basket") == basket
        and row.get("passed") is True and row.get("inside_destination_basket") is True and row.get("settled") is True
        for i, (row, basket) in enumerate(zip(parts, ("C02", "C03", "C04")))))


def profile(enable_pipergo2=False, central_demo=False):
    if not (enable_pipergo2 or central_demo):
        return FleetProfile(NAMES, MORPHOLOGY, ROBOT_CAPABILITIES, SKILL_NAMES, REGISTRY,
                           TARGETS, SKILL_LIBRARY, GOALS, PATROLLERS)
    names = {**NAMES, PIPERGO2: "四足机械臂"}
    morphology = {**MORPHOLOGY, PIPERGO2: "四足移动底盘、顶部6轴机械臂与平行夹爪（最大开度0.07 m）"}
    capabilities = {**deepcopy(ROBOT_CAPABILITIES), PIPERGO2: ["clear_debris", "patrol"]}

    registry = {r: dict(name=names[r], morphology=morphology[r], skills=skills) for r, skills in capabilities.items()}
    targets = deepcopy(TARGETS)
    targets["inbound_scattered_parts"] = Target("clear_debris", "清理通道散落件", "inbound",
        dict(corridor_debris_cleared=False), dict(corridor_debris_cleared=True), "scattered_parts", 0, 0)
    targets["inbound_corridor"] = replace(targets["inbound_corridor"],
                                          requires=dict(corridor_debris_cleared=True, corridor_released=False))
    skills = {"clear_debris": "清障", **SKILL_NAMES}
    descriptions = {**SKILL_DESCRIPTIONS, "clear_debris": "清理通道地面散落小件并转移至外侧回收托盘"}
    if central_demo:
        del targets["inbound_scattered_parts"]
        available = dict(corridor_released=False, corridor_access_owner=None)
        targets[DISCOVERY] = Target("patrol", "通道巡检", "central_corridor",
            dict(available, corridor_debris_status="unknown", corridor_debris_cleared=False),
            dict(patroller_returned_home=True), "central_corridor", 0, 0)
        targets[RECOVERY] = Target("clear_debris", "清理散落件", "central_corridor",
            dict(available, corridor_debris_status="detected", corridor_debris_detected=True,
                 corridor_debris_cleared=False, patroller_returned_home=True),
            dict(corridor_debris_cleared=True, corridor_debris_status="cleared_pending_verification"),
            "central_beams", 0, 0)
        targets["inbound_corridor"] = replace(targets["inbound_corridor"], name="通道复核",
            area="central_corridor", requires=dict(available, corridor_debris_cleared=True, patroller_returned_home=True))
        dock = targets["inbound_dock"]
        targets["inbound_dock"] = replace(dock, requires=dict(dock.requires, corridor_access_owner=None,
            corridor_debris_cleared=True, corridor_verified=True))
        descriptions.update(patrol="使用机载相机巡查中央通道路面并回报通行条件",
                            clear_debris="将实测散落件移出通道并确认放置稳定，随后归位")
    library = {s: dict(name=name, description=descriptions[s], targets={
        key: dict(description=t.name, area=t.area, requires=t.requires, confirms=t.confirms)
        for key, t in targets.items() if t.skill == s}) for s, name in skills.items()}
    if central_demo:
        library["patrol"]["targets"]["inbound_corridor"]["objective"] = VERIFICATION_OBJECTIVE
    first = "先清理主通道内散落工业件至外侧回收托盘，再完成"
    goals = {2: (first + "通道巡检并确认放行", "inbound_corridor"),
             4: (first + "通道巡检并令载货平台驶入进料泊位", "inbound_dock"),
             12: (first + "通道巡检、来料进站并将原料托盘安全搬运至装配工作台", "raw_tray_to_work"),
             121: (first + "通道巡检、来料进站、原料搬运上台、双臂装配、成品回装送站与成品交付全流程闭环", "finished_tray_to_stand")}
    if central_demo:
        goals = {k: (CENTRAL_GOAL + ("，完成双臂装配、成品回装送站与成品交付" if k == 121 else ""), end)
                 for k, (_, end) in GOALS.items()}
    return FleetProfile(names, morphology, capabilities, skills, registry, targets, library, goals,
                        (*PATROLLERS, PIPERGO2))


def contract_path(enable_pipergo2=False, central_demo=False):
    if central_demo:
        return Path(__file__).with_name("composable_pipergo2_central_contract.md")
    name = "composable_pipergo2_contract.md" if enable_pipergo2 else "composable_contract.md"
    return Path(__file__).with_name(name)


def matches(scene, conditions):
    return all(scene.get(k)==v for k,v in conditions.items())


def workload(patrol_priority=None, initial_patrol_counts=None, dispatch_seed: int | None = None, *,
             priority=None, counts=None, enable_pipergo2=False, central_demo=False):
    # Keep the original keyword spellings for callers that used the Spec 014 helper directly.
    if (patrol_priority is not None and priority is not None) or (initial_patrol_counts is not None and counts is not None):
        raise ValueError("Supply each patrol workload option only once")
    priority = priority if patrol_priority is None else patrol_priority
    counts = counts if initial_patrol_counts is None else initial_patrol_counts
    patrollers = profile(enable_pipergo2, central_demo).patrollers
    if dispatch_seed is not None:
        if type(dispatch_seed) is not int:
            raise ValueError("Dispatch seed must be an integer")
        if priority is None:
            priority = list(patrollers)
            random.Random(dispatch_seed).shuffle(priority)
    if isinstance(priority,str):
        priority = [v.strip() for v in priority.split(",")]
    if isinstance(counts,str):
        counts = json.loads(counts)
    priority = list(priority) if priority is not None else []
    if len(priority)!=len(set(priority)) or any(r not in patrollers for r in priority):
        raise ValueError("Patrol priority requires distinct patrol-capable robot IDs")
    counts = {} if counts is None else counts
    if not isinstance(counts,dict) or any(r not in patrollers or type(n) is not int or n<0 for r,n in counts.items()):
        raise ValueError("Initial patrol counts must map patrol-capable IDs to nonnegative integers")
    return priority, counts.copy()


def abstract_memory(memory, skill_library=SKILL_LIBRARY):
    data = memory.to_prompt_payload()
    if "clear_debris" not in skill_library:
        # A shared memory file can also contain shifts run with the seventh robot.
        for key in ("operation_outcomes", "recent_records", "learned_lessons"):
            data[key] = [r for r in data[key] if PIPERGO2 not in (r["agent_id"], r.get("recommended_agent"))]
    outcomes = Counter()
    for row in data["operation_outcomes"]:
        op = ALIASES.get(row["operation"],row["operation"])
        if op in skill_library:
            outcomes[row["agent_id"],op,row["object_class"],row["status"]] += row["count"]
    lessons = [dict(l,conclusion=neutral_text(l["conclusion"]),
                    operation=ALIASES.get(l.get("operation"),l.get("operation") or "carry_tray"))
               for l in data["learned_lessons"]]
    if "clear_debris" in skill_library:
        for lesson in lessons:
            lesson["conclusion"] = DISPLAY_RATIO.sub("", lesson["conclusion"])
    recent = []
    for row in data["recent_records"]:
        raw = row["measured_feedback"]
        op = ALIASES.get(raw.get("operation"),raw.get("operation"))
        if op in skill_library:
            measurements = {k:raw[k] for k in ("source","measured_tray_lift_m","max_jaw_opening_m",
                            "tray_span_m","tray_undisturbed","minimum_clearance_m","corridor_released",
                            "corridor_debris_cleared","standby_error_xy_m") if k in raw}
            recent.append(dict(episode_id=row["episode_id"],agent_id=row["agent_id"],operation=op,
                               object_class=raw.get("object_class"),status=row["status"],failure_code=row["failure_code"],
                               measured_feedback=measurements))
    return dict(recent_records=recent,operation_outcomes=[dict(agent_id=r,operation=s,object_class=c,status=z,count=n)
                                    for (r,s,c,z),n in outcomes.items()], learned_lessons=lessons)


class ComposableModelPolicy(ModelPolicy):
    def __init__(self, env, *, enable_pipergo2=False, central_demo=False):
        super().__init__(Path(env), contract_path(enable_pipergo2, central_demo).read_text())

    def decide(self, payload):
        # Preserve registry-first order in the actual model request.
        messages = [dict(role="system", content=self.contract),
                    dict(role="user", content=json.dumps(payload, ensure_ascii=False, allow_nan=False))]
        return strict_json(self._complete_with_retry(messages, complete))


def candidates(registry, states, skill, area):
    return [r for r,cap in registry.items() if skill in cap["skills"] and states[r]["status"] in ("idle","retreated")
            and area in states[r]["service_areas"]]


class ComposableOfflinePolicy:
    provider = "offline_test_policy"
    model = None

    def __init__(self, enable_pipergo2=False, central_demo=False):
        self.profile = profile(enable_pipergo2, central_demo)

    def decide(self, p):
        state = p["environment_state"]
        skill,key,spec = next((skill,key,spec) for skill,entry in p["skill_library"].items()
                              for key,spec in entry["targets"].items() if matches(state,spec["requires"]))
        robots = candidates(p["robot_capability_registry"],p["robot_states"],skill,spec["area"])
        target_class = self.profile.targets[key].object_class
        outcomes = p["experience_memory"]["operation_outcomes"]
        failed = {r["agent_id"] for r in outcomes if r["operation"]==skill and r["object_class"]==target_class and r["status"]=="failed"}
        passed = {r["agent_id"] for r in outcomes if r["operation"]==skill and r["object_class"]==target_class and r["status"]=="passed"}
        failure = p["failure_feedback"]
        def rank(r):
            robot = p["robot_states"][r]
            if skill=="patrol":
                priority = p["patrol_rotation_priority"]
                return (robot["recent_patrol_count"], priority.index(r) if r in priority else len(priority),robot["distance_to_active_target_m"])
            return (r in failed, bool(failed) and r not in passed,robot["distance_to_active_target_m"])
        available = [r for r in robots if not failure or r != failure["agent_id"]]
        if not available:
            raise ValueError("No available robot for this attempt")
        actor = min(available,key=rank)
        if spec["area"] == "central_corridor":
            reason = "优先近期巡检次数少的候选，同次数参考轮换顺序和距离" if skill == "patrol" else "具备步行搬运与夹取梁件的能力"
        elif skill == "patrol":
            reason = "优先近期巡检次数少的机器人，同次数按轮换顺序和距离选派"
        elif any(r in failed for r in robots) and actor not in failed:
            reason = "同类托盘已有失败记录，优先改派其他机器人"
        else:
            reason = "按可达区域和目标距离就近选派"
        names = self.profile.names
        rationale = f"当前需要做{spec['description']}，场景中有{'、'.join(names[r] for r in robots)}可以满足；{reason}，选择{names[actor]}执行。"
        lesson = None
        if failure:
            feedback = failure["measured_feedback"]
            conclusion = failure["failure_summary"]
            if "measured_tray_lift_m" in feedback:
                conclusion += f"实测抬升 {format_lift_mm(feedback['measured_tray_lift_m'])}，同类托盘改派具备搬运能力的机器人。"
            lesson = dict(agent_id=failure["agent_id"],operation=skill,target_object=target_class,
                          conclusion=conclusion,recommended_agent=actor)
        return dict(task_name=spec["description"],required_skill=skill,candidate_robots=robots,selected_skill=skill,selected_robot=actor,
                    target=key,rationale=rationale,memory_update=lesson)


class ComposableSkillRouter:
    def __init__(self, executor: SkillExecutor, actions: Sequence[Action], *, enable_pipergo2=False, central_demo=False):
        self.central_demo = central_demo
        self.profile = profile(enable_pipergo2, central_demo)
        if central_demo:
            for key, value in central_state().items():
                executor.scene.setdefault(key, value)
        self.patrol_controllers = ({**PATROL_CONTROLLERS, PIPERGO2: "pipergo2_inspect_corridor"}
                                   if enable_pipergo2 or central_demo else PATROL_CONTROLLERS)
        self.executor = executor
        self.actions = {a.id:a for a in actions}
        self.completed_actions = 0
        self.discovery_home = None

    def validate(self, d, p):
        if not isinstance(d,dict) or set(d)!=DECISION_KEYS:
            raise ValueError("Return exactly the fields in the decision schema")
        if any(not isinstance(d[k],str) or not d[k].strip() for k in DECISION_KEYS-{"memory_update","candidate_robots"}):
            raise ValueError("Decision strings must be nonempty")
        if len(d["rationale"])>160 or len(d["task_name"])>60:
            raise ValueError("Task name or rationale too long")
        robot,skill,target = d["selected_robot"],d["required_skill"],self.profile.targets.get(d["target"])
        library, names = self.profile.skill_library, self.profile.names
        if skill not in library or d["selected_skill"] not in library:
            raise ValueError(f"required_skill and selected_skill must be exact English keys from skill_library ({', '.join(library)}), not Chinese labels")
        if not target or target.skill!=skill or skill!=d["selected_skill"]:
            raise ValueError("Requested skill and target must agree with the skill library")
        listed = d["candidate_robots"]
        expected = candidates(p["robot_capability_registry"],p["robot_states"],skill,target.area)
        f = p["failure_feedback"]
        full_scan = frozenset(expected)
        allowed = {full_scan}
        if f is not None:
            remaining = full_scan - {f["agent_id"]}
            if remaining:
                allowed.add(remaining)
        if (not isinstance(listed,list) or not listed or not all(isinstance(r,str) for r in listed)
                or len(listed)!=len(set(listed)) or frozenset(listed) not in allowed):
            raise ValueError("candidate_robots must list every available robot with this skill and service area exactly once, optionally omitting the robot in failure_feedback")
        if robot not in listed or any(skill not in self.profile.capabilities.get(r, ()) for r in listed):
            raise ValueError("selected_robot must be in candidate_robots")
        if not matches(p["environment_state"],target.requires):
            raise ValueError("Target preconditions do not hold in the observed environment")
        if self.central_demo:
            state, key = p["environment_state"], d["target"]
            if key in CENTRAL_PHASES and robot not in self.executor.central_patrollers:
                raise ValueError("No current central route certificate for the selected robot")
            if key == "inbound_corridor" and re.search("筐|篮|容器|梁件|basket", d["task_name"] + d["rationale"], re.I):
                raise ValueError("通道复核只检查路面是否安全畅通")
            if state["corridor_access_owner"] is not None:
                raise ValueError("Central corridor already occupied")
            if key == RECOVERY:
                previous = p["robot_states"].get(state.get("discovery_patroller"))
                if (not state["detected_debris"] or not previous or previous["status"] == "busy"
                        or self.discovery_home is None
                        or not math.dist(previous["position_xy"], self.discovery_home) <= .12):
                    raise ValueError("Recovery needs a measured blockage and a patroller at standby")
            if key in ("inbound_corridor", "inbound_dock") and state["corridor_debris_status"] not in (
                    "clear", "cleared_pending_verification", "verified"):
                raise ValueError("Central corridor requires clearance evidence")
            if key == DISCOVERY and re.search("散落|清障|入筐|梁件|回收筐|堵塞", d["task_name"] + d["rationale"]):
                raise ValueError("首次巡检只说明巡查目标及选择依据，等待现场回报")
        lesson = d["memory_update"]
        if f is None:
            if lesson is not None:
                raise ValueError("Reflection requires a failed physical receipt")
        elif (robot==f["agent_id"] or d["target"]!=f["target"] or not isinstance(lesson,dict)
              or set(lesson)!={"agent_id","operation","target_object","conclusion","recommended_agent"}
              or [lesson[k] for k in ("agent_id","operation","target_object","recommended_agent")]!=
                 [f["agent_id"],f["operation"],f["object_class"],robot]
              or not isinstance(lesson["conclusion"],str) or not 0<len(lesson["conclusion"].strip())<=180):
            raise ValueError("Reflect on the measured failure and reassign its target to another robot")
        descriptions = (d["task_name"], d["rationale"], lesson["conclusion"] if lesson else "")
        if any(neutral_text(v)!=v for v in descriptions):
            raise ValueError("Use only neutral robot names from the registry in task_name, rationale and conclusion")
        if PIPERGO2 in names and any(DISPLAY_RATIO.search(v) for v in descriptions):
            raise ValueError("请用阶段名称描述进展")
        rationale = re.fullmatch(r"当前需要做(.+?)[，,]\s*场景中有(.+?)可以满足[；;，,]\s*(.+?)[，,；;]?\s*选择(.+?)执行[。.]?",
                                 d["rationale"].strip())
        if (not rationale or not rationale[3].strip() or rationale[1].strip()!=d["task_name"].strip() or rationale[4].strip()!=names[robot]
                or sorted(re.split(r"\s*[、,，]\s*", rationale[2].strip()))!=sorted(names[r] for r in listed)):
            raise ValueError("rationale 须为：当前需要做<task_name>，场景中有<全部候选名称，用、分隔>可以满足；<依据>，选择<选中名称>执行。")

    def execute(self, decision, payload, emit):
        # Re-observe interlocks after the policy's round trip.
        obs = self.executor.observe()
        states = deepcopy(payload["robot_states"])
        for robot,pose in obs.live_poses.items():
            if isinstance(pose,dict):
                states[robot].update({k:pose[k] for k in ("status","service_areas","position_xy") if k in pose})
        self.validate(decision,dict(payload,environment_state=obs.environment_state,robot_states=states))
        robot,key = decision["selected_robot"],decision["target"]
        t = self.profile.targets[key]
        if self.central_demo and key in (*CENTRAL_PHASES, "inbound_dock"):
            # Keep the lock on an aborted motion. Only a verified arrival releases it.
            if key == DISCOVERY:
                self.discovery_home = list(states[robot]["position_xy"])
            self.executor.scene["corridor_access_owner"] = robot
            if key in (DISCOVERY, RECOVERY):
                receipt = self._central_pre_action(key, robot, emit)
            else:
                receipt = self._numbered(key, robot, emit)
            if receipt.status == "passed":
                scene = self.executor.scene
                if key == "inbound_corridor" or (key == DISCOVERY and scene["corridor_released"]):
                    scene["corridor_verified"] = True
                    if scene["corridor_debris_detected"]:
                        scene["corridor_debris_status"] = "verified"
                scene["corridor_access_owner"] = None
            return receipt
        if t.skill == "clear_debris":
            receipt = self.executor.execute_debris_clearing(robot)
            if receipt.agent_id != robot or receipt.skill != "pipergo2_clear_debris" or receipt.action_id is not None:
                raise RuntimeError("Debris controller receipt identity mismatch")
            emit("action_receipt", receipt=asdict(receipt))
            if receipt.status == "passed" and not matches(self.executor.observe().environment_state, t.confirms):
                raise RuntimeError("Debris controller did not establish the target state")
            return receipt
        return self._numbered(key, robot, emit)

    def _central_pre_action(self, key, robot, emit):
        discovery = key == DISCOVERY
        expected = f"{robot}_discover_corridor" if discovery else "pipergo2_clear_central_beams"
        run = (self.executor.execute_central_discovery_patrol if discovery
               else self.executor.execute_central_beam_clearing)
        receipt = run(robot)
        if (receipt.skill, receipt.agent_id, receipt.action_id) != (expected, robot, None):
            raise RuntimeError("Unexpected central pre-action receipt")
        emit("action_receipt", receipt=asdict(receipt))
        feedback, scene = receipt.measured_feedback, self.executor.scene
        if scene["corridor_released"] or scene["corridor_access_owner"] != robot:
            raise RuntimeError("Central pre-action lost its corridor interlock")
        if receipt.status != "passed":
            return receipt
        if feedback.get("returned_home") is not True:
            raise RuntimeError("Missing measured return to standby")
        if discovery:
            outcome = feedback.get("patrol_outcome")
            observed = feedback.get("detected_debris", [])
            blocked = outcome == "blocked"
            if outcome not in ("clear", "blocked") or not isinstance(observed, list) or bool(observed) != blocked:
                raise RuntimeError("Inconsistent discovery receipt")
            self._require_vision(feedback, clear=not blocked)
            scene.update(discovery_patroller=robot, corridor_debris_status="detected" if blocked else "clear",
                         corridor_debris_detected=blocked, corridor_debris_cleared=not blocked,
                         detected_debris=deepcopy(observed), patroller_returned_home=True)
            if not blocked:
                # An empty approach needs no second dispatch. This patrol still
                # owns and completes the catalog's independent inspection/release gates.
                review = self._numbered("inbound_corridor", robot, emit)
                if review.status != "passed":
                    return review
                return replace(receipt, physics_step_end=review.physics_step_end,
                               measured_feedback=dict(feedback, verification=review.measured_feedback))
        else:
            if feedback.get("corridor_debris_cleared") is not True or feedback.get("passed") is not True:
                raise RuntimeError("Unverified central beam recovery")
            scene.update(self.profile.targets[key].confirms)
        return receipt

    @staticmethod
    def _require_vision(feedback, *, clear):
        vision = feedback.get("vlm_inspection")
        if (not isinstance(vision, dict) or vision.get("provider") not in ("online_vlm", "offline_mock")
                or not vision.get("observed_summary") or vision["observed_summary"] != feedback.get("observed_summary")
                or vision.get("corridor_clear") is not clear
                or vision.get("hazard_detected") is not (not clear)
                or feedback.get("corridor_clear") is not clear or feedback.get("lane_clear") is not clear):
            raise RuntimeError("Missing or inconsistent corridor inspection evidence")

    def _numbered(self, key, robot, emit):
        t = self.profile.targets[key]
        start = self.executor.observe().physics_step
        first_task = TASK_FOR_ACTION[t.first]
        for skill in self.executor.preparation_skills(first_task,robot):
            receipt = self.executor.execute_preparation(skill,first_task,robot)
            if receipt.skill!=skill or receipt.agent_id!=robot:
                raise RuntimeError("Preparation receipt identity mismatch")
            if receipt.status=="failed":
                return receipt
            emit("controller_receipt",receipt=asdict(receipt))
        feedback = {}
        sources = set()
        for aid in range(t.first,t.last+1):
            action = self.actions[aid]
            if key=="inbound_corridor" and aid==1:
                action = replace(action,label=self.patrol_controllers[robot])
            receipt = self.executor.execute(action,TASK_FOR_ACTION[aid],robot)
            if receipt.action_id!=aid or receipt.skill!=action.label or receipt.agent_id!=robot:
                raise RuntimeError("Controller returned a mismatched execution receipt")
            if receipt.status=="failed":
                return receipt
            emit("controller_receipt",receipt=asdict(receipt))
            self.completed_actions += 1
            feedback.update(receipt.measured_feedback)
            if self.central_demo and key == "inbound_corridor":
                self._require_vision(feedback, clear=True)
            sources.add(receipt.source)
        obs = self.executor.observe()
        if not matches(obs.environment_state,t.confirms):
            raise RuntimeError("Executed controller did not establish the target state")
        return Receipt(t.skill,robot,"passed",start,receipt.physics_step_end,
                       "+".join(sorted(sources)),feedback)


class ComposableScheduler:
    def __init__(self, router, policy, memory: ExperienceMemory, episode_id: str, *,
                 emit: Callable[[JSON],None], patrol_priority=None, initial_patrol_counts=None, dispatch_seed: int | None = None,
                 mission_through: int | None = None, enable_pipergo2=False, central_demo=False):
        self.mission_through = mission_through
        self.central_demo = central_demo
        self.enable_pipergo2 = enable_pipergo2 or central_demo
        self.profile = profile(enable_pipergo2, central_demo)
        if central_demo != getattr(router, "central_demo", False):
            raise ValueError("Router and scheduler corridor modes differ")
        self.router, self.policy, self.memory = router, policy, memory
        self.episode_id, self.write = episode_id, emit
        self.dispatch_seed = dispatch_seed if patrol_priority is None else None
        self.priority, self.counts = workload(patrol_priority,initial_patrol_counts,dispatch_seed,
                                              enable_pipergo2=self.enable_pipergo2, central_demo=central_demo)
        self.last = self.failure = None
        self.history = []
        self.start_hash = memory.file_sha256
        self.contract_hash = sha256(contract_path(enable_pipergo2, central_demo).read_bytes()).hexdigest()

    def emit(self, event, **fields):
        receipt = fields.get("receipt")
        step = receipt["physics_step_end"] if receipt is not None else self.router.executor.observe().physics_step
        self.write(dict(event=event,episode_id=self.episode_id,provider=self.policy.provider,
                        physics_step=step,timestamp_utc=utc_now(),**fields))

    def payload(self, through):
        obs = self.router.executor.observe()
        scene = {k:v for k,v in obs.environment_state.items() if k in ENV_KEYS}
        if self.central_demo:
            scene.update({k:deepcopy(obs.environment_state[k]) for k in central_state()})
        snapshot = build_agents_snapshot(obs.environment_state, live_poses=obs.live_poses)
        if self.enable_pipergo2:
            scene["corridor_debris_cleared"] = obs.environment_state["corridor_debris_cleared"]
            live = obs.live_poses[PIPERGO2]
            xy = live["position_xy"]
            if len(xy) != 2 or not all(map(math.isfinite, xy)) or live["status"] not in ("idle", "retreated", "busy"):
                raise ValueError("Invalid PiperGo2 observation")
            dock = (1.48, 5.65) if scene["cart_location"] == "receiving_dock" else (1.48, -1.25)
            snapshot.append(dict(agent_id=PIPERGO2, position_xy=list(xy), status=live["status"], zone=live["zone"],
                                 distance_to_active_tray_m=math.dist(xy, dock),
                                 hardware_capabilities=dict(quadruped_chassis=True, arm_dof=6,
                                                            parallel_jaw_gripper=True, max_jaw_opening_m=.07)))
        memory = abstract_memory(self.memory, self.profile.skill_library)
        counts = Counter(self.counts)
        for row in memory["operation_outcomes"]:
            if row["operation"]=="patrol" and row["status"]=="passed" and row["object_class"] in ("inbound_corridor", "central_corridor"):
                counts[row["agent_id"]] += row["count"]
        robots = {}
        for r in snapshot:
            actor = r["agent_id"]
            distance = r["distance_to_active_tray_m"]
            if self.central_demo and not scene["corridor_released"]:
                distance = math.dist(r["position_xy"], (1.48, -1.06))
            elif self.enable_pipergo2 and not scene["corridor_debris_cleared"]:
                distance = math.dist(r["position_xy"], (1.38, -2.80))
            elif not scene["corridor_released"]:
                distance = math.dist(r["position_xy"],(1.48,-3.10))
            elif scene["tray_owner"]=="cart" and scene["cart_location"]=="origin":
                distance = math.dist(r["position_xy"],(1.48,-1.25))
            elif scene["assembly_quanta_yielded"] and scene["cart_location"]=="inbound_dock":
                distance = math.dist(r["position_xy"],(1.48,5.65))
            areas = self.router.executor.service_areas.get(actor,("inbound","workcell","receiving"))
            live = obs.live_poses.get(actor,{})
            if isinstance(live,dict):
                areas = live.get("service_areas",areas)
            if self.central_demo and actor in self.profile.patrollers:
                certified = self.router.executor.central_patrollers
                if actor not in certified:
                    areas = tuple(a for a in areas if a != "central_corridor")
                elif "service_areas" not in live and "central_corridor" not in areas:
                    areas = (*areas, "central_corridor")
            recent = [x for x in memory["operation_outcomes"] if x["agent_id"]==actor]
            def verified(skill,cls,default):
                results = {x["status"] for x in recent if x["operation"]==skill and x["object_class"]==cls}
                return "+".join(sorted(results)) if results else default
            hardware = dict(r["hardware_capabilities"],cameras_and_sensors=r.get("inspection_sensors",[]))
            if hardware.pop("inspection",False):
                hardware["quadruped_chassis"] = True
            hardware.pop("optical_tray_grasp_status",None)  # Observed outcomes live in carry_tray_verified.
            if actor == CART:
                hardware.update(navigation_sensing="measured waypoint localization and stationary corridor clearance check")
            if self.central_demo and actor in self.router.executor.central_patrollers:
                hardware["cameras_and_sensors"] = [*hardware["cameras_and_sensors"], "onboard_rgb"]
            robots[actor] = dict(position_xy=r["position_xy"],zone=ZONES.get(r["zone"],r["zone"]),status=r["status"],
                distance_to_active_target_m=round(distance,3),recent_patrol_count=counts[actor],
                hardware_summary=hardware,
                service_areas=list(areas),patrol_verified=verified("patrol","inbound_corridor","untested"),
                carry_tray_verified=verified("carry_tray",TRAY_CLASS,r.get("tray_grasp_verified","unknown")))
            if actor == PIPERGO2:
                cls = "central_beams" if self.central_demo else "scattered_parts"
                robots[actor]["clear_debris_verified"] = verified("clear_debris", cls, "untested")
        mission_goal, target_goal = self.profile.goals[self.mission_through or through]
        last = self.last
        if self.central_demo and last and last["target"] == RECOVERY:
            # Detailed manipulation telemetry stays in its own receipt.
            last = dict(last, measured_feedback={k:last["measured_feedback"][k]
                        for k in ("corridor_debris_cleared", "returned_home")})
        return dict(robot_capability_registry=deepcopy(self.profile.registry),skill_library=deepcopy(self.profile.skill_library),
                    mission_goal=mission_goal, target_goal=target_goal,environment_state=scene,robot_states=robots,
                    patrol_rotation_priority=self.priority,exploration_seed=self.dispatch_seed,
                    exploration_priority_order=self.priority,experience_memory=memory,
                    last_receipt=last,failure_feedback=self.failure)

    def decide(self,payload):
        for _ in range(5):
            decision = None
            try:
                decision = self.policy.decide(payload)
                self.router.validate(decision,payload)
            except ValueError as exc:
                self.emit("rejected_decision",input=payload,decision=decision,reason=str(exc))
                payload = dict(payload,validation_feedback=str(exc))
                continue
            self.emit("decision",input=payload,decision=decision)
            return decision
        raise RuntimeError("No valid composition after five decisions")

    def _hold(self, expected_start):
        executor = self.router.executor
        if executor.observe().physics_step != expected_start:
            raise RuntimeError("Central handoff clock advanced outside the shared runtime")
        executor.central_standby(HANDOFF_HALF_TICKS)
        if executor.observe().physics_step != expected_start + HANDOFF_HALF_TICKS:
            raise RuntimeError("Incomplete central handoff hold")

    def run(self,through=121):
        goal = self.profile.targets[self.profile.goals[through][1]].confirms
        while not matches(self.router.executor.observe().environment_state,goal):
            handoff = self.central_demo and self.last and self.last["target"] in CENTRAL_PHASES
            if handoff:
                self._hold(self.last["physics_step_end"])
            p = self.payload(through)
            d = self.decide(p)
            if handoff:
                self._hold(self.last["physics_step_end"] + HANDOFF_HALF_TICKS)
            t = self.profile.targets[d["target"]]
            if self.failure:
                lesson = self.memory.add_lesson(episode_id=self.episode_id,source_task_id=d["target"],
                                                provider=self.policy.provider,**d["memory_update"])
                self.emit("memory_update",lesson=lesson)
            receipt = self.router.execute(d,p,self.emit)
            measured = {k:v for k,v in receipt.measured_feedback.items()
                        if k not in ("operation","object_class","skill","reference","source_step_start","source_step_end")}
            result = dict(agent_id=d["selected_robot"],operation=t.skill,target=d["target"],object_class=t.object_class,
                          status=receipt.status,failure_code=receipt.failure_code,failure_summary=receipt.failure_summary,
                          measured_feedback=measured,source=receipt.source,physics_step_start=receipt.physics_step_start,
                          physics_step_end=receipt.physics_step_end)
            try:
                self.memory.record_execution(episode_id=self.episode_id,step_index=receipt.physics_step_end,
                    task_id=d["target"],skill=t.skill,agent_id=receipt.agent_id,target_object=t.object_class,
                    status=receipt.status,measured_feedback=dict(measured,operation=t.skill,object_class=t.object_class,
                    source=receipt.source),failure_code=receipt.failure_code,failure_summary=receipt.failure_summary,
                    provider=self.policy.provider)
                if receipt.status=="failed":
                    self.emit("controller_receipt",receipt=asdict(receipt))
                self.emit("execution_receipt",receipt=result)
                self.history.append(result)
            finally:
                if receipt.status=="failed" and receipt.retry_safe:
                    for clearance in self.router.executor.recover(receipt):
                        self.emit("recovery_receipt",receipt=asdict(clearance))
                        if clearance.status!="passed":
                            raise RuntimeError("Failed to clear the previous assignment")
            self.last = result
            self.failure = result if receipt.status=="failed" else None
            if self.failure and not receipt.retry_safe:
                raise RuntimeError(receipt.failure_summary)
            if len(self.history)>len(self.profile.targets)*len(self.profile.registry):
                raise RuntimeError("Repeated compositions failed to advance the mission")
        return self.summary(through)

    def summary(self, through):
        obs = self.router.executor.observe()
        return dict(episode_id=self.episode_id,provider=self.policy.provider,mission_goal=self.profile.goals[self.mission_through or through][0],
                    contract_sha256=self.contract_hash,goal_reached=matches(obs.environment_state,self.profile.targets[self.profile.goals[through][1]].confirms),
                    compositions=[{k:r[k] for k in ("target","agent_id","operation","status")} for r in self.history],
                    actions_completed=self.router.completed_actions,failures=sum(r["status"]=="failed" for r in self.history),
                    initial_memory_file_sha256=self.start_hash,memory_file_sha256=self.memory.file_sha256,
                    final_environment_state=obs.environment_state)
