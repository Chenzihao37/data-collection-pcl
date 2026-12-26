"""Only the used contract fields from five 008 decisions. No live code reads this fixture."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from data_collection_pcl.fleet.native import composable_scheduler as cs


class RouterTest(unittest.TestCase):
    def setUp(self):
        fixture = json.loads(Path(__file__).with_name("router_inputs.json").read_text())
        self.registry = fixture["registry"]
        self.rounds = fixture["rounds"]
        initial = self.rounds[0]["robots"]
        certified = {k for k, v in initial.items() if "central_corridor" in v["service_areas"]}
        executor = SimpleNamespace(central_patrollers=certified, scene={})
        self.router = cs.ComposableSkillRouter(executor, [], enable_pipergo2=True, central_demo=True)
        self.router.discovery_home = initial["aliengo"]["position_xy"]

    def validate(self, number, robot=None, mutate=lambda decision, payload: None):
        data = copy.deepcopy(self.rounds[number-1])
        d = data["decision"]
        p = dict(robot_states=data["robots"], robot_capability_registry=self.registry,
                 environment_state=data["environment"], failure_feedback=None)
        if robot:
            d["selected_robot"] = robot
            names = cs.profile(True, True).names
            pool = "、".join(names[r] for r in d["candidate_robots"])
            d["rationale"] = f"当前需要做{d['task_name']}，场景中有{pool}可以满足；候选技能与服务区域符合目标要求，选择{names[robot]}执行。"
        mutate(d, p)
        self.router.validate(d, p)

    def test_original_and_alternative_dispatch(self):
        self.assertEqual(len(self.rounds), 5)
        for i in range(1, 6):
            with self.subTest(round=i):
                self.validate(i)
        for i, candidate in [(1, "r1pro"), (3, "aliengo"), (5, "r1pro")]:
            with self.subTest(round=i, robot=candidate):
                self.validate(i, candidate)

    def test_preconditions_and_schema(self):
        cases = [
            (5, lambda d, p: d.update(candidate_robots=["t1_quanta_assembly"])),
            (4, lambda d, p: p["environment_state"].update(corridor_access_owner="r1pro")),
            (4, lambda d, p: p["environment_state"].update(corridor_verified=False)),
            (4, lambda d, p: p["environment_state"].update(corridor_released=False)),
            (2, lambda d, p: p["robot_states"]["aliengo"].update(position_xy=[1.48, -.22])),
            (2, lambda d, p: p["environment_state"].update(detected_debris=[])),
            (5, lambda d, p: p["environment_state"].update(cart_location="origin")),
            (5, lambda d, p: d.update(selected_skill="patrol")),
            (1, lambda d, p: d.update(extraneous=1)),
            (1, lambda d, p: d.update(memory_update={"x": 1})),
        ]
        for number, (i, change) in enumerate(cases):
            with self.subTest(case=number), self.assertRaises(ValueError):
                self.validate(i, mutate=change)

    def test_visual_judgement(self):
        from data_collection_pcl.fleet.native.central_perception import parse_vlm_reply
        for clear in (False, True):
            for hazard in (False, True):
                reply = json.dumps(dict(corridor_clear=clear, hazard_detected=hazard,
                                        observed_summary="路面情况待检查"), ensure_ascii=False)
                with self.subTest(clear=clear, hazard=hazard):
                    if clear == hazard:
                        with self.assertRaises(ValueError):
                            parse_vlm_reply(reply)
                    else:
                        parse_vlm_reply(reply)
