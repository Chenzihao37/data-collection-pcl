"""Dependency and shared-clock regressions without starting Isaac Sim."""

import importlib.util
import unittest
from itertools import combinations

from data_collection_pcl.team_plan import SIM_TOOL, arguments, bind_scene_plan, catalog
from data_collection_pcl.team_schedule import PhysicsSchedule, compile_plan


def resources(action, fields):
    return {action.split(".")[0], *fields.get("fixtures", [])}


def steps():
    return [
        {"id": "deliver", "action": "r1pro.place", "depends_on": ["ready", "clear"], "fixtures": ["desk"]},
        {"id": "ready", "action": "r1pro.navigate"},
        {"id": "clear", "action": "quanta.move", "fixtures": ["desk"]},
    ]


class TeamPlanTests(unittest.TestCase):
    def test_order_is_explicit_and_does_not_require_a_sorted_document(self):
        plan = compile_plan(steps(), resources)
        self.assertEqual([job.id for job in plan], ["ready", "clear", "deliver"])
        self.assertEqual(plan[-1].dependencies, ("ready", "clear"))

    def test_shared_support_and_robot_require_a_dependency(self):
        for dependency in ("ready", "clear"):
            with self.subTest(dependency=dependency):
                candidate = steps()
                candidate[0]["depends_on"].remove(dependency)
                with self.assertRaisesRegex(ValueError, "both use"):
                    compile_plan(candidate, resources)

    def test_dependency_cycles_fail_instead_of_waiting(self):
        candidate = steps()
        candidate[1]["depends_on"] = ["deliver"]
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            compile_plan(candidate, resources)

    @unittest.skipUnless(importlib.util.find_spec("greenlet"), "use the native team Python dependencies")
    def test_controllers_share_ticks_and_join_only_after_both_complete(self):
        ticks = []
        active = set()
        timeline = []
        scheduler = PhysicsSchedule(lambda: ticks.append(tuple(sorted(active))))

        def execute(job):
            timeline.append(("start", job.id, scheduler.step))
            active.add(job.id)
            scheduler.advance({"ready": 3, "clear": 5, "deliver": 2}[job.id])
            active.remove(job.id)
            return {"passed": True}

        actual = scheduler.run(compile_plan(steps(), resources), execute, limit=20)
        self.assertEqual(set(actual), {"ready", "clear", "deliver"})
        self.assertEqual(ticks[:3], [("clear", "ready")] * 3)
        self.assertEqual(timeline[-1], ("start", "deliver", 5))
        self.assertEqual(len(ticks), 7)


class ScenePlanBindingTests(unittest.TestCase):
    def setUp(self):
        self.layout = {
            "robots": [{"id": "loader", "model": "r1pro", "spawn_xy_m": [1, 2]},
                       {"id": "unloader", "model": "quanta", "spawn_xy_m": [-1, -2]}],
            "entities": [{"id": "part", "initial_container_id": "drawer"}],
        }
        self.params = {"scene_id": "a" * 32, "steps": [{
            "id": "unload", "robot_id": "unloader", "action": "unload_drawer",
            "object_id": "part", "drawer_id": "drawer", "target_id": "table",
        }]}

    def test_every_single_pair_and_triple_bind_without_adding_models(self):
        examples = {
            "quanta": {"action": "navigate", "waypoints_xy_m": [[0., 1.]]},
            "r1pro": {"action": "pick_part", "object_id": "part"},
            "franka": {"action": "press_button", "fixture_id": "button"},
        }
        for count in range(1, 4):
            for models in combinations(examples, count):
                with self.subTest(models=models):
                    robots = [{"id": model, "model": model, "spawn_xy_m": [float(i), 0.]}
                              for i, model in enumerate(models)]
                    steps = [{"id": model, "robot_id": model, **examples[model]} for model in models]
                    bound, _ = bind_scene_plan(arguments({"scene_id": "a" * 32, "steps": steps}, SIM_TOOL),
                                               {"robots": robots, "entities": []})
                    self.assertEqual(set(bound["spawn_xy_m"]), set(models))

    def test_catalog_lists_real_model_specific_contracts(self):
        names = {model: {spec["action"] for spec in specs} for model, specs in catalog()["robots"].items()}
        self.assertIn("press_button", names["franka"])
        self.assertNotIn("press_button", names["r1pro"])
        self.assertIn("load_drawer", names["quanta"] & names["r1pro"])

    def test_robot_specific_required_fields_cannot_use_other_models_schema(self):
        step = {"id": "open", "robot_id": "loader", "action": "open_drawer", "fixture_id": "drawer"}
        validated = arguments({"scene_id": "a" * 32, "steps": [step]}, SIM_TOOL)
        with self.assertRaisesRegex(ValueError, "requires drawer_id"):
            bind_scene_plan(validated, self.layout)

    def test_plan_uses_scene_spawn_and_named_robot(self):
        bound, actors = bind_scene_plan(arguments(self.params, SIM_TOOL), self.layout)
        self.assertEqual(bound["spawn_xy_m"], {"r1pro": [1, 2], "quanta": [-1, -2]})
        self.assertEqual(bound["steps"][0]["action"], "quanta.unload_drawer")
        self.assertEqual(actors, {"loader": "r1pro", "unloader": "quanta"})
        with self.assertRaises(ValueError):
            arguments({**self.params, "spawn_xy_m": bound["spawn_xy_m"]}, SIM_TOOL)

    def test_role_capability_and_initial_contents_are_checked(self):
        step = self.params["steps"][0]
        step["robot_id"] = "loader"
        with self.assertRaisesRegex(ValueError, "does not support"):
            bind_scene_plan(self.params, self.layout)
        step["robot_id"] = "unloader"
        self.layout["entities"][0]["initial_container_id"] = "other_drawer"
        with self.assertRaisesRegex(ValueError, "must declare initial_container_id=drawer"):
            bind_scene_plan(self.params, self.layout)

    def test_franka_binds_by_instance_id_and_runs_without_a_mobile_dependency(self):
        self.layout["robots"].append({"id": "arm", "model": "franka", "spawn_xy_m": [3, 1], "yaw_deg": 90})
        self.params["steps"].append({"id": "transfer", "action": "pick_place", "robot_id": "arm",
                                     "object_id": "cube", "target_id": "receiver"})
        plan, actors = bind_scene_plan(arguments(self.params, SIM_TOOL), self.layout)
        self.assertEqual(actors["arm"], "franka")
        self.assertEqual(plan["spawn_xy_m"]["franka"], [3, 1])
        jobs = compile_plan(plan["steps"], resources)
        self.assertEqual(jobs[-1].action, "franka.pick_place")
        self.assertEqual(jobs[-1].dependencies, ())
