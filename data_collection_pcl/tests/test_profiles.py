"""Bounds, robot identity and presentation/physical capability separation."""

from __future__ import annotations

import unittest

from data_collection_pcl.contracts import (
    ACTION_TOOLS,
    PROFILES,
    STATE,
    RequestError,
    arguments,
    tool_spec,
    tools_for_backend,
)


class ProfileTests(unittest.TestCase):
    def test_all_nine_profiles_have_disjoint_action_names_and_shared_query(self):
        self.assertEqual(len(PROFILES), 9)
        actions = set()
        for name in PROFILES:
            tools = tools_for_backend(f"isaac-{name}-only")
            self.assertIn(STATE, tools)
            for tool in tools - {STATE}:
                self.assertNotIn(tool, actions)
                spec = tool_spec(tool)
                self.assertEqual(spec["semantics"], "action")
                self.assertFalse(spec["input_schema"]["additionalProperties"])
                actions.add(tool)
        self.assertEqual(actions, ACTION_TOOLS)

    def test_unvalidated_g1_turn_is_not_exposed(self):
        self.assertNotIn("a42.g1.turn", tools_for_backend("isaac-g1-only"))
        with self.assertRaises(RequestError):
            tool_spec("a42.g1.turn")

    def test_robot_specific_joint_orders_cannot_be_interchanged(self):
        arguments("a42.franka.move_joints", {"delta_rad": [0.0] * 7})
        arguments("a42.ur5e.move_joints", {"delta_rad": [0.0] * 6})
        with self.assertRaises(RequestError):
            arguments("a42.franka.move_joints", {"delta_rad": [0.0] * 6})
        with self.assertRaises(RequestError):
            arguments("a42.ur5e.move_joints", {"delta_rad": [True] * 6})

    def test_nonfinite_and_huge_cartesian_commands_fail_before_admission(self):
        for value in [float("nan"), float("inf"), 1e308, 0.5]:
            with self.subTest(value=value), self.assertRaises(RequestError):
                arguments("a42.ur5e.move_eef", {"dx_m": value, "dy_m": 0.0, "dz_m": 0.0})

    def test_gripper_booleans_and_dual_arm_selection_are_strict(self):
        with self.assertRaises(RequestError):
            arguments("a42.franka.set_gripper", {"opened": 1})
        with self.assertRaises(RequestError):
            arguments("a42.r1pro.set_gripper", {"opened": True, "arm": "both"})
        self.assertEqual(
            arguments("a42.r1pro.set_gripper", {"opened": False, "arm": "left"})["arm"], "left"
        )

    def test_drone_animation_is_explicit_and_has_no_flight_tool(self):
        self.assertIn(
            "KINEMATIC PRESENTATION", tool_spec("a42.drone_demo.move_relative")["description"]
        )
        with self.assertRaises(RequestError):
            tool_spec("a42.drone.takeoff")


if __name__ == "__main__":
    unittest.main()
