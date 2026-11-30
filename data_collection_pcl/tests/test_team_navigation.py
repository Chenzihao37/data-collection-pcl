"""Exercise the mobile robots' waypoint execution."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data_collection_pcl.team_geometry import Workcell
from data_collection_pcl.team_motion import TeamMotion


class QuantaDrive:
    def __init__(self):
        self.position = np.array([0., 0., 0.])
        self.heading = 0.
        self.angular = 0.
        self.distances = []
        self.headings = []
        self.turn_commands = []

    def measure(self):
        return {"position": self.position.copy(), "yaw": self.heading,
                "root_velocity": np.array([0., 0., 0., 0., 0., self.angular])}

    def step_fn(self, *, steps, render):
        self.heading += self.angular * steps / 240

    def turn_to_yaw(self, heading, **_):
        self.heading = heading
        self.headings.append(heading)

    def move_straight(self, distance, **_):
        if not 0 < abs(distance) <= 1.5:
            raise ValueError("Linked primitive distance limit")
        self.distances.append(distance)
        # Stops are allowed to land a few millimeters short.
        travel = distance - math.copysign(.004, distance)
        self.position[:2] += travel * np.array([math.cos(self.heading), math.sin(self.heading)])

    def _velocity(self, linear, angular):
        self.angular = angular
        if angular:
            self.turn_commands.append((linear, angular))
        self.stopped = linear == angular == 0.


class TeamQuantaNavigationTests(unittest.TestCase):
    def test_transit_accepts_two_degrees_after_settling(self):
        for initial_error in (1.8, 2.1, -2.1):
            with self.subTest(initial_error=initial_error):
                q = QuantaDrive()
                q.heading = math.radians(initial_error)
                cell = SimpleNamespace(check_route=lambda *_, **__: None)
                team = SimpleNamespace(quanta=SimpleNamespace(q=q), r1=None)
                step = SimpleNamespace(action="quanta.navigate", parameters={"waypoints_xy_m": [[1., 0.]]})
                result = TeamMotion(team, cell).execute(step)
                self.assertTrue(result["passed"] and q.stopped)
                self.assertEqual(len(result["turn_heading_errors_deg"]), 1)
                self.assertLessEqual(abs(result["turn_heading_errors_deg"][0]), 2.)
                self.assertEqual(bool(q.turn_commands), abs(initial_error) > 2.)
                self.assertTrue(all(linear == 0. and initial_error * angular < 0.
                                    for linear, angular in q.turn_commands))

    def test_long_waypoint_is_reached_with_bounded_straight_commands(self):
        for xy, heading in (((1.5005, 0.), 0.), ((3.2, 0.), 0.), ((-3.2, 0.), math.pi),
                            ((0., 3.2), math.pi / 2), ((0., -3.2), -math.pi / 2)):
            with self.subTest(xy=xy):
                q = QuantaDrive()
                target = np.array(xy)
                checked = []
                cell = SimpleNamespace(check_route=lambda _, points, **__: checked.append(points))
                team = SimpleNamespace(quanta=SimpleNamespace(q=q), r1=None)
                result = TeamMotion(team, cell).navigate_quanta([target])
                self.assertTrue(result["passed"] and q.stopped)
                self.assertGreater(len(q.distances), 1)
                self.assertTrue(all(distance > 0. for distance in q.distances))
                self.assertAlmostEqual(q.headings[0], heading)
                np.testing.assert_allclose(result["end_xy_m"], target, atol=.012)
                np.testing.assert_allclose(checked[0][-1], target)
                self.assertEqual(len(checked), len(q.distances) + 1)


class TeamR1NavigationTests(unittest.TestCase):
    def test_reverse_waypoint_turns_first_and_keeps_grasp(self):
        import torch

        position = np.zeros(2)
        yaw = speed = yaw_speed = 0.
        commands = []

        def measure():
            return {"position_xyz_m": [*position, 0.], "yaw_rad": yaw,
                    "linear_speed_m_s": speed, "angular_speed_rad_s": abs(yaw_speed)}

        def step(action):
            nonlocal yaw, speed, yaw_speed
            forward, sideways, yaw_speed, gripper = action.tolist()
            commands.append((forward, sideways, yaw_speed, gripper))
            rotate = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            position[:] += (rotate @ [forward, sideways]) / 30
            speed = math.hypot(forward, sideways)
            yaw += yaw_speed / 30

        robot = SimpleNamespace(robot=SimpleNamespace(controllers={"base": None}), measure=measure, step=step,
                                nav=SimpleNamespace(command_dim=lambda *_: 3),
                                arms=SimpleNamespace(_action=lambda _, __, grip: torch.tensor([0., 0., 0., grip])),
                                evidence=SimpleNamespace(position=lambda: [0., 0., 1.1], center=[0., 0., 1.]),
                                arm="right")
        motion = TeamMotion(SimpleNamespace(quanta=None, r1=robot), SimpleNamespace(check_route=lambda *_, **__: None))
        motion.held = "part"
        result = motion.navigate_r1([[0., .4], [0., -.4], [-1., -.4]], dock=True)

        self.assertTrue(result["passed"])
        np.testing.assert_allclose(position, [-1., -.4], atol=.020)
        self.assertLess(abs(yaw), math.radians(1.5))
        self.assertTrue(all(forward >= 0. and gripper == -1. for forward, _, _, gripper in commands))
        self.assertTrue(any(forward == 0. and lateral > 0. for forward, lateral, _, _ in commands))
        self.assertTrue(any(forward == 0. and lateral < 0. for forward, lateral, _, _ in commands))
        self.assertTrue(any(forward > 0. for forward, _, _, _ in commands))
        self.assertTrue(any(forward == lateral == 0. and angular for forward, lateral, angular, _ in commands))


class TeamDrawerDockTests(unittest.TestCase):
    def test_quanta_dock_leaves_space_for_the_turn(self):
        cell = Workcell.__new__(Workcell)
        cell.entities = {"station": {}}
        cell.obstacles = {"/World/Objects/station": (np.array([1., 0., 0.]), np.array([1.6, .8, .823]))}
        np.testing.assert_allclose(cell.quanta_dock(np.array([1.13, .4, .9]), "station"), [.55, .134])
        np.testing.assert_allclose(cell.quanta_dock(np.array([1., .4, .9]), "station"), [.531, .134])

    def test_low_r1pro_dock_moves_closer_within_the_table_clearance(self):
        cell = Workcell.__new__(Workcell)
        cell.stage = None
        cell.entities = {"drawer": {"support_id": "station"}, "station": {}}
        cell.obstacles = {"/World/Objects/station": (np.array([.78, 0., 0.]), np.array([1.4, 1., .8]))}
        with patch("data_collection_pcl.team_geometry.xyz", return_value=np.array([.90, .50, .91])):
            low = cell.drawer_dock("r1pro", "drawer")
        np.testing.assert_allclose(low, [.47, .75])
        cell.obstacles["/World/Objects/station"][0][0] = .72
        with patch("data_collection_pcl.team_geometry.xyz", return_value=np.array([.90, .50, .91])):
            capped = cell.drawer_dock("r1pro", "drawer")
        np.testing.assert_allclose(capped, [.43, .75])
        with patch("data_collection_pcl.team_geometry.xyz", return_value=np.array([.90, .50, 1.44])):
            high = cell.drawer_dock("r1pro", "drawer")
        np.testing.assert_allclose(high, [.39, .88])

    def test_placed_part_occupancy_follows_measured_pose(self):
        original = (np.array([0., 0., 0.]), np.array([.10, .04, .06]))
        cell = SimpleNamespace(path=lambda name: name, obstacles={"part": original})
        motion = TeamMotion(SimpleNamespace(quanta=None, r1=None), cell)
        center = np.array([2., 3., .8])
        angle = math.sqrt(.5)
        motion.parts["part"] = SimpleNamespace(
            get_world_pose=lambda: (center, np.array([angle, 0., 0., angle])),
        )
        motion.update_placed_obstacle("part")
        low, high = cell.obstacles["part"]
        np.testing.assert_allclose(low, center - [.02, .05, .03])
        np.testing.assert_allclose(high, center + [.02, .05, .03])

    def test_closed_drawer_checks_part_edges_and_floor_support(self):
        fixture = {
            "Front": ([0., 0., 0.], [.02, .16, .08]),
            "Back": ([.16, 0., 0.], [.17, .16, .08]),
            "LeftTray": ([.02, 0., 0.], [.16, .01, .08]),
            "RightTray": ([.02, .15, 0.], [.16, .16, .08]),
            "Floor": ([.02, .01, 0.], [.16, .15, .02]),
        }
        shift = np.array([-.003, 0., 0.])
        size = np.array([.04, .04, .04])
        cell = SimpleNamespace(stage=None, path=lambda name: name,
                               obstacles={"part": (np.zeros(3), size)})
        motion = TeamMotion(SimpleNamespace(quanta=None, r1=None), cell)
        motion.drawers["drawer"] = (SimpleNamespace(get_world_pose=lambda: (shift, None)), np.zeros(3), None)
        center = np.array([.044, .08, .04]) + shift
        motion.parts["part"] = SimpleNamespace(
            get_world_pose=lambda: (center, np.array([1., 0., 0., 0.])),
            get_linear_velocity=lambda: np.zeros(3),
        )
        with patch("data_collection_pcl.team_motion.bounds", side_effect=lambda _, path: fixture[path.split("/")[-1]]):
            self.assertTrue(motion.drawer_containment("part", "drawer")["passed"])
            center[0] -= .010
            self.assertFalse(motion.drawer_containment("part", "drawer")["passed"])
