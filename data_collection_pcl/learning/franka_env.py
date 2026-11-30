"""A resettable PhysX workcell using the existing A42 Franka and contact checks."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from ..arm_backend import ArmBackend
from ..contact_pick_trial import ContactFixture, pick_phases
from ..franka_scene import CLOSED, FINGERS, OPENED

HORIZON = 8
ACTION_CENTER = np.array([0.315, 0.065, 0.850])
ACTION_SCALE = np.array([0.11, 0.16, 0.14])
DIMENSIONS = np.array([0.028, 0.034, 0.048])
CONTEXT_SIZE = HORIZON * 7
OBSERVATION_SIZE = CONTEXT_SIZE + 27
ACTION_SIZE = 5


def layout(seed: int, *, held_out: bool) -> np.ndarray:
    """Return pickup and destination centres, using disjoint layout ranges."""
    rng = np.random.default_rng(seed)
    x_range = (0.315, 0.330) if held_out else (0.293, 0.313)
    pick = np.array([rng.uniform(*x_range), rng.uniform(-0.019, 0.019), 0.799])
    goal = pick + [rng.uniform(-0.008, 0.008), rng.uniform(0.085, 0.120), 0.0]
    return np.stack((pick, goal))


def make_action(xyz, grip, hold):
    return np.asarray([*((xyz - ACTION_CENTER) / ACTION_SCALE),
                       1.0 if grip == OPENED else -1.0, 1.0 if hold else -1.0], dtype=np.float32)


class FrankaWorkcell(gym.Env):
    """One policy step commands a bounded Cartesian waypoint and parallel jaw."""

    metadata = {"render_modes": []}

    def __init__(self, config, output, *, held_out=False):
        super().__init__()
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACTION_SIZE,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBSERVATION_SIZE,), dtype=np.float32)
        self.held_out = held_out
        self.arm = ArmBackend(config, output, "franka")
        try:
            self.arm.initialize()
            self.arm.trace.close()
            self.arm.trace = None
            self.home = self.arm.tcp().copy()
            self.make_workcell()
        except Exception:
            import traceback

            traceback.print_exc()
            self.arm.close()
            raise

    def make_workcell(self):
        from isaacsim.core.api.objects import FixedCuboid

        pick, goal = layout(0, held_out=False)
        self.fixture = ContactFixture(
            self.arm.world, pick, DIMENSIONS, goal - pick, FINGERS,
            support_size=(0.032, 0.018), receiving_size=(0.086, 0.075),
        )
        self.stations = [self.arm.world.scene.get_object(f"a42_trial_station_{i}") for i in range(2)]
        self.marker = self.arm.world.scene.get_object("a42_trial_target")
        for name, position, scale in (
            ("back", (0.65, 0.0, 0.8), (0.04, 1.3, 1.6)),
            ("side", (0.25, 0.65, 0.8), (0.82, 0.04, 1.6)),
        ):
            self.arm.world.scene.add(FixedCuboid(
                f"/World/A42FactoryWall_{name}", name=f"factory_wall_{name}",
                position=np.array(position), scale=np.array(scale), color=np.array([0.24, 0.29, 0.34]),
            ))
        self.arm.world.reset()
        self.fixture.subscribe()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31))
        self.scene_seed = seed
        pick, self.goal = layout(seed, held_out=self.held_out)
        self.fixture.block.set_default_state(position=pick)
        for station, center in zip(self.stations, (pick, self.goal), strict=True):
            station.set_default_state(position=center - [0, 0, DIMENSIONS[2] / 2 + 0.02])
        self.marker.set_default_state(position=self.goal - [0, 0, DIMENSIONS[2] / 2 - 0.0003])
        self.arm.world.reset()
        self.arm.controller.reset()
        self.arm.target = self.arm.robot.get_joint_positions().copy()
        self.arm.command = self.arm.target.copy()
        for _ in range(45):
            self.arm.tick()
        self.pick = self.fixture.position()
        if np.linalg.norm(self.pick - pick) > 0.008:
            raise RuntimeError(f"Franka workpiece did not settle on its pickup support at seed {seed}")
        self.fixture.center = self.pick.copy()
        self.fixture.transfer = self.goal - self.pick
        self.fixture.contact_window.clear()
        self.fixture.lift_trace.clear()
        self.fixture.total_contact_frames = self.fixture.lift_contact_frames = 0
        self.fixture.max_lift = 0.0
        self.index = 0
        self.previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        return self.observe(), self.info()

    def observe(self):
        context = np.zeros((HORIZON, 7), dtype=np.float32)
        context[min(self.index, HORIZON - 1)] = [
            1.0, *((self.pick - ACTION_CENTER) / ACTION_SCALE), *((self.goal - ACTION_CENTER) / ACTION_SCALE),
        ]
        measured = self.arm.measure()
        return np.asarray([
            *context.ravel(), *measured["joint_positions_rad"], *measured["joint_velocities_rad_s"],
            *measured["finger_positions"], *measured["position_xyz_m"],
            *self.fixture.position(), *[float(len(self.fixture.contact_window) == 2),
                                        self.fixture.max_lift, self.index / HORIZON],
        ], dtype=np.float32)

    def info(self):
        return {
            "seed": self.scene_seed,
            "pickup_xyz_m": self.pick.tolist(),
            "target_xyz_m": self.goal.tolist(),
            "world_step": int(self.arm.world.current_time_step_index),
            "tcp_xyz_m": self.arm.tcp()[:3, 3].tolist(),
            "object_xyz_m": self.fixture.position().tolist(),
            "contact": len(self.fixture.contact_window) == 2,
        }

    def expert(self):
        label, delta, grip = pick_phases("franka", self.goal - self.pick, OPENED, CLOSED)[self.index]
        return make_action(self.pick + [0.0, 0.0, 0.006] + delta, grip, label in {"close", "release"})

    def step(self, action):
        if self.index >= HORIZON:
            raise RuntimeError("Reset the completed episode")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError("Expected five finite Franka controls")
        action = np.clip(action, -1.0, 1.0)
        start = self.arm.tcp()[:3, 3].copy()
        target = self.home.copy()
        xyz = ACTION_CENTER + ACTION_SCALE * action[:3]
        grip = OPENED if action[3] > 0.0 else CLOSED
        hold = action[4] > 0.0
        q = self.arm.robot.get_joint_positions().copy()
        self.arm.target = q.copy()
        self.arm.command = q.copy()
        initial_opening = q[self.arm.finger_indices]
        prior_position = self.fixture.position()
        prior_lift = self.fixture.max_lift
        for tick in range(round(2.15 / self.arm.dt)):
            alpha = min(1.0, (tick + 1) * self.arm.dt / 0.8)
            alpha = alpha * alpha * (3 - 2 * alpha)
            target[:3, 3] = start * (1.0 - alpha) + xyz * alpha
            self.arm.target[self.arm.finger_indices] = initial_opening * (1.0 - alpha) + grip * alpha
            self.fixture.start_tick()
            self.arm.tick(None if hold else target)
            self.fixture.observe("transfer")
        self.index += 1
        self.previous_action = action
        verdict = self.fixture.verdict()
        opened = bool(np.min(self.arm.robot.get_joint_positions()[self.arm.finger_indices]) > 0.03)
        success = bool(self.index == HORIZON and verdict["passed"] and opened)
        deviation = np.linalg.norm(self.fixture.position() - self.goal)
        reward = (14.0 * (self.fixture.max_lift - prior_lift)
                  + 9.0 * (np.linalg.norm(prior_position - self.goal) - deviation)
                  - 0.03 + (5.0 if success else 0.0))
        info = {**self.info(), "released": opened, "success": success}
        if self.index == HORIZON:
            info["verdict"] = verdict
        return self.observe(), float(reward), success, self.index == HORIZON and not success, info

    def close(self):
        if hasattr(self, "fixture"):
            self.fixture.subscription = None
        self.arm.close()
