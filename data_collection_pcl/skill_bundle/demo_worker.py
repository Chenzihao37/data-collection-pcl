"""CPU-only kinematic plant for managed-Skill protocol demonstrations.

This process never imports Isaac, torch, a robot SDK, or a GPU renderer. The
existing A42 ActionRuntime still owns validation, queueing and cancellation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import threading
import time
from pathlib import Path

from a42_adapter.http_api import create_server
from a42_adapter.runtime import ActionRuntime


class DemoPlant:
    def __init__(self, profile: str, output: Path):
        self.profile = profile
        self.output = output
        self.state = dict(
            execution_mode="kinematic_demo",
            physics_validated=False,
            robot_profile=profile,
            position_xyz_m=[0.0, 0.0, 0.08],
            yaw_rad=0.0,
            joint_positions_rad=[0.0] * (7 if profile == "franka" else 6),
            eef_position_m=[0.40, 0.0, 0.65],
            gripper_open=True,
            has_tray=False,
            tray_owner="rack",
            tray_height_m=0.65,
            left_eef_position_m=[0.40, 0.20, 0.65],
            right_eef_position_m=[0.40, -0.20, 0.65],
            left_gripper_open=True,
            right_gripper_open=True,
        )
        self.steps = 0

    def measure(self):
        return copy.deepcopy({**self.state, "model_steps": self.steps})

    def transition(self, updates, checkpoint):
        initial = self.measure()
        for index in range(1, 31):
            alpha = index / 30
            for key, target in updates.items():
                if isinstance(target, list):
                    self.state[key] = [a + alpha * (b - a) for a, b in zip(initial[key], target)]
                elif isinstance(target, (float, int)) and not isinstance(target, bool):
                    self.state[key] = initial[key] + alpha * (target - initial[key])
                elif index == 30:
                    self.state[key] = target
            self.steps += 1
            checkpoint(self.measure())
            with (self.output / "demo_measurements.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(timestamp=time.time(), state=self.measure())) + "\n")
            time.sleep(0.02)

    def move(self, target, checkpoint):
        position = [*target, self.state["position_xyz_m"][2]]
        self.transition({"position_xyz_m": position}, checkpoint)
        return dict(success=True, execution_mode="kinematic_demo", physics_validated=False)

    def perform(self, tool_id, params, checkpoint):
        operation = tool_id.rsplit(".", 1)[-1]
        if operation == "pick_tray":
            updates = dict(
                tray_height_m=0.65 + params["lift_m"], has_tray=True, tray_owner="quanta_x1"
            )
        elif operation == "place_tray":
            updates = dict(tray_height_m=0.65, has_tray=False, tray_owner="rack")
        elif operation == "move_joints":
            updates = {
                "joint_positions_rad": [
                    a + b for a, b in zip(self.state["joint_positions_rad"], params["delta_rad"])
                ]
            }
        elif operation == "home":
            updates = dict(
                joint_positions_rad=[0.0] * len(self.state["joint_positions_rad"]),
                eef_position_m=[0.40, 0.0, 0.65],
            )
        elif operation == "move_eef":
            key = (params["arm"] + "_eef_position_m") if "arm" in params else "eef_position_m"
            updates = {
                key: [
                    a + params[axis] for a, axis in zip(self.state[key], ("dx_m", "dy_m", "dz_m"))
                ]
            }
        elif operation == "set_gripper":
            key = (params["arm"] + "_gripper_open") if "arm" in params else "gripper_open"
            updates = {key: params["opened"]}
        elif operation == "move_forward":
            p = self.state["position_xyz_m"]
            yaw = self.state["yaw_rad"]
            updates = {
                "position_xyz_m": [
                    p[0] + params["distance_m"] * math.cos(yaw),
                    p[1] + params["distance_m"] * math.sin(yaw),
                    p[2],
                ]
            }
        elif operation == "turn":
            updates = {"yaw_rad": self.state["yaw_rad"] + params["angle_rad"]}
        elif operation == "stand":
            updates = {}
        elif operation == "move_relative":
            updates = {
                "position_xyz_m": [
                    a + params[axis]
                    for a, axis in zip(self.state["position_xyz_m"], ("dx_m", "dy_m", "dz_m"))
                ]
            }
        else:
            raise ValueError("Unsupported demo operation: " + operation)
        self.transition(updates, checkpoint)
        return dict(passed=True, execution_mode="kinematic_demo", physics_validated=False)

    def stop(self):
        return dict(stopped=True, evidence_type="kinematic_model_only", physics_validated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = ActionRuntime(args.output, backend_kind=f"isaac-{args.profile}-only")
    runtime.backend_kind = "kinematic-demo-" + args.profile
    plant = DemoPlant(args.profile, args.output)
    runtime.set_ready(plant.measure())
    server = create_server(runtime, "127.0.0.1", args.port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: runtime.shutdown.set())
    try:
        while not runtime.shutdown.is_set():
            if not runtime.execute_next(plant):
                time.sleep(0.01)
    finally:
        if runtime.active is not None:
            runtime.execute_next(plant)
        (args.output / "shutdown.json").write_text(json.dumps(plant.stop()) + "\n")
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


if __name__ == "__main__":
    main()
