"""Run the bounded Franka BC/PPO experiment and publish reproducible files."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from ..config import Config, write_json
from .franka_env import ACTION_CENTER, ACTION_SCALE, CONTEXT_SIZE, HORIZON, FrankaWorkcell

EVAL_COUNT = 8
PPO_STEPS = 128


def rollout(env, seed, policy):
    observation, setup = env.reset(seed=seed)
    steps = []
    while True:
        action = policy(observation)
        following, reward, terminated, truncated, info = env.step(action)
        steps.append({
            "observation": observation, "action": env.previous_action.copy(), "next_observation": following,
            "reward": reward, "terminated": terminated, "truncated": truncated,
            "before_physics_step": setup["world_step"] if not steps else steps[-1]["physics_step"],
            "physics_step": info["world_step"], "tcp_xyz_m": info["tcp_xyz_m"],
            "object_xyz_m": info["object_xyz_m"], "bilateral_contact": info["contact"],
        })
        observation = following
        if terminated or truncated:
            return {
                "seed": seed, "pickup_xyz_m": setup["pickup_xyz_m"], "target_xyz_m": setup["target_xyz_m"],
                "success": info["success"], "released": info["released"], "metrics": info["verdict"],
            }, steps


def collect(env, directory, seed, count):
    successful = []
    steps = []
    attempts = []
    seeds = np.random.default_rng(np.random.SeedSequence([seed, 0])).choice(2**31, size=count * 4, replace=False)
    for scene_seed in seeds:
        episode, rows = rollout(env, int(scene_seed), lambda _: env.expert())
        attempts.append(episode)
        print("expert", len(attempts), episode["seed"], episode["success"],
              "placement_error_m", episode["metrics"]["final_error_m"], flush=True)
        if episode["success"]:
            successful.append({**episode, "start": len(steps), "length": len(rows)})
            steps.extend(rows)
            if len(successful) == count:
                break
    write_json(directory / "collection.json", {"accepted": len(successful), "attempts": attempts})
    if len(successful) != count:
        raise RuntimeError(f"Collected {len(successful)}/{count} successful physical demonstrations")
    arrays = {key: np.asarray([row[key] for row in steps]) for key in steps[0]}
    arrays["episode_offsets"] = np.asarray([row["start"] for row in successful] + [len(steps)])
    arrays["episode_seeds"] = np.asarray([row["seed"] for row in successful])
    arrays["pickup_xyz_m"] = np.asarray([row["pickup_xyz_m"] for row in successful])
    arrays["target_xyz_m"] = np.asarray([row["target_xyz_m"] for row in successful])
    np.savez_compressed(directory / "dataset.npz", **arrays)
    return arrays, successful, len(attempts)


def behavior_clone(model, data):
    # The observation contains one geometric context block per decision time.
    # Ridge regression estimates the continuous Cartesian action for each block.
    states = data["observation"][:, :CONTEXT_SIZE].astype(np.float64)
    targets = data["action"].astype(np.float64)
    regularizer = np.eye(CONTEXT_SIZE) * 1e-8
    weights = np.linalg.solve(states.T @ states + regularizer, states.T @ targets)
    layer = model.policy.action_net
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :CONTEXT_SIZE].copy_(torch.as_tensor(weights.T, dtype=layer.weight.dtype))
        layer.bias.zero_()
    return float(np.mean((states @ weights - targets) ** 2))


class TrainingLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episodes = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                self.episodes.append({"step": self.num_timesteps, "success": bool(info["success"]),
                                      "return": float(info["episode"]["r"]), "seed": info["seed"]})
        return True


def evaluate(env, model, seeds, label):
    cases = []
    for seed in seeds:
        episode, rows = rollout(env, seed, lambda obs: model.predict(obs, deterministic=True)[0])
        episode["replay"] = [
            {key: row[key] for key in ("physics_step", "tcp_xyz_m", "object_xyz_m", "bilateral_contact")}
            for row in rows
        ]
        episode["replay"] = [{**row, "action": step["action"].tolist()}
                             for row, step in zip(episode["replay"], rows, strict=True)]
        metrics = episode["metrics"]
        if not episode["success"]:
            episode["failure"] = (
                "insufficient_lift_or_contact"
                if metrics["measured_lift_m"] <= 0.035 or metrics["bilateral_contact_while_lifted_frames"] < 8
                else "release_or_final_placement"
            )
        cases.append(episode)
        print("eval", label, seed, episode["success"], metrics["final_error_m"], flush=True)
    successes = sum(case["success"] for case in cases)
    return {"successes": successes, "episodes": len(cases), "success_rate": successes / len(cases), "cases": cases}


def run(request, config, directory):
    args = request["arguments"]
    seed = args.get("seed", 20261121)
    count = args.get("demonstrations", 20)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    start = time.monotonic()
    env = FrankaWorkcell(Config.load(config), directory)
    try:
        data, accepted, attempts = collect(env, directory, seed, count)
        model = PPO(
            "MlpPolicy", env, seed=seed, device="cpu", n_steps=32, batch_size=16, n_epochs=4,
            learning_rate=0.00004, gamma=0.98, target_kl=0.02,
            policy_kwargs={"net_arch": {"pi": [], "vf": [64, 64]}, "log_std_init": -4.5},
        )
        mse = behavior_clone(model, data)
        model.save(directory / "bc.zip")
        history = TrainingLog()
        env.reset(seed=int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]))
        model.learn(total_timesteps=PPO_STEPS, callback=history)
        model.save(directory / "ppo.zip")
        ppo_metrics = {key: float(value) for key, value in model.logger.name_to_value.items()
                       if key.startswith("train/") and np.isscalar(value) and np.isfinite(value)}
        eval_seeds = [int(s) for s in np.random.SeedSequence([seed, 2]).generate_state(EVAL_COUNT)]
        env.held_out = True
        ppo = evaluate(env, model, eval_seeds, "PPO")
        bc = evaluate(env, PPO.load(directory / "bc.zip", device="cpu"), eval_seeds, "BC")
        for bc_case, ppo_case in zip(bc["cases"], ppo["cases"], strict=True):
            np.testing.assert_allclose(bc_case["pickup_xyz_m"], ppo_case["pickup_xyz_m"], atol=0.001, rtol=0)
            np.testing.assert_array_equal(bc_case["target_xyz_m"], ppo_case["target_xyz_m"])
        report = {
            "instruction": args["instruction"], "seed": seed, "scene": "parametric_factory_workcell",
            "observation": "simulator_state_including_measured_object_and_goal_positions",
            "action": {"xyz_center_m": ACTION_CENTER.tolist(), "xyz_scale_m": ACTION_SCALE.tolist(),
                       "fields": ["normalized_world_x", "normalized_world_y", "normalized_world_z", "gripper", "hold"],
                       "positive_gripper": "open", "positive_hold": "hold_current_joint_targets",
                       "control_period_s": 2.15, "physics_hz": 120, "decisions_per_episode": HORIZON},
            "dataset": {"file": "dataset.npz", "accepted": count, "attempts": attempts, "transitions": len(data["action"]),
                        "episodes": accepted, "observation_context_columns": CONTEXT_SIZE,
                        "post_context_order": ["arm_joint_positions_7", "joint_velocities_9", "finger_positions_2",
                                               "tcp_xyz_3", "object_xyz_3", "bilateral_contact", "max_lift", "decision_fraction"]},
            "bc": {"checkpoint": "bc.zip", "training_mse": mse, "evaluation": bc},
            "ppo": {"checkpoint": "ppo.zip", "initialization": "bc_warm_start",
                    "interaction_steps": model.num_timesteps, "training_metrics": ppo_metrics,
                    "training_episodes": history.episodes, "evaluation": ppo},
            "evaluation": {"seeds": eval_seeds, "training_pickup_x_m": [0.293, 0.313],
                           "heldout_pickup_x_m": [0.315, 0.330], "policy_controls_every_waypoint": True,
                           "success_rule": "bilateral contact during lift, lift height, target error, release and settled object",
                           "physical_grasp": True},
            "wall_time_seconds": round(time.monotonic() - start, 2),
        }
        write_json(directory / "evaluation.json", report)
        summary = {"demonstrations": count, "attempts": attempts, "transitions": len(data["action"]),
                   "bc_successes": bc["successes"], "ppo_successes": ppo["successes"],
                   "evaluation_episodes": EVAL_COUNT, "ppo_steps": model.num_timesteps}
        # Kit may terminate the interpreter while releasing the framework.
        # Publish the complete worker result before entering that shutdown.
        write_json(directory / "result.json", summary)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    run(request, args.config, args.request.parent)


if __name__ == "__main__":
    main()
