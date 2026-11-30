"""Shared-stage Quanta and R1Pro control stepped by one Isaac owner."""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import behavior_scene
from .config import digest, write_json
from .quanta_scene import QuantaSceneBackend
from .r1pro_backend import R1ProBackend, configure_omnigibson_provenance
from .r1pro_scene import R1SceneBackend
from .scene_recording import NativeSceneRecorder
from .team_geometry import Workcell
from .team_schedule import PhysicsSchedule, compile_plan

PHYSICS_HZ = 240
R1_TICKS = 8


class SharedR1(R1SceneBackend):
    schedule = None
    phase = None
    gpu_dynamics = False

    def configure_environment(self, config):
        config["env"]["physics_frequency"] = PHYSICS_HZ
        if self.gpu_dynamics:
            from omnigibson.macros import gm

            # The linked R1Pro factory defaults to rigid-only simulation.
            gm.USE_GPU_DYNAMICS = True
            config["env"]["device"] = "cuda:0"
        config["robots"][0].update(position=[*self.spawn, 0.], grasping_mode="physical")
        config["objects"] = []
        config["scene"]["floor_plane_visible"] = False

    def step(self, action, *args, **kwargs):
        if self.schedule is None:
            return super().step(action, *args, **kwargs)
        self.robot.apply_action(action)
        self.schedule.advance(R1_TICKS)
        self.steps += 1


@contextmanager
def numpy_backend(manager):
    old = manager.get_backend()
    manager.set_backend("numpy")
    try:
        yield
    finally:
        manager.set_backend(old)


class PhysicsViewAdapter:
    """Keep host controller arrays while the shared PhysX solver uses CUDA."""

    host_setters = {
        "set_dof_stiffnesses", "set_dof_dampings", "set_dof_limits", "set_dof_max_forces",
        "set_dof_max_velocities", "set_masses", "set_coms", "set_inertias",
    }

    def __init__(self, view, device, torch, *, numpy=False):
        self.view, self.device, self.torch, self.numpy = view, device, torch, numpy

    def __getattr__(self, name):
        method = getattr(self.view, name)
        if not callable(method):
            return method

        def call(*args, **kwargs):
            device = "cpu" if name in self.host_setters else self.device

            def convert(value):
                if isinstance(value, (np.ndarray, self.torch.Tensor)):
                    return self.torch.as_tensor(value, device=device)
                return value

            result = method(*(convert(value) for value in args), **{key: convert(value) for key, value in kwargs.items()})
            if name.startswith("create_"):
                return PhysicsViewAdapter(result, self.device, self.torch, numpy=self.numpy)
            if isinstance(result, self.torch.Tensor):
                host = result.cpu()
                return host.numpy() if self.numpy else host
            return result

        return call


def host_r1_controllers(og):
    """Keep the linked OmniGibson R1Pro controller input and output on the host."""
    import omni.physics.tensors as tensors
    import torch
    from isaacsim.core.simulation_manager import SimulationManager as Manager
    from omnigibson.utils.usd_utils import BatchControlViewAPIImpl, RigidContactAPI, cb

    create_view, launch = tensors.create_simulation_view, og.launch

    def launch_with_host_controllers(*args, **kwargs):
        result = launch(*args, **kwargs)
        Manager.get_physics_sim_device = classmethod(lambda cls: "cpu")
        return result

    def host_view(frontend, *args, **kwargs):
        view = create_view(frontend, *args, **kwargs)
        if frontend == "torch" and view.device_ordinal >= 0:
            return PhysicsViewAdapter(view, f"cuda:{view.device_ordinal}", torch)
        return view

    def flush_control(batch):
        for key, setter in (("dof_position_targets", "set_dof_position_targets"),
                            ("dof_velocity_targets", "set_dof_velocity_targets"),
                            ("dof_actuation_forces", "set_dof_actuation_forces")):
            if key in batch._write_idx_cache:
                rows = cb.int_array(sorted(batch._write_idx_cache[key]))
                getattr(batch._view, setter)(cb.to_torch(batch._read_cache[key]), cb.to_torch(rows))

    og.launch = launch_with_host_controllers
    tensors.create_simulation_view = host_view
    BatchControlViewAPIImpl.flush_control = flush_control
    # Shared skills can read their own actor pairs from PhysX. OmniGibson's
    # optional whole-scene contact cache is incompatible with this solver mode.
    RigidContactAPI.add_contacts_from_physics_step = lambda: None


def numpy_prims(gpu_dynamics):
    """Expose NumPy arrays to the existing rigid controllers on the shared clock."""
    import isaacsim.core.prims as prims
    import omni.physics.tensors
    from isaacsim.core.simulation_manager import SimulationManager as Manager

    class NumpyView:
        def __init__(self, *args, **kwargs):
            with numpy_backend(Manager):
                super().__init__(*args, **kwargs)

        def _on_physics_ready(self, event):
            if gpu_dynamics:
                import torch

                gpu_view = omni.physics.tensors.create_simulation_view("torch")
                view = PhysicsViewAdapter(gpu_view, f"cuda:{gpu_view.device_ordinal}", torch, numpy=True)
            else:
                view = omni.physics.tensors.create_simulation_view("numpy")
            view.set_subspace_roots("/")
            previous = Manager._physics_sim_view
            try:
                Manager._physics_sim_view = view
                with numpy_backend(Manager):
                    super()._on_physics_ready(event)
                self._team_numpy_view = view
            finally:
                Manager._physics_sim_view = previous

    class Articulation(NumpyView, prims.Articulation):
        pass

    class Rigid(NumpyView, prims.RigidPrim):
        def get_world_pose(self):
            return tuple(value[0] for value in self.get_world_poses())

        def get_linear_velocity(self):
            return self.get_linear_velocities()[0]

    return Articulation, Rigid


class TeamScene:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.initialized = False
        self.gpu_dynamics = False
        self.scene_id = None
        self.floor_contact = "authored"
        self.r1 = self.quanta = self.motion = None
        self.franka = None
        self.og = None
        self.empty_environment = None
        self.trace = self.checkpoint = None
        self.video_recorder = self.video_error = None
        self.tick_count = 0
        self.motion_overlap_steps = 0
        self.r1_moving_during_quanta_steps = 0
        self.previous_xy = None
        self.minimum_distance = None

    def measure(self):
        state = {"scene_loaded": self.initialized, "scene_id": self.scene_id,
                 "world_step": self.tick_count, "physics_hz": PHYSICS_HZ}
        if self.initialized:
            state["robots"] = {model: robot.measure() for model, robot in
                               (("quanta", self.quanta), ("r1pro", self.r1), ("franka", self.franka))
                               if robot is not None}
        return state

    @property
    def contact_stage(self):
        return self.og.sim.stage if self.gpu_dynamics else None

    def load_robots(self, stage, positions, gpu_dynamics):
        import isaacsim.core.prims as prims
        from provenance import TraceRecorder
        from pxr import UsdPhysics

        if sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()) != 1:
            raise RuntimeError("Team execution requires exactly one physics scene")
        articulation, self.rigid_type = numpy_prims(gpu_dynamics)
        if self.franka is not None:
            from isaacsim.core.simulation_manager import SimulationManager

            with numpy_backend(SimulationManager):
                self.franka.mount(stage, self.motion.cell.franka, articulation)
        if self.quanta is None:
            return
        source = self.config.candidate / "scripts/candidate_quanta_atomic.py"
        spec = importlib.util.spec_from_file_location("pcl_team_quanta", source)
        controller = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(controller)

        class ForwardOnlyQuanta(controller.QuantaAtomic):
            station_turn_speed = None

            def _velocity(self, linear, angular):
                # The differential base turns to lateral legs. Even the
                # linked straight controller's overshoot correction may not back up.
                if linear < 0.:
                    self.evidence["reverse_commands_blocked"] = self.evidence.get("reverse_commands_blocked", 0) + 1
                if self.station_turn_speed is not None:
                    angular = float(np.clip(angular, -self.station_turn_speed, self.station_turn_speed))
                super()._velocity(max(0., linear), angular)

        self.quanta.world = SimpleNamespace(stage=stage, get_physics_dt=self.og.sim.get_physics_dt,
                                           current_time_step_index=0,
                                           scene=SimpleNamespace(add=lambda body: body))
        self.quanta.scene_id = self.scene_id
        self.quanta._step = self.quanta_step
        # The linked controller imports the SDK view inside its constructor.
        original = prims.Articulation
        try:
            prims.Articulation = articulation
            self.quanta.q = ForwardOnlyQuanta(
                self.quanta.world, self.quanta.report, self.config.project, str(self.config.source_root),
                step_fn=self.quanta_step, position=[*positions["quanta"], .015],
                prim_path="/World/PCLTeam/Quanta", instance_name="pcl_team_quanta",
                asset_override=str(self.config.candidate / "assets/quanta_ex001_candidate.usdc"),
                use_authored_supports=True, trace=TraceRecorder(self.output / "quanta_calls.jsonl"),
            )
        finally:
            prims.Articulation = original

    def quanta_step(self, count=1, *, steps=None, render=False):
        self.schedule.advance(int(count if steps is None else steps))

    def sample(self):
        state = self.measure()
        state["parts_xyz_m"] = {key: body.get_world_pose()[0].tolist() for key, body in self.motion.parts.items()}
        state["drawer_opening_m"] = {key: self.motion.slide(key) for key in self.motion.drawers}
        self.trace.write(json.dumps(state, allow_nan=False) + "\n")
        if self.checkpoint is not None:
            self.checkpoint(state)

    def start_video_recording(self):
        try:
            backend = SimpleNamespace(path="/World", measure=self.measure)
            self.video_recorder = NativeSceneRecorder(backend, "team", self.output)
            self.video_recorder.begin({"invocation_id": "team_motion"})
            self.sample_video()
        except Exception as exc:
            self.video_error = f"{type(exc).__name__}: {exc}"

    def sample_video(self, *, finish=False):
        recorder = self.video_recorder
        if recorder is None or (self.video_error and not finish):
            return
        if not finish and self.tick_count % recorder.sample_interval:
            return
        try:
            state = {"world_step": self.tick_count}
            if finish:
                recorder.finish(state)
            else:
                recorder.sample(state)
        except Exception as exc:
            self.video_error = f"{type(exc).__name__}: {exc}"

    def finish_video_recording(self, receipt):
        self.sample_video(finish=True)
        if self.video_error:
            receipt["video_recording_error"] = self.video_error
        elif self.video_recorder is not None:
            receipt["video_recording"] = {
                "scene": "native_scene/scene.usdc",
                "metadata": "native_scene/scene.json",
                "trace": "native_scene/team_motion.jsonl",
                "samples": self.video_recorder.count,
            }

    def tick(self, *, guard=True):
        q_task = self.motion.quanta_action
        r_evidence = self.r1.evidence if self.r1 is not None else None
        if q_task is not None:
            q_task.evidence.start_tick()
        if r_evidence is not None:
            r_evidence.start_tick()
        if self.quanta is not None:
            self.quanta.q.control_tick()
        self.og.sim.step_physics()
        self.tick_count += 1
        if self.quanta is not None:
            self.quanta.world.current_time_step_index = self.tick_count
            self.quanta.q.sync_payload()
        if q_task is not None:
            q_task.after_tick()
        if r_evidence is not None:
            r_evidence.observe(self.r1.phase)
        if self.quanta is not None and self.r1 is not None and self.tick_count % R1_TICKS == 0:
            q = self.quanta.q.measure()["position"][:2]
            r = np.asarray(self.r1.robot.get_position_orientation()[0])[:2]
            xy = np.array([q, r])
            distance = float(np.linalg.norm(q - r))
            self.minimum_distance = distance if self.minimum_distance is None else min(distance, self.minimum_distance)
            if guard and distance < .84:
                raise RuntimeError(f"Robots entered the shared clearance band ({distance:.3f} m)")
            if self.previous_xy is not None:
                moving = np.linalg.norm(xy - self.previous_xy, axis=1) > .001
                if moving.all():
                    self.motion_overlap_steps += R1_TICKS
                if q_task is not None and moving[1]:
                    self.r1_moving_during_quanta_steps += R1_TICKS
            self.previous_xy = xy
        if self.tick_count % 48 == 0 and self.trace is not None:
            self.sample()
        if self.video_recorder is not None:
            self.sample_video()

    def stop(self):
        if not self.initialized:
            return self.r1.stop() if self.r1 is not None else {"stopped": True}
        if self.quanta is not None:
            self.quanta.q._velocity(0., 0.)
        if self.r1 is not None:
            self.r1.robot.apply_action(self.r1.base.action("stop"))
        stable = 0
        for _ in range(480):
            self.tick(guard=False)
            if self.tick_count % R1_TICKS:
                continue
            state = self.measure()
            limits = {
                "quanta": {"linear_speed_m_s": .010, "angular_speed_rad_s": .020, "ik_max_velocity_mixed": .06},
                "r1pro": {"linear_speed_m_s": .025, "angular_speed_rad_s": .04, "max_arm_joint_speed_rad_s": .08},
                "franka": {"max_joint_speed_rad_s": .06},
            }
            stopped = all(robot[field] < limit for model, robot in state["robots"].items()
                          for field, limit in limits[model].items())
            stable = stable + 1 if stopped else 0
            if stable >= 6:
                return {"stopped": True, "measured_state": state}
        return {"stopped": False, "measured_state": self.measure()}

    def execute(self, request, checkpoint):
        from .team_motion import TeamMotion

        sys.path.insert(0, str(self.config.project))
        behavior = request.get("behavior")
        gpu_dynamics = any(step["action"].endswith(".push_rope") for step in request["steps"])
        self.gpu_dynamics = gpu_dynamics
        if behavior or gpu_dynamics:
            from omnigibson.macros import gm

            gm.ENABLE_OBJECT_STATES = False
            gm.ENABLE_TRANSITION_RULES = False
        self.og = SharedR1.launch_kit(gpu_dynamics=gpu_dynamics)
        from pxr import Usd

        source, sha = Path(request["source"]), request["scene_sha256"]
        authored = Usd.Stage.Open(str(source))
        approved = request["approved"]
        cell = Workcell(authored, request["layout"], approved["quanta"], approved["r1pro"], approved.get("franka"))
        plan = compile_plan(request["steps"], cell.describe)
        positions = {role: np.asarray(point) for role, point in request["spawn_xy_m"].items()}
        self.scene_id = request["scene_id"]
        self.floor_contact = request.get("floor_contact", "authored")
        if "r1pro" in positions:
            if gpu_dynamics:
                host_r1_controllers(self.og)
            self.r1 = SharedR1(self.config, self.output, "r1pro")
            self.r1.gpu_dynamics = gpu_dynamics
            self.r1.initialize()
            self.r1.spawn = positions["r1pro"].tolist()
        if "quanta" in positions:
            self.quanta = QuantaSceneBackend(self.config, self.output)
            if self.floor_contact == "level_plane":
                self.quanta.drawer_tcp_max_steps = 4800
        self.schedule = PhysicsSchedule(self.tick)
        if "franka" in positions:
            from .team_franka import SharedFranka

            self.franka = SharedFranka(self)
        self.motion = TeamMotion(self, cell)
        report = {"passed": False, "scene_id": self.scene_id, "scene_sha256": sha,
                  "same_isaac_world": True, "physics_hz": PHYSICS_HZ}
        try:
            if self.r1 is None:
                report["omnigibson_git_head"] = configure_omnigibson_provenance(self.config.source_root)
                self.empty_environment = self.og.Environment(configs={
                    "env": {"action_frequency": 30, "physics_frequency": PHYSICS_HZ,
                            "device": "cuda:0" if gpu_dynamics else "cpu"},
                    "scene": {"type": "Scene", "use_floor_plane": True, "floor_plane_visible": False},
                    "robots": [], "objects": [],
                })
            else:
                R1ProBackend.initialize(self.r1)
                self.r1.scene_id = self.scene_id
            sim = self.og.sim
            sim.stop()
            with sim.editing_usd():
                self.load_robots(sim.stage, positions, gpu_dynamics)
                report["floor_collision"] = self.motion.bind(sim.stage, source, plan)
            behavior_objects = behavior_scene.mount(sim, cell, behavior["objects"]) if behavior else {}
            if behavior_objects:
                report["behavior_objects"] = {
                    name: {"category": obj.category, "model": obj.model, "prim_path": obj.prim_path,
                           "asset_id": cell.entities[name]["asset_id"], "loader": "OmniGibson DatasetObject"}
                    for name, obj in behavior_objects.items()
                }
            camera = request["layout"].get("camera") if behavior_objects else None
            if camera:
                try:
                    behavior_scene.prepare_preview(sim, camera)
                except Exception as exc:
                    report["native_preview_errors"] = {"setup": f"{type(exc).__name__}: {exc}"}
                    camera = None
            sim.play()
            sim.step_physics()
            if self.quanta is not None:
                self.quanta.q.robot.initialize()
                self.quanta.q.robot.post_reset()
                self.quanta.q.initialize()
                self.quanta.initialized = True
            if self.franka is not None:
                self.franka.initialize_shared()
            self.motion.initialize()
            self.initialized = True
            for _ in range(480):
                self.tick()
            if camera:
                self.capture_behavior(sim, "before", report)
            elif not behavior_objects and self.config.record_native_video:
                self.start_video_recording()
            self.trace = (self.output / "team_physics.jsonl").open("x", encoding="utf-8")
            self.checkpoint = checkpoint
            if self.r1 is not None:
                self.r1.schedule = self.schedule
            self.sample()
            self.schedule.run(plan, self.motion.execute, limit=140000)
            for name, obj in behavior_objects.items():
                report["behavior_objects"][name].update(
                    position_m=obj.get_position_orientation()[0].tolist(),
                    speed_m_s=obj.get_linear_velocity().norm().item(),
                )
            if camera:
                self.capture_behavior(sim, "after", report)
            if digest(source) != sha:
                raise RuntimeError("Validated scene changed during the team action")
            report["passed"] = True
            return report
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["traceback"] = traceback.format_exc()
            raise
        finally:
            self.checkpoint = None
            if self.r1 is not None:
                self.r1.schedule = None
            self.motion.clear_subscriptions()
            if self.trace is not None:
                self.sample()
                self.trace.close()
                self.trace = None
                report["recording_sha256"] = digest(self.output / "team_physics.jsonl")
            report.update(step_results=self.schedule.results, failed_step_results=self.schedule.failed_results,
                          events=self.schedule.events,
                          same_tick_moving_s=self.motion_overlap_steps / PHYSICS_HZ,
                          r1_moving_during_quanta_operation_s=self.r1_moving_during_quanta_steps / PHYSICS_HZ,
                          minimum_robot_separation_m=self.minimum_distance)
            if getattr(self.quanta, "q", None) is not None:
                report["quanta_reverse_commands_blocked"] = self.quanta.q.evidence.get("reverse_commands_blocked", 0)
            write_json(self.output / "team_result.json", report)

    def capture_behavior(self, sim, phase, report):
        name = f"behavior_{phase}.png"
        try:
            behavior_scene.capture(sim, self.output / name)
        except Exception as exc:
            report.setdefault("native_preview_errors", {})[phase] = f"{type(exc).__name__}: {exc}"
        else:
            report.setdefault("native_previews", {})[phase] = name

    def close(self):
        if self.r1 is not None and hasattr(self.r1, "og"):
            self.r1.close()
        elif self.og is not None and self.og.app is not None:
            self.og.shutdown()
