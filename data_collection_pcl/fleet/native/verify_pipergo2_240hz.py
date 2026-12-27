"""Run the standalone certified contact-clearing mission with Isaac Sim 5.1."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch

import numpy as np

from pipergo2_controller import (HZ, PORT, PiperGo2Controller, prepare_debris_and_tray_usd,
                                  prepare_pipergo2_usd)
from pipergo2_scene_geometry import CERT, load_certificate
from r1pro_scene_geometry import digest


class RuntimeAudit:
    """Watch USD attachments and distinguish simulation sync from authored transform changes."""
    def __init__(self, stage, ctrl, scope):
        from pxr import Sdf, Tf, Usd, UsdPhysics
        self.in_physics_step = False
        self.stats = ctrl.stats
        self.stats.update(runtime_joint_state_writes=0, runtime_object_velocity_writes=0, runtime_write_events=[])
        part_paths = {Sdf.Path(p) for p in ctrl.part_paths}
        robot_paths = {Sdf.Path(ctrl.native.prim_path), Sdf.Path(ctrl.native.prim_path).GetParentPath()}

        def record(path, field):
            events = self.stats["runtime_write_events"]
            if len(events) < 16:
                events.append(dict(path=str(path), field=field))

        def inspect_joint(prim):
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                    if any(path.HasPrefix(part) for path in rel.GetTargets() for part in part_paths):
                        if not self.stats["object_attachment_created"]:
                            record(prim.GetPath(), rel.GetName())
                        self.stats["object_attachment_created"] = True
                        break

        def changed(notice, sender):
            for path in notice.GetResyncedPaths():
                prim = sender.GetPrimAtPath(path.GetPrimPath())
                if prim:
                    for child in Usd.PrimRange(prim):
                        inspect_joint(child)
            for path in notice.GetChangedInfoOnlyPaths():
                field = path.name
                if field in ("physics:body0", "physics:body1"):
                    inspect_joint(sender.GetPrimAtPath(path.GetPrimPath()))
                elif not self.in_physics_step and field.startswith("xformOp"):
                    body = path.GetPrimPath()
                    if body in part_paths:
                        self.stats["runtime_object_pose_writes"] += 1
                        record(body, field)
                    if body in robot_paths:
                        self.stats["runtime_root_pose_writes"] += 1
                        record(body, field)

        for prim in stage.Traverse():
            inspect_joint(prim)
        self.callback = changed
        self.listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self.callback, stage)
        scope.callback(self.listener.Revoke)

        # Isaac's live setters ultimately call these tensor interfaces. Catch
        # writes even if USD mirroring is disabled or a target is immediately reset.
        def reject(key, name, paths):
            def blocked(*args, **kwargs):
                self.stats[key] += 1
                # A single tensor setter can address several bodies in view order.
                indices = kwargs.get("indices", args[1] if len(args) > 1 else None)
                targets = paths
                if len(paths) > 1 and indices is not None:
                    try:
                        targets = [paths[int(i)] for i in np.atleast_1d(indices)] or paths
                    except (IndexError, TypeError, ValueError, OverflowError):
                        # Even malformed calls must fail with the affected view identified.
                        targets = paths
                for path in targets:
                    record(path, name)
                raise RuntimeError(f"Forbidden PhysX state write: {key} {name} on {targets}")
            return blocked

        part_view_paths = getattr(ctrl.parts, "prim_paths", ctrl.part_paths)
        for view, paths, names in (
                (ctrl.view._physics_view, [ctrl.native.prim_path], {"set_root_transforms": "runtime_root_pose_writes",
                 "set_root_velocities": "runtime_root_velocity_writes", "set_dof_positions": "runtime_joint_state_writes",
                 "set_dof_velocities": "runtime_joint_state_writes"}),
                (ctrl.parts._physics_view, part_view_paths, {"set_transforms": "runtime_object_pose_writes",
                 "set_kinematic_targets": "runtime_object_pose_writes", "set_velocities": "runtime_object_velocity_writes"})):
            for name, key in names.items():
                scope.enter_context(patch.object(view, name, reject(key, name, paths)))

    def check(self):
        if self.stats["object_attachment_created"] or any(
                value for key, value in self.stats.items() if key.startswith("runtime_") and key.endswith("_writes")):
            raise RuntimeError("PiperGo2 runtime state-write or attachment gate failed: "
                               f"{self.stats['runtime_write_events']}")


def run(stage, cert, scale, report):
    from isaacsim.core.api import World
    from pxr import UsdGeom, UsdPhysics
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    world = World(physics_dt=1/HZ, rendering_dt=1/60, backend="numpy", device="cpu", stage_units_in_meters=1.)
    # Author local ground geometry so headless measurement is independent of an asset server.
    floor = UsdGeom.Plane.Define(stage, "/World/Floor")
    floor.CreateAxisAttr("Z")
    floor.CreateWidthAttr(30.)
    floor.CreateLengthAttr(30.)
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    report["arm_mass_scale"] = prepare_pipergo2_usd(stage, cert, arm_mass_scale=scale)
    prepare_debris_and_tray_usd(stage, cert)
    ctrl = PiperGo2Controller(world, stage, cert)
    report["parts"] = []
    report["total_physics_steps"] = 0
    scope = ExitStack()
    try:
        world.reset()
        ctrl.initialize_after_reset()
        initial_step = int(world.current_time_step_index)
        audit = RuntimeAudit(stage, ctrl, scope)
        report["gpu_dynamics_enabled"] = bool(world.get_physics_context().is_gpu_dynamics_enabled())
        report["spawn_part_xyz"] = [ctrl.part_state(i)[0][:3].tolist() for i in range(4)]
        if not np.allclose(report["spawn_part_xyz"], [p["initial_xyz"] for p in cert["scattered_parts"]], atol=.002):
            raise ValueError("Measured initial debris pose differs from its certificate")
        report["physics_dt_s"] = world.get_physics_dt()
        if not math.isclose(report["physics_dt_s"], 1/HZ, rel_tol=1e-6):
            raise ValueError("Unexpected physics timestep")
        last_phase = None

        def step_fn():
            nonlocal last_phase
            if last_phase != ctrl.phase:
                print(f"step {report['total_physics_steps']}  {ctrl.phase}  base {ctrl.position}", flush=True)
                last_phase = ctrl.phase
            ctrl.apply_control()
            audit.in_physics_step = True
            try:
                world.step(render=False)
            finally:
                audit.in_physics_step = False
            report["total_physics_steps"] += 1
            audit.check()

        ctrl.settle(step_fn)
        routes = cert["clearing_route"]
        for i, part in enumerate(cert["scattered_parts"]):
            if i in (0, 2):
                ctrl.phase = "approach" if i == 0 else "between_stances"
                ctrl.follow_route(routes[ctrl.phase], step_fn)
            result = ctrl.clear_part(i, part["drop_xy"], step_fn)
            report["parts"].append(result)
            print(json.dumps(result), flush=True)
            if not result["passed"]:
                raise RuntimeError(f"{part['name']} failed its physical placement gate")
            ctrl.fold_arm(step_fn)
        ctrl.phase = "return"
        ctrl.follow_route(routes["return"], step_fn)
        report["standby_error_xy_m"] = float(np.linalg.norm(ctrl.position[:2] - ctrl.standby[:2]))
        angle = ctrl.yaw - ctrl.standby[2]
        report["standby_error_yaw_rad"] = abs(math.atan2(math.sin(angle), math.cos(angle)))
        for i, row in enumerate(report["parts"]):
            final = ctrl.placement(i, cert["scattered_parts"][i]["drop_xy"])
            row["at_mission_end"] = final
            row["passed"] &= final["inside_recovery_tray"] and final["settled"] and final["drop_error_xy_m"] < .05
        report["physx_step_index_delta"] = int(world.current_time_step_index) - initial_step
        report["passed"] = (all(p["passed"] for p in report["parts"]) and
            report["standby_error_xy_m"] <= .07 and report["standby_error_yaw_rad"] <= .10 and
            len(report["parts"]) == 4 and ctrl.stats["min_up_dot"] > .65 and ctrl.stats["min_base_z_m"] > .16 and
            not report["gpu_dynamics_enabled"] and
            ctrl.stats["control_calls"] == report["total_physics_steps"] == report["physx_step_index_delta"])
    finally:
        scope.close()
        report.update(ctrl.stats)
        ctrl.contacts = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence/pipergo2_240hz_probe"))
    parser.add_argument("--arm-mass-scale", type=float, choices=(1., .35), default=1.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(schema="a42.pipergo2-240hz-probe.v1", passed=False, physics_hz=HZ,
                  arm_mass_scale=args.arm_mass_scale, total_physics_steps=0, parts=[])
    app = None
    try:
        cert = load_certificate()
        report.update(geometry_certificate_sha256=digest(CERT), asset_sha256=cert["asset_sha256"],
                      controller_sha256=digest(Path(__file__).with_name("pipergo2_controller.py")),
                      probe_sha256=digest(Path(__file__)))
        sdk = Path(os.environ.get("ISAAC_SIM_ROOT", "/home/user/isaacsim-5.1.0"))
        report["isaac_sim_version"] = (sdk / "VERSION").read_text().strip()
        if not report["isaac_sim_version"].startswith("5.1.0"):
            raise ValueError("The probe requires Isaac Sim 5.1.0")
        if str(PORT / "end_to_end/transport_working") not in sys.path:
            sys.path.append(str(PORT / "end_to_end/transport_working"))
        from isaacsim import SimulationApp
        with tempfile.TemporaryDirectory(prefix="pipergo2-kit-") as kit_dir:
            try:
                app = SimulationApp(dict(headless=True, renderer="", multi_gpu=False, limit_cpu_threads=4,
                    enable_crashreporter=False, fast_shutdown=False, extra_args=[
                        "--ext-folder", str(sdk / "extsDeprecated"), "--portable-root", kit_dir,
                        "--/app/settings/persistent=false"]),
                    experience=str(PORT / "end_to_end/transport_working/integrations/a42/native_physics_51.kit"))
                import omni.usd
                import torch
                from isaacsim.core.simulation_manager import SimulationManager
                torch.set_num_threads(1)
                SimulationManager.enable_fabric(False)
                run(omni.usd.get_context().get_stage(), cert, args.arm_mass_scale, report)
            finally:
                if app is not None:
                    app.close(wait_for_replicator=False)
    except Exception as exc:
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    output = args.output / "probe_report.json"
    with tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(output)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
