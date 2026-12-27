"""Reproducible CPU view checks with the certified scene. No rendering or VLM inference."""
import json
import math

import numpy as np
from pxr import UsdGeom
from scipy.spatial.transform import Rotation

import central_perception as vision
import pipergo2_central_geometry as geo
from pipergo2_central_geometry import g, r1


ROOTS = {"aliengo": "/World/T1NativeNavigation/aliengo", "r1pro": "/World/R1Pro",
         "t1_quanta_assembly": "/World/T1QuantaAssembly/base_link",
         "zm_cart": "/World/T1NativeNavigation/zm_robot", "pipergo2": "/World/PiperGo2"}


def check():
    cert = geo.load_certificate()
    manifest = cert["incident_manifest"]
    stage, _ = geo._authored_scene(manifest)
    beams = [geo._initial_beam(geo._beam_hull(stage, p), p) for p in manifest["parts"]]
    points = {}
    for part in manifest["parts"]:
        mesh = UsdGeom.Mesh.Get(stage, geo.DEBRIS_ROOT + "/" + part["name"] + "/mesh")
        world = np.asarray(mesh.ComputeLocalToWorldTransform(0)).T
        points[part["name"]] = np.asarray(mesh.GetPointsAttr().Get(), float) @ world[:3, :3].T + world[:3, 3]

    _, factory, parked, poses = geo._scene()
    groups = {"aliengo": {"e2e_logistics:aliengo"}, "t1_quanta_assembly": {"e2e_logistics:quanta_assembly"},
              "zm_cart": g.LOAD | {"e2e_logistics:zm_robot", "owned_cart_display"}}
    bodies = {key: parked.subset(lambda m: m.kind in kinds) for key, kinds in groups.items()}
    cart = bodies["zm_cart"]
    rigid = cart.m.copy()
    rigid[:, :3, :3] = Rotation.from_matrix(rigid[:, :3, :3]).as_matrix()
    bodies["zm_cart"] = g.Group(cart.meshes, rigid)
    bodies["pipergo2"] = geo.PiperKinematics().templates()[0].moved(g.se2(*geo.STANDBY))
    r1_body = r1.robot_template()
    bodies["r1pro"] = g.Group(r1_body.meshes, [poses[m.path] for m in r1_body.meshes])
    other = parked.subset(lambda m: not any(m.kind in kinds for kinds in groups.values()))
    outer = geo._lanes(bodies["t1_quanta_assembly"])[1]
    env = g.combine(factory, outer, other, *geo._basket_envelopes().values())
    report = dict(method="measured step 240 link transforms, rigid approach, USD vertex projection and FCL sight rays",
                  rendered=False, passed=False, discovery={})
    for actor, routes in cert["central_patrollers"].items():
        plan = routes["discovery"]
        camera = vision.onboard_camera(actor)
        link = poses[ROOTS[actor] + "/" + camera["link"]]
        home_inverse = np.linalg.inv(g.se2(*routes["home"]))
        fixed = g.combine(env, *(body for k, body in bodies.items() if k != actor))
        scans = report["discovery"][actor] = []
        for n in plan["inspection_indices"]:
            target = plan["waypoints"][n]
            align = g.se2(*target) @ home_inverse
            world = g.combine(fixed, bodies[actor].moved(align), *beams)
            boxes = np.stack([world.lo, world.hi], axis=1)
            sight = {}
            for i, (name, vertices) in enumerate(points.items()):
                def occluded(eye, end):
                    return vision.sight_blocker(eye, end, boxes, world.at,
                        ignore=(len(world.meshes)-len(beams)+i,)) is not None
                sample = vision.project_beam(camera, align @ link, vertices, occluded)
                if sample:
                    sight[name] = dict(vertices_inside=sample["vertices_inside"], total=len(vertices),
                                       visible_vertex=sample["visible_vertex"], depth_m=sample["depth_m"])
            scans.append(dict(target=target, camera_pose_world=(align @ link @ camera["camera_to_link"]).tolist(),
                              visible=sight))
        if {name for scan in scans for name in scan["visible"]} != set(points):
            raise RuntimeError(f"Incomplete discovery coverage for {actor}")
        if actor == "zm_cart":
            # Test the proposed deep stop separately from the certified route.
            robot = bodies[actor].moved(home_inverse)
            yaw = math.pi / 2
            path = [[g.X, .05, yaw], [g.X, .05, -yaw]]
            report["cart_deep_stop_trial"] = dict(
                stop=g.simple_pair(robot.moved(g.se2(*path[0])), beams[0], .200),
                loaded_pivot=geo._sweep(robot, path, g.combine(fixed, *beams), .080))
    report["passed"] = True
    return report


if __name__ == "__main__":
    output = geo.EVIDENCE / "central_patrol_views.json"
    output.write_text(json.dumps(check(), ensure_ascii=False, indent=2) + "\n")
    print(output)
