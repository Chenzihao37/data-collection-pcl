"""FCL screen of the R1Pro USD against measured A42 meshes and occupied corridors.

Run with bash src/screen_post_geometry.sh --r1pro. Lengths are world metres.
The rigid transit certificate covers the tucked posture. Articulated reach is
checked against live link poses during execution.
"""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = Path('/home/user/work/og51_datasets/omnigibson-robot-assets/models/r1pro/usd/r1pro.usda')
CONFIG = ASSET.parent.parent / 'r1pro.yaml'
CERT = ROOT / 'evidence/r1pro_geometry_certificate.json'
RECORDING = ROOT / 'evidence/G4_full_03_ref'
BASE_Z = .008


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link_hulls(stage, root):
    """Conservative collision and visual hull in each native link's local frame."""
    import itertools
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull
    cache = UsdGeom.XformCache()
    result = {}
    for body in root.GetChildren():
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        rest = np.asarray(cache.GetLocalToWorldTransform(body)).T.copy()
        vertices = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            m = np.linalg.inv(rest) @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
            pts = pts @ m[:3,:3].T + m[:3,3]
            if prim.GetAttribute('physics:approximation').Get() == 'boundingSphere':
                lo, hi = pts.min(0), pts.max(0)
                centre = (hi + lo)/2
                radius = np.linalg.norm(pts-centre,axis=1).max()
                pts = np.array(list(itertools.product(*zip(centre-radius, centre+radius))))
            vertices.append(pts)
        if vertices:
            pts = np.vstack(vertices)
            hull = ConvexHull(pts)
            ids, faces = np.unique(hull.simplices, return_inverse=True)
            result[body.GetName()] = (pts[ids], faces.reshape(-1,3), rest)
    if not all(s+'_gripper_finger_link1' in result for s in ('left','right')):
        raise ValueError('R1Pro collision geometry is incomplete')
    return result


def robot_template():
    from pxr import Usd
    import screen_single_robot_noreverse as g
    stage = Usd.Stage.Open(str(ASSET))
    meshes, poses = [], []
    for name, (points, triangles, rest) in link_hulls(stage, stage.GetDefaultPrim()).items():
        if 'gripper_finger_link' in name:
            # Enclose every finger extension up to 50 mm in either local Y direction.
            from scipy.spatial import ConvexHull
            points = np.vstack([points+[0,.05,0], points-[0,.05,0]])
            triangles = ConvexHull(points).simplices
        meshes.append(g.Mesh(dict(prim='/World/R1Pro/'+name, body=name, group='r1pro',
                                  points=points, triangles=triangles, body_rest=rest)))
        poses.append(rest)
    return g.Group(meshes, poses)


def obstacles():
    import screen_single_robot_noreverse as g
    from layout import PATROLS
    meshes, provenance = g.load_scene()
    manifest = g.read(RECORDING/'recording_manifest.json')
    # At 23616 both logistics robots still occupy the dock and the assembly alcove.
    with (RECORDING/manifest['frames']['file']).open('rb') as stream:
        for i, line in enumerate(stream):
            if manifest['first_physics_step']+i*manifest['capture_stride'] >= 23613:
                frame = json.loads(line)
                break
    if frame['tray_owner'] != 'zmrobo' or frame['physics_step'] != 23616:
        raise ValueError('Expected the G4 docked raw-tray frame')
    poses = g.frame_poses(frame)
    gate = g.read(g.CERT)
    params = gate['certified_parameters']
    stationary = [m for m in meshes if not m.kind.startswith('e2e_logistics:')
                  and m.kind not in g.LOAD | {'owned_cart_display'}]
    static = g.measured(g.partition_static(stationary), poses, stationary=True)
    # G4 has a different initial layout than the old geometry export. Always
    # place moving links, the deck and the payload at their measured G4 poses.
    moving = [m for m in meshes if m not in stationary]
    bodies = g.measured(moving, poses)
    xy = params['pickup_xy_yaw'][:2]
    start = params['assembly_initial_xy_yaw'][:2]
    waypoint = [xy[0],start[1]]
    dog = gate['layout']['dog_route_xy']
    dog_route = [g.lane_sweep(a,b,.76,'Aliengo/patrol',1.65) for a,b in zip(dog,dog[1:])]
    patrols = [g.lane_sweep([p['x'],min(p['ends_y'])],[p['x'],max(p['ends_y'])],.75,k,1.65)
               for k,p in PATROLS.items()]
    assembly = bodies.subset(lambda m: m.kind=='e2e_logistics:quanta_assembly')
    # Use the larger of the tucked and raised hand radial envelopes.
    radius = max(.75, float(np.linalg.norm(np.maximum(abs(assembly.lo[:,:2]-start),
                                                     abs(assembly.hi[:,:2]-start)),axis=1).max()))+.02
    approach = [g.lane_sweep(a,b,radius,'T1QuantaAssembly/approach',2.2)
                for a,b in ((start,waypoint),(waypoint,xy))]
    cart = g.lane_sweep(params['cart_start_xy'],params['cart_dock_xy'],g.RADIUS+g.TRACK,'zm_robot/inbound',g.H_HI)
    operating = g.combine(static, bodies, *patrols)
    return operating, g.combine(*approach,*dog_route,cart), provenance


def screen():
    import screen_single_robot_noreverse as g
    lift = np.eye(4)
    lift[2,3] = BASE_Z
    template = robot_template().moved(lift)
    world, corridors, provenance = obstacles()
    all_obstacles = g.combine(world,corridors)
    pickup = np.array([1.48,-.30])
    # Test the preferred east bay first, then alternatives north of the dog route.
    bays = [(2.63,-.30), *[(x,y) for x in (2.62,2.72,2.82,2.52)
                            for y in (-2.27,-2.35,-2.18,-2.42,.15,.55)],
            *[(x,y) for x in (.26,.16,.06,-.14,-.34,.36) for y in (-.45,-.75,-1.,-1.4,-1.8,-2.1)]]
    trials = []
    for x,y in bays:
        east = x > pickup[0]
        standby = [x,y,math.pi if east else 0.]
        if math.dist(standby[:2], pickup) >= math.dist((-.22,1.48),pickup):
            continue
        clear = g.simple_pair(template.moved(g.se2(*standby)), all_obstacles, .08)
        trials.append(dict(standby=standby, min_mm=clear['min_mm'], pair=clear['pair']))
        if not clear['passed']:
            continue
        for offset in (.91,.96,1.01,1.06):
            attempt = [1.48+(offset if east else -offset),-1.25,standby[2]]
            path = g.route_samples([standby,attempt])
            transit = g.route_minimum(template,path,world,.06,refine=True)
            if transit['rigid_continuous_lower_bound_mm'] < 60:
                continue
            corridor = g.simple_pair(template.moved(g.se2(*standby)),corridors,.08)
            return dict(passed=True, r1pro_standby_xy_yaw=standby,r1pro_attempt_xy_yaw=attempt,
                        base_z_m=BASE_Z, lowest_tucked_geometry_z_m=float(template.lo[:,2].min()),
                        distance_to_pickup_m=math.dist(standby[:2],pickup),standby=clear,transit=transit,
                        corridor_clearance_m=corridor['min_mm']/1000, trials=trials,
                        geometry_inputs_sha256=provenance['sha256'])
    return dict(passed=False,trials=trials)


def screen_opening_patrols(standby):
    """Sweep each loaded or parked opening configuration against the complete G4 opening snapshot."""
    import screen_single_robot_noreverse as g
    from layout import PATROLS
    ready = g.read(RECORDING / 'scene_geometry_ready.json')
    scene = RECORDING / 'scene_geometry.json'
    if not ready['complete_factory_environment'] or digest(scene) != ready['sha256']:
        raise ValueError('Unverified opening scene geometry')
    rows = g.load_geometry(scene)['visible_meshes']
    if len(rows) != ready['meshes']:
        raise ValueError('Incomplete opening mesh inventory')
    with (RECORDING / 'physics_frames.jsonl').open('rb') as stream:
        for line in stream:
            frame = json.loads(line)
            if frame['physics_step'] >= 240:
                break
    if frame['physics_step'] != 240 or frame['tray_owner'] != 'zmrobo':
        raise ValueError('Missing initial cart-loaded opening pose')
    poses = g.frame_poses(frame)
    meshes = [g.Mesh(row) for row in rows]
    world = g.measured(meshes, poses, stationary=True)
    boxes = np.stack([world.lo, world.hi], axis=1)
    ground = g.floor_decal_indices(rows, boxes) | g.floor_sheet_indices(rows, boxes)[0]
    ground.update(i for i,m in enumerate(meshes) if m.path == '/World/Floor'
                  or '/Stage/Floor/' in m.path and boxes[i,1,2] < .001)
    obstacles = g.measured(g.partition_static([m for i,m in enumerate(meshes) if i not in ground]),
                           poses, stationary=True)
    sweeps = [g.lane_sweep([p['x'],min(p['ends_y'])],[p['x'],max(p['ends_y'])],.75,k,1.65)
              for k,p in PATROLS.items()]
    assembly_kind = 'e2e_logistics:quanta_assembly'
    asm = [-.22,1.48,0.]
    pi = math.pi
    r1_route = [standby, [1.48,-2.27,pi], [1.48,-2.27,pi/2], [1.48,-1.55,pi/2],
                [1.48,-1.55,3*pi/2], [1.48,-2.27,3*pi/2], [1.48,-2.27,pi], standby]
    asm_route = [asm, [1.48,1.48,0.], [1.48,1.48,-pi/2], [1.48,.86,-pi/2],
                 [1.48,.86,-pi], [1.48,.86,-3*pi/2], [1.48,1.48,-3*pi/2],
                 [1.48,1.48,-pi], [.63,1.48,-pi], [.63,1.48,-pi/2], [.63,1.48,0.], asm]
    lift = np.eye(4)
    lift[2,3] = BASE_Z
    r1 = robot_template().moved(lift)
    t1 = obstacles.subset(lambda m: m.kind == assembly_kind).moved(np.linalg.inv(g.se2(*asm)))
    cart_groups = g.LOAD | {'e2e_logistics:zm_robot','owned_cart_display'}
    cart_route = [[1.48,-4.65,pi/2], [1.48,-3.10,pi/2]]
    cart = obstacles.subset(lambda m: m.kind in cart_groups).moved(np.linalg.inv(g.se2(*cart_route[0])))
    result = {}
    for skill, route, actor, fixed in (
            ('cart_inspect_corridor', cart_route, cart, g.combine(
                obstacles.subset(lambda m: m.kind not in cart_groups), r1.moved(g.se2(*standby)), *sweeps)),
            ('r1pro_inspect_corridor', r1_route, r1, g.combine(obstacles,*sweeps)),
            ('assembly_inspect_corridor', asm_route, t1, g.combine(
                obstacles.subset(lambda m:m.kind != assembly_kind), r1.moved(g.se2(*standby)), *sweeps))):
        check = g.route_minimum(actor,g.route_samples(route),fixed,.08,refine=True)
        check.update(waypoints=route, passed=check['rigid_continuous_lower_bound_mm'] >= 80 and not check['intersects'])
        result[skill] = check
    return dict(routes=result, scene_meshes=len(rows), factory_meshes=ready['factory_meshes'],
                ground_support_meshes=len(ground), geometry_sha256=ready['sha256'],
                opening_frame_sha256=hashlib.sha256(line).hexdigest(), physics_step=240)


def load_certificate():
    data = json.loads(CERT.read_bytes())
    for key,path in [('asset_sha256',ASSET),('config_sha256',CONFIG),('screen_sha256',Path(__file__)),
                     ('gate1_sha256',ROOT/'evidence/gate1_geometry_certificate.json')]:
        if data[key] != digest(path):
            raise ValueError('R1Pro certificate input changed: '+key)
    if not data['passed'] or data['standby']['min_mm'] < 80 or data['transit']['rigid_continuous_lower_bound_mm'] < 60:
        raise ValueError('No passing R1Pro geometry certificate')
    patrols = data['opening_inspection']['routes']
    for key in ('r1pro_inspect_corridor','assembly_inspect_corridor','cart_inspect_corridor'):
        if not patrols[key]['passed'] or patrols[key]['rigid_continuous_lower_bound_mm'] < 80:
            raise ValueError('Uncertified inspection route: '+key)
    return data


def main():
    result = screen()
    result.update(schema='a42.r1pro-geometry.v1',asset_sha256=digest(ASSET),config_sha256=digest(CONFIG),
                  screen_sha256=digest(Path(__file__)),gate1_sha256=digest(ROOT/'evidence/gate1_geometry_certificate.json'))
    if result['passed']:
        result['opening_inspection'] = screen_opening_patrols(result['r1pro_standby_xy_yaw'])
        result['passed'] = all(r['passed'] for r in result['opening_inspection']['routes'].values())
    if not result['passed']:
        print(json.dumps(result))
        return 2
    tmp = CERT.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(CERT)
    print(json.dumps({k:v for k,v in result.items() if k not in ('trials','geometry_inputs_sha256')}))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
