"""Offline Gate 3 CAD distances using recorded native links and the installed CAD joint tree."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import screen_single_robot_noreverse as g
import tail_routes as routes

FINISHED = "/World/T1QuantaFinished/base_link/base_link"
STAND = "/World/T1Task/A42FinishedStand/Top"
CERT = g.ROOT/"evidence/gate3_post_geometry_certificate.json"
ASSET_ROOT = Path("/home/user/work/_quanta_cad_candidate_20261102")
ASSET = ASSET_ROOT/"assets/quanta_ex001_candidate.usdc"
ASSET_HASH = "e8691d8be4aaa78f3ec226ed43ffdb60f9d97baf4d6b7c6afff745cd697e237e"


def frames_at(wanted, run=g.RUN):
    manifest = g.read(run/"recording_manifest.json")
    digest = hashlib.sha256()
    frames = {}
    with (run/manifest["frames"]["file"]).open("rb") as stream:
        for index,line in enumerate(stream):
            digest.update(line)
            step = index * manifest["capture_stride"]
            if step in wanted:
                row = json.loads(line)
                g.require(row["physics_step"] == step, "Invalid recorded motion clock")
                frames[step] = g.frame_poses(row)
    g.require(frames.keys() == wanted and digest.hexdigest() == manifest["frames"]["sha256"], "Changed source geometry frames")
    return frames,digest.hexdigest()


class HeldModel:
    """Recover joint coordinates from the native links, and evaluate each original mesh by FK."""
    def __init__(self, model, arm_names, scene, robot_meshes, base_path, poses, base):
        from transport_ik import ContinuousCarryModel
        self.model = model
        self.names = list(arm_names)
        self.solver = ContinuousCarryModel(model,{"solves":[]})
        self.base = base.copy()
        self.base[2,3] = poses[base_path][2,3]
        self.rows = robot_meshes
        self.load = scene.loadrows
        self.poses = poses
        self.recorded_base = poses[base_path]
        prefix = base_path.split("/base_link/")[0]+"/"
        bodies = {path.rsplit("/",1)[-1]:mat for path,mat in poses.items() if path.startswith(prefix)}
        self.joints = {}
        for child, (parent, name, kind, axis, f0, i1) in model.edges.items():
            if kind == "fixed" or child not in bodies or parent not in bodies:
                continue
            d = np.linalg.inv(f0) @ np.linalg.inv(bodies[parent]) @ bodies[child] @ np.linalg.inv(i1)
            self.joints[name] = float(axis @ (Rotation.from_matrix(d[:3,:3]).as_rotvec() if kind == "revolute" else d[:3,3]))
        self.q = np.array([self.joints[n] for n in self.names])
        self.board = self.base @ np.linalg.inv(self.recorded_base) @ poses[g.CARRIER]
        tcp = model.tcp(self.q,self.base)
        self.hand = {side:(np.linalg.inv(self.board) @ np.r_[mat[:3,3],1.])[:3] for side,mat in tcp.items()}
        self.offset = self.board[:3,:3].T @ tcp["left"][:3,:3]
        self.payload = g.measured(self.load,poses).moved(np.linalg.inv(poses[g.CARRIER]))

    def robot(self):
        joints = dict(self.joints,**dict(zip(self.names,self.q)))
        poses = {"base_link":self.base}
        def link(key):
            if key not in poses:
                parent,name,kind,axis,f0,i1 = self.model.edges[key]
                motion = np.eye(4)
                if kind == "revolute":
                    motion[:3,:3] = Rotation.from_rotvec(axis*joints[name]).as_matrix()
                if kind == "prismatic":
                    motion[:3,3] = axis*joints[name]
                poses[key] = link(parent) @ f0 @ motion @ i1
            return poses[key]
        return g.Group(self.rows,[link(row.body.rsplit("/",1)[-1]) for row in self.rows])

    def move(self, goal, check, *, released=False):
        start = self.board.copy()
        rotation = Rotation.from_matrix(start[:3,:3].T @ goal[:3,:3]).as_rotvec()
        count = max(1,math.ceil(np.linalg.norm(goal[:3,3]-start[:3,3])/.005),math.ceil(np.linalg.norm(rotation)/.005))
        for t in np.linspace(0.,1.,count+1):
            pose = start.copy()
            pose[:3,3] += t*(goal[:3,3]-start[:3,3])
            pose[:3,:3] = start[:3,:3] @ Rotation.from_rotvec(t*rotation).as_matrix()
            targets = {side:(pose @ np.r_[point,1.])[:3] for side,point in self.hand.items()}
            self.q,_ = self.solver.solve(targets,pose[:3,:3] @ self.offset,self.base,self.q)
            if not released:
                self.board = pose
            check(self,t)

    def lift(self, height, check):
        start,board = self.q[0],self.board.copy()
        for t in np.linspace(0.,1.,1+math.ceil(abs(height-start)/.005)):
            self.q[0] = start + t*(height-start)
            self.board[:3,3] = board[:3,3] + self.base[:3,2]*(self.q[0]-start)
            check(self,t)


class Distances:
    def __init__(self, world, cart, support, racks=None):
        self.world, self.cart, self.support = world,cart,support
        self.minimum = {key:g.Minimum() for key in ("factory_and_bystanders","stationary_cart","payload_to_robot","board_to_support")}
        self.racks = racks
        if racks is not None:
            self.minimum["racks"] = g.Minimum()
            self.minimum["robot_to_cart"] = g.Minimum()
        self.gap = math.inf

    def __call__(self, held, t):
        robot, payload = held.robot(), held.payload.moved(held.board)
        self.sample(robot, payload, t)

    def sample(self, robot, payload, t):
        actor = g.combine(robot,payload)
        if self.racks is not None:
            self.minimum["racks"].check(actor,self.racks,t)
            self.minimum["robot_to_cart"].check(robot,self.cart,t)
        support = self.support
        omit = lambda a,b:a.kind == "optical_board" and b.path == support.meshes[0].path
        self.minimum["factory_and_bystanders"].check(actor,self.world,t,omit)
        self.minimum["stationary_cart"].check(actor,self.cart,t,omit)
        self.minimum["payload_to_robot"].check(robot,payload,t,g.intended_grip)
        board = payload.subset(lambda m:m.kind == "optical_board")
        self.minimum["board_to_support"].check(board,support,t)
        matrix = np.linalg.inv(support.m[0]) @ board.m[0]
        pts = board.meshes[0].points @ matrix[:3,:3].T + matrix[:3,3]
        top = support.meshes[0].points
        if np.all(pts.min(0)[:2] <= top.max(0)[:2]) and np.all(pts.max(0)[:2] >= top.min(0)[:2]):
            self.gap = min(self.gap,float(pts[:,2].min()-top[:,2].max()))

    def result(self):
        row = {k:v.result(.000001) for k,v in self.minimum.items()}
        if math.isfinite(self.gap):
            row["signed_board_to_support_gap_mm"] = self.gap*1000
        return row


SEED_RUN = g.ROOT / "evidence/G4_full_03"
CANDIDATES = (5.55, 5.60, 5.65, 5.70)


def north_trial(y, scene, model, names, rows, world, pickup_frames, pickup_steps):
    cart = scene.cart_at(y)
    deck = cart.subset(lambda m: m.path == g.DECK+"/Top")
    stand = world.subset(lambda m: m.path == STAND)
    racks = world.subset(lambda m: "rack" in m.path.lower())
    stand_y = float((stand.lo[0,1] + stand.hi[0,1])/2)
    stand_y = round(stand_y, 5)
    pickup_y = y + .90
    seated = deck.m[0] @ g.se2(0., 0., math.pi)
    start, end = pickup_frames[pickup_steps[0]], pickup_frames[pickup_steps[-1]]
    # All the native arm configurations through approach, closure and vertical lift.
    # The board was already on the measured cart at this action's start.
    shift = seated @ np.linalg.inv(start[g.CARRIER])
    pickup = Distances(world, cart, deck, racks)
    for step in pickup_steps:
        poses = pickup_frames[step]
        pickup.sample(g.measured(rows,poses).moved(shift),g.measured(scene.loadrows,poses).moved(shift),step)
    ready = g.measured(rows,start).moved(np.linalg.inv(g.horizontal(start[FINISHED])))
    approach_path = g.route_samples([(g.X,7.,g.SOUTH),(g.X,pickup_y,g.SOUTH)])
    empty_approach = g.route_minimum(ready,approach_path,g.combine(world,scene.cart_at(y,"finished")),.005,refine=True)
    radius = float(np.linalg.norm(np.maximum(abs(ready.lo[:,:2]),abs(ready.hi[:,:2])),axis=1).max())
    # Bound every vertex of the raised receiver on the measured docking chord.
    # The XY allowance covers both accepted endpoints and straight-line tracking.
    allowance_mm = 1000*(.022+2*radius*math.sin(.040/2))
    empty_approach.update(chord_xy_allowance_m=.022,chord_heading_allowance_rad=.040,
                          rotating_radius_m=radius,chord_sweep_allowance_mm=allowance_mm,
                          corrected_continuous_lower_bound_mm=empty_approach["rigid_continuous_lower_bound_mm"]-allowance_mm)
    north = HeldModel(model,names,scene,rows,FINISHED,end,g.se2(g.X,pickup_y,g.SOUTH))
    checks = {k:Distances(world,cart,stand,racks) for k in ("mast_lift","base_to_stand","east_turn","stand_placement")}
    north.lift(.46,checks["mast_lift"])
    relative = np.linalg.inv(north.base) @ north.board
    template = g.combine(north.robot(),north.payload.moved(north.board)).moved(np.linalg.inv(g.horizontal(north.base)))
    sweep = {}
    for label,points in (("base_to_stand",[(g.X,pickup_y,g.SOUTH),(g.X,stand_y,g.SOUTH)]),
                         ("east_turn",[(g.X,stand_y,g.SOUTH),(g.X,stand_y,0.)])):
        path = g.route_samples(points)
        sweep[label] = g.route_minimum(template,path,g.combine(world,cart),.010,refine=True)
        for x,by,yaw in path:
            north.base[:2,3] = (x,by)
            north.base[:3,:3] = g.se2(0.,0.,yaw)[:3,:3]
            north.board = north.base @ relative
            checks[label](north,[x,by,yaw])
    target = g.se2(2.34,stand_y,0.)
    target[2,3] = .6508
    above = target.copy()
    above[2,3] += .085
    north.move(above,checks["stand_placement"])
    north.move(target,checks["stand_placement"])
    north.move(above,checks["stand_placement"],released=True)
    metrics = {k:v.result() for k,v in checks.items()}
    metrics["north_pick"] = pickup.result()
    corridor = g.physical_cart(scene,"finished",-1.25,y,g.combine(world.subset(lambda m:m.kind!="e2e_logistics:quanta_assembly"),ready.moved(g.se2(g.X,7.,g.SOUTH))),.05)
    gap = stand_y - deck.hi[:,1].max()
    flags = {name:all(m["passed"] for m in result.values() if isinstance(m,dict))
             and result.get("signed_board_to_support_gap_mm",0.)>=0 for name,result in metrics.items()}
    flags.update(cart=corridor["continuous_tracking_passed"], empty_approach=empty_approach["corrected_continuous_lower_bound_mm"]>0,
                 rigid_motion=all(v["rigid_continuous_lower_bound_mm"]>0 for v in sweep.values()),cart_gap=bool(gap>=.45))
    print("North berth",y,flags,flush=True)
    return dict(y_finish=y,pickup_y=pickup_y,stand_y=stand_y,center_to_deck_edge_mm=float(gap*1000),
                passed=all(flags.values()),gates=flags,cart_corridor=corridor,raised_approach=empty_approach,
                clearances=metrics,continuous=sweep)


def compute():
    from pxr import Usd
    sys.path.insert(0,str(ASSET_ROOT/"scripts"))
    from candidate_quanta_atomic import UsdDualArmModel,IK_NAMES
    g.require(g.digest(ASSET)==ASSET_HASH,"Changed CAD asset")
    stage = Usd.Stage.Open(str(ASSET))
    model = UsdDualArmModel(stage,stage.GetDefaultPrim().GetPath())
    frames,frames_hash = frames_at({0,240,75864,203232,219480,268044,269724,122208,*g.TABLE_PICK})
    meshes,info = g.load_scene()
    scene = g.Scene(meshes,frames)
    _,pre,post = g.prepare_layout(scene,meshes)
    world = g.combine(scene.post,post)
    north_world = g.combine(scene.post,post.subset(lambda m:m.kind != "e2e_logistics:quanta_finished"),
                             scene.empty.moved(g.se2(1.48,-.30,g.SOUTH)))
    gate1 = g.read(g.CERT)
    seg = gate1["segments"]
    g.require(gate1["passed"] and gate1["input_geometry"]["screening_source_sha256"]==g.digest(Path(g.__file__)),
              "Invalid Gate 1 issued-route certificate")
    cart = scene.cart_at(-1.25)
    work_pick = g.manipulation(scene,g.TABLE_PICK,world,cart,lambda _:np.eye(4),support="table")
    work = g.measured(scene.loadrows,frames[g.TABLE_PICK[0]])
    path = g.route_samples([(-.36,1.67,g.SOUTH),(-.36,1.22,g.SOUTH)])
    approach = g.route_minimum(scene.robot(122208),path,g.combine(world,cart,work),.001,g.intended_grip,refine=True)
    carried = seg["loaded_to_cart"]
    south = HeldModel(model,IK_NAMES,scene,scene.qrows,g.ASSEMBLY,frames[203232],g.se2(1.48,-.30,g.SOUTH))
    deck = cart.subset(lambda m:m.path==g.DECK+"/Top")
    reload = Distances(world,cart,deck)
    # The support target uses the actual deck rigid frame, including its pitch.
    # The mesh body is the native deck, with its cube vertices in deck-local coordinates.
    target = deck.m[0] @ g.se2(0.,0.,math.pi)
    above = target.copy();above[2,3] += .085
    south.move(above,reload);south.move(target,reload);south.move(above,reload,released=True)
    empty = south.robot().moved(np.linalg.inv(g.horizontal(south.base)))
    path = [(1.48,-.30,g.SOUTH),(1.48,1.58,g.SOUTH),(1.48,1.58,0.),(-.36,1.58,0.)]
    retreat = g.route_minimum(empty,g.route_samples(path),g.combine(world,scene.cart_at(-1.25,"finished")),.015,refine=True)
    return_path = [(-.36,1.58,0.),(1.48,1.58,0.),(1.48,1.58,g.SOUTH),(1.48,-.30,g.SOUTH)]
    returning = g.route_minimum(empty,g.route_samples(return_path),world,.015,refine=True)
    future = g.lane_sweep([1.48,2.8],[1.48,g.END],g.RADIUS+g.TRACK,"all_future_cart_positions",g.H_HI)
    simultaneous = g.route_minimum(empty,g.route_samples(return_path),future,.05,refine=True)
    rows = [m for m in meshes if m.kind == "e2e_logistics:quanta_finished"]
    report = g.read(SEED_RUN/"report.json")
    action = next(a for a in report["actions"] if a["id"]==120)
    stride = g.read(SEED_RUN/"recording_manifest.json")["capture_stride"]
    steps = list(range(action["physics_step_start"],action["physics_step_end"]+1,stride))
    delivery = next(a for a in report["actions"] if a["id"]==119)
    boundary = delivery["physics_step_start"]
    seed_step = boundary // stride * stride
    # The first legacy straight command marks the end of the lift/open sequence.
    finish_nav = report["quanta_stations"]["robots"]["finished"]["navigation_segments"]
    pull = next(row for row in finish_nav if "distance_m" in row)
    pull_start = pull["snapshots"][0]["control_tick"]
    prep_steps = list(range(seed_step, pull_start // stride * stride + 1, stride))
    poses, pick_hash = frames_at(set(steps+prep_steps),SEED_RUN)
    trials = [north_trial(y,scene,model,IK_NAMES,rows,north_world,poses,steps) for y in CANDIDATES]
    selected = next(t for t in trials if t["y_finish"]==g.END)
    checks = dict(selected["clearances"])
    pickup = checks.pop("north_pick")
    turn_bound = selected["continuous"]["east_turn"]
    distances = dict(work_approach=approach,work_pick=work_pick,loaded_carry=carried,
        cart_reload=reload.result(),empty_west_yield=retreat,cart_north=seg["northbound_physical_static_and_receiver"],
        cart_past_yield=g.physical_cart(scene,"finished",-1.25,g.END,empty.moved(g.se2(-.36,1.58,0.)),.05),
        assembly_return=returning,concurrent_future_cart=simultaneous,north_pick=pickup,
        north_unload=checks,north_turn_continuous=turn_bound)
    flags = dict(selected_berth=selected["passed"],work_approach=approach["rigid_continuous_lower_bound_mm"]>0,
        work_pick=work_pick["external"]["passed"] and work_pick["tray_vs_robot"]["passed"] and
            all(r["sampled"]["passed"] for r in work_pick["original_work_adjacencies"]) and
            work_pick["support_vertical_gap_mm"]>=-.5,
        loaded_carry=all(carried[k]["passed"] for k in ("static_and_bystanders","parked_cart","tray_vs_robot")),
        west_yield=retreat["rigid_continuous_lower_bound_mm"]>0,
        cart_north=all(distances[k]["continuous_tracking_passed"] for k in ("cart_north","cart_past_yield")),
        concurrent_return=min(x["rigid_continuous_lower_bound_mm"] for x in (returning,simultaneous))>0,
        continuous_east_turn=turn_bound["rigid_continuous_lower_bound_mm"]>0)
    for label,metrics in [("reload",distances["cart_reload"]),("north_pick",distances["north_pick"]),*checks.items()]:
        flags[label] = all(row["passed"] for row in metrics.values() if isinstance(row,dict)) and metrics.get("signed_board_to_support_gap_mm",0.)>=0
    from screen_tail_variants import screen
    variants = screen(scene, world, rows, poses, prep_steps, selected, delivery)
    flags.update({name: row["passed"] for name, row in variants["variants"].items()})
    flags["finished_prepare"] = variants["finished_prepare"]["passed"]
    passed = all(flags.values())
    return dict(status="CERTIFIED_POST_PARAMETERS" if passed else "FAILED_POST_PARAMETERS",passed=passed,
        screening_source_sha256=g.digest(Path(__file__)),gate1_sha256=g.digest(g.CERT),frames_sha256=frames_hash,
        tail_screen=variants, joint_asset_sha256=ASSET_HASH,scene=info,berth_candidates=trials,pickup_frames_sha256=pick_hash,gates=flags,clearances=distances,
        parameters=dict(cart_dock_xy=[1.48,-1.25],cart_end_xy=[1.48,g.END],pickup_y=selected["pickup_y"],stand_y=selected["stand_y"],
            center_to_deck_edge_mm=selected["center_to_deck_edge_mm"],yield_xy_yaw=[-.36,1.58,0.],
            tail_ends={key:dict(xy_yaw=pose, trigger_y=routes.TRIGGERS[key], waypoints=routes.route(key))
                       for key,pose in routes.TARGETS.items()},
            finished_wait_y_interval_m=[routes.WAIT_MIN,routes.WAIT_MAX],
            y_clear=2.8,clearing_xy_yaw=[1.48,-.30,g.SOUTH],finished_wait_xy=[1.48,7.],
            finished_lift_joint_m=.46,stand_registration_allowance_mm=.8),
        scope="Exact mesh FCL on sampled joint configurations, with continuous rigid-leg bounds where reported. WORK mat contact and measured hand/handle engagement are intended. All distances in clearance results are mm unless explicitly marked world_m.")


if __name__ == "__main__":
    result = compute()
    tmp = CERT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(CERT)
    print(result["status"],result["gates"],flush=True)
    raise SystemExit(0 if result["passed"] else 2)
