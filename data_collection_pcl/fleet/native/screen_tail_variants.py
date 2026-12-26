"""Action 119 sweeps from the measured G4 yield and pre-staging lift configurations."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import screen_single_robot_noreverse as g
import tail_routes as t

SEED = g.ROOT / "evidence/G4_full_03"
PLOT = g.ROOT / "evidence/v3_shelf_target_screen.png"
LOGISTICS = "/World/Environment/Logistics/"
RECEIVING = LOGISTICS + "Receiving/"
RACK = (LOGISTICS + "Storage/Rack1", LOGISTICS + "Rows/Storage/PartsOuterFront/Rack1")
CART_YAW = math.radians(1.5)


def radius(group):
    return float(np.linalg.norm(np.maximum(abs(group.lo[:, :2]), abs(group.hi[:, :2])), axis=1).max())


def tracking(group, xy, yaw):
    return xy + 2 * radius(group) * math.sin(yaw / 2)


def swept(group, path, other, margin, allowance):
    row = g.route_minimum(group, path, other, margin + allowance, refine=True)
    bound = row["rigid_continuous_lower_bound_mm"] - 1000 * allowance
    return dict(row, tracking_allowance_mm=1000*allowance, corrected_lower_bound_mm=bound,
                required_corrected_mm=1000*margin, passed=bound >= 1000*margin)


def overview(points):
    # The frozen overview projection, in normalized 960 x 544 image coordinates.
    x, y, z = np.asarray(points).T
    scale = 35 / (36 * (19.46-z))
    return np.column_stack((.5+(1.37-y)*scale, .5+(1.47-x)*scale*960/544))


def vertices(group):
    return [m.points @ pose[:3, :3].T + pose[:3, 3] for m, pose in zip(group.meshes, group.m)]


def factory_bay():
    from compact_geometry07 import load_geometry
    path = SEED / "factory_environment07.json"
    sha = g.digest(path)
    g.require(sha == g.read(SEED/"scene_geometry_ready.json")["cache_sha256"], "Changed G4 factory mesh cache")
    rows = load_geometry(path)["visible_meshes"]
    meshes = [g.Mesh(r) for r in rows if r["prim"].startswith((*RACK, RECEIVING+"Carton1/",
        RECEIVING+"Carton2/", RECEIVING+"Pallet/", RECEIVING+"LoadSpreader"))]
    bay = g.measured(meshes, {}, stationary=True)
    cartons = [bay.subset(lambda m: m.path.startswith(RECEIVING+name+"/")) for name in ("Carton1","Carton2")]
    pallet = bay.subset(lambda m: m.path.startswith((RECEIVING+"Pallet/", RECEIVING+"LoadSpreader")))
    racks = bay.subset(lambda m: m.path.startswith(RACK))
    return sha, cartons, pallet, racks


def interpolation_allowance(a, b):
    # Maximum per-link vertex displacement to the nearer sampled configuration
    # under linear translation and shortest-arc rotation of each rigid link.
    delta = np.swapaxes(a.m[:, :3, :3], 1, 2) @ b.m[:, :3, :3]
    angles = Rotation.from_matrix(delta).magnitude()
    radii = np.array([np.linalg.norm(abs(m.center)+m.extent) for m in a.meshes])
    return float(np.max(np.linalg.norm(a.m[:, :3, 3]-b.m[:, :3, 3], axis=1)/2 +
                        2*radii*np.sin(angles/4)))


def screen_receiver(world, rows, poses, steps, cart, selected, delivery):
    base = "/World/T1QuantaFinished/base_link/base_link"
    obstacles = world.subset(lambda m: m.kind != "e2e_logistics:quanta_finished")
    dock = cart.moved(g.se2(*t.FINISH, g.NORTH))
    lane = g.route_samples([(g.X,t.WAIT_MIN,t.SOUTH), (g.X,t.WAIT_MAX,t.SOUTH)])
    results, sampled = {}, {}
    previous = None
    interpolation = 0.
    min_y, max_radius = math.inf, 0.
    for step in steps:
        p = poses[step]
        robot = g.measured(rows,p).moved(np.linalg.inv(g.horizontal(p[base])))
        if previous is not None:
            interpolation = max(interpolation, interpolation_allowance(previous, robot))
        previous = robot
        max_radius = max(max_radius,radius(robot))
        low = robot.moved(g.se2(*lane[0]))
        min_y = min(min_y, float(low.lo[:,1].min()))
        # The loaded cart is farthest north at the dock. The Y separation
        # below proves this pose bounds every earlier translation of every mesh.
        a = g.simple_pair(low,dock,.05)
        b = g.route_minimum(robot,lane,obstacles,.005)
        for key,row,bound in (("loaded_cart",a,a["min_mm"]),("factory_and_bystanders",b,b["rigid_continuous_lower_bound_mm"])):
            if key not in sampled or bound < sampled[key]:
                results[key] = dict(row,source_step=step)
                sampled[key] = bound
    cart_error = tracking(cart, g.TRACK+.015, CART_YAW)
    for key,row in results.items():
        error = interpolation + .015 + 2*max_radius*math.sin(.020/2) + (cart_error if key=="loaded_cart" else 0.)
        row.update(tracking_and_interpolation_mm=1000*error,corrected_lower_bound_mm=sampled[key]-1000*error)
    separation = min_y - float(dock.hi[:,1].max())
    center = t.WAIT_MIN - (t.FINISH[1]+.015)
    native_start = delivery["physics_step_start"]
    pull = delivery["result"]["staging"]["after_lift_empty_staging"]["steps"]
    cart_row = delivery["result"]["cart"]
    lift_ticks = cart_row["start_step"]-native_start-pull
    ok = (center>1.2 and separation>0 and results["loaded_cart"]["corrected_lower_bound_mm"]>=50
          and results["factory_and_bystanders"]["corrected_lower_bound_mm"]>0
          and selected["raised_approach"]["corrected_continuous_lower_bound_mm"]>0)
    return dict(passed=ok, job="finished_prepare", resources=["finished"], issued_base_translations=0,
        wait_y_interval_m=[t.WAIT_MIN,t.WAIT_MAX],minimum_dock_center_separation_m=center,
        nominal_mesh_y_separation_at_dock_m=separation, source_steps=[steps[0],steps[-1]],
        source_sample_stride_ticks=steps[1]-steps[0],configuration_samples=len(steps),
        max_interpolation_allowance_mm=interpolation*1000,clearances=results,
        reference_readiness_seconds=lift_ticks/240, reference_cart_seconds=(cart_row["end_step"]-cart_row["start_step"])/240,
        forward_pickup_y=selected["pickup_y"])


def timing(delivery):
    ticks = 0
    for a,b in zip(t.route("shelf"), t.route("shelf")[1:]):
        turning = a[:2]==b[:2]
        remaining = abs(b[2]-a[2]) if turning else math.dist(a[:2],b[:2])
        limit,acceleration,tol = t.SHELF_ANGULAR if turning else t.SHELF_LINEAR
        speed = 0.
        while remaining>tol:
            speed = t.shelf_speed(remaining,speed,limit,acceleration,1/240)
            remaining -= speed/240
            ticks += 1
        ticks += 30
    marks = {}
    with (SEED/"post_assembly_ticks.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["phase"]=="north_transit":
                for key,y in (("trigger",t.TRIGGERS["shelf"]),("berth",t.FINISH[1])):
                    if key not in marks and float(row["cart_y_m"])>=y:
                        marks[key] = int(row["physics_step"])
    window = (marks["berth"]-marks["trigger"])/240
    return dict(ideal_shelf_motion_s=ticks/240,reference_ticks=marks,reference_remaining_cart_travel_s=window,
                estimated_seconds_after_cart_reaches_berth=max(0,ticks/240-window),
                reference_cart_start_step=delivery["result"]["cart"]["start_step"],
                scope="Ideal wheel tracking at 240 Hz versus G4_full_03 crossing the new berth. Native acceleration, slip and final docking can change this estimate.")


def screen(scene, world, finished_rows, poses, prep_steps, selected, delivery):
    p = poses[prep_steps[0]]
    robot = g.measured(scene.qrows,p).moved(np.linalg.inv(g.horizontal(p[g.ASSEMBLY])))
    cart = g.measured(scene.cartrows+scene.loadrows,p).moved(np.linalg.inv(g.horizontal(p[g.NAV+"zm_robot/base_link"])))
    factory_sha, cartons, pallet, racks = factory_bay()
    robot_error = tracking(robot,t.TRACK_XY,t.TRACK_YAW)
    cart_error = tracking(cart,g.TRACK+.002,CART_YAW)
    objects = g.combine(world,*cartons,pallet,racks)
    yield_robot = robot.moved(g.se2(*t.YIELD))
    before = swept(cart, g.segment((g.X,-1.25,g.NORTH),(*t.FINISH,g.NORTH)),
                   yield_robot,.08,robot_error+cart_error)
    stay_static = g.simple_pair(yield_robot,objects,.08+robot_error)
    stay = dict(passed=before["passed"] and stay_static["passed"], static=stay_static,
                cart_through_yield=before, max_park_drift_m=.002)

    path = g.route_samples(t.route("shelf"))
    leg = swept(robot,path,objects,.08,robot_error)
    target = robot.moved(g.se2(*t.SHELF))
    endpoints = {name:g.simple_pair(target,group,.100+robot_error) for name,group in
                 zip(("carton_1","carton_2","pallet_and_spreader","white_rack"),(*cartons,pallet,racks))}
    candidates = []
    for y in (2.,2.2,2.50,2.55,t.TRIGGERS["shelf"]):
        at = cart.moved(g.se2(g.X,y,g.NORTH))
        row = swept(robot,path,at,.080,cart_error+robot_error)
        # Positive separation of ALL vertices proves monotonic distance to every
        # future northbound translation, including between route samples.
        separation = at.lo[:,1].min() - max(robot.moved(g.se2(*point)).hi[:,1].max() for point in path)
        separation -= row["sampling_allowance_mm"]/1000
        candidates.append(dict(trigger_y=y,**row,nominal_mesh_y_separation_m=float(separation),
                               all_future_passed=bool(row["passed"] and separation>0)))
    uv = overview(np.concatenate(vertices(target)))
    silhouette = (uv.max(0)+uv.min(0))/2
    center = np.array([(t.RED_BOX[0]+t.RED_BOX[1])/2,(t.RED_BOX[2]+t.RED_BOX[3])/2])
    # Compare the neighboring centimetre positions at the centered X. The
    # literal floor-box center puts the protruding mast too close to Shelf1.
    trials = []
    for y in (-3.334,-3.10,-3.08,-3.07,t.SHELF[1],-3.05,-3.04,-3.00):
        pose = (t.SHELF[0],y,t.SOUTH)
        cloud = overview(np.concatenate(vertices(robot.moved(g.se2(*pose)))))
        mid = (cloud.max(0)+cloud.min(0))/2
        turn = swept(robot,g.route_samples(t.route("shelf",pose)[-2:]),objects,.08,robot_error)
        trials.append(dict(xy_yaw=pose,projected_center_uv=mid.tolist(),center_error_px=float(np.linalg.norm((mid-center)*[960,544])),
                           final_turn_bound_mm=turn["corrected_lower_bound_mm"],passed=turn["passed"]))
    chosen = min((a for a in trials if a["passed"]),key=lambda a:a["center_error_px"])
    shelf = dict(passed=bool(leg["passed"] and before["passed"] and all(v["passed"] for v in endpoints.values())
                    and candidates[-1]["all_future_passed"] and chosen["xy_yaw"]==t.SHELF and chosen["center_error_px"]<1),
        route=leg, endpoint=endpoints, trigger_trials=candidates, target_trials=trials,
        timing=timing(delivery),red_box_uv=t.RED_BOX, floor_center_uv=overview([[*t.SHELF[:2],0.]])[0].tolist(),
        projected_silhouette_center_uv=silhouette.tolist(),center_error_px=chosen["center_error_px"])
    clearing_path = g.route_samples(t.route("clearing"))
    cstatic = swept(robot,clearing_path,objects,.08,robot_error)
    envelope = g.lane_sweep([g.X,t.TRIGGERS["clearing"]-.002],list(t.FINISH),g.RADIUS+g.TRACK,"future_cart",g.H_HI)
    cfuture = swept(robot,clearing_path,envelope,.05,robot_error)
    clearing = dict(passed=cstatic["passed"] and cfuture["passed"], route=cstatic, future_cart=cfuture)
    receiver = screen_receiver(world,finished_rows,poses,prep_steps,cart,selected,delivery)
    if shelf["passed"]:
        plot(robot,cart,cartons,pallet,racks,shelf)
    return dict(variants=dict(stay=stay,shelf=shelf,clearing=clearing),finished_prepare=receiver,
                source_step=prep_steps[0],source_frames_sha256=g.read(SEED/"recording_manifest.json")["frames"]["sha256"],
                factory_file=str(SEED/"factory_environment07.json"),factory_sha256=factory_sha,
                screening_source_sha256=g.digest(Path(__file__)),route_source_sha256=g.digest(Path(t.__file__)),
                plot=PLOT.name,scope="Measured G4 release links. Continuous rigid route bounds include tracking. Receiver lift links interpolate recorded 20 Hz configurations.")


def plot(robot,cart,cartons,pallet,racks,shelf):
    import sys
    for ext in ("omni.isaac.core_archive","omni.pip.cloud"):
        sys.path.append("/home/user/isaacsim-5.1.0/exts/"+ext+"/pip_prebundle")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from scipy.spatial import ConvexHull

    fig, axes = plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={"width_ratios":[1.4,1]})
    fig.subplots_adjust(left=.06,right=.98,top=.84,bottom=.18,wspace=.21)
    fig.suptitle("Action 119   |   South-west shelf standby",x=.06,ha="left",weight="bold",fontsize=17)
    # Project exact component vertices, including height, into overview pixels.
    def pixels(points):
        return overview(points)*[960,544]
    def shapes(ax,group,color,edge):
        for v in vertices(group):
            if ax is axes[1]:
                v = np.column_stack((v[:,:2],np.zeros(len(v))))
            pts=pixels(v)
            if np.linalg.matrix_rank(pts-pts[0])==2:
                ax.add_patch(Polygon(pts[ConvexHull(pts).vertices],facecolor=color,edgecolor=edge,lw=.45))
    path = np.array(t.route("shelf"))[:,:2]
    ground = lambda xy: pixels(np.column_stack((xy,np.zeros(len(xy)))))
    u0,u1,v0,v1=t.RED_BOX
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_facecolor("#f3f1e9")
        for group,color,edge in ((pallet,"#c4ab83","#8c7756"),(racks,"#fafafa","#939ea5"),
                                  *((c,"#68ad83","#386f50") for c in cartons)):
            shapes(ax,group,color,edge)
        ax.plot(*ground(path).T,"--",c="#157e88",lw=2,zorder=3)
        shapes(ax,robot.moved(g.se2(*t.SHELF)),"#e7a14b","#96571b")
        ax.add_patch(Rectangle((u0*960,v0*544),(u1-u0)*960,(v1-v0)*544,
                               edgecolor="#c93a37",facecolor="none",lw=1.4,zorder=5))
        x,y=ground([t.SHELF[:2]])[0]
        ax.annotate("",(x+18,y),(x,y),arrowprops=dict(arrowstyle="-|>",color="#713f12",lw=1.8),zorder=6)
    ax,detail=axes
    shapes(ax,robot.moved(g.se2(*t.YIELD)),"#a8d2d1","#347d81")
    shapes(ax,cart.moved(g.se2(g.X,t.TRIGGERS["shelf"],g.NORTH)),"#81a5c4","#456d8e")
    a,b=ground([(g.X,-1.25),t.FINISH])
    ax.annotate("",b,a,arrowprops=dict(arrowstyle="->",color="#497eaa",lw=2))
    ax.text(418,250,"Cart at release",color="#365e83",fontsize=9)
    ax.text(464,385,"West yield",color="#27656a",fontsize=9)
    ax.set(xlim=(255,850),ylim=(435,210),title="Issued route and northbound cart")
    detail.set(xlim=(605,800),ylim=(425,308),title="Floor projection of the CAD meshes")
    for ax in axes:
        ax.set_xlabel("Overview pixel u   ·   right is south (−Y)")
        ax.set_ylabel("Overview pixel v")
    fig.text(.06,.055,f"Base ({t.SHELF[0]:.3f}, {t.SHELF[1]:.3f}) m, facing −Y.   Green cartons and white rack flank the standby bay. The red box marks the requested area.",fontsize=10)
    fig.savefig(PLOT,dpi=150,facecolor="white")
    plt.close(fig)
