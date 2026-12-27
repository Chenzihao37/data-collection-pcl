"""Per-clock northbound telemetry and final ownership/geometry acceptance."""
import csv
import hashlib
import math
from collections import deque

import numpy as np

from post_assembly import angle, base_receipt, waiting_pose
from tail_routes import FINISH, TARGETS, TRIGGERS


class ReceiverPoseTrace:
    """Native link tensors and all prop matrices on every pickup-to-hold tick."""
    def __init__(self, flow):
        self.recorder = flow.host.recorder
        path = flow.out/"receiver_240hz_poses.bin"
        self.stream = path.open("xb")
        self.hash = hashlib.sha256()
        self.meta = flow.report["receiver_pose_trace"] = dict(file=path.name,dtype="<f8",rows=0,
            body_paths=[p for _,paths in self.recorder.bindings for p in paths],
            prop_paths=[p.path for p in self.recorder.props],physics_hz=240)

    def capture(self, step):
        if self.meta["rows"] and step!=self.meta["last_step"]+1:
            raise RuntimeError("Nonconsecutive native receiver geometry")
        values = [np.asarray([step])]
        for view,paths in self.recorder.bindings:
            poses = np.asarray(view.get_link_transforms())
            if poses.shape!=(1,len(paths),7):
                raise RuntimeError("Receiver trace link inventory differs from the native recorder")
            values.append(poses.ravel())
        values.extend(np.asarray(p.get_pose()).reshape(16) for p in self.recorder.props)
        row = np.concatenate(values).astype("<f8",copy=False)
        if not np.isfinite(row).all():
            raise RuntimeError("Nonfinite native receiver geometry")
        self.stream.write(row)
        self.hash.update(row)
        self.meta.setdefault("first_step",step)
        self.meta.update(rows=self.meta["rows"]+1,last_step=step)

    def close(self):
        if not self.stream.closed:
            self.stream.close()
            self.meta["sha256"] = self.hash.hexdigest()


class PostAudit:
    def __init__(self, flow):
        self.flow = flow
        self.origin = flow.r.budget.steps
        self.anchor = None
        self.high_y = float(flow.r.measure("zm_robot")[0][1])
        self.last_y = self.high_y
        self.backslide = self.drift = self.cross = 0.
        self.stall = self.longest_stall = self.line_ticks = self.samples = self.unload_ticks = 0
        self.interior_slow = self.longest_slow = self.interior_zero_targets = 0
        self.window = deque(maxlen=241)
        self.minimum_one_second_advance = math.inf
        self.speeds = []
        self.first_drive_step = self.first_motion_step = self.dock_entry_step = None
        self.receiver_min_y = self.receiver_min_gap = math.inf
        self.receiver_max_y = -math.inf
        self.stay_drift = self.stay_yaw = 0.
        flow.receiver_trace = ReceiverPoseTrace(flow)
        self.stream = (flow.out/"post_assembly_ticks.csv").open("x",newline="")
        self.rows = csv.writer(self.stream)
        self.rows.writerow(("physics_step","phase","cart_x_m","cart_y_m","cart_vy_m_s","body_forward_command_m_s",
                            "assembly_x_m","assembly_y_m","tray_owner","finished_x_m","finished_y_m"))
        flow.r.register_after_step("post_assembly_240hz",self.sample)

    def sample(self):
        f = self.flow
        p,_,v = f.r.measure("zm_robot")
        state = f.q.measure()
        phase = f.audit.phase
        self.samples += 1
        step = f.r.budget.steps
        if step != self.origin + self.samples:
            raise RuntimeError("Missing post-assembly physics tick")
        self.high_y = max(self.high_y,float(p[1]))
        self.backslide = max(self.backslide,self.high_y-float(p[1]))
        self.cross = max(self.cross,abs(float(p[0])-FINISH[0]))
        if self.backslide > .002 or self.cross > .015:
            raise RuntimeError(f"Cart tracking/backslide failed at {step}: {self.cross}, {self.backslide}")
        departure = f.report.get("tail_departure")
        receiver_xy = ("","")
        if departure:
            if departure["tail_end"]=="stay":
                anchor = f.report["west_yield"]["xy_yaw"]
                self.stay_drift = max(self.stay_drift, float(np.linalg.norm(state["position"][:2]-anchor[:2])))
                self.stay_yaw = max(self.stay_yaw, abs(angle(state["yaw"]-anchor[2])))
            if phase not in ("north_pick","north_place","post_hold"):
                receiver_xy = waiting_pose(f.fleet.robots["finished"])["xy_yaw"][:2]
                self.receiver_min_y = min(self.receiver_min_y,receiver_xy[1])
                self.receiver_max_y = max(self.receiver_max_y,receiver_xy[1])
                self.receiver_min_gap = min(self.receiver_min_gap,receiver_xy[1]-p[1])
        if phase == "north_transit":
            if self.first_drive_step is None and f.audit.command[0]>0:
                self.first_drive_step = step
            if self.first_motion_step is None and v[1]>.005:
                self.first_motion_step = step
            if self.dock_entry_step is None and np.linalg.norm(p[:2]-FINISH)<=.015:
                self.dock_entry_step = step
            self.line_ticks += 1
            self.speeds.append(float(v[1]))
            if -1.15 < p[1] < FINISH[1]-.10:
                # A roller can momentarily slip sideways while the base is moving.
                # Measure a physical stop, slow northward travel, and sustained
                # forward progress separately on the same native velocity trace.
                self.stall = self.stall + 1 if np.linalg.norm(v[:2]) < .015 else 0
                self.longest_stall = max(self.longest_stall, self.stall)
                self.interior_slow = self.interior_slow + 1 if v[1] < .015 else 0
                self.longest_slow = max(self.longest_slow, self.interior_slow)
                self.interior_zero_targets += int(f.audit.command[0] <= 0.)
                self.window.append(float(p[1]))
                if len(self.window) == self.window.maxlen:
                    self.minimum_one_second_advance = min(
                        self.minimum_one_second_advance, self.window[-1] - self.window[0])
            threshold = TRIGGERS[departure["tail_end"]]
            if threshold is not None and self.last_y < threshold <= p[1] and "clear_crossing" not in f.report:
                f.report["clear_crossing"] = dict(physics_step=step,cart_y_m=float(p[1]),north_speed_m_s=float(v[1]))
        if phase in ("north_pick","north_place","post_hold"):
            f.receiver_trace.capture(step)
            if self.anchor is None:
                self.anchor = f.audit.anchor.copy()
            self.unload_ticks += 1
            self.drift = max(self.drift,float(np.linalg.norm(p[:2]-self.anchor)))
            if self.drift > .003 or any(f.audit.command) or f.audit.actor.command_mode != "zero":
                raise RuntimeError("Cart moved or its wheels were commanded during north unloading")
        self.last_y = float(p[1])
        self.rows.writerow((step,phase,*p[:2],v[1],f.audit.command[0],*state["position"][:2],f.tray.owner,*receiver_xy))

    def close(self):
        self.stream.close()
        self.flow.receiver_trace.close()

    def finish(self, cold):
        f = self.flow
        self.stream.flush()
        tail = "tail_initialization" in f.report
        ids = list(range(119 if tail else 115 if cold else 1,122))
        if [a["id"] for a in f.report["actions"]] != ids or any(a["status"] != "passed" for a in f.report["actions"]):
            raise RuntimeError("Post/full action coverage failed")
        guard = f.report["complete_transport_geometry_guard07"]
        steps = f.r.budget.steps
        geometry_ok = (guard["passed"] and guard["samples"] == steps//12 and guard["maximum_external_penetration_m"] == 0.)
        drift = max(self.backslide,f.audit.cart["max_backslide_m"])
        end = f.report["trajectory_revision"]["tail_end"]
        crossing, trigger = f.report.get("clear_crossing"), f.report.get("return_trigger")
        actions = {a["id"]:a for a in f.report["actions"]}
        cart = actions[119]["result"]["cart"]
        launch = actions[119]["physics_step_start"]
        prep = actions[119]["result"]["finished_prepare"]
        parked = f.report["native_parking"]
        motion_calls = f.q.evidence["original_wheel_action_calls"]-f.report["tail_departure"]["assembly_wheel_calls"]
        idle = (self.first_motion_step-launch)/240 if self.first_motion_step is not None else None
        destination = base_receipt(f.q,TARGETS[end])
        north = f.r.measure("zm_robot")[0][:2]
        reload = f.report["post_reload"]
        final_errors = f.check_parts_on_board()
        gates = dict(full_tick_coverage=f.audit.cart["sampled_ticks"]==steps and self.samples==steps-self.origin,
            zero_reverse=f.audit.cart["reverse_commands"]==0 and drift<=.002,
            cart_centerline=self.cross<=.015, cart_arrival=np.linalg.norm(north-FINISH)<.015,
            continuous_transit=(self.line_ticks > 0 and self.longest_stall == 0 and self.interior_zero_targets == 0
                                and math.isfinite(self.minimum_one_second_advance) and self.minimum_one_second_advance >= .060),
            nonnegative_reload=reload["board_to_deck_gap_m"]>=0 and reload["owner"]=="zmrobo" and not reload["holders"],
            yielded_before_departure=f.report["west_yield"]["physics_step"]<=cart["start_step"] and f.report["west_yield"]["stopped"],
            immediate_departure=(cart["start_step"]==launch and self.first_drive_step==launch+1 and idle is not None and idle<=.15),
            concurrent_finished_prepare=(prep["start_step"]==launch and self.dock_entry_step is not None
                and launch < prep["end_step"] < self.dock_entry_step <= cart["end_step"] and prep["base_translations"]==0),
            receiver_wait_clearance=self.receiver_min_gap>1.2,
            parked_unload=self.unload_ticks>100 and self.drift<=.003 and f.report["native_parking"]["north_dock"]["native_drive_writes"]==0,
            five_finished_parts=(len(final_errors)==5 and f.tray.assembled and f.tray.owner=="finished" and not f.fleet.check_holder()),
            complete_geometry=geometry_ok, final_hold=steps-actions[121]["physics_step_end"]==100,
            assembly_provenance=(f.report["assembly_executed"] is (not cold) and f.report["assembly_is_preset"] is cold))
        if end == "stay":
            gates["stayed_at_yield"] = (trigger is None and actions[119]["result"]["assembly"] is None
                and motion_calls==0 and parked["assembly"]["native_drive_writes"]==0
                and self.stay_drift<.002 and self.stay_yaw<.015)
        else:
            gates["concurrent_return"] = bool(crossing and trigger and crossing["physics_step"]==trigger["physics_step"]
                and trigger["cart_xy"][1]>=TRIGGERS[end] and trigger["north_speed_m_s"]>0
                and cart["start_step"]<trigger["physics_step"]<cart["end_step"] and destination["stopped"])
        symmetry = actions[121]["result"]["place"]["arm_centering"]
        stand_y = float(f.scene.finished_target[1,3])
        position = symmetry["base_xy_yaw"]
        from itertools import product
        lo,hi = f.scene.deck_bounds
        deck = f.scene.deck.get_pose()
        corners = np.array(list(product(*zip(lo,hi)))) @ deck[:3,:3].T + deck[:3,3]
        gap = float(position[1]-corners[:,1].max())
        gates["symmetric_unload"] = symmetry["passed"] and abs(position[1]-stand_y)<.012 and gap>=.45
        if tail:
            gates["measured_seed"] = f.report["tail_initialization"]["first_frame_verified"]
        trace = f.receiver_trace
        trace.close()
        gates["receiver_geometry_every_tick"] = (trace.meta["first_step"]==actions[120]["physics_step_start"]
            and trace.meta["last_step"]==steps and trace.meta["rows"]==steps-trace.meta["first_step"]+1)
        extra = f.report["post_full_scene_guard"]
        gates["post_cart_load_fcl"] = bool(extra["passed"] and extra["samples"]==steps//12-self.origin//12
                                           and extra["maximum_external_penetration_m"]==0.)
        post_start = actions[max(115,ids[0])]["physics_step_start"]
        result = dict(finished_placement_base_y_m=position[1],arm_centering=symmetry,
            placement_center_to_deck_edge_m=gap,passed=all(gates.values()),gates={k:bool(v) for k,v in gates.items()},action_ids=ids,
            physics_hz=240,post_ticks=steps-post_start,
            post_simulated_seconds=(steps-post_start)/240,
            cart_reverse_commands=f.audit.cart["reverse_commands"],max_cart_backslide_m=drift,
            board_to_deck_gap_m=reload["board_to_deck_gap_m"],reload=reload,yield_pose=f.report["west_yield"],
            north_cart_xy=north.tolist(),cross_track_error_m=self.cross,
            transit_seconds=(cart["end_step"]-cart["start_step"])/240,
            cart_velocity_profile=dict(file="post_assembly_ticks.csv",sample_count=self.line_ticks,
                north_m_s_percentiles=dict(zip(("min","p05","median","p95","max"),np.percentile(self.speeds,[0,5,50,95,100]).tolist()))),
            longest_interior_stall_ticks=self.longest_stall, longest_interior_stall_seconds=self.longest_stall/240,
            stall_definition="Consecutive interior ticks with measured planar speed below 0.015 m/s",
            slow_north_speed_threshold_m_s=.015, longest_slow_north_ticks=self.longest_slow,
            interior_zero_forward_commands=self.interior_zero_targets,
            minimum_interior_one_second_advance_m=self.minimum_one_second_advance,
            tail_end=end,concurrent_trigger=trigger,final_assembly_pose=destination,unload_ticks=self.unload_ticks,
            cart_launch_delay_ticks=cart["start_step"]-launch,first_forward_command_step=self.first_drive_step,
            measured_motion_threshold_m_s=.005,idle_wait_s=idle,finished_prepare=prep,
            finished_ready_margin_s=(self.dock_entry_step-prep["end_step"])/240 if self.dock_entry_step is not None else None,
            receiver_wait_y_range_m=[self.receiver_min_y,self.receiver_max_y],minimum_receiver_cart_center_y_gap_m=self.receiver_min_gap,
            assembly_motion_command_calls=motion_calls,stay_max_drift_m=self.stay_drift if end=="stay" else None,
            shelf_seconds_after_cart_dock=max(0,actions[119]["result"]["assembly"]["stopped_step"]-cart["end_step"])/240 if end=="shelf" else None,
            north_dock_native_drive_writes=f.report["native_parking"]["north_dock"]["native_drive_writes"],
            cart_movement_during_unload_m=self.drift,final_owner=f.tray.owner,holder=f.fleet.check_holder(),
            final_part_errors=final_errors,geometry_samples=guard["samples"],exact_checks=guard["exact_checks"],
            maximum_external_penetration_m=guard["maximum_external_penetration_m"])
        if end == "clearing":
            result["final_clearing"] = destination
        f.report["post_verification"] = result
        if not result["passed"]:
            raise RuntimeError("Post assembly acceptance failed: "+str(gates))
        return result


def install_geometry(flow):
    """Use the full guard's freshly updated native FCL shapes on every 12th tick."""
    import fcl
    from pre_assembly_geometry import accepted_work_support, inactive_deck_collider
    graph = flow.host.transport_geometry_guard07
    rows = graph["rows"]
    kinds = [r["object"] for r in rows]
    cargo = {"optical_board","fabrica_fixture","carrier_hardware",
             *("fabrica_beam_"+str(i) for i in (0,1,2,3,6))}
    cart = {"e2e_logistics:zm_robot","owned_cart_display"}
    moving = cargo | cart
    ground = set(flow.cert["input_geometry"]["support_surfaces"])
    pairs = [(i,j) for i,k in enumerate(kinds) if k in moving for j,b in enumerate(kinds)
             if (b not in moving or (k in cargo and b in cart)) and rows[j]["prim"] not in ground]
    indices = np.asarray(pairs,dtype=int)
    stats = flow.report["post_full_scene_guard"] = dict(samples=0,exact_checks=0,passed=None,
        scene_meshes=len(rows),maximum_external_penetration_m=0.,closest_within_5mm={})
    def check():
        if not getattr(flow.audit,"post_active",False) or flow.r.budget.steps%12:
            return
        a,b = graph["boxes"][indices[:,0]],graph["boxes"][indices[:,1]]
        gap = np.maximum(np.maximum(a[:,0]-b[:,1],b[:,0]-a[:,1]),0.)
        for i,j in indices[np.einsum("ij,ij->i",gap,gap) <= .005**2]:
            a,b = rows[i],rows[j]
            if inactive_deck_collider(flow.host, a, b):
                continue
            if accepted_work_support(flow.host,a,b,graph["boxes"][[i,j]]):
                continue
            if a["prim"].endswith(("/Handle_left","/Handle_right")) and "gripper" in b["body"]:
                side = a["prim"].rsplit("_",1)[-1]
                if side+"_arm_gripper" in b["body"]:
                    continue
            first,second = graph["shapes"][i],graph["shapes"][j]
            d = float(fcl.distance(first,second))
            stats["exact_checks"] += 1
            old = stats["closest_within_5mm"].get(flow.audit.phase)
            if old is None or d*1000 < old["distance_mm"]:
                stats["closest_within_5mm"][flow.audit.phase] = dict(distance_mm=d*1000,pair=[a["prim"],b["prim"]],step=flow.r.budget.steps)
            if not math.isfinite(d):
                raise RuntimeError("Nonfinite post-assembly FCL distance")
            if d <= 0.:
                contacts = fcl.CollisionResult()
                hit = fcl.collide(first,second,fcl.CollisionRequest(enable_contact=True,num_max_contacts=8),contacts)
                depth = max((float(c.penetration_depth) for c in contacts.contacts), default=0.)
                if hit and depth>1e-6:
                    stats.update(passed=False,maximum_external_penetration_m=depth,
                                 failure=dict(pair=[a["prim"],b["prim"]],step=flow.r.budget.steps))
                    raise RuntimeError("Post-assembly full-scene collision "+str(stats["failure"]))
        stats["samples"] += 1
        stats["passed"] = True
    flow.r.register_after_step("post_cart_load_full_scene_fcl",check)
