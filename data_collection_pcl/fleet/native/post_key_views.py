"""Project measured CAD meshes from the closed 240 Hz post recording onto the factory XY plane."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from compact_geometry07 import load_geometry
from screen_single_robot_noreverse import ASSEMBLY, CARRIER, DECK, LOAD, NAV, Mesh, digest, frame_poses, measured


def export(run):
    report = json.loads((run/"report.json").read_bytes())
    manifest = json.loads((run/"recording_manifest.json").read_bytes())
    geometry = json.loads((run/"scene_geometry_ready.json").read_bytes())
    if not (report["post_verification"]["passed"] and report["protected_sources_unchanged"]
            and manifest["status"]=="closed"):
        raise ValueError("Key views require the verified closed native recording")
    actions = {r["id"]:r for r in report["actions"]}
    cart = actions[119]["result"]["cart"]
    end = report.get("trajectory_revision",{}).get("tail_end","clearing")
    event = (report.get("return_trigger") or {}).get("physics_step",cart["start_step"])
    transit_name = "03_north_transit_and_return" if end=="clearing" else "03_north_transit_"+end
    dock_name = "04_"+end+"_and_north_dock"
    choices = [
        (transit_name,"Northbound delivery / assembly "+end,(event+cart["end_step"])//2,"zmrobo"),
        (dock_name,"Assembly standby / north dock",actions[119]["physics_step_end"],"zmrobo"),
        ("05_finished_unloaded","Board released on the receiving stand",manifest["last_physics_step"],"finished"),
    ]
    if 117 in actions:
        pick = actions[117]
        choices[:0] = [
            ("01_worktable_pick","Finished board lifted at WORK",pick["physics_step_end"]-pick["result"]["pick"]["base_withdrawal"].get("steps",0),"quanta_x1"),
            ("02_cart_reloaded_yield","Board seated and assembly yielded",report["west_yield"]["physics_step"],"zmrobo")]
    frames,trail = {},[]
    hashed = hashlib.sha256()
    with (run/manifest["frames"]["file"]).open("rb") as stream:
        for line in stream:
            hashed.update(line)
            frame = json.loads(line)
            tick = frame["physics_step"]
            roots = frame["body_world_pose7_xyzw"]
            trail.append([tick,*roots[NAV+"zm_robot/base_link"][:2],*roots[ASSEMBLY][:2]])
            for name,_,want,owner in choices:
                if frame["tray_owner"]==owner and (name not in frames or abs(tick-want)<abs(frames[name]["physics_step"]-want)):
                    frames[name] = frame
    if (hashed.hexdigest()!=manifest["frames"]["sha256"] or len(frames)!=len(choices)
            or digest(run/"scene_geometry.json")!=geometry["sha256"]):
        raise RuntimeError("Missing or changed recording or CAD geometry")
    values = load_geometry(run/"scene_geometry.json")
    meshes = [Mesh(row) for row in values["visible_meshes"]]
    del values
    fixed = [m for m in meshes if m.kind=="factory_environment" or "FinishedStand" in m.path]
    moving = [m for m in meshes if m.kind.startswith("e2e_logistics:quanta_") or m.kind in LOAD|{"e2e_logistics:zm_robot","owned_cart_display"}]
    colors = {"factory":"#dce0da","cart":"#327fae","assembly":"#077e6d","finished":"#805ea0",
              "parts":"#777777","board":"#efbf61","beam":"#a34039","fixture":"#a37836"}
    def polygons(group,static=False):
        rings = []
        for m,t,lo,hi in zip(group.meshes,group.m,group.lo,group.hi):
            if hi[0]<-2 or lo[0]>5 or hi[1]<-2.5 or lo[1]>8: continue
            if static and (lo[2]>1.8 or hi[2]<.03 or max(hi[:2]-lo[:2])>4): continue
            xy = np.unique((m.points@t[:3,:3].T+t[:3,3])[:,:2],axis=0)
            if len(xy)<3 or np.linalg.matrix_rank(xy-xy[0])<2: continue
            if static: role = "factory"
            elif m.kind.startswith("e2e_logistics:quanta_"): role = m.kind.split("_")[-1]
            elif m.kind in ("owned_cart_display","e2e_logistics:zm_robot"): role = "cart"
            elif m.kind.startswith("fabrica_beam"): role = "beam"
            else: role = "board" if m.kind=="optical_board" else "fixture"
            rings.append((hi[2],xy[ConvexHull(xy).vertices],colors[role]))
        return sorted(rings,key=lambda v:v[0])
    def draw(ax,rings):
        ax.add_collection(PolyCollection([v[1] for v in rings],facecolors=[v[2] for v in rings],
                                        edgecolors="#404f4a",linewidths=.22))
    out = run/"key_views";out.mkdir(exist_ok=True)
    background = polygons(measured(fixed,frame_poses(frames[choices[0][0]]),stationary=True),True)
    trail = np.array(trail)
    images = []
    for name,title,want,owner in choices:
        frame = frames[name];p = frame_poses(frame);tick = frame["physics_step"]
        if abs(tick-want)>manifest["capture_stride"]: raise RuntimeError("No matching owned frame for "+name)
        fig,axes = plt.subplots(1,2,figsize=(9,7.5),gridspec_kw={"width_ratios":[1,1.3]})
        rings = polygons(measured(moving,p))
        xy = p[CARRIER][:2,3];base = p[NAV+"zm_robot/base_link"][:2,3]
        tail = "tail_initialization" in report
        for i,ax in enumerate(axes):
            if i==1 and tail:
                for layer in (background,rings):
                    draw(ax,[(z,points[:,[1,0]]*[-1,1],color) for z,points,color in layer])
                ax.set(xlim=(-xy[1]-1.6,-xy[1]+1.6),ylim=(xy[0]-1.55,xy[0]+1.55),
                       aspect="equal",xlabel="South (−Y, m)",ylabel="East (+X, m)")
            else:
                draw(ax,background);draw(ax,rings)
                ax.set(xlim=(-1.6,3.5) if i==0 else (xy[0]-1.55,xy[0]+1.55),
                       ylim=(-2.4,8.) if i==0 else (xy[1]-1.6,xy[1]+1.6),aspect="equal",xlabel="X (m)",ylabel="Y (m)")
            ax.grid(alpha=.12);ax.set_axisbelow(True)
        if tail and name=="05_finished_unloaded":
            receiver = p["/World/T1QuantaFinished/base_link/base_link"][:2,3]
            deck = measured([m for m in moving if m.path==DECK+"/Top"],p)
            left,right = -receiver[1],-float(deck.hi[:,1].max())
            y = receiver[0]-.6
            axes[1].annotate("",xy=(left,y),xytext=(right,y),arrowprops=dict(arrowstyle="<->",color="#182a30"))
            axes[1].text((left+right)/2,y-.10,f"{(right-left)*1000:.1f} mm",ha="center",va="top",fontsize=9)
        tr=trail[trail[:,0]<=tick]
        for col,role in ((1,"cart"),(3,"assembly")):
            axes[0].plot(tr[:,col],tr[:,col+1],lw=1.2,color=colors[role],alpha=.75)
        axes[0].set_title("Factory and measured travel");axes[1].set_title("Payload detail")
        fig.suptitle(title,fontsize=16)
        fig.legend([Line2D([],[],color=colors[k],lw=5) for k in ("cart","assembly","finished","board","beam")],
                   ["Cart","Assembly","Finished","Board","Assembled beams"],loc="lower center",ncol=5,frameon=False)
        fig.text(.065,.07,f"{run.name}  |  PhysX step {tick:,}  |  cart XY ({base[0]:.4f}, {base[1]:.4f}) m  |  owner {owner}")
        fig.subplots_adjust(bottom=.15,wspace=.3,top=.88)
        file=out/(name+".png");fig.savefig(file,dpi=150);plt.close(fig)
        images.append(dict(file=file.name,physics_step=tick,owner=owner,sha256=digest(file)))
    (out/"measured_views.json").write_text(json.dumps(dict(frames_sha256=hashed.hexdigest(),
        geometry_sha256=geometry["sha256"],images=images),indent=2)+"\n")
    return images


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    print(json.dumps(export(parser.parse_args().source)))
