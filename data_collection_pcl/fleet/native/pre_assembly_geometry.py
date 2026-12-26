"""Gate 2 clearance checks on the refreshed shapes of complete_transport_guard07."""

import math

import numpy as np


MAT = "/World/T1AssemblyPorting/StandardCell/Mat"


def inactive_deck_collider(host, *rows):
    """The opt-in contact surface only exists physically during the free-board trial."""
    path = getattr(host, "r1_deck_path", None)
    return (path is not None and any(row["prim"] == path for row in rows)
            and host.r1_deck.Get() is False)


def accepted_work_support(host, actor, obstacle, boxes):
    """Only the board's underside can register on the horizontal original WORK mat."""
    if (host.pre_assembly_audit.phase not in ("work_placement","assembly_control","post_work","post_pick","cold_work") or actor["object"] != "optical_board"
            or obstacle["prim"] != MAT):
        return False
    board, mat = boxes
    if np.any(np.minimum(board[1,:2],mat[1,:2]) < np.maximum(board[0,:2],mat[0,:2])):
        return False
    signed_height = float(board[0, 2] - mat[1, 2])
    if signed_height < -.0005:
        raise RuntimeError("Board exceeded original WORK support tolerance")
    host.report["work_mat_contact_samples"] = host.report.get("work_mat_contact_samples", 0)+1
    return True


def install_margins(flow):
    import fcl

    graph = flow.host.transport_geometry_guard07
    rows, shapes = graph["rows"], graph["shapes"]
    ground = set(flow.cert["input_geometry"]["support_surfaces"])
    load = {"optical_board", "fabrica_fixture", "carrier_hardware", *flow.tray.transport_joints}
    cart = {"e2e_logistics:zm_robot", "owned_cart_display"}
    assembly = {"e2e_logistics:quanta_assembly"}
    adjacency = {tuple(r["nominal"]["pair"]): r["sampled"]["required_mm"]/1000
                 for r in flow.cert["segments"]["place_at_work"]["original_work_adjacencies"]}
    stats = flow.report["pre_assembly_clearance"] = dict(samples={}, checked_pairs=0, passed=None,
        distances="FCL on current mesh poses every 12 ticks; nominal WORK support neighbours use their registered gaps",
        nearest_within_probe_m={})
    def indices(kinds):
        return np.array([i for i,r in enumerate(rows) if r["object"] in kinds], dtype=int)
    options = {}
    for phase, moving, excluded in (
            ("approach", cart | load, cart | load),
            ("loaded_transport", assembly | load, assembly | load),
            ("pickup", assembly | load, assembly | load),
            ("tuck", assembly | load, assembly | load),
            ("work_placement", assembly | load, assembly | load)):
        fixed = [i for i,r in enumerate(rows) if r["object"] not in excluded and r["prim"] not in ground]
        options[phase] = indices(moving), np.array(fixed, dtype=int)
    if not all(any(r["prim"] == path for r in rows) for path in (MAT, MAT.replace("/Mat","/Mount1"))):
        raise RuntimeError("Active workcell missing in the run's composed geometry")
    def check():
        phase = flow.audit.phase
        if phase not in options or flow.r.budget.steps % 12:
            return
        moving, fixed = options[phase]
        # The original guard has just refreshed all FCL transforms on this clock.
        boxes = graph["boxes"]
        a, b = boxes[moving], boxes[fixed]
        gap = np.maximum(np.maximum(a[:,None,0]-b[:,1], b[:,0]-a[:,None,1]), 0.)
        margin = .05 if phase == "approach" else .015
        near = np.where(np.einsum("ijk,ijk->ij", gap, gap) <= (margin+.005)**2)
        stats["samples"][phase] = stats["samples"].get(phase, 0)+1
        for left, right in zip(*near):
            i, j = moving[left], fixed[right]
            actor, obstacle = rows[i], rows[j]
            if inactive_deck_collider(flow.host, actor, obstacle):
                continue
            if accepted_work_support(flow.host, actor, obstacle, boxes[[i,j]]):
                continue
            pair = (actor["prim"], obstacle["prim"])
            required = adjacency.get(pair, margin) if phase == "work_placement" else margin
            # The deck is a handoff surface during vertical pickup. Keep a
            # pairwise no-intersection check for close cart hardware.
            if phase in ("pickup", "tuck") and obstacle["object"] == "owned_cart_display":
                required = 0.
            distance = float(fcl.distance(shapes[i], shapes[j]))
            stats["checked_pairs"] += 1
            old = stats["nearest_within_probe_m"].get(phase)
            if old is None or distance < old["m"]:
                stats["nearest_within_probe_m"][phase] = dict(m=distance, pair=pair, step=flow.r.budget.steps)
            intersecting = required == 0. and distance <= 1e-9 and fcl.collide(shapes[i], shapes[j])
            if not math.isfinite(distance) or distance < required or intersecting:
                stats.update(passed=False, failure=dict(pair=pair, phase=phase, distance_m=distance,
                                                       required_m=required, step=flow.r.budget.steps))
                raise RuntimeError("Native CAD clearance below gate: " + str(stats["failure"]))
        stats["passed"] = True
    flow.r.register_after_step("loaded_cart_and_workcell_clearance", check)
