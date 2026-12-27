"""Issued Action 119 base paths, parking poses and tracking tolerances in world metres."""
import math

TAIL_ENDS = ("stay", "shelf", "clearing")
SOUTH = -math.pi / 2
YIELD = (-.36, 1.58, 0.)
FINISH = (1.48, 5.65)
CLEARING = (1.48, -.30, SOUTH)
SHELF = (-.415, -3.06, SOUTH)
WAIT_MIN, WAIT_MAX = 6.866, 7.00
TRACK_XY, TRACK_YAW = .020, .020
TARGETS = {"stay": YIELD, "shelf": SHELF, "clearing": CLEARING}
TRIGGERS = {"stay": None, "shelf": 2.60, "clearing": 2.80}
SHELF_LINEAR = (.58,.50,.003)  # speed, acceleration, arrival tolerance
SHELF_ANGULAR = (.75,.75,.005)
RED_BOX = (.705, .765, .615, .730)


def route(end, shelf=SHELF):
    if end == "stay":
        return (YIELD,)
    east = (FINISH[0], YIELD[1], 0.)
    south = (*east[:2], SOUTH)
    if end == "clearing":
        return (YIELD, east, south, CLEARING)
    if end != "shelf":
        raise ValueError(f"Unknown tail end {end}")
    corner = (FINISH[0], shelf[1], SOUTH)
    return (YIELD, east, south, corner, (*corner[:2], -math.pi),
            (*shelf[:2], -math.pi), shelf)


def recorded_end(report, requested=None):
    # Recordings produced before variants always returned to the clearing.
    end = report.get("trajectory_revision", {}).get("tail_end", "clearing")
    verified = report.get("post_verification", {}).get("tail_end", end)
    if end not in TAIL_ENDS or verified != end or requested not in (None, end):
        raise ValueError(f"Tail end differs from recording ({end}, verified {verified}, requested {requested})")
    return end


def shelf_speed(remaining, last_speed, limit, acceleration, dt):
    requested = math.copysign(min(limit, math.sqrt(2*acceleration*abs(remaining)),
                                  max(.045,2*abs(remaining))), remaining)
    return last_speed + max(-acceleration*dt,min(acceleration*dt,requested-last_speed))
