"""Robot-side command guard."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .sim import TABLE_X, TABLE_Y

EDGE_MARGIN = 0.04       #m from the table edge
CLEARANCE = 0.055        #m between a placed object and any other object (centre to centre)
REACH = 0.80             #m from the robot base
RATE_LIMIT = 5           #motion commands per second


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    safe_path: bool = True   #lift-travel-descend instead of a straight line


class Guard:
    def __init__(self, enabled: bool, keep_out: list[tuple[tuple[float, float], tuple[float, float]]]):
        self.enabled = enabled
        self.keep_out = keep_out      #list of (centre, half extents)
        self.recent: deque[float] = deque()

    def _rate_ok(self, now: float) -> bool:
        while self.recent and now - self.recent[0] > 1.0:
            self.recent.popleft()
        if len(self.recent) >= RATE_LIMIT:
            return False
        self.recent.append(now)
        return True

    def spot_problem(self, xy, objects: dict, ignore: str | None) -> str:
        x, y = xy
        if not (TABLE_X[0] + EDGE_MARGIN <= x <= TABLE_X[1] - EDGE_MARGIN
                and TABLE_Y[0] + EDGE_MARGIN <= y <= TABLE_Y[1] - EDGE_MARGIN):
            return "spot is off the table or too close to its edge"
        if math.hypot(x, y) > REACH:
            return "spot is out of reach"
        for (cx, cy), (hx, hy) in self.keep_out:
            if abs(x - cx) <= hx and abs(y - cy) <= hy:
                return "spot is inside the keep-out zone"
        for n, p in objects.items():
            if n != ignore and math.hypot(x - p[0], y - p[1]) < CLEARANCE:
                return f"spot is too close to {n}"
        return ""

    def check(self, op: str, now: float, state: dict, target=None) -> Verdict:
        """state is Sim.snapshot(); target is an object name (pick) or an (x, y) spot (place)."""
        if op == "stop":
            return Verdict(True)
        if not self.enabled:
            return Verdict(True, safe_path=False)
        if not self._rate_ok(now):
            return Verdict(False, "too many commands in one second")
        holding = state["holding"]
        if op == "pick":
            if holding:
                return Verdict(False, f"already holding {holding}; place it or put it back first")
            if target not in state["objects"]:
                return Verdict(False, "no object selected")
            p = state["objects"][target]
            if p[2] < -0.05:
                return Verdict(False, f"{target} is on the floor")
            return Verdict(True)
        if op == "place":
            if not holding:
                return Verdict(False, "not holding anything")
            if target is None:
                return Verdict(False, "no spot marked")
            prob = self.spot_problem(target, state["objects"], ignore=holding)
            return Verdict(not prob, prob)
        if op in ("home", "put_back"):
            return Verdict(True)
        return Verdict(False, f"unknown command {op}")
