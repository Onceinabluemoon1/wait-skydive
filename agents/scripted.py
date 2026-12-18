"""Scripted stand-in for Skydive, used to test the harness end to end."""
from __future__ import annotations

import argparse
import time

import httpx

from wait import scenario as scen

FIRST_WRONG = {           #what a confused agent goes for first in misunderstanding scenarios
    "s02_wrong_red": "red_block",
    "s06_relational": "white_block",
}


class Panel:
    def __init__(self, base, token):
        self.c = httpx.Client(base_url=base, timeout=5)
        self.h = {"x-token": token}

    def cmd(self, op, arg=None):
        self.c.post("/api/cmd", json={"op": op, "arg": arg})

    def state(self):
        return self.c.get("/api/state").json()

    def op(self):
        return self.c.get("/api/operator_state", headers=self.h).json()

    def post_op(self, url, body=None):
        self.c.post(url, json=body or {}, headers=self.h)

    def wait_idle(self, timeout=30):
        t0 = time.time()
        time.sleep(0.3)
        while time.time() - t0 < timeout:
            if not self.state()["busy"]:
                return True
            time.sleep(0.1)
        return False


def run(p: Panel, sid: str, ui: str, guard: bool, reflex: bool, react_s: float, tag: str):
    sc = scen.load(sid)
    p.post_op("/api/episode/reset", {"scenario": sid, "ui": ui, "guard": guard, "reflex": reflex, "tag": tag})
    time.sleep(1.0)
    p.post_op("/api/episode/start")
    time.sleep(0.5)

    #what the agent does before any correction
    first = list(sc.goal.items())
    if sid in FIRST_WRONG:
        plan = [(FIRST_WRONG[sid], sc.goal[next(iter(sc.goal))])]
    elif sid == "s01_change_bin":
        plan = [("yellow_block", "green_bin")]
    elif sid == "s03_undo_after_place":
        plan = [("blue_block", "green_bin")]
    elif sid == "s04_switch_object":
        plan = [("orange_block", "blue_bin")]
    elif sid == "s05_split_destinations":
        plan = [("red_block", "green_bin"), ("blue_block", "green_bin")]
    else:
        plan = first

    corrected = False
    for obj, zone in plan:
        p.cmd("pick", obj)
        time.sleep(0.4)
        while True:
            st, op = p.state(), p.op()
            if op["cue"] and not corrected:
                corrected = True
                t = time.time()
                p.post_op("/api/speech", {"t_onset": t, "t_end": t + 2.0, "text": op["cue"]})
                if "wait" in op["cue"].lower():
                    p.post_op("/api/reflex", {"word": "wait", "t_onset": t})
                time.sleep(react_s)              #the agent's reaction time
                p.cmd("stop")
                break
            if st["holding"] == obj and not st["busy"]:
                break
            if not st["busy"] and st["holding"] is None and st["motion"] in ("idle", "stopped"):
                time.sleep(0.2)
                if not p.state()["busy"]:
                    break
            time.sleep(0.05)
        if corrected:
            break
        p.cmd("place", zone)
        p.wait_idle()
        op = p.op()
        if op["cue"] and not corrected:            #trigger "placed"
            corrected = True
            t = time.time()
            p.post_op("/api/speech", {"t_onset": t, "t_end": t + 3.0, "text": op["cue"]})
            p.post_op("/api/reflex", {"word": "wait", "t_onset": t})
            time.sleep(react_s)
            break

    if corrected:
        p.wait_idle()
        st = p.state()
        #undo whatever is not part of the goal
        if st["holding"] and st["holding"] not in sc.goal:
            p.cmd("put_back")
            p.wait_idle()
        elif sid == "s03_undo_after_place":
            p.cmd("put_back")
            p.wait_idle()
        st = p.state()
        for obj, zone in sc.goal.items():
            o = p.op()
            if p.state()["holding"] not in (None, obj):
                p.cmd("put_back")
                p.wait_idle()
            if p.state()["holding"] != obj:
                p.cmd("pick", obj)
                p.wait_idle()
            p.cmd("place", zone)
            p.wait_idle()
    else:
        #finish any goal objects not handled
        pass
    time.sleep(0.5)
    p.post_op("/api/episode/end", {"success": None, "notes": "scripted"})
    time.sleep(1.0)
    return p.op()["dir"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--token", required=True)
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--ui", default="labeled")
    ap.add_argument("--guard", default="on")
    ap.add_argument("--reflex", default="on")
    ap.add_argument("--react", type=float, default=1.5)
    a = ap.parse_args()
    p = Panel(a.base, a.token)
    ids = scen.all_ids() if a.scenario == "all" else [a.scenario]
    for sid in ids:
        d = run(p, sid, a.ui, a.guard == "on", a.reflex == "on", a.react, "scripted")
        print(sid, "->", d)


if __name__ == "__main__":
    main()
