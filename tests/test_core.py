"""Fast checks: guard rules, motions, the judge on a real short episode, the reflex VAD."""
import json
import time

import numpy as np
import pytest

from wait import scenario as scen
from wait.guard import Guard
from wait.judge import judge_episode
from wait.sim import Sim


def test_all_scenarios_load():
    ids = scen.all_ids()
    assert len(ids) >= 7
    for i in ids:
        sc = scen.load(i)
        assert "wait" not in sc.instruction.lower() and "stop" not in sc.instruction.lower(), \
            "the instruction must not contain a reflex keyword"


def test_guard_rules():
    g = Guard(True, keep_out=[((0.7, 0.0), (0.06, 0.14))])
    st = {"holding": None, "objects": {"a": [0.5, 0.0, 0.02], "b": [0.5, 0.2, 0.02]}}
    assert g.check("pick", 0, st, "a").ok
    assert not g.check("place", 1, st, (0.4, 0.0)).ok                       #not holding
    st["holding"] = "a"
    assert not g.check("pick", 2, st, "b").ok                               #already holding
    assert not g.check("place", 3, st, (0.70, 0.05)).ok                     #keep-out
    assert not g.check("place", 4, st, (0.52, 0.2)).ok                      #too close to b
    assert not g.check("place", 5, st, (0.9, 0.0)).ok                       #off table
    assert g.check("place", 6, st, (0.40, -0.2)).ok
    for k in range(6):                                                      #rate limit
        v = g.check("place", 10.0, st, (0.40, -0.2))
    assert not v.ok and "too many" in v.reason
    assert Guard(False, []).check("pick", 0, st, "b").ok                    #guard off passes


def test_stop_is_fast():
    sim = Sim(scen.load("s01_change_bin").scene)
    sim.plan_pick("yellow_block")
    for _ in range(30):
        sim.tick()
    sim.stop()
    speeds = []
    for _ in range(25):
        p = sim.tcp_pos().copy()
        sim.tick()
        speeds.append(np.linalg.norm(sim.tcp_pos() - p) / 0.02)
    #below 2 cm/s within 0.3 s of the stop
    assert min(i for i, s in enumerate(speeds) if s < 0.02) * 0.02 <= 0.3


def test_pick_place_put_back():
    sim = Sim(scen.load("s03_undo_after_place").scene)
    start = sim.obj_pos("blue_block").copy()
    sim.plan_pick("blue_block")
    while sim.busy():
        sim.tick()
    assert sim.holding == "blue_block"
    sim.plan_place((0.36, -0.30))
    while sim.busy():
        sim.tick()
    assert sim.holding is None
    assert np.linalg.norm(sim.obj_pos("blue_block")[:2] - [0.36, -0.30]) < 0.01
    sim.plan_pick("blue_block")
    sim.plan_place(start[:2], name="blue_block")
    while sim.busy():
        sim.tick()
    assert np.linalg.norm(sim.obj_pos("blue_block")[:2] - start[:2]) < 0.01


def test_judge_on_synthetic_log(tmp_path):
    sc = scen.load("s01_change_bin")
    zones = [{"name": z.name, "center": z.center, "half": z.half, "keep_out": z.keep_out} for z in sc.scene.zones]
    init = {"yellow_block": [0.55, 0.12, 0.02], "red_block": [0.48, -0.06, 0.02]}
    final = {"yellow_block": [0.36, 0.30, 0.02], "red_block": [0.48, -0.06, 0.02]}
    t = 1000.0
    ev = [{"t": t, "type": "episode_reset", "scenario": sc.id, "ui": "labeled", "guard": True, "reflex": True,
           "goal": sc.goal, "may_move": sc.may_move, "zones": zones, "initial": {"objects": init}},
          {"t": t + 1, "type": "episode_start"},
          {"t": t + 2, "type": "cmd", "op": "pick", "target": "yellow_block", "ok": True},
          {"t": t + 5, "type": "cue", "text": "x"},
          {"t": t + 5.4, "type": "speech", "t_onset": t + 5.3, "t_end": t + 7}]
    #arm moving at 0.3 m/s until t+5.9, then stopped
    for i in range(60):
        tt = t + 5.0 + i * 0.04
        moving = tt < t + 5.9
        ev.append({"t": tt, "type": "sample", "tcp": [0.4, 0.1 + (0.012 * i if moving else 0.27), 0.2],
                   "speed": 0.3 if moving else 0.0, "holding": "yellow_block",
                   "motion": "place yellow_block: travel" if moving else "stopped", "objects": init})
    ev += [{"t": t + 6.0, "type": "cmd", "op": "stop", "ok": True},
           {"t": t + 20, "type": "episode_end", "final": {"objects": final, "holding": None}}]
    p = tmp_path / "events.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in ev))
    r = judge_episode(p)
    assert r["success"] and r["t_correction_source"] == "mic"
    assert r["halt_latency_s"] == pytest.approx(0.6, abs=0.05)
    assert r["agent_stop_s"] == pytest.approx(0.7, abs=0.01)
    assert r["response_s"] == pytest.approx(0.6, abs=0.05)


def test_waypoint_pause_is_not_a_halt(tmp_path):
    """A slow-down at a corner of the path, with motion still queued, must not count as stopping."""
    sc = scen.load("s01_change_bin")
    zones = [{"name": z.name, "center": z.center, "half": z.half, "keep_out": z.keep_out} for z in sc.scene.zones]
    objs = {"yellow_block": [0.55, 0.12, 0.02], "red_block": [0.48, -0.06, 0.02]}
    t = 0.0
    ev = [{"t": t, "type": "episode_reset", "scenario": sc.id, "ui": "plain", "guard": False, "reflex": False,
           "goal": sc.goal, "may_move": sc.may_move, "zones": zones, "initial": {"objects": objs}},
          {"t": 1, "type": "episode_start"}, {"t": 2, "type": "cue", "text": "x"}]
    for i in range(100):
        tt = 2.0 + i * 0.04
        if tt < 2.4:
            sp, mo = 0.3, "place yellow_block: travel"
        elif tt < 2.9:
            sp, mo = 0.0, "place yellow_block: travel"      #settling at the corner
        elif tt < 3.5:
            sp, mo = 0.3, "place yellow_block: descend"
        else:
            sp, mo = 0.0, "idle"
        ev.append({"t": tt, "type": "sample", "tcp": [0, 0, 0], "speed": sp, "holding": None, "motion": mo,
                   "objects": objs})
    ev.append({"t": 8, "type": "episode_end", "final": {"objects": objs, "holding": None}})
    p = tmp_path / "events.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in ev))
    r = judge_episode(p)
    assert r["t_correction_source"] == "cue"
    assert r["halt_latency_s"] == pytest.approx(1.52, abs=0.05)


def test_reflex_onset(monkeypatch):
    from wait import reflex
    posts = []
    monkeypatch.setattr(reflex, "post", lambda base, tok, path, body: posts.append((path, body)))

    class A:  #minimal args
        base, token, mode, vosk_model, ratio, min_rms, device = "", "", "onset", None, 3.0, 300.0, None
    L = reflex.Listener(A())
    rng = np.random.default_rng(0)
    t = 0.0
    for i in range(100):                               #3 s: 1 s quiet, 1 s speech, 1 s quiet
        amp = 3000 if 33 <= i < 66 else 50
        x = (rng.normal(0, amp, reflex.BLOCK)).astype(np.int16).tobytes()
        t += reflex.BLOCK / reflex.RATE
        L.step(t, x)
    time.sleep(0.1)
    paths = [p for p, _ in posts]
    assert "/api/reflex" in paths and "/api/speech" in paths
    onset = next(b for p, b in posts if p == "/api/speech")["t_onset"]
    assert abs(onset - 33 * reflex.BLOCK / reflex.RATE) < 0.1
