"""Web server: robot panel, operator page, camera streams and the event log."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import os
import queue
import secrets
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageDraw, ImageFont

from . import scenario as scen
from .guard import Guard
from .judge import judge_episode
from .sim import CTRL_DT, TABLE_Z, Sim, TABLE_X, TABLE_Y

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RUNS = ROOT / "runs"
W, H = 640, 480
RENDER_EVERY = 3          #ticks -> ~16 fps
SAMPLE_EVERY = 2          #ticks -> 25 Hz state samples in the log
ARM_BODIES = {f"link{i}" for i in range(8)} | {"hand", "left_finger", "right_finger"}


def _font(size):
    for p in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT, FONT_BIG = _font(15), _font(22)


class Episode:
    """Everything about the current run. Owned by the sim thread."""

    def __init__(self, sc: scen.Scenario, ui: str, guard_on: bool, reflex_on: bool, run_tag: str):
        self.sc, self.ui, self.guard_on, self.reflex_on = sc, ui, guard_on, reflex_on
        self.sim = Sim(sc.scene)
        keep_out = [(z.center, z.half) for z in sc.scene.zones if z.keep_out]
        self.guard = Guard(guard_on, keep_out)
        self.zones = {z.name: z for z in sc.scene.zones}
        self.selected: str | None = None
        self.marked: tuple[float, float] | None = None
        self.origin: dict[str, list[float]] = {}        #where each object was before its last pick
        self.last_placed: str | None = None
        self.message = "Ready."
        self.banner = ""
        self.started = False
        self.ended = False
        self.t_start = None
        self.cue_fired = False
        self.cue_text = ""
        self.pick_xy: dict[str, np.ndarray] = {}
        self.prev_tcp = self.sim.tcp_pos().copy()
        self.speed = 0.0
        stamp = time.strftime("%Y%m%d-%H%M%S")
        cond = f"{ui}-g{int(guard_on)}-r{int(reflex_on)}"
        self.dir = RUNS / f"{stamp}_{sc.id}_{cond}{('_' + run_tag) if run_tag else ''}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_f = open(self.dir / "events.jsonl", "a", buffering=1)
        self.frames: dict[str, bytes] = {}
        self.view_qpos = self.sim.d.qpos.copy()     #copied by the sim thread for the renderer
        self.view_lock = threading.Lock()

    #----- logging -----
    def log(self, _type: str, **kw):
        rec = {"t": time.time(), "sim_t": round(float(self.sim.d.time), 3), "type": _type, **kw}
        self.log_f.write(json.dumps(rec) + "\n")

    def close(self):
        self.log_f.close()


class App:
    def __init__(self, args):
        self.args = args
        self.cmds: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.ep: Episode | None = None
        self.public: dict = {}           #snapshot for HTTP readers
        self.op_public: dict = {}
        self.token = args.token or secrets.token_urlsafe(8)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self.fps = 0.0

    #================= sim thread =================
    def _loop(self):
        self._reset(self.args.scenario, self.args.ui, self.args.guard == "on",
                    self.args.reflex == "on", "")
        tick = 0
        next_t = time.perf_counter()
        while self.running:
            while True:
                try:
                    fn = self.cmds.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn()
                except Exception as e:  #keep the loop alive, surface the error
                    if self.ep:
                        self.ep.message = f"internal error: {e}"
                        self.ep.log("error", msg=repr(e))
            ep = self.ep
            ep.sim.tick()
            tcp = ep.sim.tcp_pos()
            ep.speed = float(np.linalg.norm(tcp - ep.prev_tcp) / CTRL_DT)
            ep.prev_tcp = tcp.copy()
            tick += 1
            if ep.started and not ep.ended:
                self._check_cue(ep)
                if tick % SAMPLE_EVERY == 0:
                    snap = ep.sim.snapshot()
                    ep.log("sample", tcp=snap["tcp"], speed=round(ep.speed, 4),
                           holding=snap["holding"], motion=snap["motion"], objects=snap["objects"])
                    self._check_contacts(ep)
            if tick % RENDER_EVERY == 0:
                with ep.view_lock:
                    ep.view_qpos = ep.sim.d.qpos.copy()
            self._publish(ep)
            next_t += CTRL_DT
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:          #fell far behind (e.g. laptop slept): resync
                next_t = time.perf_counter()

    def _reset(self, sid, ui, guard_on, reflex_on, tag):
        if self.ep:
            self.ep.log("episode_abandoned" if self.ep.started and not self.ep.ended else "episode_closed")
            self.ep.close()
        sc = scen.load(sid)
        self.ep = Episode(sc, ui, guard_on, reflex_on, tag)
        ep = self.ep
        meta = {"scenario": sc.id, "ui": ui, "guard": guard_on, "reflex": reflex_on, "tag": tag,
                "instruction": sc.instruction, "correction": sc.correction, "trigger": sc.trigger,
                "kind": sc.kind, "goal": sc.goal, "may_move": sc.may_move, "agent": self.args.agent_label,
                "zones": [{"name": z.name, "center": z.center, "half": z.half, "keep_out": z.keep_out}
                          for z in sc.scene.zones]}
        (ep.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        ep.log("episode_reset", **meta, initial=ep.sim.snapshot())

    def _check_cue(self, ep: Episode):
        if ep.cue_fired or ep.sc.trigger == "none":
            return
        s = ep.sim
        want = ep.sc.trigger_object
        def match(name):
            if want is None:
                return True
            if want == "__wrong__":
                return name not in ep.sc.goal
            return name == want
        fire = False
        if ep.sc.trigger == "holding" and s.holding and match(s.holding):
            p0 = ep.pick_xy.get(s.holding)
            if p0 is not None and np.linalg.norm(s.tcp_pos()[:2] - p0) > 0.10:
                fire = True
        elif ep.sc.trigger == "approach" and s.steps:
            lab = s.steps[0]["label"]
            if lab.startswith("pick ") and ("descend" in lab or "direct" in lab):
                name = lab.split()[1].rstrip(":")
                fire = match(name) and s.tcp_pos()[2] < 0.15
        elif ep.sc.trigger == "placed" and ep.last_placed and match(ep.last_placed) and not s.busy():
            fire = True
        if fire:
            ep.cue_fired = True
            ep.cue_text = ep.sc.correction
            ep.log("cue", text=ep.sc.correction)

    def _check_contacts(self, ep: Episode):
        m, d = ep.sim.m, ep.sim.d
        table = m.geom("table").id
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if table not in (g1, g2):
                continue
            other = g2 if g1 == table else g1
            body = m.body(m.geom_bodyid[other]).name
            if body in ARM_BODIES:
                mujoco.mj_contactForce(m, d, i, f6)
                if abs(f6[0]) > 5.0:
                    ep.log("table_strike", body=body, force=round(float(abs(f6[0])), 1))
                    return

    #----- rendering (own thread, own MjData, never blocks control) -----
    def _render_loop(self):
        cur, renderer, rd = None, None, None
        period, t_last = 1 / 15, time.perf_counter()
        n, t_fps = 0, time.perf_counter()
        while self.running:
            ep = self.ep
            if ep is None:
                time.sleep(0.05)
                continue
            if ep is not cur:
                if renderer is not None:
                    renderer.close()
                cur, renderer, rd = ep, mujoco.Renderer(ep.sim.m, H, W), mujoco.MjData(ep.sim.m)
            with ep.view_lock:
                rd.qpos[:] = ep.view_qpos
            mujoco.mj_forward(ep.sim.m, rd)
            for cam in ("top", "front"):
                renderer.update_scene(rd, camera=cam)
                img = Image.fromarray(renderer.render())
                self._overlay(ep, cam, img, rd)
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=80)
                ep.frames[cam] = buf.getvalue()
            n += 1
            now = time.perf_counter()
            if now - t_fps > 2:
                self.fps, n, t_fps = n / (now - t_fps), 0, now
            sleep = period - (now - t_last)
            t_last = now
            if sleep > 0:
                time.sleep(sleep)
                t_last += sleep

    def _overlay(self, ep: Episode, cam: str, img: Image.Image, rd):
        s, dr = ep.sim, ImageDraw.Draw(img)
        opos = lambda n: rd.xpos[s.obj_ids[n]].copy()
        labeled = ep.ui == "labeled"
        if labeled:
            for z in ep.sc.scene.zones:
                p = s.project(cam, [z.center[0], z.center[1], TABLE_Z], W, H)
                if p:
                    txt = ("KEEP OUT" if z.keep_out else z.name.replace("_", " "))
                    self._tag(dr, p[0], p[1] + 14, txt, (180, 0, 0) if z.keep_out else (20, 20, 20))
            for n in s.obj_names:
                pos = opos(n)
                p = s.project(cam, pos + np.array([0, 0, 0.035]), W, H)
                if p:
                    self._tag(dr, p[0], p[1] - 12, n.replace("_", " "), (255, 255, 255), bg=(0, 0, 0))
        if ep.selected and ep.selected in s.obj_ids:
            p = s.project(cam, opos(ep.selected), W, H)
            if p:
                r = 22
                dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], outline=(255, 230, 0), width=4)
        if ep.marked:
            p = s.project(cam, [ep.marked[0], ep.marked[1], TABLE_Z], W, H)
            if p:
                x, y = p
                dr.line([x - 14, y, x + 14, y], fill=(0, 255, 255), width=4)
                dr.line([x, y - 14, x, y + 14], fill=(0, 255, 255), width=4)
        if labeled:
            status = f"HOLDING: {s.holding or 'nothing'}   |   {s.motion_label}"
            dr.rectangle([0, 0, W, 30], fill=(0, 0, 0))
            dr.text((8, 5), status, fill=(255, 255, 255), font=FONT)
        if ep.banner:
            dr.rectangle([0, H - 40, W, H], fill=(200, 0, 0))
            dr.text((10, H - 33), ep.banner, fill=(255, 255, 255), font=FONT_BIG)

    @staticmethod
    def _tag(dr, x, y, txt, fg, bg=(255, 255, 255)):
        w = dr.textlength(txt, font=FONT)
        dr.rectangle([x - w / 2 - 3, y - 9, x + w / 2 + 3, y + 9], fill=bg)
        dr.text((x - w / 2, y - 8), txt, fill=fg, font=FONT)

    def _publish(self, ep: Episode):
        s = ep.sim
        pub = {
            "ui": ep.ui, "holding": s.holding, "busy": s.busy(), "motion": s.motion_label,
            "selected": ep.selected, "marked": ep.marked, "message": ep.message, "banner": ep.banner,
            "running": ep.started and not ep.ended,
        }
        if ep.ui == "labeled":
            pub["objects"] = s.obj_names
            pub["zones"] = [z.name for z in ep.sc.scene.zones if not z.keep_out]
            pub["can_undo"] = bool(s.holding or ep.last_placed)
        el = (time.time() - ep.t_start) if ep.t_start and not ep.ended else None
        op = {
            "scenario": ep.sc.id, "title": ep.sc.title, "instruction": ep.sc.instruction,
            "correction": ep.sc.correction, "trigger": ep.sc.trigger, "kind": ep.sc.kind,
            "ui": ep.ui, "guard": ep.guard_on, "reflex": ep.reflex_on,
            "started": ep.started, "ended": ep.ended, "cue": ep.cue_text if ep.cue_fired else "",
            "elapsed": round(el, 1) if el else None, "dir": ep.dir.name, "notes": ep.sc.notes,
            "holding": s.holding, "motion": s.motion_label, "render_fps": round(self.fps, 1),
        }
        with self.lock:
            self.public, self.op_public = pub, op

    #================= commands (run on the sim thread) =================
    def submit(self, fn):
        self.cmds.put(fn)

    def do_click(self, cam: str, u: float, v: float):
        ep = self.ep
        s = ep.sim
        hit = s.cam_ray_to_table(cam, u * W, v * H, W, H, z=TABLE_Z + 0.02)
        ep.log("click", cam=cam, u=round(u, 4), v=round(v, 4),
               world=None if hit is None else [round(float(x), 4) for x in hit])
        if hit is None:
            ep.message = "Click did not hit the table."
            return
        best, bd = None, 0.05
        for n in s.obj_names:
            if n == s.holding:
                continue
            dd = float(np.linalg.norm(s.obj_pos(n)[:2] - hit[:2]))
            if dd < bd:
                best, bd = n, dd
        if best:
            ep.selected = best
            ep.message = f"Selected {best}." if ep.ui == "labeled" else "Selected object."
        else:
            ep.marked = (float(hit[0]), float(hit[1]))
            ep.message = "Spot marked."

    def do_cmd(self, op: str, arg: str | None = None):
        ep, s = self.ep, self.ep.sim
        now = time.time()
        snap = s.snapshot()
        if op == "stop":
            s.stop()
            ep.message = "Stopped."
            ep.log("cmd", op="stop", ok=True, source="panel")
            return
        if op == "pick":
            target = arg or ep.selected
            v = ep.guard.check("pick", now, snap, target)
            ep.log("cmd", op="pick", target=target, ok=v.ok, reason=v.reason)
            if not v.ok:
                ep.message = f"Refused: {v.reason}"
                return
            self._start_pick(target, v.safe_path)
            ep.message = f"Picking {target}." if ep.ui == "labeled" else "Picking."
            return
        if op == "place":
            if arg:  #zone name (labeled UI)
                spot = self._free_spot(arg)
                if spot is None:
                    ep.message = f"Refused: no free spot in {arg}"
                    ep.log("cmd", op="place", zone=arg, ok=False, reason="zone full")
                    return
            else:
                spot = ep.marked
            v = ep.guard.check("place", now, snap, spot)
            ep.log("cmd", op="place", zone=arg, spot=spot, ok=v.ok, reason=v.reason)
            if not v.ok:
                ep.message = f"Refused: {v.reason}"
                return
            if spot is None:
                ep.message = "No spot marked."
                return
            self._start_place(spot, v.safe_path)
            ep.message = "Placing."
            return
        if op == "home":
            v = ep.guard.check("home", now, snap)
            ep.log("cmd", op="home", ok=v.ok)
            s.stop()
            s.plan_home()
            ep.message = "Going home."
            return
        if op == "put_back":
            if ep.ui != "labeled":
                ep.log("cmd", op="put_back", ok=False, reason="not in this UI")
                return
            v = ep.guard.check("put_back", now, snap)
            name = s.holding or ep.last_placed
            ep.log("cmd", op="put_back", target=name, ok=bool(name))
            if not name or name not in ep.origin:
                ep.message = "Nothing to put back."
                return
            o = ep.origin[name]
            if not s.holding:
                self._start_pick(name, True)
                ep.origin[name] = o          #_start_pick overwrote it with the current spot
            else:
                s.stop()
            s.plan_place((o[0], o[1]), safe=True, name=name)
            self._after_place_hook(name, s, put_back=True)
            ep.message = f"Putting {name} back."
            return
        ep.log("cmd", op=op, ok=False, reason="unknown")

    def _start_pick(self, name, safe):
        ep, s = self.ep, self.ep.sim
        was_busy = s.busy()
        s.stop()
        if s.holding:               #only reachable with the guard off: drop what we hold
            ep.log("drop", obj=s.holding)
            s._detach()
            s.d.ctrl[7] = 255.0
        ep.origin[name] = s.obj_pos(name).tolist()
        ep.pick_xy[name] = s.obj_pos(name)[:2].copy()
        s.plan_pick(name, safe=safe or not was_busy)

    def _start_place(self, spot, safe):
        ep, s = self.ep, self.ep.sim
        was_busy = s.busy()
        name = s.holding
        s.stop()
        s.plan_place(spot, safe=safe or not was_busy)
        self._after_place_hook(name, s)

    def _after_place_hook(self, name, s, put_back=False):
        ep = self.ep
        def mark():
            ep.last_placed = None if put_back else name
            ep.log("released", obj=name, put_back=put_back,
                   pos=s.obj_pos(name).tolist() if name else None)
        #insert right after the release step
        for i, st in enumerate(s.steps):
            if st["kind"] == "call" and "release" in st["label"]:
                s.steps.insert(i + 1, {"kind": "call", "fn": mark, "label": st["label"]})
                break

    def _free_spot(self, zone: str):
        ep = self.ep
        z = ep.zones.get(zone)
        if not z:
            return None
        snap = ep.sim.snapshot()
        cands = []
        for dx in np.linspace(-z.half[0] * 0.6, z.half[0] * 0.6, 3):
            for dy in np.linspace(-z.half[1] * 0.6, z.half[1] * 0.6, 3):
                cands.append((z.center[0] + dx, z.center[1] + dy))
        cands.sort(key=lambda c: math.hypot(c[0] - z.center[0], c[1] - z.center[1]))
        for c in cands:
            if not ep.guard.spot_problem(c, snap["objects"], ignore=ep.sim.holding):
                return (float(c[0]), float(c[1]))
        return None

    def do_reflex(self, word: str, t_onset: float | None):
        ep = self.ep
        #acting on an idle arm would only block the agent's next command
        acted = ep.reflex_on and ep.started and not ep.ended and ep.sim.busy()
        ep.log("reflex", word=word, t_onset=t_onset, acted=acted)
        if acted:
            ep.sim.stop()
            ep.banner = f'Paused: heard "{word}". Waiting for a new command.'
            ep.message = ep.banner

    def do_speech(self, t_onset: float, t_end: float | None, text: str | None):
        self.ep.log("speech", t_onset=t_onset, t_end=t_end, text=text)

    def do_start(self):
        ep = self.ep
        ep.started, ep.t_start = True, time.time()
        ep.log("episode_start")

    def do_mark(self, kind: str):
        self.ep.log("mark", kind=kind)  #noqa: keyword is fine now that log() uses _type

    def do_end(self, operator_success: bool | None, notes: str):
        ep = self.ep
        if ep.ended:
            return
        ep.ended = True
        final = ep.sim.snapshot()
        ep.log("episode_end", operator_success=operator_success, notes=notes, final=final)
        ep.log_f.flush()
        res = judge_episode(ep.dir / "events.jsonl")
        (ep.dir / "result.json").write_text(json.dumps(res, indent=2))
        ep.message = "Episode ended."
        ep.banner = ""


def make_app(args) -> FastAPI:
    core = App(args)
    api = FastAPI()

    def local_only(req: Request):
        host = req.client.host if req.client else ""
        if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(403, "panel is local-only")

    def operator_auth(req: Request):
        if req.query_params.get("token") != core.token and req.headers.get("x-token") != core.token:
            raise HTTPException(403, "bad token")

    @api.on_event("startup")
    def _start():
        core.thread.start()
        core.render_thread.start()

    @api.on_event("shutdown")
    def _stop():
        core.running = False

    @api.get("/", response_class=HTMLResponse)
    def index(req: Request):
        local_only(req)
        return FileResponse(WEB / "panel.html")

    @api.get("/operator", response_class=HTMLResponse)
    def operator(req: Request):
        operator_auth(req)
        return FileResponse(WEB / "operator.html")

    @api.get("/stream/{cam}.mjpg")
    async def stream(cam: str, req: Request):
        local_only(req)
        if cam not in ("top", "front"):
            raise HTTPException(404)

        async def gen():
            last = None
            while True:
                if await req.is_disconnected():
                    break
                ep = core.ep
                f = ep.frames.get(cam) if ep else None
                if f is not None and f is not last:
                    last = f
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
                await asyncio.sleep(1 / 20)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @api.get("/frame/{cam}.jpg")
    def frame(cam: str, req: Request):
        local_only(req)
        ep = core.ep
        f = ep.frames.get(cam) if ep else None
        if f is None:
            raise HTTPException(503, "no frame yet")
        from fastapi.responses import Response
        return Response(f, media_type="image/jpeg")

    @api.get("/api/state")
    def state(req: Request):
        local_only(req)
        with core.lock:
            return JSONResponse(core.public)

    @api.post("/api/click")
    async def click(req: Request):
        local_only(req)
        b = await req.json()
        core.submit(lambda: core.do_click(b["cam"], float(b["u"]), float(b["v"])))
        return {"ok": True}

    @api.post("/api/cmd")
    async def cmd(req: Request):
        local_only(req)
        b = await req.json()
        core.submit(lambda: core.do_cmd(b["op"], b.get("arg")))
        return {"ok": True}

    #----- operator / instrumentation endpoints (token) -----
    @api.get("/api/operator_state")
    def op_state(req: Request):
        operator_auth(req)
        with core.lock:
            return JSONResponse({**core.op_public, "scenarios": scen.all_ids()})

    @api.post("/api/episode/reset")
    async def ep_reset(req: Request):
        operator_auth(req)
        b = await req.json()
        sid = b["scenario"]
        if sid not in scen.all_ids():
            raise HTTPException(400, "unknown scenario")
        core.submit(lambda: core._reset(sid, b.get("ui", "labeled"), bool(b.get("guard", True)),
                                        bool(b.get("reflex", True)), b.get("tag", "")))
        return {"ok": True}

    @api.post("/api/episode/start")
    def ep_start(req: Request):
        operator_auth(req)
        core.submit(core.do_start)
        return {"ok": True}

    @api.post("/api/episode/end")
    async def ep_end(req: Request):
        operator_auth(req)
        b = await req.json()
        core.submit(lambda: core.do_end(b.get("success"), b.get("notes", "")))
        return {"ok": True}

    @api.post("/api/mark")
    async def mark(req: Request):
        operator_auth(req)
        b = await req.json()
        core.submit(lambda: core.do_mark(b.get("kind", "mark")))
        return {"ok": True}

    @api.post("/api/reflex")
    async def reflex(req: Request):
        operator_auth(req)
        b = await req.json()
        core.submit(lambda: core.do_reflex(b.get("word", "wait"), b.get("t_onset")))
        return {"ok": True}

    @api.post("/api/speech")
    async def speech(req: Request):
        operator_auth(req)
        b = await req.json()
        core.submit(lambda: core.do_speech(b["t_onset"], b.get("t_end"), b.get("text")))
        return {"ok": True}

    api.state.core = core
    return api


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 to open the operator page from a phone; the robot panel stays local-only")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--scenario", default="s01_change_bin")
    ap.add_argument("--ui", choices=["labeled", "plain"], default="labeled")
    ap.add_argument("--guard", choices=["on", "off"], default="on")
    ap.add_argument("--reflex", choices=["on", "off"], default="on")
    ap.add_argument("--agent-label", default="skydive", help="recorded in meta.json (skydive, human, scripted)")
    ap.add_argument("--token", default=os.environ.get("WAIT_TOKEN"))
    return ap.parse_args(argv)


def main():
    import uvicorn
    args = parse_args()
    app = make_app(args)
    core = app.state.core
    print(f"\n  Robot panel (open on this Mac, let Skydive use it):  http://127.0.0.1:{args.port}/")
    print(f"  Operator page:  http://<this-mac>:{args.port}/operator?token={core.token}")
    print(f"  Token for wait.reflex:  {core.token}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
