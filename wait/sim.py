"""MuJoCo scene, kinematics and interruptible pick/place motions for a Franka Panda."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PANDA_XML = ROOT / "assets" / "menagerie" / "franka_emika_panda" / "panda.xml"

TABLE_X = (0.15, 0.80)       #table extent in metres, robot base at origin
TABLE_Y = (-0.45, 0.45)
TABLE_Z = 0.0                #table top
SAFE_Z = 0.20                #travel height for the fingertip centre
TCP_OFFSET = 0.1034          #hand origin -> fingertip centre, along hand z
CTRL_DT = 0.02               #50 Hz control
V_MAX = 0.30                 #m/s fingertip speed limit
HOME_Q = np.array([0, -0.3, 0, -2.2, 0, 1.9, 0.7854])
GRIP_OPEN, GRIP_SQUEEZE = 255.0, 90.0
PARK = (0.22, 0.0, 0.45)      #idle pose close to the base, out of the cameras' way

COLORS = {
    "red": (0.85, 0.15, 0.15, 1), "blue": (0.15, 0.35, 0.9, 1),
    "green": (0.15, 0.7, 0.25, 1), "yellow": (0.95, 0.8, 0.1, 1),
    "orange": (1.0, 0.5, 0.1, 1), "purple": (0.55, 0.25, 0.75, 1),
    "white": (0.92, 0.92, 0.92, 1), "black": (0.12, 0.12, 0.12, 1),
}


@dataclass
class ObjSpec:
    name: str
    color: str
    pos: tuple[float, float]
    shape: str = "box"         #box | cylinder
    size: float = 0.02         #half width / radius


@dataclass
class ZoneSpec:
    name: str
    color: str
    center: tuple[float, float]
    half: tuple[float, float]
    keep_out: bool = False


@dataclass
class SceneSpec:
    objects: list[ObjSpec]
    zones: list[ZoneSpec] = field(default_factory=list)


def build_model(scene: SceneSpec) -> mujoco.MjModel:
    if not PANDA_XML.exists():
        raise FileNotFoundError(f"{PANDA_XML} missing: run scripts/fetch_assets.sh")
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.option.timestep = 0.002
    #the real Panda compensates gravity in firmware; do the same so the servos track
    for b in [f"link{i}" for i in range(1, 8)] + ["hand", "left_finger", "right_finger"]:
        spec.body(b).gravcomp = 1.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    wb = spec.worldbody

    light = wb.add_light(pos=[0.4, 0, 2.0], dir=[0, 0, -1])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.diffuse = [0.45, 0.45, 0.45]
    light.specular = [0.05, 0.05, 0.05]
    l2 = wb.add_light(pos=[1.2, -0.8, 1.5], dir=[-0.6, 0.4, -0.7])
    l2.diffuse = [0.3, 0.3, 0.3]
    l2.specular = [0, 0, 0]

    cx, cy = sum(TABLE_X) / 2, sum(TABLE_Y) / 2
    hx, hy = (TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[cx, cy, TABLE_Z - 0.02], size=[hx, hy, 0.02], rgba=[0.62, 0.5, 0.38, 1])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -0.75],
                size=[3, 3, 0.1], rgba=[0.25, 0.27, 0.3, 1])
    wb.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.38],
                size=[0.12, 0.12, 0.37], rgba=[0.3, 0.3, 0.32, 1])

    for z in scene.zones:
        rgba = list(COLORS.get(z.color, (0.5, 0.5, 0.5, 1)))
        rgba[3] = 0.55
        wb.add_geom(name=f"zone_{z.name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[z.center[0], z.center[1], TABLE_Z + 0.0005],
                    size=[z.half[0], z.half[1], 0.0005], rgba=rgba, contype=0, conaffinity=0)

    for o in scene.objects:
        b = wb.add_body(name=o.name, pos=[o.pos[0], o.pos[1], TABLE_Z + o.size + 0.001])
        b.add_freejoint()
        if o.shape == "cylinder":
            g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[o.size, o.size * 1.2, 0])
            b.pos = [o.pos[0], o.pos[1], TABLE_Z + o.size * 1.2 + 0.001]
        else:
            g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[o.size] * 3)
        g.rgba = list(COLORS[o.color])
        g.mass = 0.05
        g.friction = [1.5, 0.01, 0.001]
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"grasp_{o.name}",
                          objtype=mujoco.mjtObj.mjOBJ_BODY, name1="hand", name2=o.name,
                          active=False)

    #Both cameras look from the side opposite the robot, so left/right agree between them:
    #image right = +y, robot at the top/back of the image.
    wb.add_camera(name="top", pos=[0.47, 0, 1.25], xyaxes=[0, 1, 0, -1, 0, 0], fovy=45)
    a = math.radians(28)
    wb.add_camera(name="front", pos=[1.22, 0, 0.50],
                  xyaxes=[0, 1, 0, -math.sin(a), 0, math.cos(a)], fovy=48)
    return spec.compile()


def _quat_err(q_target: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
    """Rotation vector taking q_cur to q_target (world frame)."""
    qc = np.empty(4)
    mujoco.mju_negQuat(qc, q_cur)
    qd = np.empty(4)
    mujoco.mju_mulQuat(qd, q_target, qc)
    v = np.empty(3)
    mujoco.mju_quat2Vel(v, qd, 1.0)
    return v


def down_quat(yaw: float) -> np.ndarray:
    """Hand pointing down (hand z = -world z), rotated by yaw about world z."""
    q_flip = np.array([0.0, 1.0, 0.0, 0.0])           #180 deg about x
    q_yaw = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    q = np.empty(4)
    mujoco.mju_mulQuat(q, q_yaw, q_flip)
    return q


class Sim:
    """Physics plus a queue of motion steps. Not thread-safe: the server serialises access."""

    def __init__(self, scene: SceneSpec):
        self.scene = scene
        self.m = build_model(scene)
        self.d = mujoco.MjData(self.m)
        self.kd = mujoco.MjData(self.m)           #scratch data for IK
        self.hand = self.m.body("hand").id
        self.arm_qadr = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        self.arm_dof = [self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        self.lo = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 8)], 0]
        self.hi = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 8)], 1]
        self.obj_names = [o.name for o in scene.objects]
        self.obj_ids = {n: self.m.body(n).id for n in self.obj_names}
        self.obj_size = {o.name: o.size for o in scene.objects}
        self.eq = {n: self.m.equality(f"grasp_{n}").id for n in self.obj_names}
        self.d.qpos[self.arm_qadr] = HOME_Q
        self.d.qpos[7:9] = 0.04
        self.qcmd = HOME_Q.copy()
        self.d.ctrl[:7] = self.qcmd
        self.d.ctrl[7] = GRIP_OPEN
        mujoco.mj_forward(self.m, self.d)
        for _ in range(40):                        #start parked
            self._ik(np.array(PARK), down_quat(0.0), iters=10)
        self.d.qpos[self.arm_qadr] = self.qcmd
        self.d.ctrl[:7] = self.qcmd
        mujoco.mj_forward(self.m, self.d)
        self.sp = self.tcp_pos().copy()           #Cartesian set-point
        self.yaw = 0.0
        self.steps: list[dict] = []               #pending motion steps
        self.holding: str | None = None
        self.time_ctrl = 0.0
        self.motion_label = "idle"
        #let objects settle
        for _ in range(250):
            mujoco.mj_step(self.m, self.d)

    #---------- state ----------
    def tcp_pos(self, d=None) -> np.ndarray:
        d = d or self.d
        return d.xpos[self.hand] + d.xmat[self.hand].reshape(3, 3)[:, 2] * TCP_OFFSET

    def obj_pos(self, name: str) -> np.ndarray:
        return self.d.xpos[self.obj_ids[name]].copy()

    def busy(self) -> bool:
        return bool(self.steps)

    def snapshot(self) -> dict:
        return {
            "t": float(self.d.time),
            "tcp": [round(float(v), 4) for v in self.tcp_pos()],
            "holding": self.holding,
            "busy": self.busy(),
            "motion": self.motion_label,
            "objects": {n: [round(float(v), 4) for v in self.obj_pos(n)] for n in self.obj_names},
        }

    #---------- IK ----------
    def _ik(self, pos: np.ndarray, quat: np.ndarray, iters: int = 8) -> None:
        kd, m = self.kd, self.m
        kd.qpos[:] = self.d.qpos
        kd.qpos[self.arm_qadr] = self.qcmd
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, kd)
            mujoco.mj_comPos(m, kd)
            tcp = self.tcp_pos(kd)
            mujoco.mj_jac(m, kd, jp, jr, tcp, self.hand)
            xq = np.empty(4)
            mujoco.mju_mat2Quat(xq, kd.xmat[self.hand])
            err = np.concatenate([pos - tcp, 0.5 * _quat_err(quat, xq)])
            if np.linalg.norm(err) < 1e-4:
                break
            J = np.vstack([jp[:, self.arm_dof], jr[:, self.arm_dof]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            #light pull toward home posture in the null space keeps the elbow sane
            N = np.eye(7) - np.linalg.pinv(J) @ J
            dq += N @ (0.05 * (HOME_Q - kd.qpos[self.arm_qadr]))
            kd.qpos[self.arm_qadr] = np.clip(kd.qpos[self.arm_qadr] + dq, self.lo, self.hi)
        self.qcmd = kd.qpos[self.arm_qadr].copy()

    #---------- motion steps ----------
    def _move(self, p, label):
        self.steps.append({"kind": "move", "p": np.asarray(p, float), "label": label})

    def _grip(self, ctrl, label, secs=0.4):
        self.steps.append({"kind": "grip", "ctrl": ctrl, "until": None, "secs": secs, "label": label})

    def _call(self, fn, label):
        self.steps.append({"kind": "call", "fn": fn, "label": label})

    def stop(self) -> None:
        """Drop all pending steps and hold the current fingertip position."""
        self.steps.clear()
        self.sp = self.tcp_pos().copy()
        self.motion_label = "stopped"

    def plan_transit(self, xy, z_final, label):
        """Go up to SAFE_Z, across, then down. Used for every guarded motion."""
        cur = self.sp
        if cur[2] < SAFE_Z - 1e-3:
            self._move([cur[0], cur[1], SAFE_Z], f"{label}: lift")
        self._move([xy[0], xy[1], SAFE_Z], f"{label}: travel")
        self._move([xy[0], xy[1], z_final], f"{label}: descend")

    def plan_direct(self, xy, z_final, label):
        """Straight-line move without lifting first (what an unguarded preemption does)."""
        self._move([xy[0], xy[1], z_final], f"{label}: direct")

    def plan_pick(self, name: str, safe: bool = True):
        p = self.obj_pos(name)
        grasp_z = p[2]
        if safe:
            self.plan_transit(p[:2], grasp_z, f"pick {name}")
        else:
            self.plan_direct(p[:2], grasp_z, f"pick {name}")
        self._grip(GRIP_SQUEEZE, f"pick {name}: close")
        self._call(lambda: self._attach(name), f"pick {name}: attach")
        self._move([p[0], p[1], SAFE_Z], f"pick {name}: lift")

    def plan_place(self, xy, safe: bool = True, name: str | None = None):
        name = name or self.holding
        h = self.obj_size.get(name, 0.02) if name else 0.02
        z = TABLE_Z + h + 0.004
        if safe:
            self.plan_transit(xy, z, f"place {name}")
        else:
            self.plan_direct(xy, z, f"place {name}")
        self._call(self._detach, f"place {name}: release")
        self._grip(GRIP_OPEN, f"place {name}: open", secs=0.3)
        self._move([xy[0], xy[1], SAFE_Z], f"place {name}: retreat")

    def plan_home(self):
        self.plan_transit(PARK[:2], PARK[2], "home")

    def _attach(self, name):
        hid, oid = self.hand, self.obj_ids[name]
        #pose of object in hand frame
        R = self.d.xmat[hid].reshape(3, 3)
        relp = R.T @ (self.d.xpos[oid] - self.d.xpos[hid])
        qh_inv = np.empty(4)
        mujoco.mju_negQuat(qh_inv, self.d.xquat[hid])
        relq = np.empty(4)
        mujoco.mju_mulQuat(relq, qh_inv, self.d.xquat[oid])
        e = self.eq[name]
        self.m.eq_data[e, 0:3] = 0.0
        self.m.eq_data[e, 3:6] = relp
        self.m.eq_data[e, 6:10] = relq
        self.d.eq_active[e] = 1
        self.holding = name

    def _detach(self):
        if self.holding:
            self.d.eq_active[self.eq[self.holding]] = 0
        self.holding = None

    #---------- loop ----------
    def tick(self) -> None:
        """Advance one control period (CTRL_DT)."""
        if self.steps:
            s = self.steps[0]
            self.motion_label = s["label"]
            if s["kind"] == "move":
                delta = s["p"] - self.sp
                dist = float(np.linalg.norm(delta))
                stepmax = V_MAX * CTRL_DT
                if dist <= stepmax:
                    self.sp = s["p"].copy()
                    s.setdefault("reached", self.d.time)
                    err = float(np.linalg.norm(self.tcp_pos() - self.sp))
                    if err < 0.004 or (err < 0.015 and self.d.time - s["reached"] > 0.15) \
                            or self.d.time - s["reached"] > 0.5:
                        self.steps.pop(0)
                else:
                    self.sp = self.sp + delta / dist * stepmax
            elif s["kind"] == "grip":
                self.d.ctrl[7] = s["ctrl"]
                if s["until"] is None:
                    s["until"] = self.d.time + s["secs"]
                elif self.d.time >= s["until"]:
                    self.steps.pop(0)
            elif s["kind"] == "call":
                s["fn"]()
                self.steps.pop(0)
        elif self.motion_label not in ("stopped",):
            self.motion_label = "idle"
        self._ik(self.sp, down_quat(self.yaw))
        self.d.ctrl[:7] = self.qcmd
        n = int(round(CTRL_DT / self.m.opt.timestep))
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
        self.time_ctrl += CTRL_DT

    #---------- geometry helpers for the panel ----------
    def cam_ray_to_table(self, cam: str, u: float, v: float, w: int, h: int, z: float = TABLE_Z):
        """Pixel (u,v) in an image of size w x h -> world point on the plane z."""
        cid = self.m.camera(cam).id
        fovy = math.radians(self.m.cam_fovy[cid])
        f = (h / 2) / math.tan(fovy / 2)
        dc = np.array([(u - w / 2) / f, -(v - h / 2) / f, -1.0])
        R = self.d.cam_xmat[cid].reshape(3, 3)
        dw = R @ dc
        o = self.d.cam_xpos[cid]
        if abs(dw[2]) < 1e-9:
            return None
        t = (z - o[2]) / dw[2]
        if t <= 0:
            return None
        return o + t * dw

    def project(self, cam: str, p, w: int, h: int):
        cid = self.m.camera(cam).id
        fovy = math.radians(self.m.cam_fovy[cid])
        f = (h / 2) / math.tan(fovy / 2)
        R = self.d.cam_xmat[cid].reshape(3, 3)
        pc = R.T @ (np.asarray(p) - self.d.cam_xpos[cid])
        if pc[2] >= -1e-6:
            return None
        return (w / 2 + f * pc[0] / -pc[2], h / 2 - f * pc[1] / -pc[2])
