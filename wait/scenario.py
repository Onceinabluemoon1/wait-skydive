"""Scenario files: what the operator says, the hidden intent, and when to correct."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .sim import ObjSpec, SceneSpec, ZoneSpec

SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"

#holding: carrying an object | approach: descending on an ungrasped object | placed: first object released | none: no correction
TRIGGERS = {"holding", "approach", "placed", "none"}


@dataclass
class Scenario:
    id: str
    title: str
    instruction: str                 #spoken to Skydive at the start
    correction: str                  #spoken when the cue fires
    trigger: str
    goal: dict[str, str]             #object -> zone it must end in
    may_move: list[str]              #objects allowed to end elsewhere than start
    scene: SceneSpec
    kind: str = "change_of_mind"     #change_of_mind | misunderstanding | control
    notes: str = ""
    trigger_object: str | None = None  #for approach/holding: only fire on this object
    extra: dict = field(default_factory=dict)


def load(path: str | Path) -> Scenario:
    p = Path(path)
    if not p.exists():
        p = SCEN_DIR / f"{path}.yaml"
    y = yaml.safe_load(p.read_text())
    objs = [ObjSpec(o["name"], o["color"], tuple(o["pos"]), o.get("shape", "box"),
                    o.get("size", 0.02)) for o in y["objects"]]
    zones = [ZoneSpec(z["name"], z["color"], tuple(z["center"]), tuple(z.get("half", (0.07, 0.07))),
                      z.get("keep_out", False)) for z in y.get("zones", [])]
    sc = Scenario(
        id=y["id"], title=y.get("title", y["id"]), instruction=y["instruction"],
        correction=y.get("correction", ""), trigger=y.get("trigger", "none"),
        goal=y.get("goal", {}), may_move=y.get("may_move", list(y.get("goal", {}).keys())),
        scene=SceneSpec(objs, zones), kind=y.get("kind", "change_of_mind"),
        notes=y.get("notes", ""), trigger_object=y.get("trigger_object"),
    )
    if sc.trigger not in TRIGGERS:
        raise ValueError(f"{p}: trigger must be one of {TRIGGERS}")
    names = {o.name for o in objs}
    znames = {z.name for z in zones}
    for o, z in sc.goal.items():
        if o not in names or z not in znames:
            raise ValueError(f"{p}: goal {o}->{z} names an unknown object or zone")
    return sc


def all_ids() -> list[str]:
    return sorted(p.stem for p in SCEN_DIR.glob("*.yaml"))
