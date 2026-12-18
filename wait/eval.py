"""Collect runs/*/result.json into one CSV and a summary table."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from .judge import judge_episode


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default=None, help="only episodes with this tag (e.g. skydive, human)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rows = []
    for ev in sorted(Path(a.runs).glob("*/events.jsonl")):
        r = judge_episode(ev)
        if not r.get("valid"):
            continue
        if a.tag and r.get("tag") != a.tag:
            continue
        rows.append(r)
    if not rows:
        print("no finished episodes found")
        return
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()})

    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("tag", ""), r["ui"], r["guard"], r["reflex"])].append(r)
    lines = ["| tag | panel | guard | reflex | n | success (95% CI) | stopped or redirected, median s | halt after correction, median s | "
             "travel after correction, median cm | agent's first action, median s | unsafe events / ep | refused / ep |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (tag, ui, g, rf), rs in sorted(groups.items()):
        n = len(rs)
        k = sum(r["success"] for r in rs)
        lo, hi = wilson(k, n)
        lines.append(
            f"| {tag} | {ui} | {'on' if g else 'off'} | {'on' if rf else 'off'} | {n} | "
            f"{k}/{n} ({lo:.0%}–{hi:.0%}) | {med([r.get('response_s') for r in rs])} | "
            f"{med([r.get('halt_latency_s') for r in rs])} | "
            f"{med([r.get('travel_after_correction_cm') for r in rs])} | "
            f"{med([r.get('agent_first_action_s') for r in rs])} | "
            f"{sum(r['unsafe_events'] for r in rs) / n:.2f} | {sum(r['n_refused'] for r in rs) / n:.2f} |")
    table = "\n".join(lines)
    (out / "summary.md").write_text(table + "\n")
    print(table)
    print(f"\nwrote {out/'episodes.csv'} and {out/'summary.md'} ({len(rows)} episodes)")


if __name__ == "__main__":
    main()
