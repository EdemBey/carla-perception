"""Recompute the closed-loop medians the report quotes, from the per-run summaries.

Run from runs/<user>/ on the project server:
    python3 recompute_closed_loop.py > closed_loop_recomputed.json

Medians are true medians (mean of the two middle values for an even count).
scripts/closed_loop_batch.py reports sorted(x)[n // 2], which is the upper
middle value, so its report.md files can differ from these numbers.
"""
import glob
import json
import statistics as st
from collections import defaultdict


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern, recursive=True))]


def summary(values):
    if not values:
        return None
    return {"n": len(values), "median": round(st.median(values), 2),
            "mean": round(st.mean(values), 2),
            "min": round(min(values), 2), "max": round(max(values), 2)}


def contacts(runs):
    return sum(r["pedestrian_contacts"] > 0 for r in runs)


out = {"policy_ab": {}, "miss50": {}, "highspeed": {}, "faults": {}}

for name, d in (("envelope", "campaign1280_envelope_v2"),
                ("proportional", "campaign1280_proportional_v2")):
    for w in ("ClearNoon", "HardRain", "DenseFog"):
        for v in ("3", "5", "8", "10", "13.9"):
            runs = load(f"{d}/model_v{v}_{w}/**/summary.json")
            out["policy_ab"][f"{name}/{w}/{v}"] = {
                "stopped_bumper_gap_m": summary([r["stopped_bumper_gap_m"] for r in runs
                                                 if r.get("stopped_bumper_gap_m") is not None]),
                "runs": len(runs), "contacts": contacts(runs)}

for d in ("miss50_envelope_v2", "miss50_proportional_v2"):
    for m in ("0.0", "0.5", "1.0", "1.25", "1.5", "2.0"):
        runs = load(f"{d}/model_miss{m}/*/summary.json")
        if not runs:
            continue
        out["miss50"][f"{d}/{m}"] = {
            "min_bumper_gap_m": summary([r["min_bumper_gap_m"] for r in runs]),
            "first_pedestrian_contact_speed_mps": summary(
                [r["first_contact_speed_mps"] for r in runs if r.get("first_contact_speed_mps")]),
            "runs": len(runs), "contacts": contacts(runs),
            "stopped": sum(1 for r in runs if r.get("stopped"))}

for d in ("highspeed", "highspeed2", "highspeed1280"):
    cells = defaultdict(list)
    for r in load(f"{d}/**/summary.json"):
        cells[f"{d}/{r['detector']}/{r.get('weather')}/{r.get('image_size')}"].append(r)
    for key, runs in sorted(cells.items()):
        out["highspeed"][key] = {
            "stopped_bumper_gap_m": summary([r["stopped_bumper_gap_m"] for r in runs
                                             if r.get("stopped_bumper_gap_m") is not None]),
            "first_brake_gap_m": summary([r["first_brake_gap_m"] for r in runs
                                          if r.get("first_brake_gap_m") is not None]),
            "speed_at_first_brake_mps": summary([r["speed_at_first_brake_mps"] for r in runs
                                                 if r.get("speed_at_first_brake_mps") is not None]),
            "runs": len(runs), "contacts": contacts(runs)}

for d in ("faults_2026_11_11", "faults_brake_01", "faults_cam_45"):
    cells = defaultdict(list)
    for r in load(f"{d}/**/summary.json"):
        cells[f"{d}/{r.get('fault')}/at{r.get('fault_at')}/brake{r.get('brake_scale')}"].append(r)
    for key, runs in sorted(cells.items()):
        out["faults"][key] = {
            "stopped_bumper_gap_m": summary([r["stopped_bumper_gap_m"] for r in runs
                                             if r.get("stopped_bumper_gap_m") is not None]),
            "runs": len(runs), "contacts": contacts(runs)}

print(json.dumps(out, indent=1))
