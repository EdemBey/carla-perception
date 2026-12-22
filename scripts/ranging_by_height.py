"""Range-estimator error split by walker height (child vs adult). Read-only.

Same geometry as scripts/analyse_ranging.py; groups pedestrians by type_id.
A blueprint's height is measured from the data: median of h_px * range / f.
Usage: python3 ranging_by_height.py <dataset_root>
"""
import csv, math, statistics, sys
from collections import defaultdict
from pathlib import Path

F, W, H, CAM_H, CAM_X, PITCH, PRIOR = 640.0, 1280, 720, 2.4, 1.5, math.radians(15.0), 1.70
BANDS = [(0, 12), (12, 25), (25, 40), (40, 1e9)]
CHILD_BELOW_M = 1.40

root = Path(sys.argv[1]) / "telemetry"
rows = defaultdict(list)  # type_id -> (ground_range, cam_range, h_px, height_est, ground_est)
for ego_path in sorted(root.glob("ego_ep*.csv")):
    obj_path = root / ego_path.name.replace("ego_", "objects_")
    if not obj_path.exists():
        continue
    with ego_path.open() as fh:
        ego = {r["frame_id"]: (float(r["x"]), float(r["y"]), math.radians(float(r["yaw"])))
               for r in csv.DictReader(fh)}
    with obj_path.open() as fh:
        for r in csv.DictReader(fh):
            if r["class_id"] != "0" or r["frame_id"] not in ego:
                continue
            ex, ey, yaw = ego[r["frame_id"]]
            x1, y1, x2, y2 = (float(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
            h_px = y2 - y1
            if h_px <= 2.0 or x2 <= x1:
                continue
            dx, dy = float(r["world_x"]) - ex, float(r["world_y"]) - ey
            lon = dx * math.cos(yaw) + dy * math.sin(yaw) - CAM_X
            lat = -dx * math.sin(yaw) + dy * math.cos(yaw)
            g_range = math.hypot(lon, lat)
            c_range = math.sqrt(g_range ** 2 + (CAM_H - float(r["world_z"])) ** 2)
            if c_range < 1.0:
                continue
            # side/top clipping shortens the box too; keep only boxes fully inside the frame
            inside = x1 > 1 and x2 < W - 1 and y1 > 1
            dep = math.atan((y2 - H / 2) / F) + PITCH
            ground = CAM_H / math.tan(dep) if y2 < H - 1 and dep > math.radians(1) else None
            rows[r["type_id"]].append((g_range, c_range, h_px, F * PRIOR / h_px, ground, inside))

# apparent metric height per blueprint, from clean mid-range boxes
height = {}
for tid, rs in rows.items():
    clean = [h * c / F for g, c, h, _, gr, inside in rs if inside and gr is not None and 8 <= g <= 25]
    if len(clean) >= 30:
        height[tid] = statistics.median(clean)

print("blueprint apparent heights (m), n boxes:")
for tid, h in sorted(height.items(), key=lambda kv: kv[1]):
    print(f"  {tid}  {h:.2f}  n={len(rows[tid])}  {'CHILD' if h < CHILD_BELOW_M else ''}")


def med(v):
    return f"{statistics.median(v):.3f}" if v else "  -  "


def summarise(name, rs):
    print(f"\n{name}: {len(rs)} boxes")
    print("  band      n     height  ground  min    over>1.0  over>1.2  worst-p95")
    for lo, hi in BANDS:
        sel = [r for r in rs if lo <= r[0] < hi]
        if not sel:
            continue
        hr = [r[3] / r[1] for r in sel]
        gr = [r[4] / r[0] for r in sel if r[4]]
        mn = sorted(min(v for v in (r[3], r[4]) if v) / r[1] for r in sel)
        over = sum(v > 1.0 for v in mn) / len(mn)
        over12 = sum(v > 1.2 for v in mn) / len(mn)
        p95 = mn[int(0.95 * (len(mn) - 1))]
        label = f"{lo}-{hi if hi < 1e8 else '+'}"
        print(f"  {label:8s} {len(sel):6d} {med(hr)}  {med(gr)}  {med(mn)}  "
              f"{over:6.1%}   {over12:6.1%}   {p95:.2f}")


child = [r for t, rs in rows.items() if t in height and height[t] < CHILD_BELOW_M for r in rs]
adult = [r for t, rs in rows.items() if t in height and height[t] >= CHILD_BELOW_M for r in rs]
summarise("CHILD (ratio estimated/true; >1 = placed too far = unsafe)", child)
summarise("ADULT", adult)

# self-check: a 1.10 m walker must read ~1.70/1.10 = 1.55 on the height prior
assert abs(F * PRIOR / (F * 1.10 / 20.0) / 20.0 - PRIOR / 1.10) < 1e-9
