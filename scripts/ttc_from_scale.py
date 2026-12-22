"""Time-to-contact from box growth between two frames, against truth. Read-only.

Idea under test: range needs no height prior if the box is tracked over time.
For a closing object h ~ 1/d, so with s = h2/h1 over dt: TTC = dt / (s - 1),
and range = closing speed * TTC. The ratio TTC_scale / TTC_true is therefore
also the range ratio a perfect speedometer would give.

Data: dataset telemetry (label boxes, stored every 0.5 s), consecutive frames of
the same walker. Detector box jitter is emulated with Gaussian noise on y1, y2.
Usage: python3 ttc_from_scale.py <dataset_root>
"""
import csv, math, random, statistics, sys
from collections import defaultdict
from pathlib import Path

W, H, CAM_H, CAM_X = 1280, 720, 2.4, 1.5
BANDS = [(0, 12), (12, 25), (25, 40), (40, 80)]
SMALL = {"0009", "0010", "0011", "0048", "0049"}
MID = {"0012", "0013", "0014"}
rng = random.Random(0)

root = Path(sys.argv[1]) / "telemetry"
pairs = []  # (group, range2, dt, h1, h2, ttc_true)
for ego_path in sorted(root.glob("ego_ep*.csv")):
    obj_path = root / ego_path.name.replace("ego_", "objects_")
    if not obj_path.exists():
        continue
    with ego_path.open() as fh:
        ego = {r["frame_id"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader(fh)}
    tracks = defaultdict(list)
    with obj_path.open() as fh:
        for r in csv.DictReader(fh):
            if r["class_id"] != "0" or r["frame_id"] not in ego:
                continue
            x1, y1, x2, y2 = (float(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
            if not (x1 > 1 and x2 < W - 1 and y1 > 1 and y2 < H - 1) or y2 - y1 <= 4:
                continue  # clipped boxes do not scale with range
            ex, ey = ego[r["frame_id"]]
            g = math.hypot(float(r["world_x"]) - ex, float(r["world_y"]) - ey) - CAM_X
            d = math.sqrt(max(g, 0.1) ** 2 + (CAM_H - float(r["world_z"])) ** 2)
            tracks[(r["actor_id"], r["type_id"])].append((float(r["sim_time"]), d, y2 - y1))
    for (_, type_id), seq in tracks.items():
        tid = type_id.rsplit(".", 1)[-1]
        group = "small child" if tid in SMALL else "mid" if tid in MID else "adult"
        seq.sort()
        for (t1, d1, h1), (t2, d2, h2) in zip(seq, seq[1:]):
            dt = t2 - t1
            closing = (d1 - d2) / dt if dt > 0 else 0.0
            if 0.4 <= dt <= 0.6 and closing > 2.0:  # approaching at > 2 m/s
                pairs.append((group, d2, dt, h1, h2, d2 / closing))

print(f"{len(pairs)} frame pairs (dt 0.5 s, closing speed > 2 m/s)")


def report(noise_px):
    print(f"\nbox jitter sigma = {noise_px} px per edge")
    print("  group        band    n      median  p10    p90    unusable")
    for group in ("small child", "mid", "adult"):
        for lo, hi in BANDS:
            ratios, bad = [], 0
            for g, d2, dt, h1, h2, ttc_true in pairs:
                if g != group or not lo <= d2 < hi:
                    continue
                a = h1 + rng.gauss(0, noise_px * math.sqrt(2))
                b = h2 + rng.gauss(0, noise_px * math.sqrt(2))
                if b <= a or a <= 0:  # box did not grow: no estimate
                    bad += 1
                    continue
                ratios.append(dt / (b / a - 1) / ttc_true)
            n = len(ratios) + bad
            if n < 30:
                continue
            ratios.sort()
            q = lambda p: ratios[int(p * (len(ratios) - 1))] if ratios else float("nan")
            print(f"  {group:12s} {lo:>2}-{hi:<3} {n:6d}  {q(0.5):5.2f}  {q(0.1):5.2f}  "
                  f"{q(0.9):5.2f}  {bad / n:6.1%}")


for sigma in (0.0, 0.5, 1.0, 2.0):
    report(sigma)

# Two cameras one behind the other: a frame pair is exactly that, with a
# baseline equal to the distance closed between the two views.
print("\nby baseline (m closed between the views), jitter 1 px per edge, all walkers")
print("  baseline  band    n      median  p10    p90    unusable")
for blo, bhi in ((1, 2), (2, 3), (3, 5), (5, 8)):
    for lo, hi in BANDS[:3]:
        ratios, bad = [], 0
        for g, d2, dt, h1, h2, ttc_true in pairs:
            if not (blo <= d2 / ttc_true * dt < bhi and lo <= d2 < hi):
                continue
            a = h1 + rng.gauss(0, math.sqrt(2))
            c = h2 + rng.gauss(0, math.sqrt(2))
            if c <= a or a <= 0:
                bad += 1
                continue
            ratios.append(dt / (c / a - 1) / ttc_true)
        n = len(ratios) + bad
        if n < 30:
            continue
        ratios.sort()
        q = lambda p: ratios[int(p * (len(ratios) - 1))]
        print(f"  {blo}-{bhi} m     {lo:>2}-{hi:<3} {n:6d}  {q(0.5):5.2f}  {q(0.1):5.2f}  "
              f"{q(0.9):5.2f}  {bad / n:6.1%}")

# self-check: an object closing from 20 m to 15 m in 0.5 s has TTC 1.5 s
assert abs(0.5 / ((1 / 15) / (1 / 20) - 1) - 15 / ((20 - 15) / 0.5)) < 1e-9
