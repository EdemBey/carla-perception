#!/usr/bin/env python
"""Convert the BDD100K 2018 val labels (bdd100k_labels.zip) to the det_20 layout.

The mirror's det_20 archive holds images, so evaluate_bdd.py reads this converted
file instead (person -> pedestrian). Usage: convert_bdd_labels.py <bdd root>
"""
import json
import sys
import zipfile
from pathlib import Path
root = Path(sys.argv[1])
zf = zipfile.ZipFile(root / "bdd100k_labels.zip")
frames = []
for name in zf.namelist():
    if "val" not in name or not name.endswith(".json"):
        continue
    data = json.loads(zf.read(name))
    items = data if isinstance(data, list) else [data]
    for item in items:
        objects = item.get("labels") or (item.get("frames") or [{}])[0].get("objects") or []
        frames.append({"name": Path(item.get("name", name)).stem + ".jpg",
                       "attributes": item.get("attributes") or {},
                       "labels": [{"category": "pedestrian" if o["category"] == "person" else o["category"],
                                   "box2d": o["box2d"],
                                   "attributes": {"occluded": bool((o.get("attributes") or {}).get("occluded"))}}
                                  for o in objects if "box2d" in o]})
    print(name, len(frames), flush=True)
out = root / "bdd100k/labels/det_20/det_val.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(frames))
print("LABELS_CONVERTED", len(frames))
