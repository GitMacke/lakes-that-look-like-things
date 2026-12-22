"""Download HydroLAKES polygons and a per-class sample of Quick, Draw! doodles.

Quick, Draw! simplified ndjson is streamed and cut after N recognized drawings per
class, so we never download the full ~20 GB.
"""
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

DATA = Path(__file__).parent.parent / "data"
QD_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"
CATS_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
LAKES_URL = "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_polys_v10_shp.zip"
PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000


def fetch_class(cat: str):
    """Return strokes packed as (points int16 [P,2], stroke_offsets, drawing_offsets)."""
    out = DATA / "quickdraw" / f"{cat.replace(' ', '_')}.npz"
    if out.exists():
        return cat
    pts, stroke_off, draw_off = [], [0], [0]
    n_pts = 0
    with requests.get(QD_URL.format(requests.utils.quote(cat)), stream=True, timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            d = json.loads(line)
            if not d["recognized"]:
                continue
            for xs, ys in (s[:2] for s in d["drawing"]):
                pts.append(np.stack([xs, ys], 1).astype(np.int16))
                n_pts += len(xs)
                stroke_off.append(n_pts)
            draw_off.append(len(stroke_off) - 1)
            if len(draw_off) - 1 >= PER_CLASS:
                break
    np.savez(out, pts=np.concatenate(pts), stroke_off=np.array(stroke_off, np.int64),
             draw_off=np.array(draw_off, np.int64))
    return cat


def main():
    (DATA / "quickdraw").mkdir(parents=True, exist_ok=True)
    cats = requests.get(CATS_URL, timeout=30).text.split("\n")
    cats = [c.strip() for c in cats if c.strip()]
    (DATA / "categories.txt").write_text("\n".join(cats))
    with ThreadPoolExecutor(16) as ex:
        for i, c in enumerate(ex.map(fetch_class, cats)):
            print(f"[{i + 1}/{len(cats)}] {c}", flush=True)

    zpath = DATA / "HydroLAKES_polys_v10_shp.zip"
    if not (DATA / "hydrolakes").exists():
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(zpath), LAKES_URL], check=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA / "hydrolakes")
        zpath.unlink()
    print("done")


if __name__ == "__main__":
    main()
