"""Load the downloaded Quick, Draw! sample as flat arrays."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent.parent / "data"


def load_quickdraw():
    cats = (DATA / "categories.txt").read_text().split("\n")
    pts, soff, doff, labels = [], [], [], []
    p_base = s_base = 0
    for i, c in enumerate(cats):
        z = np.load(DATA / "quickdraw" / f"{c.replace(' ', '_')}.npz")
        pts.append(z["pts"])
        soff.append(z["stroke_off"][:-1] + p_base)
        doff.append(z["draw_off"][:-1] + s_base)
        labels.append(np.full(len(z["draw_off"]) - 1, i, np.int16))
        p_base += len(z["pts"])
        s_base += len(z["stroke_off"]) - 1
    soff.append([p_base])
    doff.append([s_base])
    return cats, np.concatenate(pts), np.concatenate(soff), np.concatenate(doff), np.concatenate(labels)
