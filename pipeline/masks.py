"""Render every doodle and every kept lake once as a 1-bit 96x96 silhouette."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import shapes
from quickdraw import load_quickdraw

DATA = Path(__file__).parent.parent / "data"
N = shapes.SIZE
STEP = 5000


def job(a):
    kind, lo, hi = a
    if kind == "doodles":
        rng = np.random.default_rng(lo)
        out = [shapes.doodle([p[s[k]:s[k + 1]].astype(np.float32) for k in range(d[j], d[j + 1])],
                             width=int(rng.integers(2, 6)), thin=int(rng.choice([0, 0, 5, 7])))
               for j in range(lo, hi)]
    else:
        out = [shapes.lake(P[O[j]:O[j + 1]]) for j in range(lo, hi)]
    return kind, lo, hi, np.packbits(np.stack(out).reshape(hi - lo, -1) > 127, axis=1)


if __name__ == "__main__":
    cats, p, s, d, l = load_quickdraw()
    P, O = np.load(DATA / "pts.npy"), np.load(DATA / "off.npy")
    size = {"doodles": len(l), "lakes": len(O) - 1}
    np.save(DATA / "labels.npy", l)
    mm = {k: np.lib.format.open_memmap(DATA / f"{k}.npy", "w+", np.uint8, (n, N * N // 8)) for k, n in size.items()}
    jobs = [(k, i, min(i + STEP, n)) for k, n in size.items() for i in range(0, n, STEP)]
    with Pool(8) as pool:
        for i, (k, lo, hi, x) in enumerate(pool.imap_unordered(job, jobs)):
            mm[k][lo:hi] = x
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    print("saved", flush=True)
