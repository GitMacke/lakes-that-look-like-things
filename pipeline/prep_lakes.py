"""HydroLAKES -> raw (unsimplified) outlines, keeping only lakes whose source
polygon holds enough real detail."""
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyogrio.raw import read

DATA = Path(__file__).parent.parent / "data"
MIN_EFF = 22      # effective number of edges: perimeter^2 / sum(edge^2)
MAX_RIGHT = 0.25  # share of corners that are ~90 degrees (raster staircase)

shp = next((DATA / "hydrolakes").rglob("*.shp"))
cols = ["Hylak_id", "Lake_name", "Country", "Lake_area", "Poly_src"]
meta, _, wkb, f = read(shp, columns=cols)
df = pd.DataFrame(dict(zip(meta["fields"], f)))
parts, pi = shapely.get_parts(shapely.from_wkb(wkb), return_index=True)
o = np.lexsort((-shapely.area(parts), pi))
polys = parts[o[np.r_[True, np.diff(pi[o]) > 0]]]
assert len(polys) == len(df)
b = shapely.bounds(polys)
df["lon"], df["lat"] = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2

xy, ix = shapely.get_coordinates(shapely.get_exterior_ring(polys), return_index=True)
x = (xy[:, 0] - df.lon.values[ix]) * np.cos(np.radians(df.lat.values[ix])) * 111320
y = -(xy[:, 1] - df.lat.values[ix]) * 111320
p = np.stack([x, y], 1)
n = np.bincount(ix, minlength=len(df))
off = np.r_[0, np.cumsum(n)]
same = ix[1:] == ix[:-1]
e = np.diff(p, axis=0)
e, ei = e[same], ix[1:][same]
L = np.hypot(*e.T)
eff = np.bincount(ei, L, len(df)) ** 2 / np.bincount(ei, L ** 2, len(df))
a = np.arctan2(e[:, 1], e[:, 0])
s2 = ei[1:] == ei[:-1]
t = np.degrees(np.abs((np.diff(a)[s2] + np.pi) % (2 * np.pi) - np.pi))
ti = ei[1:][s2]
right = np.bincount(ti, np.abs(t - 90) < 10, len(df)) / np.maximum(np.bincount(ti, minlength=len(df)), 1)
df["eff"], df["right"], df["extent_m"] = eff, right, 0.0
df["extent_m"] = np.maximum((b[:, 2] - b[:, 0]) * np.cos(np.radians(df.lat)), b[:, 3] - b[:, 1]) * 111320
keep = (eff >= MIN_EFF) & (right <= MAX_RIGHT)
print(f"{len(df):,} lakes; {(eff < MIN_EFF).sum():,} too coarse; {((eff >= MIN_EFF) & (right > MAX_RIGHT)).sum():,} staircase; {keep.sum():,} kept")
print(df.assign(k=keep).groupby("Poly_src").k.agg(["mean", "sum"]).round(2))
kn = n[keep]
np.save(DATA / "pts.npy", p[keep[ix]].astype(np.float32))
np.save(DATA / "off.npy", np.r_[0, np.cumsum(kn)])
df[keep].reset_index(drop=True).to_parquet(DATA / "lakes.parquet")
