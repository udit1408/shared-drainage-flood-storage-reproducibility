"""Offline low-flow gate (rule in worklog 30 Oct 02:35 IST). usage: python -I gate.py G static_tag
4-connected priority-flood drain level from the east edge; gauges and clean sections."""
import datetime as dt
import heapq
import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

G, tag = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(G / "case"))
import bathy_xs2 as b  # noqa: E402
import shapely  # noqa: E402

st = np.load(G / "derived/houston_core" / f"static{tag}.npz")
g = json.loads(str(st["grid"]))
z = st["z_bed"].astype(float)
dom = st["domain"].astype(bool)
ny, nx = z.shape
cols = np.where(dom.any(1), nx - 1 - np.argmax(dom[:, ::-1], 1), -1)
seeds = [(r, c) for r, c in enumerate(cols) if c >= int(0.97 * nx)]
F = np.full(z.shape, np.inf)
done = np.zeros(z.shape, bool)
h = []
for r, c in seeds:
    F[r, c] = z[r, c]
    heapq.heappush(h, (z[r, c], r, c))
zl = z.tolist()
while h:
    f, r, c = heapq.heappop(h)
    if done[r, c]:
        continue
    done[r, c] = True
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < ny and 0 <= cc < nx and dom[rr, cc] and not done[rr, cc]:
            v = max(f, zl[rr][cc])
            if v < F[rr, cc]:
                F[rr, cc] = v
                heapq.heappush(h, (v, rr, cc))
X = g["x0"] + (np.arange(nx) + 0.5) * 10
Y = g["y1"] - (np.arange(ny) + 0.5) * 10
gd = G / "inputs/houston/validation/usgs_gauges_harvey"
locs = {f["id"].split("-")[1]: f for f in json.load(open(gd / "monitoring_locations.json"))["features"]}
t = Transformer.from_crs(4326, 32615, always_xy=True)
geo = Transformer.from_crs("EPSG:4326+5703", "EPSG:4326+3855", always_xy=True)
T0 = dt.datetime.fromisoformat("2017-08-25T17:00:00+00:00")
out = {"gauges": {}}
ok = True
for gid in ("08073600", "08073700", "08074000", "08074500", "08074540", "08074598"):
    lon, lat = locs[gid]["geometry"]["coordinates"]
    x, y = t.transform(lon, lat)
    r0, c0 = int((g["y1"] - y) // 10), int((x - g["x0"]) // 10)
    rr, cc = np.mgrid[r0 - 10:r0 + 11, c0 - 10:c0 + 11]
    m = np.hypot(X[cc] - x, Y[rr] - y) <= 100
    rr, cc = rr[m], cc[m]
    k = np.argsort(z[rr, cc])[:6]
    drain = float(np.median(F[rr[k], cc[k]]))
    off = geo.transform(lon, lat, 0.0)[2]
    pts = [((dt.datetime.fromisoformat(p["properties"]["time"]) - T0).total_seconds() / 3600, float(p["properties"]["value"]) * 0.3048 + off)
           for p in json.load(open(gd / f"cont_{gid}_00065.json"))["features"] if p["properties"]["value"] not in (None, "")]
    obs = float(np.median([v for a, v in pts if -14 <= a <= -4]))
    gate = gid in ("08073600", "08073700", "08074500", "08074540")
    p_ = (drain <= obs - 0.15) if gate else None
    if gate:
        ok &= bool(p_)
    out["gauges"][gid] = {"drain_m": round(drain, 2), "obs_low_m": round(obs, 2), "drain_minus_obs_m": round(drain - obs, 2), "pass": p_}
secs = b.load(G / "inputs/houston/bathymetry/xs_buffalo_whiteoak.csv")
res = []
for s in b.STREAMS:
    keys = sorted([k for k in secs if k[0] == s and secs[k]["in_nest"] and secs[k]["clean"]], key=lambda k: k[1])  # downstream first
    cm = -np.inf
    for k in keys:
        sc = secs[k]
        cm = max(cm, sc["thalweg"])                       # survey-equivalent drain level (downstream cumulative max)
        tx, ty = sc["thw_xy"]
        r0, c0 = int((g["y1"] - ty) // 10), int((tx - g["x0"]) // 10)
        w = (slice(r0 - 2, r0 + 3), slice(c0 - 2, c0 + 3))
        res.append((s, float(F[w].min()) - cm))
d_ = np.array([r[1] for r in res])
share = float((np.abs(d_) <= 0.3).mean())
out["sections"] = {"n": len(res), "share_within_0.3m": round(share, 3), "median_m": round(float(np.median(d_)), 2),
                   "by_stream": {s: {"n": int(sum(r[0] == s for r in res)), "median_m": round(float(np.median([r[1] for r in res if r[0] == s])), 2),
                                     "within_0.3": round(float(np.mean([abs(r[1]) <= 0.3 for r in res if r[0] == s])), 2)} for s in b.STREAMS}}
ok &= share >= 0.9
out["PASS"] = bool(ok)
print(json.dumps(out, indent=1))
np.save(Path(sys.argv[0]).parent / f"drain{tag}.npy", F.astype(np.float32))
