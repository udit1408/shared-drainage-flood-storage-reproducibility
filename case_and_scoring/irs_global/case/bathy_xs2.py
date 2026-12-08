"""Surveyed channel bed for the Houston 10 m nest, second build (30 Oct 2026): static tag _EXP-xsbed2.

    python -I case/bathy_xs2.py [city=houston_core] [tag=_EXP-xsbed2]

Writes derived/<city>/static<tag>.npz (copy of static.npz: z_bed lowered, and the lowered cells made channel: cls 1,
channel mask, Manning 0.035), static<tag>_changes.npz / _changes.json, and the provenance is written by hand next to it.
The existing static.npz and static_EXP-xsbed.npz are not touched.

Why a second build (cold review 30 Oct, scratchpad/cold_review_houston_fixes.md): the first build lowered cells up to
163 m off the channel with land Manning, left the gauge bridges and the Shepherd -> confluence reach (no clean section,
2.2 km) unburned, and left bed sills, so the low-flow check could not pass at Heights / Trimble.

Input: inputs/houston/bathymetry/xs_buffalo_whiteoak.csv (HCFCD M3 effective HEC-RAS W100 / E100 / E101, corrected
extraction 29 Oct 22:32, CHANGES.md; EGM2008 = NAVD88 - 0.11 m). Read as CSV only.

Rule (stated before the build):
- Centreline per stream (Buffalo, WhiteOak, LittleWhiteOak): the thalweg points (lowest in-bank point) of ALL sections
  of the stream, bridge-face / interpolated / flagged ones included, taken in river-station order (positions only; the
  geometry of those sections is not used), joined by the least-cost path through the 10 m grid between consecutive
  points (cost per step = step length x (1 + 9 off the old channel mask) x (1 + max(bed - local thalweg, 0) / 5)), so
  the line follows the channel through meanders instead of cutting chords; smoothed with a 5-point running mean.
- Geometry from CLEAN sections only (not interpolated, not bridge-face, not ratio-flagged, not possibly-post-2017).
  Each clean section is placed on the centreline at the chainage of its thalweg point; its in-bank profile is expressed
  against the signed offset o from its thalweg (left of the downstream direction positive, sign checked on the section's
  own bank points).
- A grid cell at chainage s and signed offset o from the centreline takes, between the two clean sections bracketing s
  (any distance; this covers the bridge openings, including the gauge bridges, and Shepherd -> confluence), the linear
  interpolation in s of the two profiles at o. Only where |o| <= 30 m AND o lies between the interpolated bank offsets;
  no lowering beyond.
- Per clean section: the profile is raised by a uniform delta >= 0 (never above bank-top) so that the bed along the
  section line holds the surveyed area below bank (lower bank), as in the first build; PLUS a continuous low-flow channel:
  where the surveyed profile lies within 1.0 m of the section thalweg, the bed is the surveyed profile itself (no delta).
- Floodplain guard: a cell is changed only if its current bed lies below the interpolated bank-top level, except
  near a structure on the stream (bridges_buffalo_whiteoak.csv; within max(40 m, deck width / 2 + 20 m) of a bridge,
  100 m of a culvert, whose embankment width is not in the file): a deck or
  embankment surface left in the 10 m terrain there would block the opening, so the interpolated ground is burned
  through it (|o| <= 30 m and between the banks as everywhere). A culvert is thereby represented as open channel
  (its barrel capacity is not modelled: over-conveys there, e.g. Little White Oak under I-45).
- new bed = min(old bed, interpolated bed): no cell is raised. Bridge decks are never burned (ground points of clean
  sections only).
- (xsbed3, 30 Oct 02:30, cold review of xsbed2) Lowering only within 30 m of the old channel mask, except at structure
  openings (removes a 10 m deep slot burned at the west edge between out-of-nest end sections).
- (xsbed3) Thalweg thread: the centreline rasterised as a 4-connected chain of cells (at a diagonal step the face
  neighbour with the lower bed is added); each thread cell gets min(bed, surveyed thalweg interpolated linearly in
  chainage between the bracketing clean sections), subject to the same 30 m-from-mask limit; and no lowering on the
  boundary ring (outermost row/column) off the old mask (xsbed4: the thread had re-joined a slot along the west column). Water crosses cell faces only, so a one-cell core that touches at
  corners left 0.8-1 m sills; the thread makes the low-flow channel face-connected.
- Lowered cells become channel: cls = 1, channel mask True, Manning 0.035 (the 10 m nest's channel n; Manning otherwise
  unchanged).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely

REPO = Path(__file__).resolve().parents[1]
STREAMS = ("Buffalo", "WhiteOak", "LittleWhiteOak")
HALF_W = 30.0
CORE_M = 1.0
CHANNEL_N = 0.035
FLAGS = ("interpolated", "bridge_face", "ratio_flag", "possibly_post2017")


def load(path: Path):
    pts = defaultdict(list)
    meta = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["stream"] not in STREAMS:
                continue
            k = (r["stream"], float(r["river_station"]))
            pts[k].append((float(r["station_m"]), float(r["x"]), float(r["y"]), float(r["elevation_m"])))
            meta[k] = (float(r["left_bank_station_m"]), float(r["right_bank_station_m"]), r["in_nest"] == "True",
                       not any(str(r.get(f, "")).strip() == "True" for f in FLAGS))
    secs = {}
    for k, p in pts.items():
        a = np.array(sorted(set(p)))
        lb, rb, inn, clean = meta[k]
        st, x, y, z = a.T
        if not (st[0] <= lb < rb <= st[-1]):
            continue
        inb = (st >= lb) & (st <= rb)
        j = np.flatnonzero(inb)[np.argmin(z[inb])]
        s = np.unique(np.concatenate([[lb, rb], st[inb]]))
        secs[k] = {"st": s, "z": np.interp(s, st, z), "thw_st": float(st[j]), "thw_xy": (float(x[j]), float(y[j])),
                   "thalweg": float(z[j]), "lb_xy": (np.interp(lb, st, x), np.interp(lb, st, y)),
                   "rb_xy": (np.interp(rb, st, x), np.interp(rb, st, y)), "in_nest": inn, "clean": clean}
    return secs


def channel_path(pts, zb, ch, valid, g):
    """Least-cost path through the grid joining consecutive points (see the rule)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    cell, nx, ny = g["cell"], g["nx"], g["ny"]
    P = np.asarray(pts)
    out = []
    for a, b in zip(P[:-1], P[1:]):
        lo, hi = np.minimum(a, b) - 150.0, np.maximum(a, b) + 150.0
        c0, c1 = max(int((lo[0] - g["x0"]) // cell), 0), min(int((hi[0] - g["x0"]) // cell) + 1, nx)
        r0, r1 = max(int((g["y1"] - hi[1]) // cell), 0), min(int((g["y1"] - lo[1]) // cell) + 1, ny)
        if c1 - c0 < 2 or r1 - r0 < 2:
            out.append(a)
            continue
        z = zb[r0:r1, c0:c1]
        m = ch[r0:r1, c0:c1]
        v = valid[r0:r1, c0:c1]
        h, w = z.shape
        ref = float(np.min(z[m])) if m.any() else float(z.min())
        cost_c = (1 + 9 * (~m)) * (1 + np.maximum(z - ref, 0) / 5.0)
        cost_c = np.where(v, cost_c, 1e6)
        idx = np.arange(h * w).reshape(h, w)
        rows, cols, wts = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            A = idx[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)] if dc >= 0 else idx[0:h - dr, 1:w]
            B = idx[max(0, dr):, max(0, dc):][:A.shape[0], :A.shape[1]] if dc >= 0 else idx[dr:h, 0:w - 1]
            L = np.hypot(dr, dc) * cell
            ww = 0.5 * (cost_c.ravel()[A.ravel()] + cost_c.ravel()[B.ravel()]) * L
            rows += [A.ravel(), B.ravel()]
            cols += [B.ravel(), A.ravel()]
            wts += [ww, ww]
        G_ = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w)).tocsr()
        def node(p):
            cc = min(max(int((p[0] - g["x0"]) // cell) - c0, 0), w - 1)
            rr = min(max(int((g["y1"] - p[1]) // cell) - r0, 0), h - 1)
            return rr * w + cc
        s0, s1 = node(a), node(b)
        _, pred = dijkstra(G_, indices=s0, return_predecessors=True)
        path = [s1]
        while path[-1] != s0 and pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        path = path[::-1]
        rr, cc = np.divmod(np.array(path), w)
        xy = np.column_stack([g["x0"] + (cc + c0 + 0.5) * cell, g["y1"] - (rr + r0 + 0.5) * cell])
        xy[0], xy[-1] = a, b
        out += list(xy[:-1])
    out.append(P[-1])
    out = np.array(out)
    if len(out) > 5:
        k = np.ones(5) / 5
        sm = np.column_stack([np.convolve(out[:, 0], k, "same"), np.convolve(out[:, 1], k, "same")])
        sm[:2], sm[-2:] = out[:2], out[-2:]
        out = sm
    keep = np.concatenate([[True], np.hypot(*np.diff(out, axis=0).T) > 1e-6])
    return shapely.LineString(out[keep])


def signed_offset(line, P):
    """chainage s and signed offset o (left of the line direction positive) of points P (n,2)."""
    pts = shapely.points(P)
    s = shapely.line_locate_point(line, pts)
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    q2 = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + 1.0, line.length)))
    q1 = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - 1.0, 0.0)))
    tng = q2 - q1
    tng /= np.maximum(np.hypot(*tng.T), 1e-9)[:, None]
    d = P - q
    o = np.hypot(*d.T) * np.sign(tng[:, 0] * d[:, 1] - tng[:, 1] * d[:, 0])
    return s, o


def main():
    city = sys.argv[1] if len(sys.argv) > 1 else "houston_core"
    tag = sys.argv[2] if len(sys.argv) > 2 else "_EXP-xsbed2"
    d = REPO / "derived" / city
    st = np.load(d / "static.npz")
    arrays = {k: st[k] for k in st.files}
    g = json.loads(str(st["grid"]))
    zb = arrays["z_bed"].astype(np.float64)
    ny, nx, cell = g["ny"], g["nx"], g["cell"]
    X = g["x0"] + (np.arange(nx) + 0.5) * cell
    Y = g["y1"] - (np.arange(ny) + 0.5) * cell
    valid = arrays["domain"].astype(bool)
    secs = load(REPO / "inputs/houston/bathymetry/xs_buffalo_whiteoak.csv")
    structs = defaultdict(list)
    with open(REPO / "inputs/houston/bathymetry/bridges_buffalo_whiteoak.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["stream"] in STREAMS and r.get("x"):
                dw = float(r["deck_width_m"]) if r.get("deck_width_m") else 0.0
                rad = 100.0 if r.get("type") == "culvert" else max(40.0, 0.5 * dw + 20.0)
                structs[r["stream"]].append((float(r["x"]), float(r["y"]), rad))
    znew = np.full(zb.shape, np.inf)
    opened = np.zeros(zb.shape, bool)
    tmask = np.zeros(zb.shape, bool)
    owner = np.full(zb.shape, -1, np.int8)
    info = {"rule": __doc__.split("Rule (stated before the build):")[1].strip(), "streams": {}}
    for si, sname in enumerate(STREAMS):
        keys = sorted([k for k in secs if k[0] == sname], key=lambda k: -k[1])       # downstream order
        inn = [i for i, k in enumerate(keys) if secs[k]["in_nest"]]
        if not inn:
            continue
        keys = keys[max(inn[0] - 3, 0): inn[-1] + 4]
        line = channel_path([secs[k]["thw_xy"] for k in keys], zb, arrays["channel"].astype(bool), valid, g)
        clean = [k for k in keys if secs[k]["clean"]]
        # place clean sections: chainage, offset profile, area delta
        prof = []
        for k in clean:
            sc = secs[k]
            s_k = float(shapely.line_locate_point(line, shapely.Point(sc["thw_xy"])))
            _, o_lb = signed_offset(line, np.array([sc["lb_xy"]]))
            sgn = 1.0 if o_lb[0] >= 0 else -1.0                    # left bank on the + side
            o = sgn * (sc["thw_st"] - sc["st"])
            order = np.argsort(o)
            o, z = o[order], sc["z"][order]
            bank = float(min(sc["z"][0], sc["z"][-1]))
            # area-matching delta along the section line (as the first build)
            L = float(sc["st"][-1] - sc["st"][0])
            n_ = max(int(L / 2.0), 2)
            f = np.linspace(0, 1, n_)
            px = sc["lb_xy"][0] + f * (sc["rb_xy"][0] - sc["lb_xy"][0])
            py = sc["lb_xy"][1] + f * (sc["rb_xy"][1] - sc["lb_xy"][1])
            cc = np.floor((px - g["x0"]) / cell).astype(int)
            rr = np.floor((g["y1"] - py) / cell).astype(int)
            delta = 0.0
            if ((cc >= 0) & (cc < nx) & (rr >= 0) & (rr < ny)).all():
                zo_ = zb[rr, cc]
                zs = np.interp(sc["st"][0] + f * L, sc["st"], sc["z"])
                core = zs <= sc["thalweg"] + CORE_M

                def area(dl):
                    zt = np.minimum(zs + dl, bank)
                    zt = np.where(core, zs, zt)
                    return float(np.maximum(bank - np.minimum(zo_, zt), 0).sum())
                a_s = float(np.maximum(bank - zs, 0).sum())
                lo_, hi_ = 0.0, max(bank - float(zs.min()), 0.0)
                if area(0.0) > a_s:
                    if area(hi_) >= a_s:
                        delta = hi_
                    else:
                        for _ in range(40):
                            mid_ = 0.5 * (lo_ + hi_)
                            lo_, hi_ = (mid_, hi_) if area(mid_) > a_s else (lo_, mid_)
                        delta = 0.5 * (lo_ + hi_)
            zd = np.where(z <= sc["thalweg"] + CORE_M, z, np.minimum(z + delta, bank))
            prof.append({"s": s_k, "o": o, "z": zd, "oL": float(o.max()), "oR": float(o.min()), "bank": bank,
                         "delta": delta, "rs": k[1], "in_nest": sc["in_nest"]})
        prof.sort(key=lambda p: p["s"])
        S = np.array([p["s"] for p in prof])
        # candidate cells near the centreline
        buf = line.buffer(HALF_W + 2 * cell)
        x0b, y0b, x1b, y1b = buf.bounds
        ci = np.flatnonzero((X >= x0b) & (X <= x1b))
        ri = np.flatnonzero((Y >= y0b) & (Y <= y1b))
        rr, cc = np.meshgrid(ri, ci, indexing="ij")
        rr, cc = rr.ravel(), cc.ravel()
        P = np.column_stack([X[cc], Y[rr]])
        near = shapely.contains_xy(buf, P[:, 0], P[:, 1])
        rr, cc, P = rr[near], cc[near], P[near]
        s, o = signed_offset(line, P)
        k1 = np.searchsorted(S, s)                                   # bracketing clean sections
        ok = (k1 > 0) & (k1 < len(S)) & (np.abs(o) <= HALF_W)
        rr, cc, s, o, k1 = rr[ok], cc[ok], s[ok], o[ok], k1[ok]
        zt = np.full(s.size, np.inf)
        st_open = None
        if structs.get(sname):
            sp = np.array(structs[sname])
            Pc = np.column_stack([X[cc], Y[rr]])
            st_open = np.zeros(len(Pc), bool)
            for sx, sy, rad in sp:
                st_open |= np.hypot(Pc[:, 0] - sx, Pc[:, 1] - sy) <= rad
        for j in np.unique(k1):
            m = k1 == j
            A, B = prof[j - 1], prof[j]
            u = (s[m] - A["s"]) / max(B["s"] - A["s"], 1e-6)
            oL = (1 - u) * A["oL"] + u * B["oL"]
            oR = (1 - u) * A["oR"] + u * B["oR"]
            inb = (o[m] <= oL) & (o[m] >= oR)
            za = np.interp(o[m], A["o"], A["z"])
            zbb = np.interp(o[m], B["o"], B["z"])
            bank = (1 - u) * A["bank"] + u * B["bank"]
            zi = (1 - u) * za + u * zbb
            guard = zb[rr[m], cc[m]] < bank
            if st_open is not None:
                guard |= st_open[m]
            zi = np.where(inb & guard, zi, np.inf)      # banks + floodplain guard (open at structures)
            zt[m] = zi
        if st_open is not None:
            opened[rr[st_open & np.isfinite(zt)], cc[st_open & np.isfinite(zt)]] = True
        better = zt < znew[rr, cc]
        info.setdefault("structure_cells", {})[sname] = int(np.isfinite(zt[st_open]).sum()) if st_open is not None else 0
        znew[rr[better], cc[better]] = zt[better]
        owner[rr[better], cc[better]] = si
        # thalweg thread (4-connected) with the interpolated surveyed thalweg
        tw_s = np.array([p_["s"] for p_ in prof])
        tw_z = np.array([float(np.min(p_["z"])) for p_ in prof])
        dd = np.arange(tw_s[0], tw_s[-1], 2.0)
        xy = shapely.get_coordinates(shapely.line_interpolate_point(line, dd))
        tc = np.floor((xy[:, 0] - g["x0"]) / cell).astype(int)
        tr_ = np.floor((g["y1"] - xy[:, 1]) / cell).astype(int)
        thread, last = [], None
        for a_, b_, s_ in zip(tr_, tc, dd):
            if not (0 <= a_ < ny and 0 <= b_ < nx):
                last = None
                continue
            if last is not None and (a_, b_) != last[:2]:
                if abs(a_ - last[0]) == 1 and abs(b_ - last[1]) == 1:          # diagonal: add the lower face neighbour
                    f1, f2 = (last[0], b_), (a_, last[1])
                    fn = f1 if zb[f1] <= zb[f2] else f2
                    thread.append((fn[0], fn[1], s_))
            if last is None or (a_, b_) != last[:2]:
                thread.append((a_, b_, s_))
            last = (a_, b_, s_)
        thread = np.array(thread)
        ta, tb, ts = thread[:, 0].astype(int), thread[:, 1].astype(int), thread[:, 2]
        tz = np.interp(ts, tw_s, tw_z)
        tmask[ta, tb] = True
        better_t = tz < znew[ta, tb]
        znew[ta[better_t], tb[better_t]] = tz[better_t]
        owner[ta[better_t], tb[better_t]] = si
        gaps = np.diff(S)
        info["streams"][sname] = {"sections_all": len(keys), "sections_clean": len(prof),
                                  "max_gap_between_clean_m": float(gaps.max()) if gaps.size else None,
                                  "gaps_over_600m": [[prof[i]["rs"], prof[i + 1]["rs"], float(gaps[i])] for i in np.flatnonzero(gaps > 600)],
                                  "delta_m_median": float(np.median([p["delta"] for p in prof if p["in_nest"]] or [0]))}
    from scipy.ndimage import distance_transform_edt
    dmask = distance_transform_edt(~arrays["channel"].astype(bool)) * cell
    lower = np.isfinite(znew) & valid & (znew < zb) & ((dmask <= HALF_W) | opened)
    ring = np.zeros(zb.shape, bool)
    ring[[0, -1], :] = True
    ring[:, [0, -1]] = True
    ring &= ~arrays["channel"].astype(bool)
    lower &= ~ring                                        # never on the boundary ring off the old mask (west-edge slot, xsbed4)
    zout = np.where(lower, znew, zb)
    arrays["z_bed"] = zout.astype(arrays["z_bed"].dtype)
    cls_old = arrays["cls"].copy()
    arrays["cls"] = np.where(lower, 1, arrays["cls"]).astype(arrays["cls"].dtype)
    arrays["channel"] = (arrays["channel"].astype(bool) | lower).astype(arrays["channel"].dtype)
    arrays["manning"] = np.where(lower, CHANNEL_N, arrays["manning"]).astype(arrays["manning"].dtype)
    ch_old = st["channel"].astype(bool)
    for si, sname in enumerate(STREAMS):
        m = lower & (owner == si)
        dz = (zb - zout)[m]
        info["streams"].setdefault(sname, {}).update({
            "cells_lowered": int(m.sum()), "lowering_mean_m": float(dz.mean()) if dz.size else 0.0,
            "lowering_p90_m": float(np.percentile(dz, 90)) if dz.size else 0.0, "lowering_max_m": float(dz.max()) if dz.size else 0.0,
            "cells_outside_old_channel_mask": int((m & ~ch_old).sum()), "cells_reclassed_to_channel": int((m & (cls_old != 1)).sum()),
            "volume_added_m3": float(dz.sum() * cell * cell)})
    # per-section area / thalweg check along clean in-nest section lines and at the gauges
    chk = defaultdict(list)
    for k, sc in secs.items():
        if not (sc["in_nest"] and sc["clean"]):
            continue
        bank = float(min(sc["z"][0], sc["z"][-1]))
        L = float(sc["st"][-1] - sc["st"][0])
        n_ = max(int(L / 2.0), 2)
        f = np.linspace(0, 1, n_)
        px = sc["lb_xy"][0] + f * (sc["rb_xy"][0] - sc["lb_xy"][0])
        py = sc["lb_xy"][1] + f * (sc["rb_xy"][1] - sc["lb_xy"][1])
        cc = np.clip(np.floor((px - g["x0"]) / cell).astype(int), 0, nx - 1)
        rr = np.clip(np.floor((g["y1"] - py) / cell).astype(int), 0, ny - 1)
        zs = np.interp(sc["st"][0] + f * L, sc["st"], sc["z"])
        ds = L / (n_ - 1)
        a = [float(np.maximum(bank - zz, 0).sum() * ds) for zz in (zs, zb[rr, cc], zout[rr, cc])]
        tx, ty = sc["thw_xy"]
        c0, r0 = int((tx - g["x0"]) // cell), int((g["y1"] - ty) // cell)
        w = (slice(max(r0 - 2, 0), r0 + 3), slice(max(c0 - 2, 0), c0 + 3))
        chk[k[0]].append((a[1] / max(a[0], 1), a[2] / max(a[0], 1), float(zb[w].min()) - sc["thalweg"], float(zout[w].min()) - sc["thalweg"]))
    info["check_clean_sections"] = {s_: {"n": len(v), "area_old_over_survey_median": float(np.median([x[0] for x in v])),
                                         "area_new_over_survey_median": float(np.median([x[1] for x in v])),
                                         "area_new_over_survey_p10_p90": [float(np.percentile([x[1] for x in v], q)) for q in (10, 90)],
                                         "thalweg_old_minus_survey_median_m": float(np.median([x[2] for x in v])),
                                         "thalweg_new_minus_survey_median_m": float(np.median([x[3] for x in v]))}
                                    for s_, v in chk.items()}
    gauges = {"08073600": (-95.5577213, 29.7621734), "08073700": (-95.5235538, 29.7468960), "08074000": (-95.4085505, 29.7602283),
              "08074500": (-95.3971612, 29.7752278), "08074540": (-95.3680556, 29.7927778), "08074598": (-95.3585490, 29.7666168)}
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, g["crs"], always_xy=True)
    info["gauges_min_bed_100m"] = {}
    for gid, ll in gauges.items():
        x, y = tr.transform(*ll)
        w = (slice(int((g["y1"] - y) // cell) - 10, int((g["y1"] - y) // cell) + 11), slice(int((x - g["x0"]) // cell) - 10, int((x - g["x0"]) // cell) + 11))
        info["gauges_min_bed_100m"][gid] = {"old": float(zb[w].min()), "new": float(zout[w].min()), "cells_changed": int(lower[w].sum())}
    np.savez_compressed(d / f"static{tag}.npz", **arrays)
    idx = np.flatnonzero(lower.ravel())
    np.savez_compressed(d / f"static{tag}_changes.npz", pixel=idx, old_bed=zb.ravel()[idx].astype(np.float32),
                        new_bed=zout.ravel()[idx].astype(np.float32), stream=owner.ravel()[idx],
                        old_cls=cls_old.ravel()[idx], streams=np.array(STREAMS))
    info["changed_pixels_total"] = int(idx.size)
    (d / f"static{tag}_changes.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    main()
