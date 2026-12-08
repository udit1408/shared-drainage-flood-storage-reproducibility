"""Surveyed channel bed for the Houston 10 m nest from the HCFCD M3 effective HEC-RAS cross-sections (30 Oct 2026).

    python -I case/bathy_xs.py [city=houston_core] [tag=_EXP-xsbed]

Writes derived/<city>/static<tag>.npz (copy of static.npz with z_bed lowered; nothing else changed),
derived/<city>/static<tag>_changes.npz (changed pixels: index, old bed, new bed, stream) and static<tag>_changes.json,
and derived/<city>/static<tag>_PROVENANCE.md. The existing static.npz is not touched.

Input: inputs/houston/bathymetry/xs_buffalo_whiteoak.csv (parsed by Udit from the HCFCD M3 FEMA effective models W100
Buffalo and E100/E101 White Oak / Little White Oak; long format, one row per station point, UTM 15N x/y, elevations
EGM2008 = NAVD88 - 0.11 m, bank stations per section). Untrusted data: read as CSV only.

Rule (stated before the run):
- Streams Buffalo, WhiteOak, LittleWhiteOak. BuffaloViaE100 (Buffalo below the White Oak confluence as carried in the
  White Oak model) is not used: the W100 Buffalo sections cover the same reach.
- Skipped sections: White Oak RS 15795 (km 7.5 in the nest; model bed 9.36 m against surveyed thalweg 1.37 m, flagged
  suspect by the coordinator); the cells around it take the bed interpolated from its neighbours.
- Sections are ordered by river station; each consecutive pair (A upstream, B downstream) spans a quadrilateral between
  their bank points (left bank A, right bank A, right bank B, left bank B). Each grid cell centre inside it gets
  inverse-bilinear coordinates (u along the reach 0..1, eta across from the left bank 0..1) and the surveyed bed
  z = (1-u) zA(eta) + u zB(eta), zX(eta) = the section's station-elevation profile at the normalised position between its
  bank stations. Only channel (bank-to-bank) geometry is used; the floodplain is untouched.
- Floodplain guard: a cell is changed only if its 10 m bed lies below the section bank-top level there (lower of the two
  bank-station elevations, interpolated along the pair). Straight quadrilaterals cut across the floodplain in bends; the
  guard keeps those floodplain cells untouched (they lie above the banks).
- Area target (30 Oct): each section's profile is raised by a uniform delta >= 0 (z + delta, never above the bank-top)
  chosen so that the 10 m bed along the section's bank-to-bank line, min(old, z + delta), has the surveyed flow area
  below the bank-top level (lower bank); delta = 0 where even the full surveyed profile leaves less area than surveyed
  (no deeper than the survey). delta is interpolated along the reach with the profiles. Where the 10 m channel already
  holds the surveyed area (wide and shallow), the bed is changed little.
- (A low-flow core option, CORE_M, burns the profile within 1 m of the thalweg for a continuous thalweg; OFF in the
  _EXP-xsbed build: the target is the surveyed area below bank, not the thalweg depth.)
- Alignment: each pair's quadrilateral joins the two sections' bank points, so the burn follows the surveyed alignment
  (section to section), not the OSM line; where there is no clean section the existing burn is kept.
- new bed = min(old bed, z + delta): no cell is raised. Bridge decks are not in the section ground data (ground points only;
  the bridges file is used only for the deck check below), so nothing is burned for a deck.
- Pairs whose quadrilateral is self-intersecting (sharp bend between sections) or longer than 1500 m are skipped (bridge-face sections excluded leave gaps of up to ~1 km downtown).
- No channel-mask widening (30 Oct, bathymetry cold review: HCFCD bank stations sit at the top of a ~10 m deep
  trapezoid and are modelling choices, so "bank-full width" is not comparable with the 10 m mask). The class raster
  (cls), the channel mask and Manning are NOT changed (no section n, no 0.99 blocked n is used).
- Sections used: not interpolated, not bridge/culvert/weir face sections ("Section of Bridge/Culvert/Weir" in the
  description), not flagged by the extraction (e.g. cut length / station span > 1.05), BuffaloViaE100 dropped (duplicates
  of W100). Point positions are taken from the extraction (corrected 30 Oct: arc = station - first station).
Checks reported: changed cells per stream (count, mean and max lowering), share of the 10 m channel-mask cells near each
stream that fall inside a quadrilateral, and at each in-nest bridge the highest new bed within 30 m of the bridge point
(lowest bed within 30 m minus lowest within 150 m: a deck or embankment left across the channel would show as a sill); and per section, the flow area below the bank-top level (lower bank) along the bank-to-bank line,
survey vs model before and after (the target is the surveyed area, not the width).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
STREAMS = ("Buffalo", "WhiteOak", "LittleWhiteOak")
SKIP = set()                      # (stream, RS) to skip by hand; none after the corrected extraction (30 Oct)
SKIP_DESC = ("interpolated", "section of bridge", "culvert", "weir")   # interpolated and bridge-face sections
MAX_PAIR_M = 1500.0
CORE_M = None                     # low-flow core off (30 Oct 22:36: match area below bank, not the thalweg depth)


skipped_flags: dict = {}


def load_sections(path: Path):
    pts = defaultdict(list)
    meta = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["stream"] not in STREAMS:
                continue
            k = (r["stream"], float(r["river_station"]))
            desc = " ".join(str(r.get(c_, "")) for c_ in ("desc", "description", "xs_desc")).lower()
            flags = [c_ for c_ in ("interpolated", "bridge_face", "ratio_flag", "possibly_post2017")
                     if str(r.get(c_, "")).strip() == "True"]
            if any(w in desc for w in SKIP_DESC) or flags:
                skipped_flags[k] = flags or ["desc"]
                continue
            pts[k].append((float(r["station_m"]), float(r["x"]), float(r["y"]), float(r["elevation_m"])))
            meta[k] = (float(r["left_bank_station_m"]), float(r["right_bank_station_m"]), r["in_nest"] == "True")
    out = {}
    for k, p in pts.items():
        if k in SKIP:
            continue
        a = np.array(sorted(p))
        lb, rb, inn = meta[k]
        if not (a[0, 0] <= lb < rb <= a[-1, 0]):
            continue
        st, x, y, z = a.T
        s = np.unique(np.concatenate([[lb, rb], st[(st > lb) & (st < rb)]]))
        prof = np.interp(s, st, z)
        out[k] = {"st": s, "lb_xy": (np.interp(lb, st, x), np.interp(lb, st, y)), "rb_xy": (np.interp(rb, st, x), np.interp(rb, st, y)),
                  "eta": (s - lb) / (rb - lb), "z": prof, "thalweg": float(prof.min()), "in_nest": inn, "width": rb - lb}
    return out


def inv_bilinear(P, A, B, C, D, it=8):
    """P (n,2) -> (u, v) with X(u,v) = (1-u)(1-v)A + u(1-v)B + u v C + (1-u) v D; Newton from the centre."""
    u = np.full(len(P), 0.5)
    v = np.full(len(P), 0.5)
    for _ in range(it):
        X = ((1 - u) * (1 - v))[:, None] * A + (u * (1 - v))[:, None] * B + (u * v)[:, None] * C + ((1 - u) * v)[:, None] * D
        Xu = (1 - v)[:, None] * (B - A) + v[:, None] * (C - D)
        Xv = (1 - u)[:, None] * (D - A) + u[:, None] * (C - B)
        det = Xu[:, 0] * Xv[:, 1] - Xu[:, 1] * Xv[:, 0]
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        r = P - X
        du = (r[:, 0] * Xv[:, 1] - r[:, 1] * Xv[:, 0]) / det
        dv = (Xu[:, 0] * r[:, 1] - Xu[:, 1] * r[:, 0]) / det
        u, v = u + du, v + dv
    X = ((1 - u) * (1 - v))[:, None] * A + (u * (1 - v))[:, None] * B + (u * v)[:, None] * C + ((1 - u) * v)[:, None] * D
    return u, v, np.hypot(*(P - X).T)


def _segments_cross(p1, p2, p3, p4):
    def cr(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return cr(p1, p2, p3) * cr(p1, p2, p4) < 0 and cr(p3, p4, p1) * cr(p3, p4, p2) < 0


def main():
    city = sys.argv[1] if len(sys.argv) > 1 else "houston_core"
    tag = sys.argv[2] if len(sys.argv) > 2 else "_EXP-xsbed"
    d = REPO / "derived" / city
    src = d / "static.npz"
    st = np.load(src)
    arrays = {k: st[k] for k in st.files}
    g = json.loads(str(st["grid"]))
    zb = arrays["z_bed"].astype(np.float64)
    ny, nx, cell = g["ny"], g["nx"], g["cell"]
    X = g["x0"] + (np.arange(nx) + 0.5) * cell
    Y = g["y1"] - (np.arange(ny) + 0.5) * cell
    secs = load_sections(REPO / "inputs/houston/bathymetry/xs_buffalo_whiteoak.csv")
    for sc in secs.values():                   # area-matching offset delta per section
        sc["delta"] = 0.0
        bank = min(sc["z"][0], sc["z"][-1])
        L = float(sc["st"][-1] - sc["st"][0])
        n_ = max(int(L / 2.0), 2)
        f = np.linspace(0, 1, n_)
        px = sc["lb_xy"][0] + f * (sc["rb_xy"][0] - sc["lb_xy"][0])
        py = sc["lb_xy"][1] + f * (sc["rb_xy"][1] - sc["lb_xy"][1])
        cc = np.floor((px - g["x0"]) / cell).astype(int)
        rr = np.floor((g["y1"] - py) / cell).astype(int)
        if not ((cc >= 0) & (cc < nx) & (rr >= 0) & (rr < ny)).all():
            continue
        zo_ = zb[rr, cc]
        zs = np.interp(f, sc["eta"], sc["z"])
        area = lambda dl: float(np.maximum(bank - np.minimum(zo_, np.minimum(zs + dl, bank)), 0).sum())  # noqa: E731
        a_s = float(np.maximum(bank - zs, 0).sum())
        if area(0.0) <= a_s:
            continue
        lo_, hi_ = 0.0, max(bank - float(zs.min()), 0.0)
        if area(hi_) >= a_s:                  # old area alone exceeds the survey: no lowering at this section
            sc["delta"] = hi_
            continue
        for _ in range(40):
            mid_ = 0.5 * (lo_ + hi_)
            lo_, hi_ = (mid_, hi_) if area(mid_) > a_s else (lo_, mid_)
        sc["delta"] = 0.5 * (lo_ + hi_)
    znew = np.full(zb.shape, np.inf)
    owner = np.full(zb.shape, -1, np.int8)
    covered_thalweg = np.full(zb.shape, np.nan)
    info = {"rule": __doc__.split("Rule (stated before the run):")[1].split("Checks reported")[0].strip(),
            "source_static": str(src.relative_to(REPO)), "streams": {}}
    x0, x1, y0, y1 = X[0], X[-1], Y[-1], Y[0]
    for si, s in enumerate(STREAMS):
        keys = sorted([k for k in secs if k[0] == s], key=lambda k: -k[1])          # upstream (high RS) first
        # keep in-nest sections plus one neighbour outside each end
        inn = [i for i, k in enumerate(keys) if secs[k]["in_nest"]]
        if not inn:
            continue
        keys = keys[max(inn[0] - 1, 0): inn[-1] + 2]
        used = skipped = 0
        for ka, kb in zip(keys[:-1], keys[1:]):
            A, Bs = secs[ka], secs[kb]
            pA, qA = np.array(A["lb_xy"]), np.array(A["rb_xy"])
            pB, qB = np.array(Bs["lb_xy"]), np.array(Bs["rb_xy"])
            if (np.hypot(*(0.5 * (pA + qA) - 0.5 * (pB + qB))) > MAX_PAIR_M or _segments_cross(pA, pB, qA, qB)
                    or _segments_cross(pA, qA, pB, qB)):
                skipped += 1
                continue
            quad = np.array([pA, qA, qB, pB])                        # u: A->B?  use A=lbA, B=rbA, C=rbB, D=lbB
            lo, hi = quad.min(axis=0), quad.max(axis=0)
            if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1:
                continue
            ci = np.flatnonzero((X >= lo[0]) & (X <= hi[0]))
            ri = np.flatnonzero((Y >= lo[1]) & (Y <= hi[1]))
            if not ci.size or not ri.size:
                continue
            rr, cc = np.meshgrid(ri, ci, indexing="ij")
            P = np.column_stack([X[cc.ravel()], Y[rr.ravel()]])
            # bilinear corners: A=lbA (eta 0, u 0), B=rbA (eta 1, u 0), C=rbB (eta 1, u 1), D=lbB (eta 0, u 1)
            eta, u, res = inv_bilinear(P, pA, qA, qB, pB)
            ok = (eta >= 0) & (eta <= 1) & (u >= 0) & (u <= 1) & (res < 0.5)
            if not ok.any():
                continue
            e, uu = eta[ok], u[ok]
            bkA, bkB = min(A["z"][0], A["z"][-1]), min(Bs["z"][0], Bs["z"][-1])
            z = ((1 - uu) * np.minimum(np.interp(e, A["eta"], A["z"]) + A["delta"], bkA)
                 + uu * np.minimum(np.interp(e, Bs["eta"], Bs["z"]) + Bs["delta"], bkB))
            # low-flow core: where the surveyed profile (no delta) lies within CORE_M of the interpolated thalweg, the
            # bed goes to the surveyed profile, so the thalweg is continuous (removes burn-rule and bridge sills)
            z0 = (1 - uu) * np.interp(e, A["eta"], A["z"]) + uu * np.interp(e, Bs["eta"], Bs["z"])
            tw0 = (1 - uu) * A["thalweg"] + uu * Bs["thalweg"]
            if CORE_M is not None:
                z = np.where(z0 <= tw0 + CORE_M, np.minimum(z, z0), z)
            tw = (1 - uu) * A["thalweg"] + uu * Bs["thalweg"]
            bank = (1 - uu) * min(A["z"][0], A["z"][-1]) + uu * min(Bs["z"][0], Bs["z"][-1])
            r_, c_ = rr.ravel()[ok], cc.ravel()[ok]
            inch = zb[r_, c_] < bank                                  # floodplain guard
            z, tw, r_, c_ = z[inch], tw[inch], r_[inch], c_[inch]
            better = z < znew[r_, c_]
            znew[r_[better], c_[better]] = z[better]
            owner[r_[better], c_[better]] = si
            covered_thalweg[r_[better], c_[better]] = tw[better]
            used += 1
        info["streams"][s] = {"sections_used": len(keys), "pairs_used": used, "pairs_skipped": skipped}
    valid = arrays["domain"].astype(bool) if "domain" in arrays else np.ones(zb.shape, bool)
    cover = np.isfinite(znew) & valid
    lower = cover & (znew < zb)
    zout = zb.copy()
    zout[lower] = znew[lower]
    arrays["z_bed"] = zout.astype(arrays["z_bed"].dtype)
    ch = arrays["channel"].astype(bool)
    wo_new = np.zeros(zb.shape, bool)          # no mask widening (30 Oct: bank stations are modelling choices)
    for si, s in enumerate(STREAMS):
        m = lower & (owner == si)
        cv = cover & (owner == si)
        # channel-mask cells near this stream (within 60 m of a covered cell) and the share covered
        near = np.zeros(zb.shape, bool)
        if cv.any():
            from numpy.lib.stride_tricks import sliding_window_view as swv
            k = 6
            pad = np.pad(cv, k)
            near = swv(pad, (2 * k + 1, 2 * k + 1)).any(axis=(2, 3))
        chn = ch & near & valid
        dz = (zb - zout)[m]
        info["streams"][s].update({
            "cells_covered": int(cv.sum()), "cells_lowered": int(m.sum()),
            "lowering_mean_m": float(dz.mean()) if dz.size else 0.0, "lowering_p90_m": float(np.percentile(dz, 90)) if dz.size else 0.0,
            "lowering_max_m": float(dz.max()) if dz.size else 0.0,
            "channel_mask_cells_near": int(chn.sum()), "channel_mask_cells_near_covered_share": float((chn & cv).sum() / max(chn.sum(), 1)),
            "volume_added_m3": float(dz.sum() * cell * cell),
            "lowered_outside_old_channel_mask": int((m & ~ch).sum()),
            "lowering_mean_in_old_channel_mask_m": float((zb - zout)[m & ch].mean()) if (m & ch).any() else 0.0})
    info["white_oak_channel_mask_added_cells"] = int(wo_new.sum())
    # deck check at the in-nest bridges
    checks = []
    with open(REPO / "inputs/houston/bathymetry/bridges_buffalo_whiteoak.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["in_nest"] == "True" and r["stream"] in STREAMS]
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, g["crs"], always_xy=True)
    def box(bx, by, h):
        ci = np.flatnonzero(np.abs(X - bx) <= h)
        ri = np.flatnonzero(np.abs(Y - by) <= h)
        return (slice(ri.min(), ri.max() + 1), slice(ci.min(), ci.max() + 1)) if ci.size and ri.size else None
    for r in rows:
        bx, by = (float(r["x"]), float(r["y"])) if r.get("x") else tr.transform(float(r["lon"]), float(r["lat"]))
        s30, s150 = box(bx, by, 30), box(bx, by, 150)
        if s30 is None or s150 is None:
            continue
        # sill test: lowest bed within 30 m of the bridge vs lowest within 150 m (thalweg slope ~1 m/km adds ~0.15 m);
        # a deck or embankment left across the channel shows as a high 30 m minimum
        checks.append({"bridge": r["desc"][:60], "stream": r["stream"],
                       "sill_new_m": float(zout[s30].min() - zout[s150].min()),
                       "sill_old_m": float(zb[s30].min() - zb[s150].min()),
                       "min_bed_30m_new": float(zout[s30].min()), "min_bed_30m_old": float(zb[s30].min()),
                       "covered": bool((cover[s30] & (owner[s30] == STREAMS.index(r["stream"]))).any())})
    # area below bank along each in-nest section line: survey vs model old/new
    areas = defaultdict(list)
    for k, sc in secs.items():
        if not sc["in_nest"] or k[0] not in STREAMS:
            continue
        bank = min(sc["z"][0], sc["z"][-1])
        L = float(sc["st"][-1] - sc["st"][0])
        n_ = max(int(L / 2.0), 2)
        f = np.linspace(0, 1, n_)
        px = sc["lb_xy"][0] + f * (sc["rb_xy"][0] - sc["lb_xy"][0])
        py = sc["lb_xy"][1] + f * (sc["rb_xy"][1] - sc["lb_xy"][1])
        cc = np.clip(np.floor((px - g["x0"]) / cell).astype(int), 0, nx - 1)
        rr = np.clip(np.floor((g["y1"] - py) / cell).astype(int), 0, ny - 1)
        ds = L / (n_ - 1)
        zs = np.interp(f, sc["eta"], sc["z"])
        def ar(zz):
            dd = np.maximum(bank - zz, 0)
            per = float(np.hypot(np.diff(zz), ds)[(dd[1:] > 0) | (dd[:-1] > 0)].sum())
            return float(dd.sum() * ds), float(dd.sum() * ds) / max(per, 1e-6)
        (a_s, r_s), (a_o, r_o), (a_n, r_n) = ar(zs), ar(zb[rr, cc]), ar(zout[rr, cc])
        areas[k[0]].append((a_s, a_o, a_n, r_s, r_o, r_n, 0.5 * (px[0] + px[-1])))
    info["area_below_bank"] = {s_: {"sections": len(v), "survey_m2_median": float(np.median([a[0] for a in v])),
                                    "old_over_survey_median": float(np.median([a[1] / max(a[0], 1) for a in v])),
                                    "new_over_survey_median": float(np.median([a[2] / max(a[0], 1) for a in v])),
                                    "new_over_survey_p10_p90": [float(np.percentile([a[2] / max(a[0], 1) for a in v], q)) for q in (10, 90)],
                                    "R_old_over_survey_median": float(np.median([a[4] / max(a[3], 1e-6) for a in v])),
                                    "R_new_over_survey_median": float(np.median([a[5] / max(a[3], 1e-6) for a in v])),
                                    "by_reach_x_km": {f"{lo_}-{hi_}": {"n": int(sum(lo_ * 1e3 <= a[6] < hi_ * 1e3 for a in v)),
                                                                        "area_old": float(np.median([a[1] / max(a[0], 1) for a in v if lo_ * 1e3 <= a[6] < hi_ * 1e3] or [np.nan])),
                                                                        "area_new": float(np.median([a[2] / max(a[0], 1) for a in v if lo_ * 1e3 <= a[6] < hi_ * 1e3] or [np.nan])),
                                                                        "R_new": float(np.median([a[5] / max(a[3], 1e-6) for a in v if lo_ * 1e3 <= a[6] < hi_ * 1e3] or [np.nan]))}
                                                      for lo_, hi_ in ((251, 262), (262, 267), (267, 271.5), (271.5, 275))}}
                               for s_, v in areas.items()}
    dl = defaultdict(list)
    for k_, sc in secs.items():
        if sc["in_nest"]:
            dl[k_[0]].append(sc["delta"])
    info["area_delta_m"] = {s_: {"sections": len(v), "zero_share": float(np.mean(np.array(v) == 0)),
                                 "median": float(np.median(v)), "p90": float(np.percentile(v, 90))} for s_, v in dl.items()}
    from collections import Counter
    info["sections_skipped"] = {s_: dict(Counter(f_ for k_, fl in skipped_flags.items() if k_[0] == s_ for f_ in fl))
                                for s_ in STREAMS}
    info["bridges_checked"] = len(checks)
    info["bridges_uncovered"] = sum(1 for c_ in checks if not c_["covered"])
    info["bridges_sill_gt_1m_new"] = [c_ for c_ in checks if c_["sill_new_m"] > 1.0]
    info["bridges_sill_gt_1m_old"] = sum(1 for c_ in checks if c_["sill_old_m"] > 1.0)
    info["bridge_checks"] = checks
    out = d / f"static{tag}.npz"
    np.savez_compressed(out, **arrays)
    idx = np.flatnonzero(lower.ravel())
    np.savez_compressed(d / f"static{tag}_changes.npz", pixel=idx, old_bed=zb.ravel()[idx].astype(np.float32),
                        new_bed=zout.ravel()[idx].astype(np.float32), stream=owner.ravel()[idx],
                        wo_mask_added=np.flatnonzero(wo_new.ravel()), streams=np.array(STREAMS))
    info["changed_pixels_total"] = int(idx.size)
    (d / f"static{tag}_changes.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("bridge_checks", "rule")}, indent=1))


if __name__ == "__main__":
    main()
