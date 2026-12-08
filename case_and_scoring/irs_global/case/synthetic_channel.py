"""Synthetic conveyance test of the FloodAstra+ 2D engine (30 Oct 2026; rule in irs_surat/notes/worklog_2026-10-30.md 08:29 IST).

    FLOODASTRA_SRC=<engine>/src python case/synthetic_channel.py <case> [--hours 4] [--angle 0|45] [--phi 1.0] [--tag R1.6.1]

Straight prismatic reach, length 4 km, bed slope S0 = 5e-4, 10 m grid (2 triangles per cell, case/mesh.grid_mesh):
trapezoidal channel 40 m bed, 1:2 side slopes, 5 m deep; 100 m floodplain each side at bank level; Manning 0.035 channel,
0.06 floodplain. Normal depth 7 m (2 m on the floodplain). Inflow Q = strip Manning sum psi (1/n) h^(5/3) sqrt(S0) dy at
normal depth (psi = floodplain edge open fraction where buildings are on, else 1) on the upstream boundary edges; downstream
edges hold the normal water level (stage boundary, riemann ghost velocity); side walls closed. Start at normal depth.
Order 2, cfl 0.65, max_dt 10 s. Metrics, last hour, middle 1 km (s 1500-2500 m): discharge through the mid cut (s 2000,
probe edges), strip Manning at the model's own mean depths per lateral strip and its WSE slope, depths vs normal, mass.
Writes derived/synthetic/runs/synthetic_channel_<case>_<tag>_EXP-conv/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _engine  # noqa: F401,E402
import floodastra.core.triangular_backend as tb  # noqa: E402
from floodastra.core.backends import get_array_backend  # noqa: E402
from floodastra.core.config import BackendConfig  # noqa: E402
from floodastra.core.triangular_backend import (  # noqa: E402
    TriangularSurfaceState, build_triangular_surface_topology, stable_triangular_timestep_s, step_triangular_surface,
    triangular_topology_to_backend)
from floodastra.forcing import StageBoundary, SurfaceForcingBuilder, TimeSeries, assign_boundary_code  # noqa: E402
from floodastra.forcing.sources import InflowBoundary  # noqa: E402

from mesh import grid_mesh  # noqa: E402

LEN, S0, CELL = 4000.0, 5e-4, 10.0
BW, SIDE, DEPTH_BANK, FP = 40.0, 2.0, 5.0, 100.0
N_CH, N_FP = 0.035, 0.06
H_NORMAL = 7.0
HALF = BW / 2 + SIDE * DEPTH_BANK + FP          # 130 m


PROFILE = "compound"


def zsec(n):
    """bed elevation (relative to the thalweg at s = 0) across the section ("rect": flat, for the discriminating tests)."""
    if PROFILE == "rect":
        return np.zeros_like(np.asarray(n, float))
    a = np.abs(n)
    return np.where(a <= BW / 2, 0.0, np.where(a <= BW / 2 + SIDE * DEPTH_BANK, (a - BW / 2) / SIDE, DEPTH_BANK))


def _patch_hllc():
    import floodastra.core.equations as eq
    orig = eq.hll_shallow_water_normal_flux

    def hllc_t(h_left, hu_left, hv_left, h_right, hu_right, hv_right, normal_x, normal_y, gravity_mps2=9.80665, min_depth_m=1.0e-5):
        fh, fhu, fhv = orig(h_left, hu_left, hv_left, h_right, hu_right, hv_right, normal_x, normal_y, gravity_mps2, min_depth_m)
        xp = np
        tx, ty = -np.asarray(normal_y), np.asarray(normal_x)
        hl, hr = np.maximum(h_left, 0.0), np.maximum(h_right, 0.0)
        vtl = np.where(hl > min_depth_m, (hu_left * tx + hv_left * ty) / np.maximum(hl, min_depth_m), 0.0)
        vtr = np.where(hr > min_depth_m, (hu_right * tx + hv_right * ty) / np.maximum(hr, min_depth_m), 0.0)
        fn = fhu * normal_x + fhv * normal_y
        ft = fh * np.where(fh >= 0.0, vtl, vtr)
        return fh, fn * normal_x + ft * tx, fn * normal_y + ft * ty
    eq.hll_shallow_water_normal_flux = hllc_t


def strip_q(h, n_strip, psi_strip, S, dy):
    return float(np.sum(psi_strip / n_strip * np.maximum(h, 0) ** (5 / 3) * np.sqrt(max(S, 0.0)) * dy))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--angle", type=float, default=0.0)
    p.add_argument("--phi", type=float, default=1.0, help="floodplain storage porosity (edge open fraction derived as min)")
    p.add_argument("--hours", type=float, default=4.0)
    p.add_argument("--tag", default="R1.6.1")
    p.add_argument("--avg-min", type=float, default=60.0, help="averaging window at the end (min); steady check compares its halves")
    p.add_argument("--backend", default="numpy")
    p.add_argument("--bed", default="pixel", choices=["pixel", "centroid"])
    p.add_argument("--tri", default="checker", choices=["checker", "fixed"],
                   help="checker = production case/mesh.grid_mesh (diagonal alternates with (row+col) parity); fixed = every pixel "
                        "split with the same tl-br diagonal (the fixture in the engine's test_conveyance_r18.py)")
    p.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), help="shift of the reach origin against the grid (m, x y)")
    p.add_argument("--profile", default="compound", choices=["compound", "rect"])
    p.add_argument("--hllc-test", action="store_true",
                   help="DIAGNOSTIC ONLY (numpy backend): monkeypatch the engine's HLL so the tangential momentum flux is upwinded "
                        "with the mass flux (HLLC contact/shear wave), to test the lateral numerical-viscosity hypothesis")
    p.add_argument("--order", type=int, default=2, choices=[1, 2])
    p.add_argument("--depth", type=float, default=None, help="normal depth for --profile rect (default 2 m)")
    a = p.parse_args()
    if a.hllc_test:
        _patch_hllc()
    global PROFILE, H_NORMAL
    PROFILE = a.profile
    if a.profile == "rect":
        H_NORMAL = a.depth or 2.0
    th = np.deg2rad(a.angle)
    es, en_ = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    # grid box holding the rotated reach (+ 40 m margin)
    off = np.array(a.offset, float)
    corners = np.array([s * es + n * en_ for s in (0, LEN) for n in (-HALF, HALF)]) + off
    # grid origin snapped to whole cells, so --offset moves the reach against a FIXED grid (grid-parity sweep)
    x0, y0 = np.floor((corners.min(axis=0) - 40) / CELL) * CELL
    x1, y1 = np.ceil((corners.max(axis=0) + 40) / CELL) * CELL
    nx, ny = int(np.ceil((x1 - x0) / CELL)), int(np.ceil((y1 - y0) / CELL))
    X = x0 + (np.arange(nx) + 0.5) * CELL
    Y = y1 - (np.arange(ny) + 0.5) * CELL
    XX, YY = np.meshgrid(X, Y)
    S_ = (XX - off[0]) * es[0] + (YY - off[1]) * es[1]
    N_ = (XX - off[0]) * en_[0] + (YY - off[1]) * en_[1]
    dom = (S_ >= 0) & (S_ <= LEN) & (np.abs(N_) <= HALF)
    nodes, tris, pix = grid_mesh(dom, x0, y1, CELL)
    if a.tri == "fixed":
        rr_, cc_ = np.divmod(pix[0::2], nx)
        corners = np.stack([rr_ * (nx + 1) + cc_, rr_ * (nx + 1) + cc_ + 1, (rr_ + 1) * (nx + 1) + cc_ + 1, (rr_ + 1) * (nx + 1) + cc_], 1)
        used, inv = np.unique(corners.ravel(), return_inverse=True)
        tl, tr, br, bl = inv.reshape(-1, 4).T
        nr_, nc_ = np.divmod(used, nx + 1)
        nodes = np.column_stack([x0 + nc_ * CELL, y1 - nr_ * CELL]).astype(np.float64)
        tris = np.empty((2 * tl.size, 3), np.int64)
        tris[0::2], tris[1::2] = np.column_stack([tl, bl, br]), np.column_stack([tl, br, tr])
    cent = nodes[tris].mean(axis=1)
    s_c = (cent - off) @ es
    n_c = (cent - off) @ en_
    # bed rule (30 Oct amendment): "pixel" = both triangles of a pixel take the pixel-centre bed, as the production meshes do;
    # "centroid" = each triangle its own centroid bed (the first runs; exaggerates bank-step losses on diagonal faces)
    if a.bed == "pixel":
        r_, c_ = np.divmod(pix, nx)
        px_, py_ = X[c_], Y[r_]
        zbed = zsec((px_ - off[0]) * en_[0] + (py_ - off[1]) * en_[1]) - S0 * ((px_ - off[0]) * es[0] + (py_ - off[1]) * es[1])
    else:
        zbed = zsec(n_c) - S0 * s_c
    fp = (np.abs(n_c) > BW / 2 + SIDE * DEPTH_BANK) if a.profile == "compound" else np.zeros(n_c.size, bool)
    man = np.where(fp, N_FP, N_CH)
    kw = {}
    if a.phi < 1.0:
        kw = {"storage_porosity": np.where(fp, a.phi, 1.0).astype(np.float32), "derive_edge_open_fraction_from_storage": True}
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=zbed, manning_n=man, boundary_mode="closed", **kw)
    L, R = np.asarray(topo.edge_left_cell), np.asarray(topo.edge_right_cell)
    from floodastra.mesh.edges import build_edges
    from floodastra.core.triangular_backend import _orient_triangles_ccw
    oriented, _ = _orient_triangles_ccw(nodes, tris)
    _l, _r, _nx, _ny, _len, _p, en = build_edges(nodes, oriented)
    mid = 0.5 * (nodes[en[:, 0]] + nodes[en[:, 1]])
    s_e = (mid - off) @ es
    bnd = np.flatnonzero(R < 0)
    up = bnd[s_e[bnd] < 1.5 * CELL]
    dn = bnd[s_e[bnd] > LEN - 1.5 * CELL]
    psi_fp = a.phi if a.phi < 1.0 else 1.0
    # strip reference at normal depth (1 m strips)
    ys = np.arange(-HALF + 0.5, HALF, 1.0)
    zs = zsec(ys)
    n_s = np.where(np.abs(ys) > BW / 2 + SIDE * DEPTH_BANK, N_FP, N_CH) if a.profile == "compound" else np.full(ys.size, N_CH)
    psi_s = np.where(np.abs(ys) > BW / 2 + SIDE * DEPTH_BANK, psi_fp, 1.0)
    Q = strip_q(H_NORMAL - zs, n_s, psi_s, S0, 1.0)
    lev_dn = H_NORMAL - S0 * LEN
    topo = assign_boundary_code(topo, dn, "dirichlet_stage")
    forcing = SurfaceForcingBuilder(topo, cent, rainfall_mps=TimeSeries.constant(0.0),
                                    stage_boundaries=[StageBoundary(dn, TimeSeries.constant(lev_dn), "normal")],
                                    inflows=[InflowBoundary(up, TimeSeries.constant(Q), "q")])
    tb.STAGE_BOUNDARY_VELOCITY = "riemann"
    backend = get_array_backend(BackendConfig(name=a.backend))
    xp = backend.xp
    from dataclasses import replace
    topo_d = triangular_topology_to_backend(replace(topo, spatial_order=a.order), backend)
    h0 = np.maximum(H_NORMAL - S0 * s_c - zbed, 0.0)
    # initial velocity: uniform-flow pore/plan velocity along s (q per unit width / h)
    u0 = np.where(h0 > 0, (1.0 / man) * h0 ** (2 / 3) * np.sqrt(S0), 0.0)
    qh = h0 * u0
    state = TriangularSurfaceState(h_m=xp.asarray(h0.astype(np.float32)), hu_m2ps=xp.asarray((qh * es[0]).astype(np.float32)),
                                   hv_m2ps=xp.asarray((qh * es[1]).astype(np.float32)))
    # mid cut: interior edges whose dual segment crosses s = 2000
    sL, sR = s_c[L], np.where(R >= 0, s_c[np.maximum(R, 0)], np.nan)
    cut = np.flatnonzero((R >= 0) & (((sL < 2000) & (sR >= 2000)) | ((sL >= 2000) & (sR < 2000))))
    sign = np.where(sL[cut] < 2000, 1.0, -1.0)
    probe = xp.asarray(cut.astype(np.int32))
    mid_ch = (s_c >= 1500) & (s_c <= 2500) & (np.abs(n_c) <= BW / 2)
    area = np.asarray(topo.cell_area_m2, np.float64)
    stor = area * (np.asarray(topo.storage_porosity, np.float64) if topo.storage_porosity is not None else 1.0)
    v0 = float((h0 * stor).sum())
    t, steps, t_end = 0.0, 0, a.hours * 3600.0
    q_acc, t_acc, vin, vnet = 0.0, 0.0, 0.0, 0.0
    t_avg = a.avg_min * 60.0
    half = {0: [0.0, 0.0, 0.0, 0], 1: [0.0, 0.0, 0.0, 0]}      # q volume, time, mid-depth sum, n
    hsum, nsum = np.zeros(h0.size), 0
    wall = time.time()
    dt = 1.0
    while t < t_end - 1e-9:
        if steps % 20 == 0:
            dt = min(stable_triangular_timestep_s(topo_d, state, cfl=0.65) * 0.9, 10.0)
        step = min(dt, t_end - t)
        f = forcing.forcing(t, step, xp)
        state, diag = step_triangular_surface(state, topo_d, f, timestep_s=step, probe_edges=probe)
        vin += forcing.source_volume_m3(t, t + step)
        vnet += float(np.asarray(diag.boundary_net_flux_m3))
        t += step
        steps += 1
        if t > t_end - t_avg:
            pv = np.asarray(diag.probe_edge_volume_m3, np.float64)
            qv = float((pv * sign).sum())
            q_acc += qv
            t_acc += step
            k_ = 0 if t <= t_end - 0.5 * t_avg else 1
            half[k_][0] += qv
            half[k_][1] += step
            if steps % 50 == 0:
                hh_ = np.asarray(state.h_m, np.float64)
                half[k_][2] += float(hh_[mid_ch].mean())
                half[k_][3] += 1
            if steps % 50 == 0:
                hsum += np.asarray(state.h_m, np.float64)
                nsum += 1
    h_end = np.asarray(state.h_m, np.float64)
    vol = float((h_end * stor).sum())
    resid = vol - (v0 + vin + vnet)
    Q_mid = q_acc / max(t_acc, 1e-9)
    hm = hsum / max(nsum, 1)
    mid = (s_c >= 1500) & (s_c <= 2500)
    wse = zbed + hm
    wet = hm > 0.01
    S_mod = -np.polyfit(s_c[mid & wet], wse[mid & wet], 1)[0]
    # model depth per lateral 1 m strip from the mid-reach mean WSE (WSE flat across)
    wse_mid_at2000 = float(np.mean(wse[mid & wet] + S_mod * (s_c[mid & wet] - 2000)))
    h_strip = wse_mid_at2000 - (zsec(ys) - S0 * 2000)
    Q_man_model = strip_q(h_strip, n_s, psi_s, S_mod, 1.0)
    ch = mid & (np.abs(n_c) <= BW / 2)
    fpm = mid & fp
    out = {"triangulation": a.tri, "offset_m": list(a.offset), "bed_rule": a.bed, "hllc_test": bool(a.hllc_test), "profile": a.profile, "order": a.order, "case": a.case, "engine": str(_engine.ENGINE_SRC), "angle_deg": a.angle, "phi_floodplain": a.phi,
           "psi_floodplain_ref": psi_fp, "cells": int(tris.shape[0]), "steps": steps, "wall_s": round(time.time() - wall, 1),
           "Q_in": Q, "Q_mid_last_hour": Q_mid, "Q_mid_over_Q_in": Q_mid / Q,
           "S_model": float(S_mod), "S0": S0, "Q_manning_at_model_state": Q_man_model,
           "Q_mid_over_manning_model_state": Q_mid / Q_man_model,
           "depth_channel_mid": float(np.mean(hm[ch])), "depth_floodplain_mid": float(np.mean(hm[fpm])),
           "depth_err_channel_rel": float(np.mean(hm[ch]) / H_NORMAL - 1),
           "depth_err_floodplain_rel": float(np.mean(hm[fpm]) / (H_NORMAL - DEPTH_BANK) - 1),
           "mass_residual_rel": resid / max(vin, 1e-9), "up_edges": int(up.size), "dn_edges": int(dn.size), "cut_edges": int(cut.size)}
    qh0, qh1 = half[0][0] / max(half[0][1], 1e-9), half[1][0] / max(half[1][1], 1e-9)
    dh0, dh1 = half[0][2] / max(half[0][3], 1), half[1][2] / max(half[1][3], 1)
    out.update({"hours": a.hours, "avg_min": a.avg_min, "steady_Q_change_rel": (qh1 - qh0) / max(abs(qh0), 1e-9),
                "steady_depth_change_rel": (dh1 - dh0) / max(dh0, 1e-9)})
    out["STEADY"] = bool(abs(out["steady_Q_change_rel"]) < 0.01 and abs(out["steady_depth_change_rel"]) < 0.01)
    out["PASS"] = out["STEADY"] and bool(abs(out["Q_mid_over_manning_model_state"] - 1) <= 0.10 and abs(out["depth_err_channel_rel"]) <= 0.10
                       and abs(out["depth_err_floodplain_rel"]) <= 0.10 and abs(out["mass_residual_rel"]) < 1e-3)
    d = Path(__file__).resolve().parents[1] / "derived" / "synthetic" / "runs" / f"synthetic_channel_{a.case}_{a.tag}_EXP-conv"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
