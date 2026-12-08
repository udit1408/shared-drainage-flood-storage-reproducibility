"""R1.8 conveyance and well-balancing regression tests (numpy reference path).

Added with the HLLC shear-wave flux (30 Oct 2026). Meshes are raster grids with two triangles per pixel and the pixel's bed on
both triangles, as the production case builders make them.
- lake at rest over a rough, partly dry bed stays at rest (well-balanced);
- Ritter dam break on a dry, frictionless bed (depth profile against the analytic solution);
- tilted plane: normal depth from Manning;
- straight compound channel (40 m trapezoid, 100 m floodplains), aligned: discharge / strip Manning at the model's own state
  within 3 %, with and without floodplain storage porosity (edge open fraction derived from storage); 45 deg staircase on the production checkerboard: 0.75 to 1.10 over four offsets
  (known limitation: stair-stepped walls; conforming meshes reach 1.00).
Each flow case also checks the mass ledger.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import floodastra.core.triangular_backend as tb
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (TriangularSurfaceState, build_triangular_surface_topology,
                                                stable_triangular_timestep_s, step_triangular_surface,
                                                triangular_topology_to_backend)
from floodastra.forcing import StageBoundary, SurfaceForcingBuilder, TimeSeries, assign_boundary_code
from floodastra.forcing.sources import InflowBoundary

G = 9.80665


def _grid(mask, cell, fixed_diagonal=False):
    """Raster mesh as the production builder (irs_global case/mesh.grid_mesh): diagonal alternating with (row + col) parity
    (checkerboard). fixed_diagonal=True splits every pixel with the same tl-br diagonal (stress fixture only)."""
    ny, nx = mask.shape
    r, c = np.nonzero(mask)
    corners = np.stack([r * (nx + 1) + c, r * (nx + 1) + c + 1, (r + 1) * (nx + 1) + c + 1, (r + 1) * (nx + 1) + c], 1)
    used, inv = np.unique(corners.ravel(), return_inverse=True)
    inv = inv.reshape(-1, 4)
    nr, nc = np.divmod(used, nx + 1)
    nodes = np.column_stack([nc * cell, (ny - nr) * cell]).astype(float)
    tl, tr, br, bl = inv.T
    if fixed_diagonal:
        even = np.ones(r.size, bool)
    else:
        even = ((r + c) % 2) == 0
    t1 = np.where(even[:, None], np.column_stack([tl, bl, br]), np.column_stack([tl, bl, tr]))
    t2 = np.where(even[:, None], np.column_stack([tl, br, tr]), np.column_stack([tr, bl, br]))
    tris = np.empty((2 * r.size, 3), np.int64)
    tris[0::2], tris[1::2] = t1, t2
    pix = np.repeat(r * nx + c, 2)
    return nodes, tris, pix


def _run_lake():
    rng = np.random.default_rng(3)
    ny, nx, cell = 12, 20, 10.0
    zp = rng.uniform(0.0, 2.0, size=(ny, nx))
    zp[5:7, 8:12] = 3.0                                   # dry island above the lake level
    nodes, tris, pix = _grid(np.ones((ny, nx), bool), cell)
    bed = zp.ravel()[pix]
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.03, boundary_mode="closed")
    backend = get_array_backend(BackendConfig(name="numpy"))
    topo = triangular_topology_to_backend(replace(topo, spatial_order=2), backend)
    h = np.maximum(2.5 - bed, 0.0)
    st = TriangularSurfaceState(h_m=h.copy(), hu_m2ps=np.zeros_like(h), hv_m2ps=np.zeros_like(h))
    f = SurfaceForcingBuilder(topo, nodes[tris].mean(axis=1)).forcing(0.0, 1.0, np)
    for _ in range(300):
        st, _ = step_triangular_surface(st, topo, f, timestep_s=0.5)
    return bed, h, st


def test_lake_at_rest_is_well_balanced():
    bed, h0, st = _run_lake()
    h = np.asarray(st.h_m, np.float64)
    wet = h0 > 0
    # the backend topology stores bed and areas in float32, so "at rest" means float32 round-off on the free surface
    # (eps32 x 2.5 m ~ 3e-7 m): measured 7e-8 m after 300 order-2 steps, identical on R1.6.1; velocities stay at round-off
    tol = 1e-6
    assert np.abs((bed + h)[wet] - 2.5).max() <= tol
    assert np.abs(np.asarray(st.hu_m2ps)).max() <= tol and np.abs(np.asarray(st.hv_m2ps)).max() <= tol
    assert np.all(h[~wet] == 0.0)


def test_ritter_dam_break_on_dry_bed():
    nx, ny, cell = 400, 2, 5.0                             # 2 km x 10 m, frictionless, dam at x = 1 km
    nodes, tris, pix = _grid(np.ones((ny, nx), bool), cell)
    cent = nodes[tris].mean(axis=1)
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(tris.shape[0]), manning_n=0.0,
                                             boundary_mode="closed")
    backend = get_array_backend(BackendConfig(name="numpy"))
    topo = triangular_topology_to_backend(replace(topo, spatial_order=2), backend)
    h0 = np.where(cent[:, 0] < 1000.0, 1.0, 0.0)
    st = TriangularSurfaceState(h_m=h0.copy(), hu_m2ps=np.zeros_like(h0), hv_m2ps=np.zeros_like(h0))
    f = SurfaceForcingBuilder(topo, cent).forcing(0.0, 1.0, np)
    t, T = 0.0, 60.0
    while t < T - 1e-9:
        dt = min(stable_triangular_timestep_s(topo, st, cfl=0.5), T - t)
        st, _ = step_triangular_surface(st, topo, f, timestep_s=dt)
        t += dt
    x = cent[:, 0] - 1000.0
    c0 = np.sqrt(G * 1.0)
    ritter = np.where(x <= -c0 * T, 1.0, np.where(x >= 2 * c0 * T, 0.0, (2 * c0 - x / T) ** 2 / (9 * G)))
    h = np.asarray(st.h_m, np.float64)
    m = (x > -c0 * T * 1.2) & (x < 2 * c0 * T * 1.1)
    assert np.abs(h[m] - ritter[m]).mean() / ritter[m].mean() < 0.05      # L1 error < 5 % over the rarefaction and front
    assert abs(float(h.sum() - h0.sum())) <= 1e-6 * float(h0.sum())       # closed box: mass conserved


def _channel(profile, angle=0.0, phi=1.0, hours=1.5, avg_s=1800.0, L=4000.0, offset=(0.0, 0.0), fixed_diagonal=False, diagnostics=None, floodplain_depth_m=None):
    """Straight reach, slope 5e-4, 10 m grid, pixel beds, inflow Q = strip Manning at normal depth, normal stage downstream."""
    S0, cell = 5e-4, 10.0
    if profile == "rect":
        half, hn = 60.0, 1.0
        zsec = lambda n: np.zeros_like(n)                                            # noqa: E731
        nsec = lambda n: np.full_like(n, 0.035)                                      # noqa: E731
        fpm = lambda n: np.zeros(n.shape, bool)                                      # noqa: E731
    else:
        half, hn = 130.0, 7.0
        if floodplain_depth_m is not None:
            hn = 5.0 + floodplain_depth_m
        zsec = lambda n: np.where(np.abs(n) <= 20, 0.0, np.where(np.abs(n) <= 30, (np.abs(n) - 20) / 2, 5.0))  # noqa: E731
        fpm = lambda n: np.abs(n) > 30                                               # noqa: E731
        nsec = lambda n: np.where(fpm(n), 0.06, 0.035)                               # noqa: E731
    th = np.deg2rad(angle)
    es, en = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    off = np.asarray(offset, float)
    corners = np.array([s * es + n * en for s in (0, L) for n in (-half, half)]) + off
    x0, y0 = np.floor((corners.min(0) - 30) / cell) * cell
    x1, y1 = np.ceil((corners.max(0) + 30) / cell) * cell
    nx_, ny_ = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    X = x0 + (np.arange(nx_) + 0.5) * cell
    Y = y1 - (np.arange(ny_) + 0.5) * cell
    XX, YY = np.meshgrid(X, Y)
    S_, N_ = (XX - off[0]) * es[0] + (YY - off[1]) * es[1], (XX - off[0]) * en[0] + (YY - off[1]) * en[1]
    mask = (S_ >= 0) & (S_ <= L) & (np.abs(N_) <= half)
    nodes, tris, pix = _grid(mask, cell, fixed_diagonal)
    nodes = nodes + np.array([x0, y0 - (ny_ * cell - (y1 - y0))])
    sp, npix = S_.ravel()[pix], N_.ravel()[pix]
    bed = zsec(npix) - S0 * sp
    man = nsec(npix)
    kw = {}
    if phi < 1.0:
        kw = {"storage_porosity": np.where(fpm(npix), phi, 1.0), "derive_edge_open_fraction_from_storage": True}
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=man, boundary_mode="closed", **kw)
    cent = nodes[tris].mean(axis=1)
    s_c = (cent - off) @ es
    L_, R_ = np.asarray(topo.edge_left_cell), np.asarray(topo.edge_right_cell)
    from floodastra.mesh.edges import build_edges
    oriented, _ = tb._orient_triangles_ccw(nodes, tris)
    *_, en_ = build_edges(nodes, oriented)
    mid = 0.5 * (nodes[en_[:, 0]] + nodes[en_[:, 1]])
    se = (mid - off) @ es
    bnd = np.flatnonzero(R_ < 0)
    up, dn = bnd[se[bnd] < 15], bnd[se[bnd] > L - 15]
    ys = np.arange(-half + 0.5, half, 1.0)
    psi = np.where(fpm(ys), phi, 1.0)
    strip = lambda wse_rel, S: float(np.sum(psi / nsec(ys) * np.maximum(wse_rel - zsec(ys), 0) ** (5 / 3) * np.sqrt(S)))  # noqa: E731
    Q = strip(hn, S0)
    topo = assign_boundary_code(topo, dn, "dirichlet_stage")
    fb = SurfaceForcingBuilder(topo, cent, stage_boundaries=[StageBoundary(dn, TimeSeries.constant(hn - S0 * L))],
                               inflows=[InflowBoundary(up, TimeSeries.constant(Q))])
    old = tb.STAGE_BOUNDARY_VELOCITY
    tb.STAGE_BOUNDARY_VELOCITY = "riemann"
    try:
        backend = get_array_backend(BackendConfig(name="numpy"))
        topo_d = triangular_topology_to_backend(replace(topo, spatial_order=2), backend)
        h = np.maximum(hn - S0 * s_c - bed, 0.0)
        u = np.where(h > 0, h ** (2 / 3) * np.sqrt(S0) / man, 0.0)
        st = TriangularSurfaceState(h_m=h.copy(), hu_m2ps=h * u * es[0], hv_m2ps=h * u * es[1])
        sL, sR = s_c[L_], np.where(R_ >= 0, s_c[np.maximum(R_, 0)], np.nan)
        mid_s = L / 2
        cut = np.flatnonzero((R_ >= 0) & (((sL < mid_s) & (sR >= mid_s)) | ((sL >= mid_s) & (sR < mid_s))))
        sign = np.where(sL[cut] < mid_s, 1.0, -1.0)
        area = np.asarray(topo.cell_area_m2)
        stor = area * (np.asarray(topo.storage_porosity) if topo.storage_porosity is not None else 1.0)
        v0, vin, vnet = float((h * stor).sum()), 0.0, 0.0
        t, T, qv, tq, hs, nh, steps, dt = 0.0, hours * 3600.0, 0.0, 0.0, 0.0, 0, 0, 1.0
        mid_m = (s_c > L / 2 - 500) & (s_c < L / 2 + 500)
        q_windows, time_windows = [0.0, 0.0], [0.0, 0.0]
        max_cfl_ratio = 0.0
        while t < T - 1e-9:
            if steps % 20 == 0:
                dt = min(stable_triangular_timestep_s(topo_d, st, cfl=0.65) * 0.9, 10.0)
            step = min(dt, T - t)
            if diagnostics is not None:
                max_cfl_ratio = max(max_cfl_ratio, step / stable_triangular_timestep_s(topo_d, st, cfl=0.65))
            st, d = step_triangular_surface(st, topo_d, fb.forcing(t, step, np), timestep_s=step, probe_edges=cut)
            vin += fb.source_volume_m3(t, t + step)
            vnet += float(d.boundary_net_flux_m3)
            t += step
            steps += 1
            if t > T - avg_s:
                q_step = float((np.asarray(d.probe_edge_volume_m3) * sign).sum())
                qv += q_step
                window = int(t > T - avg_s / 2)
                q_windows[window] += q_step
                time_windows[window] += step
                tq += step
                if steps % 25 == 0:
                    hs = hs + np.asarray(st.h_m, np.float64)
                    nh += 1
    finally:
        tb.STAGE_BOUNDARY_VELOCITY = old
    hm = hs / nh
    wet = mid_m & (hm > 0.01)
    wse = bed + hm
    Sm = -np.polyfit(s_c[wet], wse[wet], 1)[0]
    wse_mid = float(np.mean(wse[wet] + Sm * (s_c[wet] - L / 2)))
    q_mod = qv / tq
    q_man = strip(wse_mid + S0 * L / 2, Sm)
    resid = float((np.asarray(st.h_m, np.float64) * stor).sum()) - (v0 + vin + vnet)
    if diagnostics is not None:
        means = np.asarray(q_windows) / np.asarray(time_windows)
        diagnostics.update({"conveyance_ratio": q_mod / q_man, "mass_relative": resid / vin,
            "discharge_over_inflow": q_mod / Q, "discharge_m3ps": q_mod, "inflow_m3ps": Q,
            "manning_discharge_m3ps": q_man, "water_surface_slope": Sm,
            "window_discharge_m3ps": means.tolist(),
            "steady_q_relative_change": float(abs(means[1]-means[0])/max(abs(means[1]), 1e-12)),
            "max_dt_over_stable_cfl065": max_cfl_ratio, "steps": steps,
            "cells": len(bed), "final_depth_dtype": str(np.asarray(st.h_m).dtype),
            "min_final_depth_m": float(np.min(st.h_m)),
            "finite": bool(all(np.isfinite(z).all() for z in (st.h_m, st.hu_m2ps, st.hv_m2ps)))})
    return q_mod / q_man, resid / vin, q_mod / Q


def test_tilted_plane_normal_depth():
    ratio, mass, qq = _channel("rect")
    assert abs(ratio - 1) < 0.02 and abs(mass) < 1e-6 and abs(qq - 1) < 0.02


@pytest.mark.parametrize("phi", [1.0, 0.6])
def test_compound_channel_conveyance_aligned(phi):
    ratio, mass, qq = _channel("compound", phi=phi)
    assert abs(ratio - 1) < 0.03, ratio            # R1.6.1 (plain HLL): 0.87 / 0.89
    assert abs(mass) < 1e-6 and abs(qq - 1) < 0.03


@pytest.mark.parametrize("offset", [(0, 0), (3.33, 0), (5, 5), (6.67, 3.33)])
def test_compound_channel_conveyance_45deg_grid_offsets(offset, request):
    """Production checkerboard regression floor: 0.75 <= ratio <= 1.10.

    This floor was chosen after exploratory measurements (minimum 0.764); it
    distinguishes regressions, and is not an a priori physical-accuracy gate.

    Single-diagonal geometry remains a separately recorded stress case. Each
    offset must satisfy mass closure; a passing ratio cannot hide a bad ledger.
    """
    ratio, mass, qq = _channel("compound", angle=45.0, offset=offset)
    request.node.user_properties.extend([
        ("conveyance_ratio", ratio), ("mass_relative", mass), ("discharge_over_inflow", qq)])
    assert 0.75 <= ratio <= 1.10, (offset, ratio)
    assert abs(mass) < 1e-6, (offset, mass)


def test_compound_channel_45deg_fixed_diagonal_stress(request):
    """Stress fixture, not a release gate: every pixel split with the same diagonal (not the production mesh). Recorded value
    only; must stay finite and mass-conserving."""
    ratio, mass, _ = _channel("compound", angle=45.0, fixed_diagonal=True)
    request.node.user_properties.extend([("stress_conveyance_ratio", ratio), ("mass_relative", mass)])
    assert np.isfinite(ratio) and abs(mass) < 1e-6


@pytest.mark.parametrize("floodplain_depth_m", [0.1, 0.3])
def test_shallow_floodplain_retains_compound_channel_conveyance(floodplain_depth_m, request):
    details = {}
    ratio, mass, qq = _channel("compound", hours=1.0, avg_s=900.0, L=2000.,
        floodplain_depth_m=floodplain_depth_m, diagnostics=details)
    request.node.user_properties.extend([(key, value) for key, value in details.items() if not isinstance(value, list)])
    assert abs(ratio-1) < 0.03, ratio
    assert abs(mass) < 1e-6 and abs(qq-1) < 0.02
    assert details['max_dt_over_stable_cfl065'] <= 1.0
    assert details['steady_q_relative_change'] < 0.01
