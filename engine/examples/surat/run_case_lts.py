"""Run a Surat scenario with FloodAstra+ and save maxima, hourly snapshots and the mass ledger.

Copy of ``lab_research/irs_surat/case/run_case.py`` (case commit 329ec74, sha256 d981e3502bbf6ef7...)
for the R1.6 local-time-stepping validation (ADR-0014). The only additions are the options
``--lts-levels`` / ``--lts-ratio`` (passed to ``CoupledChannelSurface``) and the LTS statistics in
``summary.json``. The case module ``surat_case.py`` is imported unchanged from ``SURAT_CASE_DIR``.

    SURAT_CASE_DIR=.../irs_surat/case PYTHONPATH=<engine>/src \
        python run_case_lts.py S3 --cfl 0.65 --lts-levels 2 --lts-ratio 2 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
import time
from pathlib import Path

import os
import sys

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import TriangularSurfaceState, triangular_topology_to_backend
from floodastra.coupling.channel_surface import CoupledChannelSurface
from floodastra.outputs.accounting import EventMaxTracker
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

sys.path.insert(0, os.environ["SURAT_CASE_DIR"])
import surat_case as sc  # noqa: E402


def engine_version(repo: Path | None = None) -> dict:
    """Git commit of FloodAstra+ (default) or of ``repo``, and whether its tree had uncommitted changes."""
    import subprocess

    import floodastra

    repo = Path(floodastra.__file__).resolve().parents[2] if repo is None else repo
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        stamp = repo / "ENGINE_COMMIT"                 # deployed from `git archive` (no .git): stamped at deploy
        commit, dirty = (stamp.read_text().strip(), False) if stamp.exists() else ("unknown", True)
    return {"commit": commit, "dirty": dirty, "version": getattr(floodastra, "__version__", "unknown")}


def host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def infiltration_kw(case, a, xp) -> dict:
    if a.infiltration is None:
        return {}
    from floodastra.physics.soil_infiltration import InfiltrationParams

    mmh, mm = 1e-3 / 3600.0, 1e-3
    table = {c: (f0 * mmh, fc * mmh, k / 3600.0, smax * mm) for c, (f0, fc, k, smax) in sc.INFILTRATION_TABLE.items()}
    return {"infiltration": InfiltrationParams.from_classes(sc.zone_codes(case.centroids), table, a.infiltration)}


def cell_classes(case) -> np.ndarray:
    """IRS receptor class per solver cell (0 wetland, 1 water, 2 built-up, 3-5 non-designated, -1 outside SMC)."""
    orig = np.load(sc.LAB / "irs_surat/derived/mike_exports/replication_index/element_classes.npy")
    cls = np.full(len(case.cell_area), -1, dtype=np.int16)
    em = np.asarray(case.element_map)
    keep = np.flatnonzero(em >= 0)
    keep = keep[np.argsort(em[keep], kind="stable")][::-1]   # last write wins = first original element
    cls[em[keep]] = orig[keep]
    return cls


def control_sections_kw(case, a) -> dict:
    """E7: flux lines between IRS receptor groups and 1D-2D exchange by reach (output only)."""
    if not a.flux_lines:
        return {}
    from floodastra.outputs.flux_lines import ControlSections, FluxLine, exchange_groups_from_nodes

    cls = cell_classes(case)
    topo = case.topology_host
    wet, built, nondes = cls == 0, cls == 2, np.isin(cls, [3, 4, 5])
    lines = [FluxLine.from_cells("builtup_to_wetland", topo, from_cells=built, to_cells=wet),
             FluxLine.from_cells("all_to_wetland", topo, from_cells=~wet, to_cells=wet),
             FluxLine.from_cells("builtup_outflow", topo, from_cells=built, to_cells=~built),
             FluxLine.from_cells("builtup_to_nondesignated", topo, from_cells=built, to_cells=nondes),
             FluxLine.from_cells("wetland_to_nondesignated", topo, from_cells=wet, to_cells=nondes),
             FluxLine.from_cells("all_to_nondesignated", topo, from_cells=~nondes, to_cells=nondes)]
    groups = exchange_groups_from_nodes(case.coupling, case.reach_nodes)
    return {"control_sections": ControlSections(lines=lines, exchange_groups=groups, snapshot_interval_s=3600.0)}


def drain_capture(case, cap_mm_h: float) -> None:
    """Drain-capture sensitivity: on built-up cells, the share of rain below cap_mm_h is taken off the surface
    (static factor 1 - phi, phi = event-total captured share) and delivered as time-varying inflow to the 1D node of
    the nearest bank-coupled cell, in proportion to the built-up area each node serves. Volume is conserved."""
    from floodastra.forcing import TimeSeries
    import shapely

    rain = case.forcing.rainfall_mps                         # m/s
    r_mmh = np.asarray(rain.values) * 3.6e6
    phi = float(np.minimum(r_mmh, cap_mm_h).sum() / max(r_mmh.sum(), 1e-12))
    built = cell_classes(case) == 2
    factor = np.where(built, 1.0 - phi, 1.0)
    case.forcing = replace(case.forcing, rainfall_cell_factor=factor)
    cpl = case.coupling
    tree = shapely.STRtree(shapely.points(case.centroids[cpl.cell]))   # nearest bank-coupled cell (no scipy here)
    k = tree.query_nearest(shapely.points(case.centroids[built]), all_matches=False)[1]
    node_area = np.bincount(np.asarray(cpl.node)[k], weights=case.cell_area[built], minlength=len(case.node_inflow))
    nodes = np.flatnonzero(node_area > 0)
    case.lateral = list(case.lateral) + [(int(n), TimeSeries(np.asarray(rain.times_s), phi * np.asarray(rain.values) * node_area[n]))
                                         for n in nodes]
    case.drain_capture_info = {"cap_mm_h": cap_mm_h, "phi": phi, "builtup_km2": float(case.cell_area[built].sum() / 1e6),
                               "receiving_nodes": int(nodes.size)}
    print(f"drain capture {cap_mm_h} mm/h: phi = {phi:.3f} of built-up rain to {nodes.size} creek nodes", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scenario", choices=["B", "S2", "S3"])
    p.add_argument("--backend", default="mlx")
    p.add_argument("--hours", type=float, default=14.0)
    p.add_argument("--cfl", type=float, default=0.45)
    p.add_argument("--max-dt", type=float, default=2.0)
    p.add_argument("--order", type=int, default=2, choices=[1, 2], help="2D spatial order (2 = MUSCL + Heun)")
    p.add_argument("--stage-bc", default="riemann", choices=["extrapolate", "riemann", "zero"],
                   help="ghost velocity at the tide boundary")
    p.add_argument("--exchange", default="implicit", choices=["explicit", "implicit"], help="bank exchange scheme")
    p.add_argument("--hotstart-q", type=int, default=1, help="1 = start links at MIKE's initial discharge")
    p.add_argument("--bank-scale", default="", help="sensitivity: reach=factor[,reach=factor] on bank weir flow")
    p.add_argument("--advection", type=int, default=1, help="1 = 1D convective acceleration (full dynamic)")
    p.add_argument("--roughness", default="mike", help="1D roughness: global | section | section:Reach1,Reach2")
    p.add_argument("--release", default="", help="release name, e.g. R1.0 -> folder surat_<scenario>_<release><tag>")
    p.add_argument("--event", default="", help="observed event under derived/events/<event> (validation)")
    p.add_argument("--wetland-depth", type=float, default=None, help="E2: S3 wetland deepening (m); default MIKE S3 (1 m)")
    p.add_argument("--infiltration", type=float, default=None,
                   help="Horton soil storage (surat_case.INFILTRATION_TABLE), value = initial storage fraction; default off")
    p.add_argument("--rain-scale", type=float, default=1.0, help="E5: multiplier on the rain series")
    p.add_argument("--tapi-lateral", default="", help="event mode: Tapi local inflow file in derived/events/<event>/")
    p.add_argument("--flux-lines", type=int, default=0, help="E7: 1 = donor/receiver flux lines and exchange by reach (engine >= R1.2.1)")
    p.add_argument("--rain-on", default="", help="E7: rain only on these IRS classes, e.g. 2 (built-up) or 3,4,5 (engine with rainfall_cell_factor)")
    p.add_argument("--manning-scale", type=float, default=1.0, help="UQ: multiplier on 2D Manning n")
    p.add_argument("--creek-n-scale", type=float, default=1.0, help="UQ: multiplier on 1D Manning n")
    p.add_argument("--bank-scale-all", type=float, default=1.0, help="UQ: multiplier on bank weir flow")
    p.add_argument("--rain-shift-h", type=float, default=0.0, help="UQ: rain shifted later (h)")
    p.add_argument("--tide-shift-h", type=float, default=0.0, help="UQ/E6: tide shifted later (h)")
    p.add_argument("--terrain-sigma", type=float, default=0.0, help="UQ: smooth terrain error std (m)")
    p.add_argument("--terrain-seed", type=int, default=0)
    p.add_argument("--drain-capture", type=float, default=0.0,
                   help="sensitivity: storm-drain capture rate on built-up cells (mm/h), delivered to the nearest creek nodes")
    p.add_argument("--connect-wetland", type=int, default=0,
                   help="S4: 1 = connect closed depressions on non-designated land to the deepened wetland (S3 only)")
    p.add_argument("--connect-cap", type=float, default=3.0e6, help="S4: cap on total excavated channel volume (m3)")
    p.add_argument("--tag", default="", help="suffix for the output folder")
    p.add_argument("--crest", default="Lateral Link Crests", help="MIKE crest profile (when --crest-source profile)")
    p.add_argument("--crest-source", default="highest", choices=["highest", "profile"],
                   help="highest = max(2D ground, section bank marker), as MIKE+ 'Highest'")
    p.add_argument("--out", required=True)
    p.add_argument("--lts-levels", default="1", help="1 = global step; K >= 2 or auto: local time stepping (ADR-0014)")
    p.add_argument("--network-fused", type=int, default=1, help="0 = R1.5 1D sub-step loop (exact R1.5 1D arithmetic)")
    p.add_argument("--lts-exchange", default="substep", choices=["substep", "macro"])
    p.add_argument("--exchange-momentum", default="scale", choices=["scale", "legacy"],
                   help="bank exchange momentum (ADR-0017); legacy = R1.5")
    p.add_argument("--lts-ratio", default="2", help="fast sub-steps per macro step, or auto")
    a = p.parse_args()
    t_build = time.time()
    sc.CREST_PROFILE = a.crest
    sc.CREST_SOURCE = a.crest_source
    sc.EVENT = a.event or None
    sc.WETLAND_DEEPENING_M = a.wetland_depth
    sc.RAIN_SCALE = a.rain_scale
    sc.TAPI_LATERAL = a.tapi_lateral or None
    sc.MANNING_2D_SCALE, sc.CREEK_N_SCALE, sc.BANK_SCALE_ALL = a.manning_scale, a.creek_n_scale, a.bank_scale_all
    sc.RAIN_SHIFT_S, sc.TIDE_SHIFT_S = 3600.0 * a.rain_shift_h, 3600.0 * a.tide_shift_h
    sc.TERRAIN_SIGMA_M, sc.TERRAIN_SEED = a.terrain_sigma, a.terrain_seed
    sc.RUN_HOURS = a.hours
    sc.CONNECT_WETLAND, sc.CONNECT_CAP_M3 = bool(a.connect_wetland), a.connect_cap
    n1.ADVECTION = bool(a.advection)
    sc.ROUGHNESS_RULE = a.roughness
    sc.BANK_FLOW_SCALE = {k: float(v) for k, v in (kv.split("=") for kv in a.bank_scale.split(",") if kv)}
    import floodastra.core.triangular_backend as tb

    tb.STAGE_BOUNDARY_VELOCITY = a.stage_bc
    case = sc.build(a.scenario)
    if a.rain_on:                                            # E7 donor-only rain: factor 1 on the chosen classes
        on = np.isin(cell_classes(case), [int(c) for c in a.rain_on.split(",")]).astype(np.float64)
        case.forcing = replace(case.forcing, rainfall_cell_factor=on)
    if a.drain_capture > 0.0:
        drain_capture(case, a.drain_capture)
    backend = get_array_backend(BackendConfig(name=a.backend))
    xp = backend.xp
    topo = triangular_topology_to_backend(replace(case.topology_host, spatial_order=a.order), backend)
    arr = n1.to_arrays(case.network, xp)
    fixed = xp.array(case.fixed_nodes.astype(np.int32))

    def fixed_levels(t):
        return xp.array(np.array([f.at(t) for f in case.fixed_fns], np.float32))

    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2, surface_forcing=case.forcing,
        network=arr, coupling=case.coupling, xp=xp, node_inflow_m3ps=xp.array(case.node_inflow.astype(np.float32)),
        fixed_level_nodes=fixed, fixed_level_fn=fixed_levels, structures=st.to_arrays(case.structures, xp),
        cfl_2d=a.cfl, exchange_scheme=a.exchange, **infiltration_kw(case, a, xp), **control_sections_kw(case, a),
        lts_levels=a.lts_levels if a.lts_levels == "auto" else int(a.lts_levels),
        lts_ratio=a.lts_ratio if a.lts_ratio == "auto" else int(a.lts_ratio), exchange_momentum=a.exchange_momentum,
        network_fused=bool(a.network_fused), lts_exchange=a.lts_exchange)
    n = len(case.cell_area)
    surface = TriangularSurfaceState(h_m=xp.array(case.h0.astype(np.float32)), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.array(case.net_level0.astype(np.float32))),
                          xp.array(case.net_q0.astype(np.float32)) if a.hotstart_q
                          else xp.zeros((len(case.network.link_tables),), dtype=xp.float32))
    tracker = EventMaxTracker(xp, n)
    build_s = time.time() - t_build
    out = Path(a.out) / (f"surat_{a.scenario}_{a.release}{a.tag}" if a.release else f"{a.scenario}_{a.backend}{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    t, steps, dt, next_out = 0.0, 0, a.max_dt, 3600.0
    t_end = a.hours * 3600.0
    hourly = {}
    hourly_exchange = {}
    hourly_ledger = {}
    hourly_level = {}
    t0 = time.time()
    while t < t_end - 1e-6:
        if steps % 20 == 0:
            dt = min(system.stable_dt(surface) * 0.9, a.max_dt)
        step = min(dt, t_end - t, next_out - t)
        if (case.tapi_q is not None or case.lateral) and steps % 200 == 0:   # time-varying 1D inflows
            q = case.node_inflow.astype(np.float64).copy()
            if case.tapi_q is not None:
                q[case.tapi_node] += case.tapi_q.at(t) - case.tapi_q.at(0.0)
            for node, series in case.lateral:   # Tapi local catchment (event) / drain capture to creeks
                q[node] += series.at(t)
            system.node_inflow_m3ps = xp.array(q.astype(np.float32))
            system.__dict__.pop("_inflow_total", None)
        surface, net = system.step(surface, net, t, step)
        t += step
        steps += 1
        tracker.update(surface.h_m if system.lts is None else system.lts.step_max_depth_m, t)
        if t >= next_out - 1e-6:
            hourly[int(round(t / 3600))] = host(surface.h_m, a.backend).astype(np.float32)
            hourly_exchange[int(round(t / 3600))] = host(system.node_exchange_m3, a.backend).astype(np.float64)
            hourly_ledger[int(round(t / 3600))] = system.ledger
            hourly_level[int(round(t / 3600))] = host(n1.level_from_volume(arr, net.volume_m3), a.backend).astype(np.float32)
            lg = hourly_ledger[int(round(t / 3600))]
            print(f"t={t/3600:5.2f} h  steps={steps}  dt~{dt:.3f}s  wall={time.time()-t0:7.1f}s  "
                  f"sea_net={lg['surface_boundary_net_m3']/1e6:.2f}  exch_1d2d={lg['exchange_1d_to_2d_m3']/1e6:.2f} Mm3",
                  flush=True)
            next_out += 3600.0
    wall = time.time() - t0
    np.savez_compressed(out / "max_depth.npz", max_depth=host(tracker.max_depth_m, a.backend),
                        time_of_max=host(tracker.time_of_max_s, a.backend))
    np.savez_compressed(out / "hourly_depth.npz", **{f"h{k:02d}": v for k, v in hourly.items()})
    np.savez_compressed(out / "net_level_hourly.npz", **{f"h{k:02d}": v for k, v in hourly_level.items()})
    np.save(out / "net_level_final.npy", host(n1.level_from_volume(arr, net.volume_m3), a.backend))
    np.save(out / "element_map.npy", case.element_map)
    if case.channel_elements is not None:                    # S4: channel elements (original mesh) + layer report
        np.save(out / "channel_elements.npy", case.channel_elements)
        (out / "connect_wetland.json").write_text(json.dumps(case.connect_info, indent=1))
    np.save(out / "node_exchange_m3.npy", host(system.node_exchange_m3, a.backend))  # + = channel -> floodplain
    np.savez_compressed(out / "node_exchange_hourly_cum_m3.npz", **{f"h{k:02d}": v for k, v in hourly_exchange.items()})
    lts = None if system.lts is None else {
        "levels": a.lts_levels, "ratio_option": a.lts_ratio, "relevels": system.lts.relevels,
        "history": system.lts.history[:: max(1, len(system.lts.history) // 200)]}
    summary = {"engine": engine_version(), "case_code": engine_version(Path(os.environ["SURAT_CASE_DIR"]).parent),
               "lts": lts, "exchange_momentum": a.exchange_momentum, "network_fused": a.network_fused,
               "lts_exchange": a.lts_exchange,
               "scenario": a.scenario, "backend": a.backend, "hours": a.hours, "steps": steps,
               "build_s": round(build_s, 1), "wall_s": round(wall, 1), "ms_per_step": round(1e3 * wall / steps, 3),
               "order": a.order, "stage_bc": a.stage_bc, "crest_source": a.crest_source, "exchange": a.exchange, "hotstart_q": a.hotstart_q, "bank_scale": a.bank_scale, "release": a.release, "event": a.event, "advection": a.advection, "roughness": a.roughness, "wetland_depth_m": a.wetland_depth, "infiltration_init": a.infiltration, "rain_scale": a.rain_scale, "tapi_lateral": a.tapi_lateral, "rain_on": a.rain_on, "flux_lines": a.flux_lines, "drain_capture": getattr(case, "drain_capture_info", None),
               "connect_wetland": None if case.connect_info is None else {
                   k: v for k, v in case.connect_info.items() if k != "channels"},
               "uq": {"manning_scale": a.manning_scale, "creek_n_scale": a.creek_n_scale, "bank_scale_all": a.bank_scale_all,
                      "rain_shift_h": a.rain_shift_h, "tide_shift_h": a.tide_shift_h, "terrain_sigma": a.terrain_sigma,
                      "terrain_seed": a.terrain_seed}, "ledger_m3": system.ledger, "hourly_ledger_m3": hourly_ledger}
    if a.flux_lines:                                         # E7: cumulative volumes and hourly series
        def plain(v):
            return {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else np.asarray(v).tolist()
        (out / "control_sections.json").write_text(json.dumps(
            {"lines": plain(system.flux_line_volumes), "exchange_groups": plain(system.exchange_group_volumes),
             "series": plain(system.control_section_series())}, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
