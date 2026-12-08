"""Run a Surat scenario with FloodAstra+ and save maxima, hourly snapshots and the mass ledger.

    python run_case.py S3 [--backend mlx|cupy|numpy] [--hours 14] [--out ../derived/floodastra_runs]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
import time
from pathlib import Path

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import TriangularSurfaceState, triangular_topology_to_backend
from floodastra.coupling.channel_surface import CoupledChannelSurface
from floodastra.outputs.accounting import EventMaxTracker
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

import surat_case as sc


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
    p.add_argument("--package-reaches", default=None,
                   help="experimental S3-terrain arm: none | all | comma-separated reaches; default legacy scenario")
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
    p.add_argument('--building-coverage',default='',help='Prepared exact cleaned-mesh footprint/edge cache; experimental case configuration')
    p.add_argument('--building-wall-fraction',type=float,default=.95,
                   help='Declared Gurugram-consistent inactive-wall threshold; roof rain redistributed conservatively')
    p.add_argument('--max-steps',type=int,default=0,help='Bounded diagnostic only; 0 = complete requested event')
    p.add_argument('--wall-budget-s',type=float,default=0.,help='Stop this own run and preserve partial state when budget is exhausted; 0 = no cap')
    p.add_argument('--snapshot-seconds',type=float,default=900.,help='Common output and full-state diagnostic checkpoint cadence')
    p.add_argument('--soil-parameters',default='',help='Native-mesh SI soil bundle; exactly one infiltration path')
    p.add_argument('--surface-parameters',default='',help='Pinned pervious share and water mask used by mapped soil')
    p.add_argument('--paper-policy',default='',help='Frozen source/runtime/feature contract, required for paper acceptance')
    p.add_argument('--surface-layout',choices=['input','morton'],default='input',
                   help='Runtime index locality only; all public cell output IDs remain original')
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
    p.add_argument("--connect-realistic", default="",
                   help="S5: drain-network design .npz from connect_realistic.py (S3 only, engine >= R1.4); default off")
    p.add_argument("--tide-hw", default="", help="boundary test: neap | mhws | level (m): tide record shifted so that "
                   "monsoon HW falls at h10 (surat_case.TIDE_HW); default design tide")
    p.add_argument("--tapi-q", type=float, default=None, help="boundary test: constant Tapi inflow (m3/s); default design")
    p.add_argument("--tide-period-h", type=float, default=None,
                   help="long runs: tide repeated with this period after h14 (24.84 = lunar day); default the record")
    p.add_argument("--rain-end-h", type=float, default=None, help="long runs: rain zero after this hour (14 = design storm)")
    p.add_argument("--head-level", default="", help="boundary test: Reach=level|bed[,...] for the constant creek heads "
                   "(surat_case.HEAD_LEVEL), e.g. Creek5=bed; default MIKE+ design levels")
    p.add_argument("--boundary-flux", type=int, default=0,
                   help="1 = also write per-node boundary inflow at the fixed-level 1D nodes and link discharges (hourly; "
                        "observer only, the engine is unchanged)")
    p.add_argument("--warm-start", type=int, default=0,
                   help="1 = sea-connected 2D cells (bed below the t = 0 tide) and the linked 1D tide nodes start at the "
                        "t = 0 tide stage (surat_case.WARM_START; derived/maxdepth_spike_check.md); default 0 = cold start")
    p.add_argument("--spinup-max-h", type=float, default=1.0,
                   help="also track the per-element maximum from this hour on (max_depth_spinup.npz; observer only, "
                        "max_depth.npz unchanged); 0 = off")
    p.add_argument("--tag", default="", help="suffix for the output folder")
    p.add_argument("--crest", default="Lateral Link Crests", help="MIKE crest profile (when --crest-source profile)")
    p.add_argument("--crest-source", default="highest", choices=["highest", "profile"],
                   help="highest = max(2D ground, section bank marker), as MIKE+ 'Highest'")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "derived/floodastra_runs"))
    a = p.parse_args()
    if a.soil_parameters and (a.infiltration is not None or not a.surface_parameters):
        p.error('Mapped soil requires surface parameters and cannot be combined with legacy infiltration.')
    if a.paper_policy and not a.soil_parameters:p.error('Paper policy requires the mapped soil operator.')
    if a.building_coverage and (a.rain_on or a.drain_capture>0. or a.infiltration is not None):
        p.error('Building case requires prepared soil/forcing policy; legacy class-soil, rain-on and drain-capture paths are not combined silently.')
    if a.max_steps<0 or a.wall_budget_s<0 or a.snapshot_seconds<=0:
        p.error('Run bounds must be non-negative and snapshot cadence must be positive.')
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
    sc.WARM_START = bool(a.warm_start)
    sc.CONNECT_WETLAND, sc.CONNECT_CAP_M3 = bool(a.connect_wetland), a.connect_cap
    sc.TIDE_HW = None if not a.tide_hw else (a.tide_hw if a.tide_hw in ("neap", "mhw", "mhws") else float(a.tide_hw))
    sc.TAPI_Q, sc.TIDE_PERIOD_H, sc.RAIN_END_H = a.tapi_q, a.tide_period_h, a.rain_end_h
    sc.HEAD_LEVEL = {k: (v if v == "bed" else float(v)) for k, v in (kv.split("=") for kv in a.head_level.split(",") if kv)}
    n1.ADVECTION = bool(a.advection)
    sc.ROUGHNESS_RULE = a.roughness
    sc.BANK_FLOW_SCALE = {k: float(v) for k, v in (kv.split("=") for kv in a.bank_scale.split(",") if kv)}
    import floodastra.core.triangular_backend as tb

    tb.STAGE_BOUNDARY_VELOCITY = a.stage_bc
    packaged = None
    if a.package_reaches is not None:
        if a.scenario != "S3":
            p.error("--package-reaches requires S3 common terrain")
        packaged = (set(sc.TOPO_BASE) - {"Tapi"} if a.package_reaches == "all" else
                    set() if a.package_reaches == "none" else set(a.package_reaches.split(",")))
    case = sc.build(a.scenario, packaged_reaches=packaged,
                    building_coverage_path=a.building_coverage or None,building_wall_fraction=a.building_wall_fraction)
    if a.rain_on:                                            # E7 donor-only rain: factor 1 on the chosen classes
        on = np.isin(cell_classes(case), [int(c) for c in a.rain_on.split(",")]).astype(np.float64)
        case.forcing = replace(case.forcing, rainfall_cell_factor=on)
    if a.drain_capture > 0.0:
        drain_capture(case, a.drain_capture)
    s5_kw = {}
    if a.connect_realistic:                                  # S5: depressions linked to the wetland by 1D drain links
        import connect_realistic as cr

        if a.scenario != "S3" or a.connect_wetland:
            raise SystemExit("--connect-realistic applies to S3 only and not with --connect-wetland")
        s5_kw = {"drain_network": cr.drain_spec(case, a.connect_realistic)}
    backend = get_array_backend(BackendConfig(name=a.backend))
    xp = backend.xp
    original_case=case
    soil_kw=infiltration_kw(case,a,xp)
    soil_receipt=None
    if a.soil_parameters:
        import floodastra
        from paper_soil_adapter import mapped_soil
        soil_kw,soil_receipt=mapped_soil(case,a,engine_identity=engine_version()['commit'],
            case_identity=engine_version(Path(__file__).resolve().parents[1])['commit'],
            engine_src=Path(floodastra.__file__).resolve().parents[1],case_src=Path(__file__).resolve().parent,
            forcing_path=sc.LAB/'irs_surat/derived/events'/a.event/'rain.csv')
    surface_inverse=None
    layout_receipt={'mode':'input','public_output_cell_ids':'original'}
    if a.surface_layout=='morton':
        if a.connect_realistic:
            p.error('Morton layout requires a remapped S5 drain specification; this combination is not enabled.')
        from runtime_layout import prepare
        case,surface_inverse,layout_receipt=prepare(case,xp)
        if soil_kw:
            from paper_soil_adapter import reorder_soil_keywords
            soil_kw=reorder_soil_keywords(soil_kw,np.argsort(surface_inverse))
    def host_surface(value):
        arr=host(value,a.backend)
        return arr if surface_inverse is None else arr[surface_inverse]

    topo = triangular_topology_to_backend(replace(case.topology_host, spatial_order=a.order), backend)
    arr = n1.to_arrays(case.network, xp)
    fixed = xp.array(case.fixed_nodes.astype(np.int32))

    def fixed_levels(t):
        return xp.array(np.array([f.at(t) for f in case.fixed_fns], np.float32))

    storage_area=topo.cell_area_m2 if topo.storage_porosity is None else topo.cell_area_m2*topo.storage_porosity
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=storage_area, surface_forcing=case.forcing,
        network=arr, coupling=case.coupling, xp=xp, node_inflow_m3ps=xp.array(case.node_inflow.astype(np.float32)),
        fixed_level_nodes=fixed, fixed_level_fn=fixed_levels, structures=st.to_arrays(case.structures, xp),
        cfl_2d=a.cfl, exchange_scheme=a.exchange, **soil_kw, **control_sections_kw(case, a), **s5_kw)
    n = len(case.cell_area)
    surface = TriangularSurfaceState(h_m=xp.array(case.h0.astype(np.float32)), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.array(case.net_level0.astype(np.float32))),
                          xp.array(case.net_q0.astype(np.float32)) if a.hotstart_q
                          else xp.zeros((len(case.network.link_tables),), dtype=xp.float32))
    tracker = EventMaxTracker(xp, n)
    tracker_spin = EventMaxTracker(xp, n) if a.spinup_max_h > 0.0 else None   # maxima after the spin-up only
    if a.boundary_flux:
        # observer: per fixed-level node, the volume the hold adds each 1D sub-step (target - before, as the engine's
        # summed boundary_in_m3), captured at network1d's _set_rows call on the volume array; plus link volumes q*dt
        flux = {"acc": xp.zeros((len(case.fixed_nodes),), dtype=xp.float64), "n": 0}
        _orig_set_rows, _orig_step = n1._set_rows, n1.step

        def _set_rows_obs(xp_, arr_, idx, values):
            if idx is fixed:
                flux["n"] += 1
                if flux["n"] == 2:                                   # 1st call = levels h, 2nd = volume hold
                    flux["acc"] = flux["acc"] + (values - xp_.take(arr_, idx)).astype(xp_.float64)
            return _orig_set_rows(xp_, arr_, idx, values)

        def _step_obs(*args, **kw):
            flux["n"] = 0
            return _orig_step(*args, **kw)

        n1._set_rows, n1.step = _set_rows_obs, _step_obs
        link_vol = xp.zeros((len(case.network.link_tables),), dtype=xp.float64)
        hourly_bflux, hourly_q, hourly_lvol = {}, {}, {}
    if a.connect_realistic:
        s5_v0 = {"surface": float((host(surface.h_m, a.backend).astype(np.float64) * host(storage_area,a.backend)).sum()),
                 "network": float(host(net.volume_m3, a.backend).astype(np.float64).sum())}
    build_s = time.time() - t_build
    out = Path(a.out) / (f"surat_{a.scenario}_{a.release}{a.tag}" if a.release else f"{a.scenario}_{a.backend}{a.tag}")
    if packaged is not None:
        pin = hashlib.sha256(json.dumps(sorted(packaged)).encode()).hexdigest()[:12]
        out = out.with_name(out.name + "_PKG-" + pin)
    out.mkdir(parents=True, exist_ok=True)
    t, steps, dt, next_out = 0.0, 0, a.max_dt, 3600.0
    t_end = a.hours * 3600.0
    hourly = {}
    hourly_exchange = {}
    hourly_ledger = {}
    hourly_level = {}
    t0 = time.time()
    next_snapshot=a.snapshot_seconds
    stop_reason=None
    import signal
    stop_requested=[False]
    def request_stop(*_):stop_requested[0]=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    def save_state(path):
        import os,tempfile
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f:
                np.savez_compressed(f,h=host_surface(surface.h_m).astype(np.float32),
                    hu=host_surface(surface.hu_m2ps).astype(np.float32),hv=host_surface(surface.hv_m2ps).astype(np.float32),
                    network_volume=host(net.volume_m3,a.backend).astype(np.float32),network_q=host(net.q_m3ps,a.backend).astype(np.float32),
                    network_level=host(n1.level_from_volume(arr,net.volume_m3),a.backend).astype(np.float32),
                    t_s=np.float64(t),step=np.int64(steps),cell_ids=np.array('original'),
                    runtime_layout_json=np.array(json.dumps(layout_receipt,sort_keys=True)),
                    **{f'soil_state_{i}':(host_surface(v) if getattr(v,'ndim',0)==1 else host(v,a.backend))
                       for i,v in enumerate(() if system.soil_infiltration is None else system.soil_infiltration.state_arrays())})
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    while t < t_end - 1e-6:
        if stop_requested[0]:stop_reason='STOPPED_BY_SIGNAL';break
        if a.max_steps and steps>=a.max_steps:
            stop_reason='DIAGNOSTIC_STEP_LIMIT';break
        if a.wall_budget_s and time.time()-t0>=a.wall_budget_s:
            stop_reason='WALL_BUDGET_EXHAUSTED';break
        if steps % 20 == 0:
            dt = min(system.stable_dt(surface) * 0.9, a.max_dt)
        step = min(dt, t_end - t, next_out - t, next_snapshot - t)
        if (case.tapi_q is not None or case.lateral) and steps % 200 == 0:   # time-varying 1D inflows
            q = case.node_inflow.astype(np.float64).copy()
            if case.tapi_q is not None:
                q[case.tapi_node] += case.tapi_q.at(t) - case.tapi_q.at(0.0)
            for node, series in case.lateral:   # Tapi local catchment (event) / drain capture to creeks
                q[node] += series.at(t)
            system.node_inflow_m3ps = xp.array(q.astype(np.float32))
            system.__dict__.pop("_inflow_total", None)
        surface, net = system.step(surface, net, t, step)
        if a.boundary_flux:
            link_vol = link_vol + net.q_m3ps.astype(xp.float64) * step
        t += step
        steps += 1
        if steps%500==0:
            progress={'steps':steps,'simulated_s':t,'dt_s':step,'wall_s':time.time()-t0,'ms_per_step':1000*(time.time()-t0)/steps}
            print('RUN_PROGRESS '+json.dumps(progress),flush=True)
            tmp=out/'progress.tmp';tmp.write_text(json.dumps(progress));tmp.replace(out/'progress.json')
        tracker.update(surface.h_m, t)
        if tracker_spin is not None and t >= 3600.0 * a.spinup_max_h - 1e-6:
            tracker_spin.update(surface.h_m, t)
        if t >= next_snapshot - 1e-6:
            save_state(out/'snapshots'/f't{int(round(next_snapshot)):09d}.npz')
            next_snapshot+=a.snapshot_seconds
        if t >= next_out - 1e-6:
            hourly[int(round(t / 3600))] = host_surface(surface.h_m).astype(np.float32)
            hourly_exchange[int(round(t / 3600))] = host(system.node_exchange_m3, a.backend).astype(np.float64)
            hourly_ledger[int(round(t / 3600))] = system.ledger
            hourly_level[int(round(t / 3600))] = host(n1.level_from_volume(arr, net.volume_m3), a.backend).astype(np.float32)
            if a.boundary_flux:
                hh = int(round(t / 3600))
                hourly_bflux[hh] = host(flux["acc"], a.backend).astype(np.float64)
                hourly_q[hh] = host(net.q_m3ps, a.backend).astype(np.float32)
                hourly_lvol[hh] = host(link_vol, a.backend).astype(np.float64)
            lg = hourly_ledger[int(round(t / 3600))]
            print(f"t={t/3600:5.2f} h  steps={steps}  dt~{dt:.3f}s  wall={time.time()-t0:7.1f}s  "
                  f"sea_net={lg['surface_boundary_net_m3']/1e6:.2f}  exch_1d2d={lg['exchange_1d_to_2d_m3']/1e6:.2f} Mm3",
                  flush=True)
            next_out += 3600.0
    wall = time.time() - t0
    save_state(out/'final_state.npz')
    np.savez_compressed(out / "max_depth.npz", max_depth=host_surface(tracker.max_depth_m),
                        time_of_max=host_surface(tracker.time_of_max_s))
    if tracker_spin is not None:
        np.savez_compressed(out / "max_depth_spinup.npz", max_depth=host_surface(tracker_spin.max_depth_m),
                            time_of_max=host_surface(tracker_spin.time_of_max_s), spinup_h=np.float64(a.spinup_max_h))
    np.savez_compressed(out / "hourly_depth.npz", **{f"h{k:02d}": v for k, v in hourly.items()})
    np.savez_compressed(out / "net_level_hourly.npz", **{f"h{k:02d}": v for k, v in hourly_level.items()})
    np.save(out / "net_level_final.npy", host(n1.level_from_volume(arr, net.volume_m3), a.backend))
    np.save(out / "element_map.npy", original_case.element_map)
    if case.channel_elements is not None:                    # S4: channel elements (original mesh) + layer report
        np.save(out / "channel_elements.npy", case.channel_elements)
        (out / "connect_wetland.json").write_text(json.dumps(case.connect_info, indent=1))
    np.save(out / "node_exchange_m3.npy", host(system.node_exchange_m3, a.backend))  # + = channel -> floodplain
    np.savez_compressed(out / "node_exchange_hourly_cum_m3.npz", **{f"h{k:02d}": v for k, v in hourly_exchange.items()})
    if a.boundary_flux:
        np.savez_compressed(out / "boundary_flux_hourly_cum_m3.npz", nodes=case.fixed_nodes,
                            labels=np.array(sc.FIXED_LABELS), **{f"h{k:02d}": v for k, v in hourly_bflux.items()})
        np.savez_compressed(out / "link_q_hourly.npz", **{f"h{k:02d}": v for k, v in hourly_q.items()})
        np.savez_compressed(out / "link_volume_hourly_cum_m3.npz", **{f"h{k:02d}": v for k, v in hourly_lvol.items()})
        bflux_final = dict(zip(sc.FIXED_LABELS, host(flux["acc"], a.backend).astype(float).tolist()))
    summary = {"engine": engine_version(), "case_code": engine_version(Path(__file__).resolve().parents[1]),
               "reach_packages": case.package_info,
               "buildings":case.building_info,"runtime_layout":layout_receipt,"paper_preflight":soil_receipt,
               "scenario": a.scenario, "backend": a.backend, "hours": a.hours, "steps": steps,
               "completed":stop_reason is None,"status":stop_reason or "COMPLETE","simulated_s":t,
               "snapshot_seconds":a.snapshot_seconds,"diagnostic_step_cap":a.max_steps,"wall_budget_s":a.wall_budget_s,
               "build_s": round(build_s, 1), "wall_s": round(wall, 1), "ms_per_step": round(1e3 * wall / steps, 3),
               "order": a.order, "stage_bc": a.stage_bc, "crest_source": a.crest_source, "exchange": a.exchange, "hotstart_q": a.hotstart_q, "bank_scale": a.bank_scale, "release": a.release, "event": a.event, "advection": a.advection, "roughness": a.roughness, "wetland_depth_m": a.wetland_depth, "infiltration_init": a.infiltration, "rain_scale": a.rain_scale, "tapi_lateral": a.tapi_lateral, "rain_on": a.rain_on, "flux_lines": a.flux_lines,
               "warm_start": dict(sc.WARM_INFO) if a.warm_start else None, "spinup_max_h": a.spinup_max_h,
               "drain_capture": getattr(case, "drain_capture_info", None),
               "boundary": {"tide_hw": a.tide_hw or "design", "tapi_q": a.tapi_q, "tide_period_h": a.tide_period_h,
                            "rain_end_h": a.rain_end_h, "head_level": a.head_level or "design",
                            "boundary_flux_out": a.boundary_flux,
                            "boundary_flux_final_m3": bflux_final if a.boundary_flux else None, **sc.BOUNDARY_INFO},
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
    if a.connect_realistic:
        (out / "connect_realistic.json").write_text(json.dumps(
            {"design": a.connect_realistic, "mass": cr.mass_report(system, surface, net, arr, case, s5_v0, a.backend)},
            indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
