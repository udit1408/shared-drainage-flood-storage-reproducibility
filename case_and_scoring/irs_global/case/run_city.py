"""Run one global-tier scenario (2D only) with FloodAstra+ R1.5 and save maxima, hourly depths, flux lines, the ledger.

    ~/.venvs/floodastra-plus/bin/python case/run_city.py dhaka S3 --scale 1.0 [--hours 18] [--max-steps N] [--tag _smoke]

Output: derived/<city>/runs/<city>_<scen>_<release>_x<scale>[<tag>][_<host>]/
The 2D driver is case-side (as Gurugram): step_triangular_surface with the city's rain and stage boundaries.
Flux lines (output only): the urban-channel bank edges (= the S2 wall edges; + = channel -> land), donor -> receiver,
donor -> non-designated, receiver -> non-designated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _engine  # noqa: F401,E402

from floodastra.core.backends import get_array_backend  # noqa: E402
from floodastra.core.config import BackendConfig  # noqa: E402
import floodastra.core.triangular_backend as tb  # noqa: E402
from floodastra.core.triangular_backend import (  # noqa: E402
    TriangularSurfaceState,
    stable_triangular_timestep_s,
    step_triangular_surface,
    triangular_topology_to_backend,
)
from floodastra.outputs.accounting import EventMaxTracker  # noqa: E402
from floodastra.outputs.flux_lines import ControlSectionAccounting, ControlSections, FluxLine  # noqa: E402

import scenarios as scn  # noqa: E402
from common import CLASS_NAMES, REPO, derived, load_city  # noqa: E402


def git_info(repo: Path) -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        tag = subprocess.run(["git", "-C", str(repo), "describe", "--tags", "--exact-match"], capture_output=True,
                             text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        commit, dirty, tag = "unknown", True, None
        # remote hosts / plain copies without git: the commit synced with the code (CASE_COMMIT / ENGINE_COMMIT stamp
        # files). 30 Oct: the engine tree's OWN stamp (repo / ENGINE_COMMIT) first; before, the irs_global root's stale
        # ENGINE_COMMIT (0aea1de, the R1.5 sync) was read for the R1.6.1 tree on GPU host B, and the Mac copy found none.
        for stamp in (repo / "CASE_COMMIT", repo / "ENGINE_COMMIT", repo.parent / "ENGINE_COMMIT", repo.parent.parent / "ENGINE_COMMIT"):
            if stamp.exists() and (("ENGINE" in stamp.name) == ("FloodAstra" in str(repo))):
                commit, dirty = stamp.read_text().strip() + " (synced copy)", False
                break
    out = {"commit": commit, "dirty": dirty, "tag": tag, "path": str(repo)}
    src = repo / "src"
    if src.is_dir():                     # engine tree: content hash of its python sources (verifiable against a git archive)
        import hashlib
        h = hashlib.sha256()
        for f in sorted(src.rglob("*.py"), key=lambda q: str(q.relative_to(src))):
            if "__pycache__" in f.parts:
                continue
            h.update(str(f.relative_to(src)).encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
        out["src_py_sha256"] = h.hexdigest()
        out["src_py_files"] = sum(1 for f in src.rglob("*.py") if "__pycache__" not in f.parts)
    return out


def host(x):
    return x.get() if hasattr(x, "get") else np.array(x)


BOUNDARY_CODE_NAMES = {0: "closed", 1: "transmissive", 2: "reflective", 3: "stage", 4: "outflow"}


def boundary_and_section_lines(c, case, seg_m: float = 200.0):
    """Output-only flux lines (30 Oct 2026, Houston nest diagnostics).
    Boundary: every perimeter edge, sign -1 on its outward normal, so + = INTO the domain. One line per side and
    boundary type ("bnd_<side>_<type>", type = stage / outflow / closed; inflow edges are closed walls, their gauge
    discharge is a source counted in the ledger as inflow_<name>_m3) and one per side and seg_m segment along the side
    ("bseg_<side>_<k>", all types). Sections: c["diag_sections"] (lon/lat, "ns" or "ew", from_m/to_m offsets): edges
    crossing the line, + = east for "ns", + = south for "ew" (downstream on the Houston bayous). Returns (lines, meta,
    cells for velocity snapshots)."""
    from common import to_utm
    topo = case.topology_host
    left, right = np.asarray(topo.edge_left_cell), np.asarray(topo.edge_right_cell)
    code = np.asarray(topo.boundary_code)
    be = np.flatnonzero(right < 0)
    en_x = case.centroids[left[be]]                          # side from the cell centroid next to the edge
    gx0, gx1 = case.nodes_xy[:, 0].min(), case.nodes_xy[:, 0].max()
    gy0, gy1 = case.nodes_xy[:, 1].min(), case.nodes_xy[:, 1].max()
    nx_, ny_ = np.asarray(topo.edge_normal_x)[be], np.asarray(topo.edge_normal_y)[be]
    # outward normal decides the side (domain_box = rectangle): +x east, -x west, +y north, -y south
    side = np.where(np.abs(nx_) >= np.abs(ny_), np.where(nx_ > 0, "east", "west"), np.where(ny_ > 0, "north", "south"))
    cell = float(c["cell_m"])
    near = {"west": np.abs(en_x[:, 0] - gx0) < cell, "east": np.abs(en_x[:, 0] - gx1) < cell,
            "south": np.abs(en_x[:, 1] - gy0) < cell, "north": np.abs(en_x[:, 1] - gy1) < cell}
    on_side = np.zeros(be.size, bool)
    for sd, m in near.items():
        on_side |= (side == sd) & m
    side = np.where(on_side, side, "inner")                 # holes in the domain (if any)
    lines, meta = [], {"boundary_edges": int(be.size), "segment_m": seg_m, "sign": "+ = into the domain",
                       "lines": {}, "segments": {}}
    for sd in ("west", "north", "south", "east", "inner"):
        m = side == sd
        if not m.any():
            continue
        for k, nm in BOUNDARY_CODE_NAMES.items():
            e = be[m & (code[be] == k)]
            if e.size:
                lines.append(FluxLine.from_edges(f"bnd_{sd}_{nm}", topo, e, -1.0))
                meta["lines"][f"bnd_{sd}_{nm}"] = int(e.size)
        along = en_x[m, 1] if sd in ("west", "east") else en_x[m, 0]
        lo0 = gy0 if sd in ("west", "east") else gx0
        seg = np.floor((along - lo0) / seg_m).astype(int)
        for k in np.unique(seg):
            e = be[m][seg == k]
            lines.append(FluxLine.from_edges(f"bseg_{sd}_{k}", topo, e, -1.0))
            meta["segments"][f"bseg_{sd}_{k}"] = {"from_m": float(lo0 + k * seg_m), "to_m": float(lo0 + (k + 1) * seg_m),
                                                  "edges": int(e.size),
                                                  "types": {BOUNDARY_CODE_NAMES[int(v)]: int((code[e] == v).sum())
                                                            for v in np.unique(code[e])}}
    vel_cells = [left[be]]
    t = to_utm(c)
    meta["sections"] = {}
    for sec in c.get("diag_sections", []):
        x, y = t.transform(*sec["ll"])
        x, y = x + 0.37, y + 0.37                  # off the grid nodes (no dual segment through a polyline vertex)
        if sec["dir"] == "ns":
            poly = np.array([[x, y + sec["from_m"]], [x, y + sec["to_m"]]])
        else:
            poly = np.array([[x + sec["from_m"], y], [x + sec["to_m"], y]])
        ln = FluxLine.from_polyline(sec["name"], topo, case.centroids, poly)
        if ln.edges.size:
            lines.append(ln)
            vel_cells += [left[ln.edges], right[ln.edges]]
            meta["sections"][sec["name"]] = {**{k: v for k, v in sec.items() if k != "name"}, "edges": int(ln.edges.size),
                                             "poly_utm": poly.tolist()}
    return lines, meta, np.unique(np.concatenate(vel_cells))


def zone_lines(case, path):
    """Output only (X-ROT, as lock A17 for Gurugram): one FluxLine per pair of adjacent zones, for every zone set in the
    npz (arrays zone_<kind>, one id per mesh cell, -1 = outside every zone of that kind). Positive from the lower id to
    the higher id; name '<kind><lo>_to_<kind><hi>'. Edges to cells with id -1 are not counted."""
    topo = case.topology_host
    left = np.asarray(topo.edge_left_cell, dtype=np.int64)
    right = np.asarray(topo.edge_right_cell, dtype=np.int64)
    n_c = int(np.asarray(topo.cell_area_m2).shape[0])
    interior = right >= 0
    out, meta = [], {}
    with np.load(path) as z:
        for key in sorted(k for k in z.files if k.startswith("zone_")):
            kind = key[5:]
            zone = np.asarray(z[key], dtype=np.int64)
            if zone.shape[0] != n_c:
                raise SystemExit(f"{key}: {zone.shape[0]} ids for {n_c} cells")
            zr_all = zone[np.where(interior, right, 0)]
            e = np.flatnonzero(interior & (zone[left] != zr_all) & (zone[left] >= 0) & (zr_all >= 0))
            zl, zr = zone[left[e]], zone[right[e]]
            lo, hi = np.minimum(zl, zr), np.maximum(zl, zr)
            k = lo * 1000000 + hi
            order = np.argsort(k, kind="stable")
            k, e, zl, lo, hi = k[order], e[order], zl[order], lo[order], hi[order]
            cuts = np.flatnonzero(np.diff(k)) + 1
            for idx in np.split(np.arange(len(e)), cuts):
                if idx.size:
                    out.append(FluxLine(f"{kind}{lo[idx[0]]}_to_{kind}{hi[idx[0]]}", e[idx],
                                        np.where(zl[idx] == lo[idx], 1.0, -1.0)))
            meta[kind] = {"zones": int(np.unique(zone[zone >= 0]).size), "pairs": int(len(cuts) + (len(e) > 0)),
                          "edges": int(e.size)}
    return out, meta


def flux_lines(case, xp, extra=(), snapshot_s=3600.0):
    topo, cls = case.topology_host, case.classes
    lines = [FluxLine.from_edges("urban_channel_banks", topo, case.wall_edges, case.wall_sign)]
    don, rec, nd = cls == 2, cls == 0, np.isin(cls, [3, 4, 5])
    for name, f, t in (("donor_to_receiver", don, rec), ("donor_to_nondesignated", don, nd),
                       ("receiver_to_nondesignated", rec, nd), ("all_to_receiver", ~rec, rec)):
        ln = FluxLine.from_cells(name, topo, from_cells=f, to_cells=t)
        if ln.edges.size:
            lines.append(ln)
    lines = [ln for ln in lines if ln.edges.size] + list(extra)
    return ControlSectionAccounting(ControlSections(lines=lines, snapshot_interval_s=snapshot_s), xp,
                                    int(np.asarray(topo.edge_length_m).shape[0]))


def hot_start(c, case, t0_hours: float) -> np.ndarray:
    """Initial depth of a nested window from its parent run's hourly snapshot at t0: parent bed + depth (larger of the
    parent pixel's two triangles) minus the nested bed, floored at 0. Only substantial parent water is used: depth >=
    0.3 m, or >= 0.05 m on parent channel cells, so a puddle on a 30 m pixel does not fill the incised 10 m terrain
    inside it (cold review 29 Oct)."""
    b = c["boundary"]
    pc = load_city(b["parent_city"])
    pd = derived(pc)
    pg = json.loads(str(np.load(pd / "static.npz")["grid"]))
    g = json.loads(str(np.load(derived(c) / "static.npz")["grid"]))
    rd = pd / "runs" / b["parent_run"]
    pcells = np.load(rd / "cells.npz")
    h = np.load(rd / "snapshot_depth.npz")[f"h{int(round(t0_hours)):02d}"].astype(np.float64)
    wse = np.full(pg["ny"] * pg["nx"], -np.inf)
    _check_snapshots(rd)
    wet = (h >= 0.3) | ((pcells["classes"] == 1) & (h >= 0.05))
    np.maximum.at(wse, pcells["pixel"][wet], pcells["bed"][wet].astype(np.float64) + h[wet])
    r, cc = np.divmod(case.pixel, g["nx"])
    x = g["x0"] + (cc + 0.5) * g["cell"]
    y = g["y1"] - (r + 0.5) * g["cell"]
    pr = np.floor((pg["y1"] - y) / pg["cell"]).astype(int)
    pcl = np.floor((x - pg["x0"]) / pg["cell"]).astype(int)
    ok = (pr >= 0) & (pr < pg["ny"]) & (pcl >= 0) & (pcl < pg["nx"])
    lev = np.full(case.pixel.size, -np.inf)
    lev[ok] = wse[pr[ok] * pg["nx"] + pcl[ok]]
    bed = np.asarray(case.topology_host.bed_elevation_m, np.float64)
    return np.maximum(lev - bed, 0.0).astype(np.float32)


def _check_snapshots(rd: Path) -> None:
    """Snapshot keys are hour indices only when the parent ran with --snapshot-h 1."""
    sh = json.loads((rd / "summary.json").read_text()).get("snapshot_h", 1.0)
    if abs(float(sh) - 1.0) > 1e-9:
        raise SystemExit(f"parent {rd.name} has snapshot_h {sh}; nesting needs hourly snapshots")


def run_folder(c, a) -> Path:
    name = (f"{c['name']}_{a.scenario}_{a.release}_{a.event}{a.tag}" if a.event else
            f"{c['name']}_{a.scenario}_{a.release}_x{a.scale:.1f}{a.tag}")
    if a.host:
        name += f"_{a.host}"
    return derived(c) / "runs" / name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("city")
    p.add_argument("scenario", choices=["B", "S2", "S3", "S4"])
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--release", default="R1.5")
    p.add_argument("--tag", default="")
    p.add_argument("--host", default="")
    p.add_argument("--backend", default="mlx")
    p.add_argument("--hours", type=float, default=None, help="absolute end time (h); with --t0-hours the run covers t0..hours")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--cfl", type=float, default=0.65)
    p.add_argument("--max-dt", type=float, default=5.0)
    p.add_argument("--order", type=int, default=2, choices=[1, 2])
    p.add_argument("--wall-height", type=float, default=None)
    p.add_argument("--deepen", type=float, default=None)
    p.add_argument("--snapshot-h", type=float, default=1.0)
    p.add_argument("--zone-lines", type=Path, default=None,
                   help="output only: npz of zone ids per cell (zone_<kind>); adds one flux line per adjacent zone pair")
    p.add_argument("--line-snapshot-s", type=float, default=3600.0,
                   help="output only: interval of the cumulative flux-line series in control_sections.json")
    p.add_argument("--series-s", type=float, default=0.0,
                   help="output only: interval of the pump-station and level-group series (series.npz); 0 = off")
    p.add_argument("--level-groups", type=Path, default=None,
                   help="output only: npz with group (id per cell, -1 = none) and names; mean water level per group")
    p.add_argument("--stage-key", default="level_m", help="river_stage: gauge level set (level_m = config default)")
    p.add_argument("--static-tag", default="", help="variant static layers static<tag>.npz (e.g. _EXP-rec28)")
    p.add_argument("--drain-capture", type=float, default=0.0,
                   help="sensitivity: storm-drain capture on built-up cells (mm/h) to the nearest channel cell; tag "
                        "_EXP-drain<cap>")
    p.add_argument("--event", default="", help="observed event storm derived/<city>/events/<event>.json "
                   "(case/event_rain.py); run folder <city>_<scen>_<release>_<event>[tag]")
    p.add_argument("--flap-gates", type=int, default=None,
                   help="override the city rule (default rule since 2026-10-26: 1 = one-way flap-gated outlets in the "
                        "S2/S3 walls; 0 = plain walls, sensitivity, tag _EXP-nogate)")
    p.add_argument("--pumps", default="",
                   help="pumping-station file (.npz: intake_cell, intake_station, start_level_m, capacity_m3ps, outlet_cell "
                        "[-1 = out of the domain], optional names), built for this mesh (case/pumps.py); applied in every scenario")
    p.add_argument("--point-sources", default="",
                   help="point-source file (.npz: cell, source, t_s, q_m3ps, names), case/point_sources.py (lock A27); "
                        "a discharge hydrograph added to interior cells, counted in the mass ledger")
    p.add_argument("--pump-factor", type=float, default=1.0,
                   help="fraction of station capacity available: 1 = pumps on, 0.5 = partial, 0 = pumps off (power failure)")
    p.add_argument("--infiltration", default="off", choices=["off", "lulc"],
                   help="lulc (29 Oct, sensitivity): Gurugram production Horton (f0 8, fc 2.5 mm/h, k 4/h, S_max 50 mm) x the "
                        "pervious share of each cell from WorldCover 10 m (1 - built-up share, floor 0.03); none on water/channel cells")
    p.add_argument("--soil-init", type=float, default=None,
                   help="initial filled fraction of S_max (with --infiltration lulc); default 0, required with --t0-hours")
    p.add_argument("--stage-velocity", default=None, choices=["extrapolate", "riemann", "zero"],
                   help="ghost velocity on stage (dirichlet) edges: sets the engine module global "
                        "triangular_backend.STAGE_BOUNDARY_VELOCITY before the run (default: the engine's, R1.6.1 "
                        "'extrapolate'); recorded in summary.json")
    p.add_argument("--diag", action="store_true",
                   help="diagnostics (30 Oct): per-side/per-segment boundary flux lines, c['diag_sections'] discharge "
                        "sections, hourly velocity snapshots at their cells (snapshot_velocity.npz)")
    p.add_argument("--init-channel-depth", type=float, default=None,
                   help="low-flow rating check (30 Oct): start with this depth on channel/water (class 1) cells and dry "
                        "elsewhere instead of the parent hot start; --t0-hours then only sets the clock (may be negative)")
    p.add_argument("--init-level-npy", default=None,
                   help="low-flow check (30 Oct): per-pixel water level raster (ny x nx .npy, e.g. the priority-flood drain "
                        "level from case/lowflow_gate.py); class-1 cells start at max(level - bed, 0), others dry")
    p.add_argument("--lts", action="store_true", help="local time stepping (engine R1.6.1, auto levels and ratio)")
    p.add_argument("--t0-hours", type=float, default=0.0,
                   help="nested window: start at this hour, hot-started from the parent run's snapshot (parent level "
                        "where the parent depth >= 0.05 m, minus the nested bed); the soil starts full (--soil-init)")
    a = p.parse_args()
    if a.infiltration != "off" and a.t0_hours and a.soil_init is None and a.init_channel_depth is None and not a.init_level_npy:
        raise SystemExit("--t0-hours with --infiltration needs an explicit --soil-init")
    a.soil_init = 0.0 if a.soil_init is None else a.soil_init
    c = load_city(a.city)
    if a.stage_velocity:
        if a.stage_velocity not in tb.STAGE_VELOCITY_CODES:
            raise SystemExit(f"engine has no stage velocity mode {a.stage_velocity}")
        tb.STAGE_BOUNDARY_VELOCITY = a.stage_velocity          # module global read at each kernel launch
    t_build = time.time()
    case = scn.build(a.city, a.scenario, a.scale, a.wall_height, a.deepen, a.stage_key, a.static_tag, a.event,
                     a.drain_capture)
    if a.init_level_npy:
        lvl = np.load(a.init_level_npy).ravel()[case.pixel].astype(np.float64)
        bedc = np.asarray(case.topology_host.bed_elevation_m, np.float64)
        case.h0 = np.where((case.classes == 1) & np.isfinite(lvl), np.maximum(lvl - bedc, 0.0), 0.0).astype(np.float32)
        case.meta["init_level"] = {"file": a.init_level_npy, "t0_hours": a.t0_hours, "cells": int((case.h0 > 0).sum()),
                                   "volume_m3": float(np.dot(case.h0, np.asarray(case.topology_host.cell_area_m2)))}
    elif a.init_channel_depth is not None:
        case.h0 = np.where(case.classes == 1, a.init_channel_depth, 0.0).astype(np.float32)
        case.meta["init_channel_depth"] = {"depth_m": a.init_channel_depth, "t0_hours": a.t0_hours,
                                           "cells": int((case.h0 > 0).sum())}
    elif a.t0_hours:
        case.h0 = hot_start(c, case, a.t0_hours)
        case.meta["hot_start"] = {"t0_hours": a.t0_hours, "parent_run": c["boundary"]["parent_run"],
                                  "wet_cells": int((case.h0 > 0).sum()), "max_depth_m": float(case.h0.max())}
    backend = get_array_backend(BackendConfig(name=a.backend))
    xp = backend.xp
    topo = triangular_topology_to_backend(replace(case.topology_host, spatial_order=a.order), backend)
    n = case.cell_area.size
    storage = topo.cell_area_m2 if topo.storage_porosity is None else topo.cell_area_m2 * topo.storage_porosity
    diag_meta, vel_cells, extra = None, None, ()
    if a.diag:
        extra, diag_meta, vel_cells = boundary_and_section_lines(c, case)
    zone_meta = None
    if a.zone_lines is not None:
        zl, zone_meta = zone_lines(case, a.zone_lines)
        extra = tuple(extra) + tuple(zl)
        zone_meta["file_sha256"] = hashlib.sha256(Path(a.zone_lines).read_bytes()).hexdigest()
    acc = flux_lines(case, xp, extra, a.line_snapshot_s)
    vel_idx = None if vel_cells is None else xp.array(vel_cells.astype(np.int32))
    vel_snaps = {}
    surface = TriangularSurfaceState(h_m=xp.array(case.h0.astype(np.float32)), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    gates = None
    use_gates = c["wall"].get("flap_gates", True) if a.flap_gates is None else bool(a.flap_gates)
    if a.scenario == "B":
        use_gates = False
    if use_gates:
        import flapgates
        gates = flapgates.FlapGates(case, xp, c["wall"].get("outlet"))
    pumps = None
    if a.pumps:
        import pumps as pumps_mod
        pf = np.load(a.pumps, allow_pickle=False)
        pumps = pumps_mod.Pumps(xp, np.asarray(case.topology_host.bed_elevation_m, np.float64), host(storage).astype(np.float64),
                                pf["intake_cell"], pf["intake_station"], pf["start_level_m"], pf["capacity_m3ps"],
                                pf["outlet_cell"], factor=a.pump_factor,
                                names=[str(s) for s in pf["names"]] if "names" in pf.files else None,
                                **{k: pf[k] for k in ("rated_head_m", "shutoff_head_m", "outside_level_m", "outside_t_s",
                                                      "outside_m", "factor_t_s", "factor_m", "stop_level_m") if k in pf.files})
        pumps.info["file"] = str(a.pumps)
        pumps.info["file_sha256"] = hashlib.sha256(Path(a.pumps).read_bytes()).hexdigest()
    psrc = None
    if a.point_sources:                                       # lock A27: case-side point sources (case/point_sources.py)
        import point_sources as psrc_mod
        sf = np.load(a.point_sources, allow_pickle=False)
        psrc = psrc_mod.PointSources(xp, host(storage).astype(np.float64), sf["cell"], sf["source"], sf["t_s"], sf["q_m3ps"],
                                     names=sf["names"] if "names" in sf.files else None)
        psrc.info["file"] = str(a.point_sources)
        psrc.info["file_sha256"] = hashlib.sha256(Path(a.point_sources).read_bytes()).hexdigest()
    soil = None
    if a.infiltration == "lulc":
        from floodastra.physics.soil_infiltration import InfiltrationParams, SoilInfiltration
        from terrain import WC_CLASSES
        st = np.load(derived(c) / f"static{a.static_tag}.npz")
        wc = st["wc_counts"].reshape(len(WC_CLASSES), -1).astype(np.float64)
        built = wc[WC_CLASSES.index(50)] / np.maximum(wc.sum(axis=0), 1.0)
        factor = np.clip(1.0 - built[case.pixel], 0.03, 1.0)
        por = case.topology_host.storage_porosity
        if por is not None:          # the storage area already excludes footprints: scale to the open area only
            factor = np.minimum(1.0, factor / np.asarray(por, np.float64))
        factor[case.classes == 1] = 0.0
        mmh = 1e-3 / 3600.0
        ip = InfiltrationParams(8.0 * factor * mmh, 2.5 * factor * mmh, np.full(n, 4.0 / 3600.0), 0.050 * factor, a.soil_init)
        soil = SoilInfiltration(ip, storage, xp)
        case.meta["infiltration"] = {"rule": "lulc: Gurugram production Horton x WorldCover pervious share", "soil_init": a.soil_init,
                                     "pervious_factor_mean": float(factor.mean()),
                                     "smax_volume_Mm3": float((0.050 * factor * host(storage)).sum() / 1e6)}
    lts = None
    if a.lts:
        if "R1.6.1" not in str(_engine.ENGINE_SRC):
            raise SystemExit("--lts needs FLOODASTRA_SRC = the R1.6.1 release tree")
        from floodastra.stepping.lts import LocalTimeStepper, LtsOptions
        lts = LocalTimeStepper(topo, LtsOptions(levels=2, ratio=2, auto_levels=True, auto_ratio=True), cfl=a.cfl)
    tracker = EventMaxTracker(xp, n)
    tracker.update(surface.h_m, a.t0_hours * 3600.0)
    v0 = float(np.dot(case.h0, host(storage).astype(np.float64)))
    build_s = time.time() - t_build
    out = run_folder(c, a)
    out.mkdir(parents=True, exist_ok=True)
    hours = a.hours or case.run_hours
    t_end = hours * 3600.0
    rain_ts = case.forcing.rainfall_mps
    rain_area = float(case.cell_area.sum())
    led = {"rain_m3": 0.0, "inflow_m3": 0.0}
    for q in case.forcing.inflows:
        led[f"inflow_{q.name}_m3"] = 0.0
    dev = {"solver_sources_m3": 0.0, "boundary_net_m3": 0.0, "infiltration_m3": 0.0, "pumped_out_m3": 0.0}
    if psrc is not None:
        dev["point_source_m3"] = 0.0
    t0_s = a.t0_hours * 3600.0
    t, steps, dt, next_out = t0_s, 0, a.max_dt, t0_s + a.snapshot_h * 3600.0
    snaps, snap_ledger = {}, {}
    # output-only series (X-ROT): cumulative volume per pump station and mean water level per level group
    ser_t, ser_pump, ser_lvl, lvl = [], [], [], None
    if a.level_groups is not None:
        with np.load(a.level_groups) as z:
            grp, lvl_names = np.asarray(z["group"], np.int64), [str(x) for x in z["names"]]
        if grp.shape[0] != n:
            raise SystemExit(f"level groups: {grp.shape[0]} ids for {n} cells")
        sel = np.flatnonzero(grp >= 0)
        lvl = (sel, grp[sel], np.asarray(case.topology_host.bed_elevation_m, np.float64)[sel],
               host(storage).astype(np.float64)[sel], len(lvl_names))
    next_ser = t0_s + a.series_s if a.series_s > 0 else None
    is_mlx = xp.__name__ == "mlx.core"
    t0 = time.time()
    print(f"{out.name}: {n} cells, build {build_s:.0f}s, initial volume {v0/1e6:.2f} Mm3", flush=True)
    while t < t_end - 1e-6 and not (a.max_steps and steps >= a.max_steps):
        if lts is not None:
            if steps % 10 == 0:
                dt = min(lts.stable_dt(surface) * 0.9, a.max_dt)
        elif steps % 20 == 0:
            dt = min(stable_triangular_timestep_s(topo, surface, cfl=a.cfl) * 0.9, a.max_dt)
        step = min(dt, t_end - t, next_out - t)
        f = case.forcing.forcing(t, step, xp)
        led["rain_m3"] += rain_ts.integral(t, t + step) * rain_area
        if case.forcing.inflows:
            led["inflow_m3"] += case.forcing.source_volume_m3(t, t + step)
            for q in case.forcing.inflows:
                led[f"inflow_{q.name}_m3"] += max(float(q.discharge.integral(t, t + step)), 0.0)
        if lts is not None:
            surface, diag = lts.step(surface, f, step, probe_edges=acc.probe_edges)
            tracker.update(lts.step_max_depth_m, t + step)
        else:
            surface, diag = step_triangular_surface(surface, topo, f, timestep_s=step, probe_edges=acc.probe_edges)
        dev["solver_sources_m3"] = dev["solver_sources_m3"] + diag.rainfall_input_m3
        dev["boundary_net_m3"] = dev["boundary_net_m3"] + diag.boundary_net_flux_m3
        acc.add_line_volumes(diag.probe_edge_volume_m3)
        if soil is not None:
            hh, uu, vv, inf_m3 = soil.apply(surface.h_m, surface.hu_m2ps, surface.hv_m2ps, step, min_depth_m=f.min_depth_m)
            surface = TriangularSurfaceState(h_m=hh, hu_m2ps=uu, hv_m2ps=vv)
            dev["infiltration_m3"] = dev["infiltration_m3"] + inf_m3
        if gates is not None:
            hh, uu, vv = gates.apply(surface.h_m, surface.hu_m2ps, surface.hv_m2ps, step)
            surface = TriangularSurfaceState(h_m=hh, hu_m2ps=uu, hv_m2ps=vv)
        if pumps is not None:
            pumps.set_time(t + step)
            hh, uu, vv = pumps.apply(surface.h_m, surface.hu_m2ps, surface.hv_m2ps, step)
            surface = TriangularSurfaceState(h_m=hh, hu_m2ps=uu, hv_m2ps=vv)
            dev["pumped_out_m3"] = pumps.out_m3
        if psrc is not None:
            surface = TriangularSurfaceState(h_m=psrc.apply(surface.h_m, t, step), hu_m2ps=surface.hu_m2ps, hv_m2ps=surface.hv_m2ps)
            dev["point_source_m3"] = psrc.volume_m3
        if is_mlx:
            xp.eval(surface.h_m, surface.hu_m2ps, surface.hv_m2ps, *[v for v in dev.values() if not isinstance(v, float)],
                    *(() if soil is None else soil.state_arrays()),
                    *acc.device_arrays(), *(() if gates is None or isinstance(gates.volume_m3, float) else (gates.volume_m3,)),
                    *(() if pumps is None or isinstance(pumps.volume_m3, float) else (pumps.volume_m3,)))
        t += step
        steps += 1
        tracker.update(surface.h_m, t)
        acc.maybe_snapshot(t)
        if next_ser is not None and t >= next_ser - 1e-6:
            ser_t.append(t)
            if pumps is not None:
                ser_pump.append(np.asarray(host(pumps.station_m3), np.float64))
            if lvl is not None:
                sel, gid, bsel, wsel, ng = lvl
                hs = host(surface.h_m).astype(np.float64)[sel]
                wet = hs > 0.01
                num = np.bincount(gid[wet], weights=((bsel + hs) * wsel)[wet], minlength=ng)
                den = np.bincount(gid[wet], weights=wsel[wet], minlength=ng)
                ser_lvl.append(np.where(den > 0, num / np.maximum(den, 1e-30), np.nan))
            while next_ser <= t + 1e-6:
                next_ser += a.series_s
        if t >= next_out - 1e-6:
            k = int(round(t / 3600.0 / a.snapshot_h))
            snaps[k] = host(surface.h_m).astype(np.float32)
            if vel_idx is not None:
                vel_snaps[k] = np.stack([host(xp.take(v, vel_idx)) for v in (surface.h_m, surface.hu_m2ps, surface.hv_m2ps)]
                                        ).astype(np.float32)
            snap_ledger[k] = {**led, **{kk: float(host(v)) for kk, v in dev.items()}}
            print(f"t={t/3600:5.2f} h steps={steps} dt~{dt:.3f}s wall={time.time()-t0:7.1f}s "
                  f"rain={led['rain_m3']/1e6:.2f} boundary_net={snap_ledger[k]['boundary_net_m3']/1e6:+.2f} Mm3", flush=True)
            next_out += a.snapshot_h * 3600.0
    wall = time.time() - t0
    h = host(surface.h_m).astype(np.float64)
    volume = float(np.dot(h, host(storage).astype(np.float64)))
    ledger = {**led, **{k: float(host(v)) for k, v in dev.items()}, "initial_volume_m3": v0, "surface_volume_m3": volume}
    residual = volume - (v0 + ledger["solver_sources_m3"] + ledger["boundary_net_m3"] - ledger["infiltration_m3"]
                         - ledger["pumped_out_m3"] + ledger.get("point_source_m3", 0.0))
    ledger["mass_residual_m3"] = residual
    ledger["mass_residual_rel_to_rain"] = residual / max(ledger["rain_m3"], 1e-30)
    ledger["mass_residual_rel_to_inputs"] = residual / max(ledger["rain_m3"] + ledger["inflow_m3"] + ledger.get("point_source_m3", 0.0), 1e-30)
    host_in = ledger["rain_m3"] + ledger["inflow_m3"]               # observed inflows (nested windows) are solver sources
    ledger["sources_host_minus_solver_rel"] = (host_in - ledger["solver_sources_m3"]) / max(host_in, 1e-30)
    hmax = host(tracker.max_depth_m)
    np.savez_compressed(out / "max_depth.npz", max_depth=hmax, time_of_max=host(tracker.time_of_max_s))
    np.savez_compressed(out / "final_depth.npz", h=h.astype(np.float32), h0=case.h0.astype(np.float32),
                        hu=host(surface.hu_m2ps).astype(np.float32), hv=host(surface.hv_m2ps).astype(np.float32))
    np.savez_compressed(out / "cells.npz", classes=case.classes, cell_area=case.cell_area, pixel=case.pixel,
                        people=case.people, buildings=case.buildings, wall_edges=case.wall_edges,
                        bed=np.asarray(case.topology_host.bed_elevation_m))
    if snaps:
        np.savez_compressed(out / "snapshot_depth.npz", **{f"h{k:02d}": v for k, v in snaps.items()})
    if vel_snaps:
        np.savez_compressed(out / "snapshot_velocity.npz", cells=vel_cells,
                            **{f"h{k:02d}": v for k, v in vel_snaps.items()})   # rows h, hu, hv
    if diag_meta is not None:
        (out / "diag_lines.json").write_text(json.dumps(diag_meta, indent=1))
    if ser_t:
        extra_ser = {}
        if ser_pump:
            extra_ser.update(pump_station_m3=np.array(ser_pump),
                             pump_names=np.array(pumps.info["names"] or [str(i) for i in range(pumps.ns)]))
        if ser_lvl:
            extra_ser.update(level_m=np.array(ser_lvl), level_names=np.array(lvl_names))
        np.savez_compressed(out / "series.npz", t_s=np.array(ser_t), **extra_ser)

    def plain(v):
        return {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else np.asarray(v).tolist()
    lines = plain(acc.line_volumes())
    # per-edge net volume on the urban-channel bank edges (+ = channel -> land); the line's per-step gross sums count
    # back-and-forth exchange, so the spill the S2 wall stops is taken as the sum of positive per-edge nets
    enet, _pos, _neg = acc._edge_sums.host()
    first = acc._line_of == 0
    wall_net = (acc._sign * np.asarray(enet, np.float64))[first] if acc.line_names[0] == "urban_channel_banks" else np.zeros(0)
    np.save(out / "wall_edge_net_m3.npy", wall_net)
    if "urban_channel_banks" not in lines:      # no urban-channel bank edges (e.g. Rotterdam polders): an empty line
        lines["urban_channel_banks"] = {}
    lines["urban_channel_banks"]["spill_pos_edges_m3"] = float(wall_net[wall_net > 0].sum())
    lines["urban_channel_banks"]["inflow_neg_edges_m3"] = float(-wall_net[wall_net < 0].sum())
    (out / "control_sections.json").write_text(json.dumps({"lines": lines, "series": plain(acc.series())}, indent=1))
    # wall overtopping check (S2/S3): water level on the channel side above the crest at any time is not tracked per
    # edge; report max water surface of the channel cells next to walls vs their crest from the maxima
    wall_check = None
    if a.scenario in ("S2", "S3", "S4") and case.wall_edges.size:
        L = np.asarray(case.topology_host.edge_left_cell)[case.wall_edges]
        R = np.asarray(case.topology_host.edge_right_cell)[case.wall_edges]
        chan = np.where(case.wall_sign > 0, L, R)
        land = np.where(case.wall_sign > 0, R, L)
        bed = np.asarray(case.topology_host.bed_elevation_m, np.float64)
        crest = np.asarray(case.topology_host.edge_barrier_crest_m, np.float64)[case.wall_edges]
        wse = bed[chan] + hmax[chan]
        wall_check = {"edges": int(case.wall_edges.size), "edges_overtopped_from_channel": int((wse > crest).sum()),
                      "share_overtopped": float((wse > crest).mean()),
                      "max_channel_depth_above_crest_m": float((wse - crest).max()),
                      "land_side_max_wse_above_crest_edges": int((bed[land] + hmax[land] > crest).sum())}
    summary = {"engine": git_info(Path(_engine.ENGINE_SRC).parent), "case_code": git_info(REPO), "city": a.city,
               "scenario": a.scenario, "scale": a.scale, "release": a.release, "backend": a.backend, "hours": hours,
               "simulated_s": t - t0_s, "steps": steps, "completed": t >= t_end - 1e-6, "build_s": round(build_s, 1),
               "wall_s": round(wall, 1), "ms_per_step": round(1e3 * wall / max(steps, 1), 3),
               "mean_dt_s": (t - t0_s) / max(steps, 1), "cells": int(n), "snapshot_h": a.snapshot_h, "order": a.order, "cfl": a.cfl, "max_dt": a.max_dt,
               "case_meta": case.meta, "zone_lines": zone_meta, "line_snapshot_s": a.line_snapshot_s, "series_s": a.series_s,
               "ledger_m3": ledger, "snapshot_ledger_m3": snap_ledger,
               "flux_lines_m3": {k: {kk: float(np.sum(vv)) for kk, vv in v.items()} if isinstance(v, dict) else v
                                 for k, v in lines.items()},
               "wall_check": wall_check, "class_names": CLASS_NAMES,
               "stage_boundary_velocity": tb.STAGE_BOUNDARY_VELOCITY, "stage_velocity_arg": a.stage_velocity,
               "diag": bool(a.diag), "argv": sys.argv[1:],
               "flap_gates": None if gates is None else {**gates.info, "volume_m3": float(host(gates.volume_m3))},
               **({} if psrc is None else {"point_sources": {**psrc.info, "volume_m3": psrc.volume_m3,
                                                              "source_m3": psrc.source_m3.tolist()}}),
               "pumps": None if pumps is None else {**pumps.info, "volume_m3": float(host(pumps.volume_m3)),
                                                     "out_m3": float(host(pumps.out_m3))}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("scenario", "scale", "steps", "simulated_s", "wall_s", "ms_per_step",
                                              "ledger_m3", "wall_check")}, indent=1, default=float))


if __name__ == "__main__":
    main()
