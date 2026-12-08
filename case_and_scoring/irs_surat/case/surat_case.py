"""Surat IRS case for FloodAstra+, built from the shared MIKE+ setup and exports.

Paper-side code (FloodAstra+ ADR-0003). Scenarios:
  S3: supplied mesh (wetland already lowered), trapezoidal creeks (S2/S3 sections)
  S2: mesh + 1 m on the lowered wetland nodes, trapezoidal creeks
  B : mesh + 1 m on the lowered wetland nodes, baseline creeks (baseline folder sections)
All inputs are read from nas_intake (read-only) and derived/mike_exports.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from floodastra.core.triangular_backend import (
    _orient_triangles_ccw,
    build_triangular_surface_topology,
)
from floodastra.coupling.channel_surface import BankCoupling
from floodastra.forcing import StageBoundary, SurfaceForcingBuilder, TimeSeries, assign_boundary_code
from floodastra.io.mike_lateral_links import match_segments_to_edges, read_lateral_links
from floodastra.io.mike_mesh import read_mike_mesh
from floodastra.mesh.edges import build_edges
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

LAB = Path(__file__).resolve().parents[2]
SETUP = LAB / "nas_intake/data/model_setup/simulation_setup"
S2DIR = SETUP / "trapezoidal_scenario_200m2"
BDIR = SETUP / "baseline_200m2"
EXP = LAB / "irs_surat/derived/mike_exports"
RUN_HOURS = 14.0
# Observed-event mode (validation): forcing from derived/events/<EVENT>/{tide,rain,tapi_q}.csv
# (seconds_from_run_start, value); no MIKE initial state (spin-up instead); time-varying Tapi inflow.
EVENT: str | None = None
# Experiment E2: wetland deepening depth (m) on the S3 network. None = MIKE's S3 terrain (1 m).
# The S3 lowering is scaled: z = z_base + d * (z_S3 - z_base), so d = 1 reproduces S3, d = 0 the baseline terrain.
WETLAND_DEEPENING_M: float | None = None
# Experiment E5: event severity, multiplier on the rain series (1 = observed / design event).
RAIN_SCALE = 1.0
# Event mode: Tapi local-catchment inflow file under derived/events/<EVENT>/ (from tapi_runoff.py); None = off.
TAPI_LATERAL: str | None = None
# Uncertainty ensemble (UQ) perturbations; defaults reproduce the validated configuration.
MANNING_2D_SCALE = 1.0          # multiplier on land-cover Manning n
CREEK_N_SCALE = 1.0             # multiplier on 1D link Manning n
BANK_SCALE_ALL = 1.0            # multiplier on bank (lateral weir) flow, all reaches
RAIN_SHIFT_S = 0.0              # rain series shifted later by this many seconds
TIDE_SHIFT_S = 0.0              # tide series shifted later by this many seconds
TERRAIN_SIGMA_M = 0.0           # std of a smooth terrain error field (250 m correlation), added to all nodes
TERRAIN_SEED = 0
# Experiment S4: connect closed depressions on non-designated land to the deepened wetland (connect_wetland.py),
# applied to the S3 terrain (after WETLAND_DEEPENING_M); off by default = S3 unchanged.
CONNECT_WETLAND = False
# Boundary experiments (cold review of the headline analyses, C1/C2; tools/e5small_dispatch.sh). Defaults = design case.
# TIDE_HW: None = design tide (tide_june_2025, 15 Nov 2025 window, HW 4.26 m at h10). "neap" / "mhws" / a level (m):
#   the same tide record (Jun-Nov 2025, hourly), shifted so that the monsoon (Jun-Sep) high water nearest the target
#   falls at h10, the design HW time. Targets from the record (tide_hw_stats): neap = 10th percentile of monsoon HWs,
#   mhws = mean of the fortnightly (14.765 d) maximum monsoon HWs. The tide is that day's actual curve (its own range),
#   with the design phase relative to the rain; it drives the 2D sea boundary and the Creek11 / Branch / Tapi nodes.
#   Initial creek levels stay MIKE's design state, so the first hours adjust to the shifted tide (same in B and S).
# TAPI_Q: None = design (diacharge_2025 at t = 0, held constant); else a constant (m3/s).
# TIDE_PERIOD_H: periodic continuation of the tide after TIDE_PERIOD_FROM_H (long runs): T(t) = T(t - k P), P = 24.84 h
#   (one lunar day = 2 M2 cycles, keeps the diurnal inequality). None = the record as is.
# RAIN_END_H: rain is zero after this hour (long runs keep the 14 h design storm); None = the series as is.
# Not varied (no data): upstream creek heads (MIKE constant levels Creek1 16 m, Creek2 9 m, Creek4 11.2 m, Creek5 8 m;
#   Creek1 and Creek4 sit below their bed, 18.9 / 14.9 m, so act as free outflows) and the STP outfalls (constant).
# HEAD_LEVEL: override of the constant upstream creek-head levels, {reach: level (m) or "bed" (the head node's invert:
#   the head then only drains, a free-outflow-like boundary)}; {} = MIKE+ design levels (msm_BBoundary).
HEAD_LEVEL: dict = {}
FIXED_LABELS = ("Creek1 head", "Creek2 head", "Creek4 head", "Creek5 head", "Creek11 tide", "Branch tide", "Tapi tide")
TIDE_HW: str | float | None = None
TAPI_Q: float | None = None
TIDE_PERIOD_H: float | None = None
TIDE_PERIOD_FROM_H = 14.0
RAIN_END_H: float | None = None
MONSOON_MONTHS = ("06", "07", "08", "09")
DESIGN_TIDE_HW_H = 10.0
BOUNDARY_INFO: dict = {}
CONNECT_CAP_M3 = 3.0e6
# Warm start (derived/maxdepth_spike_check.md): the cold start (2D still water at 0.2 m, 1D at MIKE's design state) is
# out of equilibrium with the sea boundary, which imposes the tide (3.29 m at t = 0 for the design tide), so a ~3 m
# dam-break front runs ~700 m inland in the first minutes and stays in the per-element maxima. WARM_START = True sets the
# initial free surface to the t = 0 tide stage on the 2D cells hydraulically connected to the open sea boundary with bed
# below that stage (flood fill over 2D cell adjacency only, from the cells on the tide edges; no 1D links, culverts or
# gates), the mask computed ONCE on B's terrain so the initial level is identical in every scenario; the 1D tide nodes (Creek11, Branch,
# Tapi) and the 1D nodes connected to them through links whose initial level is below that stage (and invert below it)
# start at it (for the design tide MIKE's initial state already has them at the stage, so 1D is unchanged; it matters
# for shifted tides: --tide-hw, UQ --tide-shift-h). Everything else as the cold start. Default off (old runs).
WARM_START = False
WARM_INFO: dict = {}

# 2D Manning M (=1/n) by land-cover zone MUID (from the .m21fm MATERIAL_ZONE_1..5)
ZONE_M = {1: 6.66666666666667, 2: 28.5714285714286, 3: 6.66666666666667, 4: 33.3333333333333, 5: 18.1818181818182}
CREEK_M = 30.0                  # global 1D Manning M (.m1dx)
MODIFIED_N = 0.012              # S2/S3 trapezoidal reaches (manuscript)
# 1D link roughness: "global" = M 30 everywhere, MODIFIED_N in MODIFIED_REACHES (S2/S3);
# "section" = each MIKE processed section's own Manning n (its resistance column; MIKE's
# conveyance factor = A R^(2/3) / n_section).
ROUGHNESS_RULE = "global"
# "mike": MIKE's own per-section Manning n (cross-section formulation Manning_n, uniform) in every
# scenario, except the lined redesigned channels LINED_REACHES in S2/S3, where MIKE behaves as
# n ~ 0.012 (conveyance back-calculated from MIKE Q and slopes: Creek4 ratio ~0.17 at n = 0.08).
LINED_REACHES = {"Creek2": (0, 1e9), "Creek4": (0, 1e9), "Creek11": (0, 6361.88), "Creek5": (0, 5400.0)}
# (Creek11 0-6.36 km: MIKE n_eff 0.016-0.04 vs 0.06-0.09 below; Creek5 0-5.4 km: section n 0.012.)
# Link geometry: "interpolate" = section interpolated at the link mid chainage; "series" = the two
# end sections in series (higher invert; friction 1/K^2 averaged), so a sill section controls.
LINK_GEOMETRY = "interpolate"
MODIFIED_REACHES = {"Creek1": (0, 1e9), "Creek2": (0, 1e9), "Creek4": (0, 1e9), "Creek5": (0, 5400.0),
                    "Creek11": (0, 6361.88)}   # from scenario_cross_section file names
WEIR_C_TO_COEF = 1.0 / np.sqrt(2 * 9.80665)   # MIKE weir C (Q = C W H^1.5) -> our coefficient

# Cross-section topography used by each branch (MIKE .m1dx TopoId / mrm_Branch.topographyid).
# S2/S3 runs use the trapezoidal-scenario sets (_TS1) for the modified creeks.
TOPO_BASE = {"Creek1": "20062_smc_carto", "Creek11": "202611_smc_carto", "Creek2": "21_smc_carto",
             "Creek4": "42_smc_carto", "Creek5": "51_smc_carto", "Creek_Connection": "0_smc_carto",
             "Tapi": "1_srtm", "Branch": "2_srtm"}
TOPO_TS = {**TOPO_BASE, **{k: v + "_TS1" for k, v in TOPO_BASE.items()
                            if k in ("Creek1", "Creek11", "Creek2", "Creek4", "Creek5")}}


def _event_series(name: str) -> TimeSeries | None:
    p = LAB / "irs_surat/derived/events" / EVENT / f"{name}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p).dropna()
    if df.empty:
        return None
    return TimeSeries(df["seconds_from_run_start"].to_numpy(float), df["value"].to_numpy(float))


def terrain_error(xy: np.ndarray, sigma_m: float, seed: int, corr_m: float = 250.0) -> np.ndarray:
    """Smooth random terrain error: N(0, sigma) on a corr_m grid, bilinear to the nodes (UQ)."""
    rng = np.random.default_rng(seed)
    x0, y0 = xy.min(0)
    nx, ny = int((xy[:, 0].max() - x0) // corr_m) + 2, int((xy[:, 1].max() - y0) // corr_m) + 2
    g = rng.normal(0.0, sigma_m, (ny, nx))
    fx, fy = (xy[:, 0] - x0) / corr_m, (xy[:, 1] - y0) / corr_m
    i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - i, fy - j
    e = ((1 - tx) * (1 - ty) * g[j, i] + tx * (1 - ty) * g[j, i + 1]
         + (1 - tx) * ty * g[j + 1, i] + tx * ty * g[j + 1, i + 1])
    return e * (sigma_m / e.std())          # bilinear smoothing lowers the spread; restore std = sigma


def _shifted(series: TimeSeries, name: str, shift_s: float) -> TimeSeries:
    """Shift a forcing series later by shift_s; for the design tide, reload the full record first."""
    if not EVENT and name == "tide":
        df = pd.read_csv(EXP / "trapezoidal_scenario_200m2" / "forcing" / "boundary_conditions__tide_june_2025__tide_level.csv")
        series = TimeSeries(df["seconds_from_run_start"].to_numpy(float), df["value"].to_numpy(float))
    return TimeSeries(series.times_s + shift_s, series.values)


def _tide_record():
    df = pd.read_csv(EXP / "trapezoidal_scenario_200m2" / "forcing" / "boundary_conditions__tide_june_2025__tide_level.csv")
    return (df["seconds_from_run_start"].to_numpy(float), df["value"].to_numpy(float),
            df["time"].astype(str).str[5:7].to_numpy())


def tide_hw_stats() -> dict:
    """Monsoon (Jun-Sep) high waters of the tide record: times (s from run start), levels, neap / MHW / MHWS levels."""
    t, v, mon = _tide_record()
    i = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])) + 1
    i = i[np.isin(mon[i], MONSOON_MONTHS)]
    b = ((t[i] - t[i].min()) // (14.765 * 86400.0)).astype(int)
    mhws = float(np.mean([v[i][b == k].max() for k in np.unique(b)]))
    return {"t_s": t[i], "hw_m": v[i], "neap": float(np.percentile(v[i], 10)), "mhw": float(v[i].mean()), "mhws": mhws,
            "design_hw_m": float(np.interp(DESIGN_TIDE_HW_H * 3600.0, t, v))}


def _boundary_tide(tide: TimeSeries) -> TimeSeries:
    """TIDE_HW / TIDE_PERIOD_H applied to the design tide (see the module constants)."""
    t, v, _ = _tide_record()
    shift = 0.0
    if TIDE_HW is not None:
        st_ = tide_hw_stats()
        target = st_[TIDE_HW] if isinstance(TIDE_HW, str) else float(TIDE_HW)
        # candidates: HWs that are the highest level in the run window around them (h-12 to h+6 relative to h10),
        # so the chosen HW is the window's peak, as in the design tide
        dom = np.array([v[(t >= th - 12 * 3600.0) & (t <= th + 6 * 3600.0)].max() <= hv
                        for th, hv in zip(st_["t_s"], st_["hw_m"])])
        k = int(np.flatnonzero(dom)[np.argmin(np.abs(st_["hw_m"][dom] - target))])
        shift = DESIGN_TIDE_HW_H * 3600.0 - st_["t_s"][k]
        BOUNDARY_INFO.update({"tide_hw": TIDE_HW, "tide_hw_target_m": target, "tide_hw_used_m": float(st_["hw_m"][k]),
                              "tide_hw_date_s_from_design_start": float(st_["t_s"][k]), "tide_shift_s": float(shift),
                              "neap_m": st_["neap"], "mhw_m": st_["mhw"], "mhws_m": st_["mhws"]})
    if TIDE_HW is None and not TIDE_PERIOD_H:
        return tide
    tt = np.arange(-3600.0, (RUN_HOURS + 1.0) * 3600.0 + 1.0, 300.0)
    src = tt.copy()
    if TIDE_PERIOD_H:
        t0, per = TIDE_PERIOD_FROM_H * 3600.0, TIDE_PERIOD_H * 3600.0
        late = tt > t0
        src[late] = tt[late] - np.ceil((tt[late] - t0) / per) * per
        BOUNDARY_INFO.update({"tide_period_h": TIDE_PERIOD_H, "tide_period_from_h": TIDE_PERIOD_FROM_H})
    return TimeSeries(tt, np.interp(src, t + shift, v))


def _series(name: str, item: str, folder: str = "trapezoidal_scenario_200m2") -> TimeSeries:
    p = EXP / folder / "forcing" / f"boundary_conditions__{name}__{item}.csv"
    df = pd.read_csv(p)
    t = df["seconds_from_run_start"].to_numpy(float)
    keep = (t >= -3600) & (t <= (RUN_HOURS + 1) * 3600)
    return TimeSeries(t[keep], df["value"].to_numpy(float)[keep])


@dataclass
class SuratCase:
    scenario: str
    nodes_xy: np.ndarray
    triangles: np.ndarray
    topology_host: object
    forcing: SurfaceForcingBuilder
    h0: np.ndarray
    network: n1.ChannelNetwork
    net_level0: np.ndarray
    node_inflow: np.ndarray
    fixed_nodes: np.ndarray
    fixed_fns: list
    structures: st.Structures
    coupling: BankCoupling
    centroids: np.ndarray
    cell_area: np.ndarray


def lowered_wetland_nodes(mesh) -> np.ndarray:
    """Mesh nodes lowered by 1 m in S3, recovered from S2 results (elements +1.00 m)."""
    s2 = np.load(EXP / "results2d/basecase_HYD_2026r_200m2_RT_S2_TSBaseDefault_2D_Flood_statistics.npz")
    h, eta = s2["Maximum_water_depth"], s2["Maximum_surface_elevation"]
    wet = h > 0.02
    diff = np.where(wet, (eta - h) - mesh.cell_bed_m, np.nan)
    full = np.flatnonzero(np.abs(diff - 1.0) < 0.02)
    return np.unique(mesh.triangles[full].ravel())


# Horton infiltration with finite soil storage by land-cover zone (MUID): f_0, f_c (mm/h), decay (1/h), S_max (mm).
# Literature ranges for clayey alluvium / vertisols (Rawls et al. 1983; Chow et al. 1988); built-up is the
# pervious share only. Not in the MIKE+ setup: used as a sensitivity, never calibrated.
INFILTRATION_TABLE = {1: (10.0, 1.0, 2.0, 10.0),      # Built-up
                      2: (50.0, 3.0, 2.0, 60.0),      # Agriculture
                      3: (75.0, 8.0, 2.0, 100.0),     # Forest
                      4: (0.0, 0.0, 1.0, 0.0),        # Water
                      5: (40.0, 2.0, 2.0, 40.0)}      # Wasteland


def zone_codes(centroids: np.ndarray) -> np.ndarray:
    """Land-cover zone MUID per cell (default 2, agriculture, as manning_by_zone)."""
    import shapefile
    import shapely

    r = shapefile.Reader(str(S2DIR / "lulc/LandCover_MIKE_5class_Dissolved.shp"))
    code = np.full(centroids.shape[0], 2, dtype=np.int32)
    for shp, rec in zip(r.shapes(), r.records(), strict=True):
        geom = shapely.geometry.shape(shp.__geo_interface__)
        code[shapely.contains_xy(geom, centroids[:, 0], centroids[:, 1])] = int(rec[0])
    return code


def manning_by_zone(centroids: np.ndarray) -> np.ndarray:
    import shapefile
    import shapely

    r = shapefile.Reader(str(S2DIR / "lulc/LandCover_MIKE_5class_Dissolved.shp"))
    n = np.full(centroids.shape[0], 1.0 / ZONE_M[2])  # default agriculture
    for shp, rec in zip(r.shapes(), r.records(), strict=True):
        geom = shapely.geometry.shape(shp.__geo_interface__)
        inside = shapely.contains_xy(geom, centroids[:, 0], centroids[:, 1])
        n[inside] = 1.0 / ZONE_M[int(rec[0])]
    return n


def _results_header(scenario: str) -> list[str]:
    run = "S2" if scenario in ("S2", "B") else "S3"
    with gzip.open(EXP / f"network_{run}/results_timeseries.csv.gz", "rt") as fh:
        return next(csv.reader(fh))


def _package_selection(packaged_reaches):
    if packaged_reaches is None:
        return None
    selected = frozenset(packaged_reaches)
    allowed = set(TOPO_BASE) - {"Tapi"}
    if not selected <= allowed:
        raise ValueError(f"unknown or protected package reaches: {sorted(selected - allowed)}")
    return selected


def _section_rows(filename, scenario, packaged_reaches=None):
    """Legacy scenario rows, or a disjoint B/S2 selection by reach."""
    selected = _package_selection(packaged_reaches)
    frames = []
    sources = [("B", None)] if scenario == "B" else [("S2", None)]
    if selected is not None:
        sources = [("B", False), ("S2", True)]
    for source, packaged in sources:
        folder = "baseline_200m2" if source == "B" else "trapezoidal_scenario_200m2"
        frame = pd.read_csv(EXP / folder / "network" / filename)
        topo = TOPO_BASE if source == "B" else TOPO_TS
        keep = np.array([topo.get(r) == t for r, t in zip(frame["reach"], frame["topo_id"])])
        if selected is not None:
            keep &= frame["reach"].isin(selected).to_numpy() == packaged
        frames.append(frame[keep])
    return pd.concat(frames, ignore_index=True)


def build_network(scenario: str, *, packaged_reaches=None, audit=None):
    """Node-link network on MIKE's H points; sections from the scenario's xns11."""
    selected = _package_selection(packaged_reaches)
    # One common H-point grid/header for all factorial arms, independent of terrain.
    grid_scenario = "S2" if selected is not None else scenario
    run = "S2" if grid_scenario in ("S2", "B") else "S3"
    gp = pd.read_csv(EXP / f"network_{run}/gridpoints.csv")
    reaches = json.load(open(EXP / f"network_{run}/reaches.json"))
    header = _results_header(grid_scenario)
    h_cols = {c for c in header if c.startswith("WaterLevel:") and "'" not in c}
    # MIKE+ result item names carry the chainage to 6 significant digits (e.g. "12307.3" for the
    # grid point at 12307.258), so grid points are matched to items within that precision and keyed
    # by the item's chainage (the key every results lookup uses).
    h_chs: dict[str, np.ndarray] = {}
    for c in h_cols:
        _, reach, ch = c.split(":")
        h_chs.setdefault(reach, []).append(float(ch))
    h_chs = {k: np.unique(np.array(v)) for k, v in h_chs.items()}

    def h_key(reach: str, ch: float):
        cands = h_chs.get(reach)
        if cands is None:
            return None
        c = float(cands[int(np.argmin(np.abs(cands - ch)))])
        return (reach, round(c, 3)) if abs(c - ch) <= max(1e-3, 6e-6 * abs(ch)) else None
    proc = _section_rows("processed_sections.csv", scenario, selected)
    groups = {k: g.sort_values("level") for k, g in proc.groupby(["reach", "chainage"])}
    xs_index: dict[str, np.ndarray] = {}
    for (reach, ch) in groups:
        xs_index.setdefault(reach, []).append(ch)
    xs_index = {k: np.array(sorted(v)) for k, v in xs_index.items()}
    table_cache: dict[tuple, n1.SectionTable] = {}

    def processed(reach: str, ch: float):
        g = groups[(reach, ch)]
        width = g["storage_width"].to_numpy(float) + 0.0
        return (g["level"].to_numpy(float), g["flow_area"].to_numpy(float), width,
                g["radius"].to_numpy(float), g["conveyance_factor"].to_numpy(float))

    def table_for(reach: str, ch: float, levels: int = 48) -> n1.SectionTable:
        """MIKE processed section at chainage ch (interpolated between bracketing sections
        at common absolute levels, as MIKE 1D does)."""
        key = (reach, round(ch, 3))
        if key in table_cache:
            return table_cache[key]
        chs = xs_index[reach]
        j = int(np.searchsorted(chs, ch))
        exact = [c for c in chs[max(j - 1, 0):j + 1] if abs(c - ch) < 1e-3]
        if exact or j == 0 or j >= len(chs):
            c = exact[0] if exact else float(chs[min(max(j, 0), len(chs) - 1)])
            t = n1.SectionTable.from_processed(*processed(reach, c), levels=levels)
        else:
            c0, c1 = float(chs[j - 1]), float(chs[j])
            w = (ch - c0) / (c1 - c0)
            p0, p1 = processed(reach, c0), processed(reach, c1)
            bottom = (1 - w) * p0[0][0] + w * p1[0][0]
            top = max(p0[0][-1] - p0[0][0], p1[0][-1] - p1[0][0]) + bottom
            rel = np.linspace(0.0, top - bottom, 64)
            cols = []
            for k in range(1, 5):
                v0 = np.interp(p0[0][0] + rel, p0[0], p0[k])
                v1 = np.interp(p1[0][0] + rel, p1[0], p1[k])
                cols.append((1 - w) * v0 + w * v1)
            t = n1.SectionTable.from_processed(bottom + rel, *cols, levels=levels)
        table_cache[key] = t
        return t

    res_by_reach = {r: g.groupby("chainage")["resistance"].apply(lambda v: float(np.median(v[v < 0.999])) if (v < 0.999).any() else np.nan)
                    for r, g in proc.groupby("reach")}

    def section_n(reach: str, ch: float) -> float:
        """Manning n of the processed section nearest to ch (MIKE resistance column)."""
        ser = res_by_reach[reach].dropna()
        return float(ser.iloc[int(np.argmin(np.abs(ser.index.to_numpy(float) - ch)))])

    node_id: dict[tuple, int] = {}
    nodes_xy, tables, plan, z0 = [], [], [], []
    link_up, link_dn, link_len, link_n, link_tables, link_meta = [], [], [], [], [], []
    candidates = {}

    def node_for(key, xy, table, bed):
        if key not in node_id:
            node_id[key] = len(tables)
            nodes_xy.append(xy)
            tables.append(table)
            plan.append(0.0)
            z0.append(bed)
        elif table.invert_m < tables[node_id[key]].invert_m:
            # junction node shared by several reaches: keep the deepest connecting section
            tables[node_id[key]] = table
            z0[node_id[key]] = min(z0[node_id[key]], bed)
        return node_id[key]

    hpoint_node: dict[tuple, int] = {}
    # gridpoints.csv lists sub-reaches in reaches.json order; "index" restarts at 0 for each
    group = np.cumsum(gp["index"].to_numpy() == 0) - 1
    for r_idx, r in enumerate(reaches):
        name = r["reach"]
        pts = gp[group == r_idx]
        if len(pts) != r["n_gridpoints"] or (pts["reach"] != name).any():
            raise ValueError(f"grid point grouping mismatch for sub-reach {r_idx} ({name})")
        hpts = [row for row in pts.itertuples() if h_key(name, row.chainage) is not None]
        prev = None
        for k, row in enumerate(hpts):
            if k == 0:
                key = ("node", r["start_node"])
            elif k == len(hpts) - 1:
                key = ("node", r["end_node"])
            else:
                key = (name, round(row.chainage, 3))
            table = table_for(name, row.chainage)
            if audit is not None:
                candidates.setdefault(key, []).append({"reach": name, "chainage_m": float(row.chainage),
                    "packaged": name in selected if selected is not None else scenario != "B",
                    "section_invert_m": float(table.invert_m), "grid_bed_m": float(row.z)})
            idx = node_for(key, (row.x, row.y), table, row.z)
            hpoint_node[h_key(name, row.chainage)] = idx
            if prev is not None:
                prow, pidx = prev
                length = max(row.chainage - prow.chainage, 1.0)
                plan[pidx] += 0.5 * length
                plan[idx] += 0.5 * length
                lo_, hi_ = MODIFIED_REACHES.get(name, (1, 0))
                mid = 0.5 * (row.chainage + prow.chainage)
                packaged = name in selected if selected is not None else scenario in ("S2", "S3")
                n_link = MODIFIED_N if (packaged and lo_ <= mid <= hi_) else 1.0 / CREEK_M
                if ROUGHNESS_RULE == "section" or (ROUGHNESS_RULE.startswith("section:")
                                                    and name in ROUGHNESS_RULE.split(":", 1)[1].split(",")):
                    n_link = section_n(name, mid)
                elif ROUGHNESS_RULE == "mike":
                    lo_l, hi_l = LINED_REACHES.get(name, (1, 0))
                    lined = packaged and lo_l <= mid <= hi_l
                    n_link = MODIFIED_N if lined else section_n(name, mid)
                link_up.append(pidx)
                link_dn.append(idx)
                link_len.append(length)
                n_link *= CREEK_N_SCALE
                link_n.append(n_link)
                lt = table_for(name, mid) if LINK_GEOMETRY == "interpolate" else \
                    n1.SectionTable.series(table_for(name, prow.chainage), table_for(name, row.chainage), n_link)
                # Roughness rule (validated against MIKE+ 1D levels): global Manning M = 30 from the
                # .m1dx, n = 0.012 in the modified trapezoidal reaches (S2/S3); processed geometry.
                conv = lt.conveyance if LINK_GEOMETRY == "series" else lt.area_m2 * lt.radius_m ** (2.0 / 3.0) / n_link
                link_tables.append(n1.SectionTable(lt.invert_m, lt.dz_m, lt.area_m2, lt.width_m, lt.radius_m, conv))
                link_meta.append((name, mid))
            prev = (row, idx)
    net = n1.ChannelNetwork(np.array(z0), np.maximum(np.array(plan), 1.0), tables, np.array(link_up),
                            np.array(link_dn), np.array(link_len), np.array(link_n), link_tables)
    if audit is not None:
        audit.update({"grid": run, "packaged_reaches": sorted(selected) if selected is not None else None,
            "junction_rule": "deepest section; first encountered wins equal-invert tie",
            "junctions": [{"key": list(key), "node": node_id[key], "candidates": values,
                "winner": min(values, key=lambda v: v["section_invert_m"]),
                "equal_minimum_ties": [v for v in values if v["section_invert_m"] ==
                                       min(x["section_invert_m"] for x in values)],
                "mixed": len({v["packaged"] for v in values}) > 1}
                for key, values in candidates.items() if len({v["reach"] for v in values}) > 1]})
    return net, np.array(nodes_xy), hpoint_node, link_meta, node_id


def initial_levels(scenario: str, hpoint_node: dict, node_id: dict, n_nodes: int) -> np.ndarray:
    run = "S2" if scenario in ("S2", "B") else "S3"
    with gzip.open(EXP / f"network_{run}/results_timeseries.csv.gz", "rt") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        first = next(reader)
    lv = np.full(n_nodes, np.nan)
    for c, v in zip(header, first, strict=False):
        if not c.startswith("WaterLevel:"):
            continue
        if "'" in c:
            key = ("node", c.split(":", 1)[1])
            if key in node_id:
                lv[node_id[key]] = float(v)
        else:
            _, reach, ch = c.split(":")
            idx = hpoint_node.get((reach, round(float(ch), 3)))
            if idx is not None and np.isnan(lv[idx]):
                lv[idx] = float(v)
    return lv


def sea_connected_cells(left: np.ndarray, right: np.ndarray, tide_edges: np.ndarray, bed: np.ndarray,
                        stage: float, *, active_mask=None, edge_open_fraction=None) -> np.ndarray:
    """Cells with bed < stage connected (through interior edges between such cells) to a cell on a tide edge.
    Connected components by min-label propagation with pointer jumping (numpy only; no scipy on the run hosts)."""
    low = bed < stage
    if active_mask is not None:
        low &= np.asarray(active_mask)>0.5
    inner = right >= 0
    if edge_open_fraction is not None:
        inner &= np.asarray(edge_open_fraction)>0.
    a, b = left[inner], right[inner]
    keep = low[a] & low[b]
    a, b = a[keep], b[keep]
    lab = np.arange(len(bed))
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        while True:                                # pointer jumping to the root
            nn = new[new]
            if np.array_equal(nn, new):
                break
            new = nn
        if np.array_equal(new, lab):
            break
        lab = new
    seeds = np.unique(left[tide_edges])
    seeds = seeds[low[seeds]]
    return low & np.isin(lab, np.unique(lab[seeds]))


def warm_network_levels(net, lv0: np.ndarray, inv: np.ndarray, tide_nodes, stage: float) -> np.ndarray:
    """1D warm start: the tide nodes start at the t = 0 stage; so do the nodes reachable from them through links whose
    nodes have invert and initial level below the stage (the search stops at a node already at or above it)."""
    lv = lv0.copy()
    up, dn = np.asarray(net.link_up), np.asarray(net.link_dn)
    ok = (inv < stage) & (lv0 < stage)
    seen = set(int(i) for i in tide_nodes)
    front = list(seen)
    while front:
        nxt = []
        for i in front:
            for j in np.concatenate([dn[up == i], up[dn == i]]):
                j = int(j)
                if j not in seen and ok[j]:
                    seen.add(j)
                    nxt.append(j)
        front = nxt
    idx = np.array(sorted(seen))
    raised = idx[lv[idx] < stage]
    WARM_INFO.update({"net_nodes_connected": int(idx.size), "net_nodes_raised": int(raised.size),
                      "net_tide_nodes_level0_m": [float(lv0[int(i)]) for i in tide_nodes],
                      "net_raise_m_max": float((stage - lv[raised]).max()) if raised.size else 0.0,
                      "net_raise_m_median": float(np.median(stage - lv[raised])) if raised.size else 0.0})
    lv[raised] = stage
    lv[np.asarray(tide_nodes, dtype=int)] = stage
    return lv


SLIVER_MIN_LENGTH_M = 3.0   # collapse triangles narrower than this (0.06 % of cells; area kept to 4e-6)


def build(scenario: str, *, packaged_reaches=None, building_coverage_path=None, building_wall_fraction=.95) -> SuratCase:
    from floodastra.mesh.cleanup import collapse_slivers

    selected = _package_selection(packaged_reaches)
    if selected is not None and scenario != "S3":
        raise ValueError("selective study builds require common S3 terrain")
    if selected is not None and CREST_SOURCE != "highest":
        raise ValueError("selective packages require the established highest crest rule")
    mesh = read_mike_mesh(S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    node_z = mesh.node_z.copy()
    if scenario in ("S2", "B"):
        # B and S2 keep the baseline terrain (no wetland lowering): MIKE's own baseline mesh
        # (same nodes/triangles; 78,149 nodes up to 1 m higher). The earlier inference from S2
        # results (lowered_wetland_nodes, 64,750 nodes) missed 13,399 of them.
        base = read_mike_mesh(S2DIR.parent / "baseline_200m2/creek_model_redesign_Flooding/creek_model_redesign.mesh")
        if not (np.array_equal(base.triangles, mesh.triangles) and np.allclose(base.nodes_xy, mesh.nodes_xy)):
            raise ValueError("baseline mesh topology differs from the scenario mesh")
        node_z = base.node_z.copy()
    elif scenario == "S3" and WETLAND_DEEPENING_M is not None:
        base = read_mike_mesh(S2DIR.parent / "baseline_200m2/creek_model_redesign_Flooding/creek_model_redesign.mesh")
        if not (np.array_equal(base.triangles, mesh.triangles) and np.allclose(base.nodes_xy, mesh.nodes_xy)):
            raise ValueError("baseline mesh topology differs from the scenario mesh")
        node_z = base.node_z + WETLAND_DEEPENING_M * (mesh.node_z - base.node_z)
    connect_info = channel_elements = None
    if CONNECT_WETLAND:
        if scenario != "S3":
            raise ValueError("--connect-wetland applies to the S3 network only")
        node_z, connect_info, channel_elements = connection_layer(mesh, node_z)
    if TERRAIN_SIGMA_M > 0.0:
        node_z = node_z + terrain_error(mesh.nodes_xy, TERRAIN_SIGMA_M, TERRAIN_SEED)
    if WARM_START:                                # the warm mask is computed on B's terrain (same in every scenario)
        node_z_b = read_mike_mesh(S2DIR.parent / "baseline_200m2/creek_model_redesign_Flooding/creek_model_redesign.mesh"
                                  ).node_z.copy()
        if TERRAIN_SIGMA_M > 0.0:
            node_z_b = node_z_b + terrain_error(mesh.nodes_xy, TERRAIN_SIGMA_M, TERRAIN_SEED)
    # couplings are matched on the original mesh, then mapped to the cleaned mesh
    oriented0, _ = _orient_triangles_ccw(mesh.nodes_xy, mesh.triangles)
    _, right0, _, _, _, _, edge_nodes0 = build_edges(mesh.nodes_xy, oriented0)
    bed0 = node_z[mesh.triangles].mean(axis=1)
    coupling0 = build_coupling(scenario, mesh, oriented0, edge_nodes0, right0, None, bed0,
                               defer_nodes=True, packaged_reaches=selected)
    nodes_xy, node_z, node_code, tris, mapping = collapse_slivers(
        mesh.nodes_xy, node_z, mesh.triangles, SLIVER_MIN_LENGTH_M, mesh.node_code)
    bed = node_z[tris].mean(axis=1)
    if WARM_START:
        _, z_b, _, tris_b, _ = collapse_slivers(mesh.nodes_xy, node_z_b, mesh.triangles, SLIVER_MIN_LENGTH_M,
                                                mesh.node_code)
        if not np.array_equal(tris_b, tris):
            raise ValueError("sliver collapse differs between the scenario and B terrain")
        bed_b = z_b[tris].mean(axis=1)
    centroids = nodes_xy[tris].mean(axis=1)
    manning = manning_by_zone(centroids) * MANNING_2D_SCALE
    topo = build_triangular_surface_topology(nodes_xy, tris, bed_elevation_m=bed, manning_n=manning,
                                             boundary_mode="closed")
    oriented, _ = _orient_triangles_ccw(nodes_xy, tris)
    left, right, _, _, _, _, edge_nodes = build_edges(nodes_xy, oriented)
    building_fields = building_info = None
    if building_coverage_path is not None:
        from pyproj import CRS
        if not CRS.from_user_input(mesh.projection_wkt).equals(CRS.from_epsg(32643),ignore_axis_order=True):
            raise ValueError('Building projection EPSG:32643 differs from the MIKE mesh CRS.')
        from building_coverage import load_or_build
        from building_hydraulics import hydraulic_fields
        if not Path(building_coverage_path).is_file():
            raise ValueError('Prepare the exact mesh-pinned building cache before case construction.')
        sources=sorted((LAB/'irs_surat/derived/external/ms_buildings').glob('*.csv.gz'))
        coverage_data,coverage_meta=load_or_build(building_coverage_path,nodes_xy,tris,edge_nodes,sources,
                                                  repair_invalid=True)
        building_fields=hydraulic_fields(coverage_data['building_fraction'],coverage_data['edge_open_fraction'],
                                         np.asarray(topo.cell_area_m2),centroids,
                                         wall_fraction=building_wall_fraction,edge_left=left,edge_right=right,
                                         edge_length=np.asarray(topo.edge_length_m),
                                         geometric_length=np.asarray(topo.characteristic_length_m))
        topo=build_triangular_surface_topology(nodes_xy,tris,bed_elevation_m=bed,manning_n=manning,
            boundary_mode='closed',**{k:building_fields[k] for k in
                ('active_mask','storage_porosity','edge_open_fraction')})
        building_info={'coverage':coverage_meta,'hydraulics':building_fields['info'],
                       'cache':str(Path(building_coverage_path).resolve()),
                       'classification':'subgrid obstruction; not building-resolved flood depths'}
    code = node_code
    tide_edges = np.flatnonzero((right < 0) & (code[edge_nodes[:, 0]] == 2) & (code[edge_nodes[:, 1]] == 2))
    topo = assign_boundary_code(topo, tide_edges, "dirichlet_stage")
    if EVENT:
        tide = _event_series("tide")
        rain_mm_h = _event_series("rain") or TimeSeries.constant(0.0)   # no observed rain -> none
    else:
        tide = _series("tide_june_2025", "tide_level")
        rain_mm_h = _series("2D_design_storms", "2026_rainfall")
    if TIDE_SHIFT_S:
        tide = _shifted(tide, "tide", TIDE_SHIFT_S)
    if not EVENT and (TIDE_HW is not None or TIDE_PERIOD_H):
        tide = _boundary_tide(tide)
    if RAIN_END_H is not None:                    # storm ends: zero after RAIN_END_H (values up to it unchanged)
        keep = rain_mm_h.times_s <= RAIN_END_H * 3600.0
        rain_mm_h = TimeSeries(np.append(rain_mm_h.times_s[keep], RAIN_END_H * 3600.0 + 1.0),
                               np.append(rain_mm_h.values[keep], 0.0))
        BOUNDARY_INFO["rain_end_h"] = RAIN_END_H
    rain = TimeSeries(rain_mm_h.times_s + RAIN_SHIFT_S, RAIN_SCALE * rain_mm_h.values / 1000.0 / 3600.0)
    forcing = SurfaceForcingBuilder(topo, centroids, rainfall_mps=rain,
                                    stage_boundaries=[StageBoundary(tide_edges, tide, "tide")],
                                    rainfall_cell_factor=None if building_fields is None else building_fields['rainfall_cell_factor'])
    h0 = np.maximum(0.2 - bed, 0.0)
    if WARM_START:
        # mask on B's terrain (bed_b), then the same initial water LEVEL (the t = 0 stage) on those cells in every
        # scenario: depth = stage - own bed. Cells outside the mask keep the cold start (0.2 m level).
        stage0 = float(tide.at(0.0))
        sea = sea_connected_cells(left, right, tide_edges, bed_b, stage0,
                                  active_mask=topo.active_mask,edge_open_fraction=topo.edge_open_fraction)
        h0_cold = h0
        h0 = np.where(sea, np.maximum(stage0 - bed, 0.0), h0)
        area = np.asarray(topo.cell_area_m2, dtype=np.float64)
        dug = bed < bed_b - 0.01
        WARM_INFO.update({"mask_terrain": "B", "stage0_m": stage0, "sea_cells": int(sea.sum()),
                          "sea_area_km2": float(area[sea].sum() / 1e6),
                          "added_volume_mm3": float(((h0 - h0_cold) * area).sum() / 1e6),
                          "dug_cells": int(dug.sum()), "dug_cells_in_mask": int((dug & sea).sum()),
                          "dug_in_mask_volume_beyond_B_m3": float(((bed_b - bed) * area)[dug & sea].sum())})

    if building_fields is not None:
        h0=np.where(building_fields['active_mask']>0.5,h0,0.)
    package_info = {} if selected is not None else None
    net, net_xy, hpoint_node, link_meta, node_id = build_network(scenario, packaged_reaches=selected, audit=package_info)
    initial_scenario = "S2" if selected is not None else scenario
    reference_net = build_network("B")[0] if selected is not None else net
    reference_inv = np.array([t.invert_m for t in reference_net.node_tables])
    if package_info is not None:
        package_info.update(terrain="S3", initial_levels=("common event start from B-reference invert" if EVENT else
                            "MIKE S2-run t0 levels shared by legacy B/S2; missing levels use B-reference invert"),
                            initial_discharge="zero in event mode; common MIKE S2-run t0 discharge otherwise",
                            fixed_head_audit=[],
                            exchange_law="unchanged two-way lateral weir; highest crest rule")
        for junction in package_info["junctions"]:
            i = junction["node"]
            junction["baseline_section_invert_m"] = float(reference_inv[i])
            junction["section_invert_change_m"] = float(net.node_tables[i].invert_m - reference_inv[i])
    lv0 = (np.full(len(net.node_tables), np.nan) if EVENT
           else initial_levels(initial_scenario, hpoint_node, node_id, len(net.node_tables)))
    inv = np.array([t.invert_m for t in net.node_tables])
    if EVENT:
        # no hotstart: weir pools full at their crests, other nodes 0.5 m above invert (then spin-up)
        for (reach, ch), i in hpoint_node.items():
            if reach == "Tapi":
                crest = 48.98 if ch < 21670.0 else (6.0 if ch < 99050.0 else -np.inf)
                lv0[i] = max(reference_inv[i] + 0.5, crest)
    lv0 = np.where(np.isnan(lv0), reference_inv + 0.5, lv0)

    def nearest_node(reach: str, chainage: float) -> int:
        cands = [(abs(c - chainage), i) for (r, c), i in hpoint_node.items() if r == reach]
        return min(cands)[1]

    inflow = np.zeros(len(net.node_tables))
    for name, reach, ch in [("Karjan", "Creek1", 13750.0), ("Bhatar", "Creek11", 3800.0),
                            ("Khajod", "Creek11", 12800.0), ("Barmoli", "Creek11", 9146.0),
                            ("Anajana", "Creek2", 9400.0)]:
        q = {"Karjan": 1.157, "Bhatar": 1.389, "Khajod": 0.289, "Barmoli": 1.157, "Anajana": 0.955}[name]
        inflow[nearest_node(reach, ch)] += q
    ukai = _event_series("tapi_q") if EVENT else _series("diacharge_2025", "Discharge")
    tapi_node = nearest_node("Tapi", 0.0)
    inflow[tapi_node] += ukai.at(0.0) if TAPI_Q is None else TAPI_Q   # design event: constant over the run (22.6 m3/s in the paper)
    fixed, fns = [], []
    for reach, level in (("Creek1", 16.0), ("Creek2", 9.0), ("Creek4", 11.2), ("Creek5", 8.0)):
        fixed.append(nearest_node(reach, 0.0))
        if reach in HEAD_LEVEL:
            level = float(reference_inv[fixed[-1]]) if HEAD_LEVEL[reach] == "bed" else float(HEAD_LEVEL[reach])
            BOUNDARY_INFO.setdefault("head_level_m", {})[reach] = level
        fns.append(TimeSeries.constant(level))
        if package_info is not None:
            package_info["fixed_head_audit"].append({"reach": reach, "node": int(fixed[-1]),
                "packaged": reach in selected, "imposed_level_m": float(level),
                "baseline_invert_m": float(reference_inv[fixed[-1]]),
                "own_invert_m": float(inv[fixed[-1]]),
                "level_minus_own_invert_m": float(level-inv[fixed[-1]])})
    for reach, ch in (("Creek11", 17036.546), ("Branch", 11755.988), ("Tapi", 120932.0)):
        fixed.append(nearest_node(reach, ch))
        fns.append(tide)
    if WARM_START:                                # 1D: tide nodes and the nodes linked to them below the t = 0 stage
        lv0 = warm_network_levels(reference_net, lv0, reference_inv, fixed[4:], stage0)
    weirs = []
    for ch, crest, width, c, nonreturn in ((21670.0, 48.98, 635.0, 1.88, True), (99050.0, 6.0, 635.0, 1.67, False)):
        li = int(np.argmin([abs(m[1] - ch) if m[0] == "Tapi" else 1e18 for m in link_meta]))
        weirs.append((li, st.FLAP_WEIR if nonreturn else st.WEIR, crest, width, c * WEIR_C_TO_COEF))
    structs = st.Structures(np.array([w[0] for w in weirs]), np.array([w[1] for w in weirs]),
                            np.array([w[2] for w in weirs]), np.array([w[3] for w in weirs]),
                            np.array([w[4] for w in weirs]), np.zeros(len(weirs)), np.zeros(len(weirs)))

    coupling = finish_coupling(coupling0, hpoint_node, mapping, bed)
    if building_fields is not None:
        from building_hydraulics import reattach_bank_cells
        cell_new,dist=reattach_bank_cells(coupling.cell,building_fields['active_mask'],centroids)
        moved=cell_new!=coupling.cell
        building_info['bank_pairs_reattached']=int(moved.sum())
        building_info['reattached_bank_length_m']=float(coupling.length_m[moved].sum())
        building_info['bank_reattachment_max_distance_m']=float(dist.max(initial=0.))
        building_info['bank_reattachment_rule']='nearest active centroid; lowest ID tie; crest/node/length preserved'
        coupling=BankCoupling(coupling.node,cell_new,coupling.crest_m,coupling.length_m,coupling.coefficient)

    if BANK_FLOW_SCALE:
        # sensitivity only: scale weir flow per reach (applied through the bank length, Q ~ C L)
        reach_of = {i: r for (r, _c), i in hpoint_node.items()}
        scale = np.array([BANK_FLOW_SCALE.get(reach_of.get(int(i)), 1.0) for i in coupling.node])
        coupling.length_m = coupling.length_m * scale
    if BANK_SCALE_ALL != 1.0:
        coupling.length_m = coupling.length_m * BANK_SCALE_ALL
    case = SuratCase(scenario, nodes_xy, tris, topo, forcing, h0, net, lv0, inflow, np.array(fixed), fns,
                     structs, coupling, centroids, np.asarray(topo.cell_area_m2, dtype=np.float64))
    case.building_info=building_info
    case.element_map = mapping   # original MIKE element -> FloodAstra+ cell
    case.connect_info, case.channel_elements = connect_info, channel_elements   # S4 (None when off)
    case.reach_nodes = {}                                                 # {reach: [1D node ids]} (E7 exchange groups)
    owner = {}                                                            # junction nodes belong to one reach only
    for (r, _c), i in hpoint_node.items():
        owner.setdefault(i, r)
    for i, r in owner.items():
        case.reach_nodes.setdefault(r, []).append(i)
    case.net_q0 = np.zeros(len(link_meta)) if EVENT else initial_discharge(initial_scenario, link_meta)
    case.package_info = package_info
    if package_info is not None:
        own_arr, base_arr = n1.to_arrays(net, np), n1.to_arrays(reference_net, np)
        package_info["initial_channel_volume_m3"] = float(n1.volume_from_level(own_arr, lv0).astype(np.float64).sum())
        package_info["baseline_geometry_at_same_level_volume_m3"] = float(n1.volume_from_level(base_arr, lv0).astype(np.float64).sum())
    case.tapi_node, case.tapi_q = tapi_node, (ukai if EVENT else None)   # event: time-varying Tapi inflow
    case.lateral = []                                                     # [(node, TimeSeries m3/s)]
    if EVENT and TAPI_LATERAL:
        lat = pd.read_csv(LAB / "irs_surat/derived/events" / EVENT / TAPI_LATERAL)
        tt = lat["seconds_from_run_start"].to_numpy(float)
        case.lateral = [(nearest_node("Tapi", float(c)), TimeSeries(tt, lat[c].to_numpy(float)))
                        for c in lat.columns if c != "seconds_from_run_start"]
    return case


def connection_layer(mesh, node_z: np.ndarray, cap_m3: float | None = None):
    """S4: cut the depression-to-wetland channels (connect_wetland.py rule) into node_z (the S3 terrain or a reduced
    deepening). Returns (new node_z, report, channel element mask on the original mesh)."""
    import connect_wetland as cw

    base = read_mike_mesh(S2DIR.parent / "baseline_200m2/creek_model_redesign_Flooding/creek_model_redesign.mesh")
    w_nodes = (base.node_z - mesh.node_z) > 0.01                       # S3 lowered nodes (MIKE S3 vs baseline mesh)
    classes = np.load(EXP / "replication_index/element_classes.npy").astype(np.int64)
    oriented, _ = _orient_triangles_ccw(mesh.nodes_xy, mesh.triangles)
    _, right, _, _, _, _, edge_nodes = build_edges(mesh.nodes_xy, oriented)
    bed = node_z[mesh.triangles].mean(axis=1)
    _, bank_cells, crest, _ = build_coupling("S3", mesh, oriented, edge_nodes, right, None, bed, defer_nodes=True)
    tide_cells = np.flatnonzero((mesh.node_code[mesh.triangles] == 2).any(axis=1))
    z, report, channels = cw.connect(mesh.nodes_xy, mesh.triangles, node_z, w_nodes, classes, bank_cells, tide_cells,
                                     crest, cap_m3=CONNECT_CAP_M3 if cap_m3 is None else cap_m3)
    report["w_nodes"] = int(w_nodes.sum())
    return z, report, channels


def initial_discharge(scenario: str, link_meta: list) -> np.ndarray:
    """Initial link discharge from the MIKE+ first output (its 1D run starts from a hotstart file,
    so channels are flowing at t = 0). Links take the Q-point at their mid chainage; positive is
    towards increasing chainage in both models. Links without a Q-point start at rest."""
    run = "S2" if scenario in ("S2", "B") else "S3"
    with gzip.open(EXP / f"network_{run}/results_timeseries.csv.gz", "rt") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        first = next(reader)
    by_reach: dict[str, list] = {}
    for c, v in zip(header, first, strict=False):
        if c.startswith("Discharge:"):
            _, reach, ch = c.split(":")
            by_reach.setdefault(reach, []).append((float(ch), float(v)))
    q0 = np.zeros(len(link_meta))
    for k, (reach, mid) in enumerate(link_meta):
        pts = by_reach.get(reach)
        if pts:
            ch, val = min(pts, key=lambda t: abs(t[0] - mid))
            if abs(ch - mid) < 1.0:
                q0[k] = val
    return q0


CREST_PROFILE = "Lateral Link Crests"   # or "Surface Model Crests" / "River Model Crests"


# Bank crest for lateral links. MIKE+ couple file: Lateral_structure_definition 'Highest', which
# MIKE+ documents as the maximum of the 2D topography and the cross-section bank marker
# (marker 1 for the left side, 3 for the right side). "highest" reproduces that; any other value
# selects a profile from LateralLinkCrestLevels.xns11 by name (the earlier behaviour).
CREST_SOURCE = "highest"

# Sensitivity tests only (not calibration): {reach: factor} on lateral-link weir flow.
BANK_FLOW_SCALE: dict[str, float] = {}


def crest_profiles(scenario: str, *, packaged_reaches=None) -> dict:
    selected = _package_selection(packaged_reaches)
    if selected is not None:
        if CREST_SOURCE != "highest":
            raise ValueError("selective packages require the established highest crest rule; profile exports differ on protected Tapi")
        base, redesigned = crest_profiles("B"), crest_profiles("S2")
        return {k: v for profiles, packaged in ((base, False), (redesigned, True))
                for k, v in profiles.items() if (k[0] in selected) == packaged}
    folder = "baseline_200m2" if scenario == "B" else "trapezoidal_scenario_200m2"
    if CREST_SOURCE == "highest":
        mk = pd.read_csv(EXP / folder / "network" / "section_markers.csv")
        topo = TOPO_BASE if scenario == "B" else TOPO_TS
        mk = mk[[topo.get(r) == t for r, t in zip(mk["reach"], mk["topo_id"])]]
        out = {}
        for side, marker in (("left", 1), ("right", 3)):
            for reach, g in mk[mk.marker == marker].groupby("reach"):
                g = g.sort_values("chainage")
                out[(reach, side)] = (g["chainage"].to_numpy(float), g["elevation"].to_numpy(float))
        return out
    df = pd.read_csv(EXP / folder / "network" / "xns11_LateralLinkCrestLevels.csv")
    out = {}
    for (reach, topo), g in df.groupby(["reach", "topo_id"]):
        if CREST_PROFILE in topo:
            side = "left" if topo.startswith("Left") else "right"
            g = g.sort_values("station")
            out[(reach, side)] = (g["station"].to_numpy(float), g["elevation"].to_numpy(float))
    return out


def build_coupling(scenario, mesh, oriented, edge_nodes, right, hpoint_node, bed, defer_nodes=False,
                   *, packaged_reaches=None):
    links = read_lateral_links(S2DIR / "LateralLinkConnections.txt")
    edges = match_segments_to_edges(links, mesh.nodes_xy, edge_nodes)
    left_cell = np.empty(edge_nodes.shape[0], dtype=np.int64)
    lft, rgt, *_ = build_edges(mesh.nodes_xy, oriented)
    left_cell[:] = lft
    cent = mesh.cell_centroids_xy
    crest = crest_profiles(scenario, packaged_reaches=packaged_reaches)
    nodes, cells, crests, lengths = [], [], [], []
    seg_len = links.seg_length_m
    for k in range(len(links.chainage)):
        e = edges[k]
        if e < 0:
            continue
        node = (links.branch[k], float(links.chainage[k]))
        a, b = lft[e], rgt[e]
        if b < 0:
            cell = a
        else:  # interior face: floodplain side = cell farther from the h-point
            da = np.hypot(*(cent[a] - links.hpoint_xy[k]))
            db = np.hypot(*(cent[b] - links.hpoint_xy[k]))
            cell = a if da >= db else b
        prof = crest.get((links.branch[k], links.side[k]))
        c_level = float(np.interp(links.chainage[k], *prof)) if prof is not None else float(bed[cell])
        nodes.append(node)
        cells.append(cell)
        crests.append(max(c_level, float(bed[cell])))
        lengths.append(seg_len[k] * links.weight[k])
    return nodes, np.array(cells), np.array(crests), np.array(lengths)


def finish_coupling(raw, hpoint_node, mapping, bed) -> BankCoupling:
    """Attach h-point keys to network nodes and original cells to cleaned-mesh cells."""
    keys, cells, crests, lengths = raw
    by_reach: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for (r, c), i in hpoint_node.items():
        by_reach.setdefault(r, ([], []))
        by_reach[r][0].append(c)
        by_reach[r][1].append(i)
    by_reach = {r: (np.array(c), np.array(i)) for r, (c, i) in by_reach.items()}
    nodes = []
    for branch, ch in keys:
        chs, ids = by_reach[branch]
        nodes.append(int(ids[np.argmin(np.abs(chs - ch))]))
    new_cells = mapping[cells]
    crests = np.maximum(crests, bed[new_cells])
    return BankCoupling(np.array(nodes), new_cells, crests, lengths, coefficient=1.838 * WEIR_C_TO_COEF)
