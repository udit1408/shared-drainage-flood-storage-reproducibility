"""Run a Gurugram scenario (2D only) with FloodAstra+ and save maxima, hourly depths and the mass ledger.

    python case/run_case.py --scenario S3 [--release R1.3] [--backend mlx|cupy|numpy] [--hours 6] [--tag _E2-deepen0.50m]

Output: derived/floodastra_runs/gurugram_<scenario>_<release>[_<event>][<tag>][_<host>]/
(event omitted for the 107 mm / 3 h design event; host omitted on the Mac).
The 2D driver is case-side: R1.3's CoupledChannelSurface needs a 1D network, so this script calls
step_triangular_surface and SoilInfiltration directly (ADR-0008 consequence) and keeps its own ledger.
"""

from __future__ import annotations

import _engine  # noqa: F401

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceState,
    stable_triangular_timestep_s,
    step_triangular_surface,
    triangular_topology_to_backend,
)
from floodastra.outputs.accounting import EventMaxTracker
from floodastra.outputs.flux_ledger import FluxLedger

import gurugram_case as gc

RUNS = gc.DER / "floodastra_runs"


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
        tag = subprocess.run(["git", "-C", str(repo), "describe", "--tags", "--exact-match"], capture_output=True,
                             text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        stamp = repo / "ENGINE_COMMIT"                 # deployed from `git archive` (no .git): stamped at deploy
        commit, dirty, tag = (stamp.read_text().strip(), False, None) if stamp.exists() else ("unknown", True, None)
    return {"commit": commit, "dirty": dirty, "tag": tag, "path": str(repo),
            "version": getattr(floodastra, "__version__", "unknown")}


def host(x) -> np.ndarray:
    return x.get() if hasattr(x, "get") else np.array(x)


def flux_lines(case, xp):
    """E7-style lines between IRS receptor groups (output only)."""
    from floodastra.outputs.flux_lines import ControlSectionAccounting, ControlSections, FluxLine

    cls, topo = case.classes, case.topology_host
    wet, built, road = cls == 0, cls == 2, cls == 6
    nondes = np.isin(cls, [3, 4, 5])
    pond, park = cls == 7, cls == 8
    defs = [("builtup_to_wetland", built, wet), ("all_to_wetland", ~wet, wet), ("builtup_outflow", built, ~built),
            ("builtup_to_nondesignated", built, nondes), ("wetland_to_nondesignated", wet, nondes),
            ("all_to_nondesignated", ~nondes, nondes), ("all_to_ponds", ~pond, pond), ("all_to_parks", ~park, park),
            ("roads_outflow", road, ~road)]
    lines = [FluxLine.from_cells(n, topo, from_cells=f, to_cells=t) for n, f, t in defs]
    lines = [ln for ln in lines if ln.edges.size]
    return ControlSectionAccounting(ControlSections(lines=lines, snapshot_interval_s=900.0), xp,
                                    int(np.asarray(topo.edge_length_m).shape[0]))


ARM_SELECTION = json.loads((Path(__file__).resolve().parent / "arm_selection_gurugram_leg2.json").read_text())
ARM_P_SELECTION = json.loads((Path(__file__).resolve().parent / "arm_selection_gurugram_P.json").read_text())
PIT_FILL_C4 = json.loads((Path(__file__).resolve().parent / "pit_fill_c4.json").read_text())


def apply_pit_fill(case, a) -> None:
    """Case c4: fill the second-checked false terrain pits of pit_fill_c4.json to spill level (in place)."""
    if a.pit_fill != "c4":
        return
    import terrain_fill

    bed, filled, receipt = terrain_fill.fill(case.topology_host, PIT_FILL_C4["kept_seeds"])
    case.topology_host = replace(case.topology_host, bed_elevation_m=bed)
    case.changes["pit_fill"] = {"case": "c4", "seeds": PIT_FILL_C4["kept_seeds"], **receipt,
                                "rule": "depressions > 3 m below spill raised to spill level; real ponds and johads kept"}


def apply_storage_arm(case, a) -> None:
    """Arm P: lower the bed of the selected MCG ponds and parks (arm_selection_gurugram_P.json) as local storage (in place)."""
    if a.design_arm != "P":
        return
    bed = np.asarray(case.topology_host.bed_elevation_m).copy()
    info = {"arm": "P", "rule": "bed lowered on arm_selection_gurugram_P.json cells (ponds 2.0 m, parks 1.0 m); soil unchanged"}
    for name in ("ponds", "parks"):
        sel = ARM_P_SELECTION[name]
        cells = np.flatnonzero(np.isin(case.cell_orig, np.asarray(sel["orig_cells"], dtype=np.int64)))
        bed[cells] -= np.float32(sel["lower_m"])
        info[name] = {"cells": int(cells.size), "selected_orig_cells": len(sel["orig_cells"]), "lower_m": sel["lower_m"],
                      "area_m2": float(case.cell_area[cells].sum())}
    case.topology_host = replace(case.topology_host, bed_elevation_m=bed)
    case.changes["design_arm"] = info


def apply_design_arm(arr: dict, case, a) -> None:
    """Experiment arms on the drain arrays: double the width and the capacity cap of the selected links (in place)."""
    links = []
    if a.design_arm in ("A", "AB"):
        links += ARM_SELECTION["A_local_fix"]["links"]
    if a.design_arm in ("W", "AB"):
        links += ARM_SELECTION["W_receiver_fix"]["links"]
    if not links:
        return
    links = np.asarray(sorted(set(links)), dtype=np.int64)
    arr["link_rect_width_m"] = arr["link_rect_width_m"].copy()
    arr["link_capacity_m3ps"] = arr["link_capacity_m3ps"].copy()
    arr["link_rect_width_m"][links] *= 2
    arr["link_capacity_m3ps"][links] *= 2
    case.changes["design_arm"] = {"arm": a.design_arm, "links_widened": int(links.size),
                                  "rule": "width x2 and capacity cap x2 on arm_selection_gurugram_leg2.json links"}


def drain_network(case, a, storage, topo, xp):
    """Stage-1 storm + trunk drains from the production build, mapped to case cells (case/drain_tables.py)."""
    from floodastra.physics.drain_network import DrainNetwork, DrainNetworkSpec

    arr = dict(np.load(gc.DER / "drains/storm_trunk_network.npz"))
    prod = arr["production_node_index"]
    apply_design_arm(arr, case, a)
    outfall_head = {}                                         # production terminal node per main leg -> tailwater head
    for prod_node, head in DRAIN_OUTFALL_HEADS.items():
        k = np.flatnonzero(prod == prod_node)
        if k.size:
            outfall_head[int(k[0])] = head if a.outfall_head == "production" else float(arr["node_invert_m"][k[0]])
            arr["node_is_outfall"][k[0]] = True
    if a.receiver_stage != "production":                       # experiment receiver condition (benign free / adverse bank-full)
        node = int(ARM_SELECTION["receiver_leg"]["terminal_node"])
        k = int(np.flatnonzero(prod == node)[0])
        outfall_head[k] = float(arr["node_invert_m"][k] if a.receiver_stage == "free" else arr["node_rim_m"][k])
        case.changes["receiver_stage"] = {"terminal_node": node, "stage": a.receiver_stage, "head_m": outfall_head[k]}
    arr["node_storage_area_m2"] = np.maximum(arr["node_storage_area_m2"], a.node_area_floor)
    extra = []
    if gc.UNDERPASS_INLETS:                                    # selection on the stage-1 network as it is (A4)
        extra, rows = underpass_inlets(arr, case)
        case.changes["underpass_inlets"] = rows
    if case.legs is not None:                                  # A5: legs are 1D channels (case/leg_channels.py)
        extra = legs_from_drains(arr, case, extra, outfall_head)
    inlet_node = np.flatnonzero(~arr["node_is_outfall"])
    inlet_cell = arr["node_cell"][inlet_node]
    inlet_area = np.full(inlet_node.size, 0.15)               # engine default grating (production inlet rule)
    if gc.UNDERPASS_INLETS:
        if extra:
            en, ec = np.array([e[0] for e in extra]), np.array([e[1] for e in extra])
            inlet_node, inlet_cell = np.concatenate([inlet_node, en]), np.concatenate([inlet_cell, ec])
            inlet_area = np.concatenate([inlet_area, np.full(en.size, UNDERPASS_INLET_AREA_M2)])
    spec = DrainNetworkSpec.from_arrays(arr, outfall_head_m=outfall_head, inlet_node=inlet_node, inlet_cell=inlet_cell,
                                        inlet_orifice_area_m2=inlet_area)
    return DrainNetwork(spec, storage, topo.bed_elevation_m, xp)


def legs_from_drains(arr: dict, case, extra: list, outfall_head: dict) -> list:
    """A5: remove the trunk links and the storm links joining two trunk nodes (parallel duplicates of the leg path);
    trunk nodes become outfalls (head = channel level, set by LegRuntime); underpass inlets on trunk nodes become
    channel pairs. Returns the underpass inlets that stay on street drains."""
    import leg_channels as lc

    legs = case.legs
    is_tr = legs.trunk_node[: arr["node_x_m"].size] >= 0
    tr = arr["link_family"] == "trunk"
    par = ~tr & is_tr[arr["link_from"]] & is_tr[arr["link_to"]]
    keep = ~(tr | par)
    info = {"trunk_links_removed": int(tr.sum()), "parallel_storm_links_removed": int(par.sum()),
            "parallel_storm_links_km": float(arr["link_length_m"][par].sum() / 1e3),
            "street_links_into_legs": int((keep & (is_tr[arr["link_from"]] | is_tr[arr["link_to"]])).sum())}
    for k in [k for k in arr if k.startswith("link_")]:
        arr[k] = arr[k][keep]
    arr["node_is_outfall"] = arr["node_is_outfall"] | is_tr
    for k in [k for k in outfall_head if is_tr[k]]:            # leg terminals: tailwater now on the channel outlet
        del outfall_head[k]
    stay, up = [], []
    for j, cell in extra:
        (up if is_tr[j] else stay).append((j, cell))
    if up:
        bed = np.asarray(case.topology_host.bed_elevation_m)
        p = legs.pairs
        for j, cell in up:
            for key, v in (("node", legs.trunk_node[j]), ("cell", cell), ("crest", bed[cell]),
                           ("length", lc.UNDERPASS_PERIMETER_M), ("kind", lc.KIND["underpass"])):
                p[key] = np.append(p[key], v)
    info["underpass_inlets_to_legs"] = len(up)
    legs.info.update(info)
    case.changes["legs"].update(info)
    legs.trunk_outfall_mask = is_tr
    return stay


UNDERPASS_INLET_AREA_M2, UNDERPASS_INLET_MAX_M = 1.0, 150.0


def underpass_inlets(arr: dict, case) -> tuple[list, dict]:
    """A4: one inlet per burned underpass at its sag cell (gurugram_case.UNDERPASS_FP), orifice area 1.0 m2 (typical
    underpass grating set; weir perimeter = that of a circle of the area, coefficients as the other inlets), linked to
    the nearest non-outfall drain node if it is within 150 m and its invert lies below the sag bed; otherwise the
    underpass has no gravity outlet and is left unconnected (no pipe is invented)."""
    xy = np.column_stack([arr["node_x_m"], arr["node_y_m"]])
    ok = ~arr["node_is_outfall"]
    extra, table = [], []
    for f in gc.UNDERPASS_FP:
        c = case.centroids[f["sag_cell"]]
        d = np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1])
        d[~ok] = np.inf
        j = int(np.argmin(d))
        row = {"chain": f["chain"], "name": f["name"], "sag_cell": f["sag_cell"], "sag_bed_m": f["sag_bed_m"],
               "nearest_node": j, "distance_m": float(d[j]), "node_invert_m": float(arr["node_invert_m"][j])}
        if d[j] > UNDERPASS_INLET_MAX_M:
            row["connected"] = False; row["why"] = "nearest drain node > 150 m: no gravity outlet"
        elif arr["node_invert_m"][j] >= f["sag_bed_m"]:
            row["connected"] = False; row["why"] = "nearest drain node invert above the sag bed: no gravity outlet"
        else:
            row["connected"] = True
            extra.append((j, f["sag_cell"]))
        table.append(row)
    return extra, {"area_m2": UNDERPASS_INLET_AREA_M2, "connected": len(extra), "unconnected": len(table) - len(extra),
                   "rows": table}


# Main-leg terminal nodes (production node index) and tailwater heads (m), from the production report
# (outfall_head_margin_diagnostics): Leg 1 node 419, Leg 2 node 307, Leg 3 (Badshahpur) node 202, Leg 4 node 486.
DRAIN_OUTFALL_HEADS = {419: 208.978, 307: 208.853, 202: 207.003, 486: 220.458}


def run_folder(a) -> Path:
    name = f"gurugram_{a.scenario}_{a.release}"
    if a.event != "107mm3h":
        name += f"_{a.event}"
    name += a.tag
    if a.host:
        name += f"_{a.host}"
    return Path(a.out) / name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scenario_pos", nargs="?", choices=["B", "S2", "S3"], help="scenario (or --scenario)")
    p.add_argument("--scenario", choices=["B", "S2", "S3"], default=None)
    p.add_argument("--release", default="R1.3", help="engine release tag in the folder name (dev-<hash> before a release)")
    p.add_argument("--tag", default="", help="variant suffix, e.g. _E2-deepen0.50m")
    p.add_argument("--paper-policy", type=Path, required=True, help="Frozen mapped-soil configuration")
    p.add_argument("--host", default="", help="host suffix, e.g. dgx (Mac runs: none)")
    p.add_argument("--backend", default="mlx")
    p.add_argument("--event", default="107mm3h", choices=list(gc.EVENTS))
    p.add_argument("--hours", type=float, default=None, help="simulated hours (default: event length, 6 or 12)")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    p.add_argument("--wall-budget-s", type=float, default=0., help="Stop own run and save partial state at the availability limit")
    p.add_argument("--cfl", type=float, default=0.65)
    p.add_argument("--max-dt", type=float, default=5.0)
    p.add_argument("--order", type=int, default=2, choices=[1, 2])
    p.add_argument("--flux-lines", type=int, default=0, help="1 = flux lines between receptor groups")
    p.add_argument("--surface", default=gc.SURFACE, choices=["v73", "production"])
    p.add_argument("--outside-terrain", default=gc.OUTSIDE_TERRAIN, choices=["v73context", "fabdem"])
    p.add_argument("--wetland-depth", type=float, default=gc.WETLAND_DEPTH_M, help="S3: west-wetland deepening (m)")
    p.add_argument("--receiver-depth", type=float, default=gc.POND_DEPTH_M, help="S3: pond deepening (m)")
    p.add_argument("--park-depth", type=float, default=gc.PARK_DEPTH_M, help="S3: selected-park lowering (m)")
    p.add_argument("--receivers", default=",".join(gc.RECEIVERS), help="S3 receiver sub-classes: wetlands,ponds,parks")
    p.add_argument("--corridor-lower", type=float, default=gc.CORRIDOR_LOWER_M, help="S2/S3: corridor bed lowering (m)")
    p.add_argument("--no-leg4", action="store_true", help="exclude the provisional Leg 4 corridor")
    p.add_argument("--boundary", default=gc.BOUNDARY, choices=["perimeter_outflow", "closed", "production_holes"])
    p.add_argument("--infiltration", default=gc.INFILTRATION, choices=["production", "off"])
    p.add_argument("--external-inflow", type=int, default=1)
    p.add_argument("--rain-scale", type=float, default=1.0)
    p.add_argument("--manning-scale", type=float, default=1.0)
    p.add_argument("--snapshot-h", type=float, default=1.0, help="depth snapshot interval (h)")
    p.add_argument("--drains", default="off", choices=["off", "stage1"],
                   help="stage1 = storm + trunk drain network (derived/drains/storm_trunk_network.npz; engine >= feat/drain-network-coupling)")
    p.add_argument("--outfall-head", default="production", choices=["production", "free"],
                   help="leg outfall tailwater: production heads (DRAIN_OUTFALL_HEADS, backed up) or free (head = outfall invert)")
    p.add_argument("--node-area-floor", type=float, default=1.0, help="drains: minimum node plan area (m2), manhole size")
    p.add_argument("--design-arm", default="0", choices=["0", "A", "W", "AB", "P"],
                   help="experiment arm (arm_selection_gurugram_leg2.json): A = selected secondary drains, W = receiver-leg "
                        "outfall section, each width x2 and capacity cap x2; P = MCG ponds and parks in the A wards "
                        "lowered as storage (arm_selection_gurugram_P.json); 0 = none (default, unchanged case)")
    p.add_argument("--pit-fill", default="off", choices=["off", "c4"],
                   help="c4: fill the second-checked false terrain pits of pit_fill_c4.json to spill level (default off)")
    p.add_argument("--receiver-stage", default="production", choices=["production", "free", "bankfull"],
                   help="receiver-leg terminal tailwater: production (unchanged default), free (head = invert) or "
                        "bankfull (head = node rim) for the whole storm; other legs keep --outfall-head")
    p.add_argument("--underpass-depth", type=float, default=gc.UNDERPASS_DEPTH_M,
                   help="OSM vehicular underpasses burned into the 1 m DTM this deep below the surrounding road level (m); 0 = off")
    p.add_argument("--culverts", default=gc.CULVERTS, choices=["open_box", "all", "off"],
                   help="openings through roads at v73 road-drain crossings (open_box = open drains and boxes only)")
    p.add_argument("--road-lower", type=float, default=gc.ROAD_LOWER_M,
                   help="structural sensitivity: lower road-presence pixels of the 1 m DTM by this much (m)")
    p.add_argument("--burn", default=gc.BURN, choices=["v1", "v2", "v2b"],
                   help="burn layer version (v2 = v1 + pump-site underpasses; v2b = v2 + pit caps; PREREGISTRATION.md A4)")
    p.add_argument("--underpass-kerb", type=float, default=gc.UNDERPASS_KERB_M,
                   help="kerb height on burned-underpass side edges (edge barrier crest, m); 0 = off")
    p.add_argument("--underpass-inlets", type=int, default=int(gc.UNDERPASS_INLETS),
                   help="1 = drain inlet (1.0 m2) at each burned underpass sag cell, linked to the nearest drain node "
                        "(<= 150 m, invert below the sag bed); needs --drains stage1")
    p.add_argument("--pocket-fix", type=int, default=int(gc.POCKET_FIX),
                   help="1 = enclosed cell pockets get no rain (their rain goes to the nearest connected cell)")
    p.add_argument("--legs", default=gc.LEGS, choices=["drain", "channel"],
                   help="main legs as trunk drain links (drain) or 1D open channels with bank exchange (channel, A5); "
                        "channel needs --drains stage1")
    p.add_argument("--leg-inlet-spacing", type=float, default=gc.LEG_INLET_SPACING_M, help="channel: side inlet spacing per bank (m)")
    p.add_argument("--leg-inlet-length", type=float, default=gc.LEG_INLET_LENGTH_M, help="channel: side inlet opening length (m)")
    p.add_argument("--leg-wall", type=float, default=gc.LEG_WALL_M, help="channel: bank wall above the bank bed (m); 0 = open banks")
    p.add_argument("--first-order-step-m", type=float, default=0.0,
                   help="first-order fluxes on interior edges whose bed step exceeds this (m); 0 = off. "
                        "Removes the order-2 energy gain at large bed steps (case gurugram-R1.9-c3)")
    p.add_argument("--out", default=str(RUNS))
    a = p.parse_args()
    a.scenario = a.scenario or a.scenario_pos
    if a.scenario is None:
        p.error("scenario required")
    t_build = time.time()
    gc.EVENT, gc.RUN_HOURS = a.event, a.hours
    gc.SURFACE, gc.OUTSIDE_TERRAIN = a.surface, a.outside_terrain
    gc.WETLAND_DEPTH_M, gc.POND_DEPTH_M, gc.PARK_DEPTH_M = a.wetland_depth, a.receiver_depth, a.park_depth
    gc.RECEIVERS = tuple(r for r in a.receivers.split(",") if r)
    gc.CORRIDOR_LOWER_M, gc.INCLUDE_LEG4 = a.corridor_lower, not a.no_leg4
    gc.BOUNDARY, gc.INFILTRATION = a.boundary, a.infiltration
    gc.EXTERNAL_INFLOW = bool(a.external_inflow)
    gc.RAIN_SCALE, gc.MANNING_SCALE = a.rain_scale, a.manning_scale
    gc.UNDERPASS_DEPTH_M, gc.CULVERTS, gc.ROAD_LOWER_M = a.underpass_depth, a.culverts, a.road_lower
    gc.BURN = a.burn
    gc.UNDERPASS_KERB_M, gc.UNDERPASS_INLETS, gc.POCKET_FIX = a.underpass_kerb, bool(a.underpass_inlets), bool(a.pocket_fix)
    gc.LEGS, gc.LEG_INLET_SPACING_M, gc.LEG_INLET_LENGTH_M, gc.LEG_WALL_M = (a.legs, a.leg_inlet_spacing,
                                                                            a.leg_inlet_length, a.leg_wall)
    if a.legs == "channel" and a.drains == "off":
        p.error("--legs channel needs --drains stage1")
    gc.PAPER_EVENT_RUNON = True
    case = gc.build(a.scenario)

    import paper_runtime
    paper_receipt = paper_runtime.prepare(case,a.event,a.paper_policy,gc.run_hours(),a)
    apply_pit_fill(case, a)                                    # after prepare: the policy terrain check is on the baseline bed
    apply_storage_arm(case, a)

    backend = get_array_backend(BackendConfig(name=a.backend))
    xp = backend.xp
    host_topo = replace(case.topology_host, spatial_order=a.order)
    if a.first_order_step_m > 0:
        left, right = host_topo.edge_left_cell, host_topo.edge_right_cell
        bed = np.asarray(host_topo.bed_elevation_m, dtype=np.float64)
        step = np.abs(bed[left] - bed[np.maximum(right, 0)])
        first = (right >= 0) & (step > a.first_order_step_m)
        second = np.asarray(host_topo.edge_second_order).copy()
        changed = int(((second > 0.5) & first).sum())
        second[first] = 0.0
        host_topo = replace(host_topo, edge_second_order=second)
        case.changes["first_order_steps"] = {"threshold_m": a.first_order_step_m, "edges_over_threshold": int(first.sum()),
                                             "edges_switched_to_first_order": changed}
    topo = triangular_topology_to_backend(host_topo, backend)
    n = case.cell_area.size
    storage = topo.cell_area_m2 * topo.storage_porosity
    soil = None
    if case.infiltration is not None:
        from floodastra.physics.soil_infiltration import SoilInfiltration

        from floodastra.physics.soil_storage import StorageDrivenInfiltration
        prepared=case.paper_prepared_soil
        soil = StorageDrivenInfiltration(case.infiltration,storage,xp,prepared.field_capacity_m,prepared.drainage_rate_mps)
    drain = drain_network(case, a, storage, topo, xp) if a.drains != "off" else None
    legrt = None
    if case.legs is not None:
        import leg_channels as lc

        legrt = lc.LegRuntime(case.legs, topo, storage, case.forcing, xp, DRAIN_OUTFALL_HEADS, a.outfall_head)
        legrt.bind_drains(drain, case.legs.trunk_outfall_mask)
    acc = flux_lines(case, xp) if a.flux_lines else None
    probe_kw = {} if acc is None else {"probe_edges": acc.probe_edges}
    ext = None
    if case.ext_cells is not None:
        from floodastra.core.network_kernels import scatter_add_1d

        ucells, inv = np.unique(case.ext_cells, return_inverse=True)
        ext = (xp.array(ucells.astype(np.int32)), inv,
               xp.array((1.0 / case.cell_area[ucells]).astype(np.float32)), case.ext_times_s, case.ext_q)

        def ext_rate(t0, t1):
            q = _interp_rows(ext[3], ext[4], 0.5 * (t0 + t1))      # step-mean discharge (midpoint)
            qc = np.bincount(ext[1], weights=q, minlength=ucells.size)
            return scatter_add_1d(ext[0], xp.array(qc.astype(np.float32)) * ext[2], n), float(q.sum())

    surface = TriangularSurfaceState(h_m=xp.zeros((n,), dtype=xp.float32), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    tracker = EventMaxTracker(xp, n)
    build_s = time.time() - t_build
    out = run_folder(a)
    out.mkdir(parents=True, exist_ok=True)
    hours = gc.run_hours()
    t_end = hours * 3600.0
    rain_ts = case.forcing.rainfall_mps
    rain_area = float(np.dot(case.cell_area, case.forcing.rainfall_cell_factor))
    led = {"rain_m3": 0.0, "external_inflow_m3": 0.0}
    dev = FluxLedger(xp, ("solver_sources_m3", "boundary_net_m3", "infiltration_m3"))
    t, steps, dt, next_out = 0.0, 0, a.max_dt, a.snapshot_h * 3600.0
    snaps, snap_ledger = {}, {}
    is_mlx = xp.__name__ == "mlx.core"
    t0 = time.time()
    import signal
    requested_stop=[False]
    def request_stop(*_): requested_stop[0]=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    stop_reason=None
    while t < t_end - 1e-6 and not (a.max_steps and steps >= a.max_steps):
        if requested_stop[0] or (a.wall_budget_s and time.time()-t0>=a.wall_budget_s):
            stop_reason='STOPPED_BY_SIGNAL' if requested_stop[0] else 'WALL_BUDGET_EXHAUSTED'
            break
        if steps % 20 == 0:
            dt = min(stable_triangular_timestep_s(topo, surface, cfl=a.cfl) * 0.9, a.max_dt)
            if legrt is not None:
                legrt.update_drain_heads(drain)
        step = min(dt, t_end - t, next_out - t)
        if legrt is not None:                                     # bank exchange first (CoupledChannelSurface order)
            surface = legrt.exchange(surface, step)
        f = case.forcing.forcing(t, step, xp)
        led["rain_m3"] += rain_ts.integral(t, t + step) * rain_area
        if ext is not None:
            r_ext, qsum = ext_rate(t, t + step)
            f = replace(f, rainfall_rate_mps=f.rainfall_rate_mps + r_ext)
            led["external_inflow_m3"] += qsum * step
        surface, diag = step_triangular_surface(surface, topo, f, timestep_s=step, **probe_kw)
        dev.add("solver_sources_m3", diag.rainfall_input_m3)
        dev.add("boundary_net_m3", diag.boundary_net_flux_m3)
        if acc is not None:
            acc.add_line_volumes(diag.probe_edge_volume_m3)
        extra = ()
        if soil is not None:
            h, hu, hv, iv = soil.apply(surface.h_m, surface.hu_m2ps, surface.hv_m2ps, step, min_depth_m=f.min_depth_m)
            surface = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
            dev.add("infiltration_m3", iv)
            extra = soil.state_arrays()
        if drain is not None:                                     # drains sub-stepped inside the 2D step
            nsub = drain.substeps(step)
            h, hu, hv = surface.h_m, surface.hu_m2ps, surface.hv_m2ps
            for k in range(nsub):
                h, hu, hv, dv = drain.step(h, hu, hv, t + k * step / nsub, step / nsub)
                for key in ("capture_m3", "return_m3", "outfall_m3"):
                    dev.add("drain_" + key, dv[key])
            surface = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
            extra = extra + drain.device_arrays()
        if legrt is not None:                                     # street drains -> legs, then 1D sub-steps
            legrt.take_drain_outfall(drain)
            legrt.advance(step, rain_ts.integral(t, t + step) / step)
            extra = extra + legrt.device_arrays()
        if is_mlx:
            xp.eval(surface.h_m, surface.hu_m2ps, surface.hv_m2ps, *dev.state_arrays(),
                    *extra, *(() if acc is None else acc.device_arrays()))
        t += step
        steps += 1
        if steps % 100 == 0:
            progress = {"steps": steps, "simulated_s": t, "wall_s": time.time()-t0,
                        "dt_s": step, "physical_dtype": str(surface.h_m.dtype)}
            (out / "night_progress.json").write_text(json.dumps(progress)+"\n")
            print("NIGHT_PROGRESS " + json.dumps(progress), flush=True)
        tracker.update(surface.h_m, t)
        if acc is not None:
            acc.maybe_snapshot(t)
        if t >= next_out - 1e-6:
            k = int(round(t / 3600.0 / a.snapshot_h))
            snaps[k] = host(surface.h_m).astype(np.float32)
            snap_ledger[k] = {**led, **{kk: float(host(v)) for kk, v in dev.items()}}
            if legrt is not None:
                snap_ledger[k].update({kk: float(host(v)) for kk, v in legrt.led.items()})
                snap_ledger[k]["leg_storage_m3"] = legrt.storage_m3()
                snap_ledger[k]["leg_storage_by_leg_m3"] = legrt.storage_by_leg()
            print(f"t={t/3600:5.2f} h  steps={steps}  dt~{dt:.3f}s  wall={time.time()-t0:7.1f}s  "
                  f"rain={led['rain_m3']/1e6:.2f}  out={-snap_ledger[k]['boundary_net_m3']/1e6:.3f}  "
                  f"inf={snap_ledger[k]['infiltration_m3']/1e6:.3f} Mm3", flush=True)
            next_out += a.snapshot_h * 3600.0
    wall = time.time() - t0
    h = host(surface.h_m).astype(np.float64)
    stor = host(storage).astype(np.float64)
    volume = float(np.dot(h, stor))
    ledger = {**led, **{k: float(host(v)) for k, v in dev.items()}, "surface_volume_m3": volume}
    sources = ledger["rain_m3"] + ledger["external_inflow_m3"]
    drain_term = 0.0
    if drain is not None:                                       # drains hold or export what they captured
        ledger["drain_storage_m3"] = float(host(drain.storage_m3()))
        drain_term = ledger.get("drain_capture_m3", 0.0) - ledger.get("drain_return_m3", 0.0)
        ledger["drain_balance_m3"] = drain_term - ledger["drain_storage_m3"] - ledger.get("drain_outfall_m3", 0.0)
    leg_term = 0.0
    if legrt is not None:                                      # legs: 1D storage, exchange, rain on the footprint
        ledger.update({k: float(host(v)) for k, v in legrt.led.items()})
        ledger["leg_storage_m3"] = legrt.storage_m3()
        ledger["leg_outlet_m3"] = -ledger["leg_boundary_in_m3"]
        ledger["leg_balance_m3"] = ledger["leg_storage_m3"] - (ledger["leg_rain_m3"] + ledger["leg_from_drains_m3"]
                                                               - ledger["leg_exchange_1d_to_2d_m3"] + ledger["leg_boundary_in_m3"])
        leg_term = ledger["leg_exchange_1d_to_2d_m3"]
        sources += ledger["leg_rain_m3"]
        ledger["system_residual_m3"] = (volume + ledger["drain_storage_m3"] + ledger["leg_storage_m3"]
                                        - (ledger["solver_sources_m3"] + ledger["leg_rain_m3"] + ledger["boundary_net_m3"]
                                           - ledger["infiltration_m3"] - ledger["drain_outfall_m3"]
                                           + ledger["leg_from_drains_m3"] + ledger["leg_boundary_in_m3"]))
        ledger["system_residual_rel"] = ledger["system_residual_m3"] / max(sources, 1e-30)
    residual = volume - (ledger["solver_sources_m3"] + ledger["boundary_net_m3"] - ledger["infiltration_m3"] - drain_term
                         + leg_term)
    ledger["mass_residual_m3"] = residual
    ledger["mass_residual_rel"] = residual / max(sources, 1e-30)
    ledger["sources_host_minus_solver_rel"] = (sources - ledger["solver_sources_m3"]) / max(sources, 1e-30)
    inf_by_class = {}
    if soil is not None:
        ledger["soil_unrealised_demand_m3"] = float(host(soil._soil.unrealised_demand_m3()))
        ledger["soil_balance"] = soil.balance()
        ledger["deep_percolation_m3"] = float(host(soil.deep_percolation_m3))
        f_cum = host(soil.retained_m).astype(np.float64) * stor
        inf_by_class = {gc.CLASS_NAMES[c]: float(f_cum[case.classes == c].sum()) for c in gc.CLASS_NAMES}
    state_fields=dict(h=host(surface.h_m).astype(np.float32),hu=host(surface.hu_m2ps).astype(np.float32),
        hv=host(surface.hv_m2ps).astype(np.float32),t_s=np.float64(t),step=np.int64(steps),cell_ids=np.array('original'),
        max_depth=host(tracker.max_depth_m),time_of_max=host(tracker.time_of_max_s))
    if soil is not None:state_fields.update({f'soil_state_{i}':host(v) for i,v in enumerate(soil.state_arrays())})
    if drain is not None:state_fields.update({f'drain_state_{i}':host(v) for i,v in enumerate(drain.device_arrays())})
    state_fields.update({f'ledger_total_{k}':host(v) for k,v in dev.items()})
    state_fields.update({f'ledger_carry_{k}':host(v) for k,v in dev.carries.items()})
    np.savez_compressed(out/'final_state.npz',**state_fields)
    np.savez_compressed(out / "max_depth.npz", max_depth=host(tracker.max_depth_m), time_of_max=host(tracker.time_of_max_s))
    np.savez_compressed(out / "final_depth.npz", h=h.astype(np.float32))
    if snaps:
        np.savez_compressed(out / "snapshot_depth.npz", **{f"h{k:02d}": v for k, v in snaps.items()})
    if drain is not None:                                       # where the network overflows back to the surface
        np.savez_compressed(out / "drain_nodes.npz", node_overflow_m3=host(drain.node_overflow_m3).astype(np.float64),
                            outfall_volume_m3=host(drain.outfall_volume_m3).astype(np.float64),
                            outfall_nodes=np.asarray(drain.host.outfall_nodes),
                            node_volume_m3=host(drain.node_volume_m3).astype(np.float64))
    if legrt is not None:
        np.savez_compressed(out / "legs.npz", **legrt.outputs())
    np.save(out / "element_map.npy", case.element_map)
    np.save(out / "classes.npy", case.classes)
    np.save(out / "jurisdiction.npy", case.jurisdiction)
    np.save(out / "cell_area.npy", case.cell_area)
    summary = {"engine": engine_version(), "case_code": engine_version(gc.REPO), "scenario": a.scenario,
               "release": a.release, "event": a.event, "backend": a.backend, "hours": hours, "simulated_s": t,
               "drains": a.drains, "node_area_floor": a.node_area_floor, "outfall_head": a.outfall_head, "legs": a.legs,
               "steps": steps, "completed": t >= t_end - 1e-6, "status":stop_reason or ("COMPLETE" if t >= t_end-1e-6 else "DIAGNOSTIC_STEP_LIMIT"), "wall_budget_s":a.wall_budget_s, "build_s": round(build_s, 1), "wall_s": round(wall, 1),
               "ms_per_step": round(1e3 * wall / max(steps, 1), 3), "mean_dt_s": t / max(steps, 1),
               "cells": int(n), "order": a.order, "cfl": a.cfl, "max_dt": a.max_dt, "flux_lines": a.flux_lines,
               "options": gc.options(), "changes": case.changes, "case_meta": case.meta, "paper_preflight":paper_receipt, "ledger_m3": ledger,
               "snapshot_ledger_m3": snap_ledger, "retained_soil_water_by_class_m3": inf_by_class,
               "class_names": gc.CLASS_NAMES, "jurisdiction_names": gc.JURISDICTION}
    if legrt is not None:
        summary["leg_results"] = legrt.results()
    if acc is not None:
        def plain(v):
            return {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else np.asarray(v).tolist()
        (out / "control_sections.json").write_text(json.dumps({"lines": plain(acc.line_volumes()),
                                                               "series": plain(acc.series())}, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("scenario", "steps", "simulated_s", "wall_s", "ms_per_step", "mean_dt_s",
                                              "ledger_m3")}, indent=1, default=float))


def _interp_rows(times: np.ndarray, q: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation in time of every column of q (held at the ends)."""
    if t <= times[0]:
        return q[0]
    if t >= times[-1]:
        return q[-1]
    j = int(np.searchsorted(times, t)) - 1
    w = (t - times[j]) / (times[j + 1] - times[j])
    return (1.0 - w) * q[j] + w * q[j + 1]


if __name__ == "__main__":
    main()
