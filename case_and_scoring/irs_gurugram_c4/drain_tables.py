"""Stage-1 drain network for the Gurugram case: storm + trunk (+ unclassified) links from the production model,
mapped onto the FloodAstra+ case cells. Sewer links are excluded (stage 1).

    python case/drain_tables.py

Source: inputs/production/gpu_triangular_alpha_outputs.npz (production v2_final_107mm build: node/link tables,
inverts, rims, storage, surface cell per node) and its report (inlet rule, outfall tailwater).
Writes derived/drains/storm_trunk_network.npz and derived/drains/storm_trunk_network.json (summary).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PROD = ROOT / "inputs/production"
OUT = ROOT / "derived/drains"
STAGE1_FAMILIES = ("storm", "trunk", "unknown")


def main() -> None:
    z = np.load(PROD / "gpu_triangular_alpha_outputs.npz")
    rep = json.loads((PROD / "gurugram_triangular_alpha_report.json").read_text())["backend_run"]
    fam = z["drainage_link_family"].astype(str)
    keep = np.isin(fam, STAGE1_FAMILIES)
    frm, to = z["drainage_link_from_node_index"][keep], z["drainage_link_to_node_index"][keep]
    nodes_used = np.unique(np.concatenate([frm, to]))
    renum = np.full(z["drainage_node_x_m"].shape[0], -1, np.int64)
    renum[nodes_used] = np.arange(nodes_used.size)

    # production surface cell (original triangle index) -> case cell; cells outside the case get the nearest case cell
    run = sorted((ROOT / "derived/floodastra_runs").glob("gurugram_B_R1.3_*"))[0]
    em = np.load(run / "element_map.npy")
    cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"]
    case_cent = cent[np.flatnonzero(em >= 0)]
    tri = z["drainage_node_surface_cell_index"][nodes_used].astype(np.int64)
    cell = np.where(tri >= 0, em[np.clip(tri, 0, None)], -1)
    xy = np.column_stack([z["drainage_node_x_m"][nodes_used], z["drainage_node_y_m"][nodes_used]]).astype(np.float64)
    miss = cell < 0
    if miss.any():
        _, nearest = cKDTree(case_cent).query(xy[miss])
        cell[miss] = nearest
    snap_m = np.linalg.norm(case_cent[cell] - xy, axis=1)

    outfall = z["outfall_discharge_by_node_m3"][nodes_used] > 0.0
    heads = {d["outfall_id"]: d["tailwater_head_m"] for d in rep["outfall_head_margin_diagnostics"]["by_leg"].values()}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "storm_trunk_network.npz",
        node_x_m=xy[:, 0], node_y_m=xy[:, 1], node_cell=cell.astype(np.int64),
        node_invert_m=z["drainage_node_invert_elevation_m"][nodes_used], node_rim_m=z["drainage_node_rim_elevation_m"][nodes_used],
        node_storage_area_m2=z["drainage_node_storage_area_m2"][nodes_used],
        node_is_outfall=outfall, production_node_index=nodes_used,
        link_from=renum[frm], link_to=renum[to], link_family=fam[keep],
        link_length_m=z["drainage_link_length_m"][keep], link_manning_n=z["drainage_link_manning_n"][keep],
        link_geometry_code=z["drainage_link_geometry_code"][keep],   # 1 circular pressurised, 2 open rectangular
        link_diameter_m=z["drainage_link_diameter_m"][keep], link_rect_width_m=z["drainage_link_rect_width_m"][keep],
        link_rect_height_m=z["drainage_link_rect_height_m"][keep], link_invert_m=z["drainage_link_invert_elevation_m"][keep],
        link_capacity_m3ps=z["drainage_link_capacity_m3ps"][keep])
    summary = {
        "source": "production v2_final_107mm build (inputs/production/gpu_triangular_alpha_outputs.npz)",
        "families": {f: int((fam[keep] == f).sum()) for f in STAGE1_FAMILIES}, "links": int(keep.sum()),
        "nodes": int(nodes_used.size), "outfall_nodes": int(outfall.sum()),
        "nodes_snapped_to_nearest_case_cell": int(miss.sum()), "snap_distance_p95_m": float(np.percentile(snap_m, 95)),
        "inlet_rule": {"rule": rep["inlet_capture_rule"], "orifice_area_m2": rep["inlet_orifice_area_m2"],
                       "weir_coefficient": rep["inlet_weir_coefficient"]},
        "main_leg_tailwater_head_m": heads,
        "excluded": "sewer links (stage 1)",
    }
    (OUT / "storm_trunk_network.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
