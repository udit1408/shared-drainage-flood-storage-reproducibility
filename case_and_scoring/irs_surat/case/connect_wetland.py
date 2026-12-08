"""Experiment S4 (connected wetland): connect closed depressions on non-designated land to the deepened wetland.

Rule (fixed before any run; notes/s4_connected_wetland_2026-10-25.md):
  1. Element graph of the original MIKE mesh (elements sharing an edge); element bed = mean of its node z.
  2. Fill/spill by priority flood from three outlet types: deepened-wetland elements W (all three nodes lowered in
     the MIKE S3 mesh vs the baseline mesh), bank-coupled elements (seeded at their bank crest) and tide-boundary
     elements. Each element gets a fill level and the outlet its water reaches at the lowest spill.
  3. A depression = a connected set of elements with fill - bed > 0.01 m at one common fill level.
     Candidates: max depth >= MIN_DEPTH_M, storage >= MIN_VOLUME_M3, >= 50 % of its area on classes 3-5 and its
     lowest element on classes 3-5, nearest element within RADIUS_M of W. SPILL_RULE "all" keeps every such
     depression (water below the spill level cannot reach W whatever the spill outlet); "not_wetland" keeps
     only those whose spill outlet is not W.
  4. Channel: shortest path (centroid distance) on the element graph from the depression's lowest element to a W
     element whose (deepened) bed is at least MIN_DROP_M below the depression bottom, through allowed elements only
     (classes 0, 3-5; not bank-coupled, not on the tide boundary). Invert grades linearly from the depression bottom
     to that W element's bed; every node of a path element is lowered to min(z, invert), except nodes of
     bank-coupled or tide elements. Channel width = one mesh element (the mesh cannot carry a narrower cut;
     nominal 3 m volume reported alongside).
  5. Each channel is first planned alone; channels are then built in decreasing order of connected storage per m3
     dug, skipping any that would take the total excavated volume (mesh-represented, sum of element area x bed
     lowering, all elements) above CAP_M3.
"""

from __future__ import annotations

import heapq
import json
from pathlib import Path

import numpy as np

MIN_DEPTH_M = 0.10
MIN_VOLUME_M3 = 1000.0
RADIUS_M = 1500.0
MIN_DROP_M = 0.05
MAX_PATH_M = 3000.0
MAX_CUT_M = float("inf")     # no cut-depth limit (mechanism test); a 3 m limit is reported as a terrain-only check
CAP_M3 = 3.0e6
SPILL_RULE = "all"            # "all": every closed depression; "not_wetland": only those whose spill misses W
NOMINAL_WIDTH_M = 3.0
ALLOWED_CLASSES = (0, 3, 4, 5)
NONDES = (3, 4, 5)
DEBUG = False


def element_adjacency(nodes_xy, tris):
    from floodastra.core.triangular_backend import _orient_triangles_ccw
    from floodastra.mesh.edges import build_edges

    oriented, _ = _orient_triangles_ccw(nodes_xy, tris)
    left, right, *_ = build_edges(nodes_xy, oriented)
    inner = right >= 0
    a, b = np.concatenate([left[inner], right[inner]]), np.concatenate([right[inner], left[inner]])
    order = np.argsort(a, kind="stable")
    indptr = np.zeros(len(tris) + 1, dtype=np.int64)
    np.add.at(indptr, a + 1, 1)
    return np.cumsum(indptr), b[order]


def priority_flood(bed, indptr, nbr, seeds, seed_level, seed_label):
    n = len(bed)
    fill = np.full(n, np.nan)
    label = np.zeros(n, dtype=np.int8)
    seen = np.zeros(n, dtype=bool)
    bedl, ip, nb = bed.tolist(), indptr.tolist(), nbr.tolist()
    fl, lb, sn = fill.tolist(), label.tolist(), seen.tolist()
    heap = []
    for s, lv, la in zip(seeds.tolist(), seed_level.tolist(), seed_label.tolist()):
        if not sn[s]:
            sn[s], fl[s], lb[s] = True, lv, la
            heap.append((lv, s))
    heapq.heapify(heap)
    while heap:
        lv, i = heapq.heappop(heap)
        la = lb[i]
        for j in nb[ip[i]:ip[i + 1]]:
            if not sn[j]:
                sn[j] = True
                f = bedl[j] if bedl[j] > lv else lv
                fl[j], lb[j] = f, la
                heapq.heappush(heap, (f, j))
    return np.array(fl), np.array(lb, dtype=np.int8)


def depressions(bed, fill, seed_mask, indptr, nbr, area):
    dep = (fill - bed > 0.01) & ~seed_mask
    comp = np.full(len(bed), -1, dtype=np.int64)
    ip, nb = indptr.tolist(), nbr.tolist()
    fl = fill.tolist()
    depl = dep.tolist()
    k = 0
    for s in np.flatnonzero(dep).tolist():
        if comp[s] >= 0:
            continue
        comp[s] = k
        stack = [s]
        while stack:
            i = stack.pop()
            for j in nb[ip[i]:ip[i + 1]]:
                if depl[j] and comp[j] < 0 and abs(fl[j] - fl[i]) < 1e-9:
                    comp[j] = k
                    stack.append(j)
        k += 1
    return comp, k


def shortest_path(start, targets_ok, allowed, elen, indptr, nbr, max_len):
    """Dijkstra on the element graph (centroid distance) to the nearest element with targets_ok."""
    ip, nb = indptr, nbr
    dist = {start: 0.0}
    prev = {}
    heap = [(0.0, start)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist.get(i, np.inf):
            continue
        if targets_ok[i]:
            path = [i]
            while path[-1] != start:
                path.append(prev[path[-1]])
            return path[::-1], d
        if d > max_len:
            return None, d
        for q in range(ip[i], ip[i + 1]):
            j = nb[q]
            if not (allowed[j] or targets_ok[j]):
                continue
            nd = d + elen[q]
            if nd < dist.get(j, np.inf):
                dist[j], prev[j] = nd, i
                heapq.heappush(heap, (nd, j))
    return None, np.inf


def _cut(z, tris, path, inv, protect):
    """Lower every unprotected node of each path element (except the W end element) to min(z, invert)."""
    znew = z.copy()
    for e, iv in zip(path[:-1], inv[:-1]):
        nodes = tris[e][~protect[tris[e]]]
        znew[nodes] = np.minimum(znew[nodes], iv)
    return znew


def connect(nodes_xy, tris, node_z, w_nodes, classes, bank_cells, tide_cells, crest, cap_m3=CAP_M3, verbose=True):
    """Return (new node_z, report). node_z is the terrain the channels are cut into (S3 or a reduced deepening);
    w_nodes the S3 lowered nodes (bool per node); classes the IRS class per element; bank_cells/crest the
    bank-coupled elements and their crest levels; tide_cells the tide-boundary elements."""
    import shapely

    z = np.asarray(node_z, dtype=np.float64).copy()
    p = nodes_xy[tris]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    cent = p.mean(axis=1)
    indptr, nbr = element_adjacency(nodes_xy, tris)
    bed = z[tris].mean(axis=1)
    W = w_nodes[tris].all(axis=1)
    seeds = np.concatenate([np.flatnonzero(W), bank_cells, tide_cells])
    lvl = np.concatenate([bed[W], np.maximum(crest, bed[bank_cells]), bed[tide_cells]])
    lab = np.concatenate([np.full(W.sum(), 1), np.full(len(bank_cells), 2), np.full(len(tide_cells), 3)])
    seed_mask = np.zeros(len(tris), dtype=bool)
    seed_mask[seeds] = True
    fill, label = priority_flood(bed, indptr, nbr, seeds, lvl, lab)
    comp, ncomp = depressions(bed, fill, seed_mask, indptr, nbr, area)
    m = comp >= 0
    c = comp[m]
    depth = (fill - bed)[m]
    vol = np.bincount(c, weights=area[m] * depth, minlength=ncomp)
    dmax = np.zeros(ncomp)
    np.maximum.at(dmax, c, depth)
    ar = np.bincount(c, weights=area[m], minlength=ncomp)
    ar_nd = np.bincount(c, weights=area[m] * np.isin(classes[m], NONDES), minlength=ncomp)
    order = np.lexsort((bed[m], c))                       # lowest element per depression
    first = np.r_[True, c[order][1:] != c[order][:-1]]
    low = np.flatnonzero(m)[order[first]]
    outlet = label[low]
    tree = shapely.STRtree(shapely.points(cent[W]))
    _, dist_w = tree.query_nearest(shapely.points(cent[m]), return_distance=True, all_matches=False)
    dmin = np.full(ncomp, np.inf)
    np.minimum.at(dmin, c, dist_w)
    base = (dmax >= MIN_DEPTH_M) & (vol >= MIN_VOLUME_M3) & (ar_nd >= 0.5 * ar) & np.isin(classes[low], NONDES) \
        & (dmin <= RADIUS_M)
    cand = base & (outlet != 1) if SPILL_RULE == "not_wetland" else base
    census = {"depressions_all": int(ncomp),
              "near_nondesignated_ge_thresholds": int(base.sum()),
              "of_which_spill_to_wetland": int((base & (outlet == 1)).sum()),
              "of_which_spill_to_creek": int((base & (outlet == 2)).sum()),
              "of_which_spill_to_sea": int((base & (outlet == 3)).sum()),
              "candidates": int(cand.sum()),
              "candidate_storage_m3": float(vol[cand].sum()),
              "spill_to_wetland_storage_m3": float(vol[base & (outlet == 1)].sum())}
    if verbose:
        print(json.dumps(census, indent=1), flush=True)
    bank = np.zeros(len(tris), dtype=bool)
    bank[bank_cells] = True
    tide = np.zeros(len(tris), dtype=bool)
    tide[tide_cells] = True
    allowed = np.isin(classes, ALLOWED_CLASSES) & ~bank & ~tide & ~W
    protect = np.zeros(len(z), dtype=bool)                # nodes of bank-coupled / tide elements keep their level
    protect[tris[bank | tide].ravel()] = True
    ip, nb = indptr.tolist(), nbr.tolist()
    src = np.repeat(np.arange(len(tris)), np.diff(indptr))
    elen = np.hypot(*(cent[src] - cent[nbr]).T).tolist()
    allowed_l = allowed.tolist()
    total = 0.0
    built, skipped = [], {"no_lower_wetland_within_reach": 0, "cut_deeper_than_max": 0, "cap": 0}
    channel_cells = np.zeros(len(tris), dtype=bool)
    plans = []                                            # phase A: each channel alone on the input terrain
    bed_now = z[tris].mean(axis=1)
    for k in np.flatnonzero(cand):
        s = int(low[k])
        z_start = float(bed_now[s])
        targets_ok = (W & (bed_now < z_start - MIN_DROP_M)).tolist()
        path, L = shortest_path(s, targets_ok, allowed_l, elen, ip, nb, MAX_PATH_M)
        if path is None:
            skipped["no_lower_wetland_within_reach"] += 1
            if DEBUG:
                lowW = W & (bed_now < z_start - MIN_DROP_M)
                dd = np.hypot(*(cent[lowW] - cent[s]).T) if lowW.any() else np.array([np.inf])
                print(f"skip dep {k}: z_start {z_start:.2f} vol {vol[k]:.0f} out {outlet[k]} dW {dmin[k]:.0f} "
                      f"nearest lower-W straight {dd.min():.0f} m", flush=True)
            continue
        z_end = float(bed_now[path[-1]])
        sdist = np.r_[0.0, np.cumsum(np.hypot(*(np.diff(cent[path], axis=0).T)))]
        inv = z_start + (z_end - z_start) * sdist / max(sdist[-1], 1e-9)
        znew = _cut(z, tris, path, inv, protect)
        if (z - znew).max() > MAX_CUT_M:
            skipped["cut_deeper_than_max"] += 1
            continue
        dv = float((area * (z - znew)[tris].mean(axis=1)).sum())
        plans.append((vol[k] / max(dv, 1.0), k, path, inv, sdist, z_start, z_end, dv))
    plans.sort(key=lambda t: -t[0])                       # phase B: most storage per m3 dug first, up to the cap
    for eff, k, path, inv, sdist, z_start, z_end, dv0 in plans:
        znew = _cut(z, tris, path, inv, protect)
        dbed = (z - znew)[tris].mean(axis=1)
        dv = float((area * dbed).sum())
        if total + dv > cap_m3:
            skipped["cap"] += 1
            continue
        cut = (z - znew)[np.unique(tris[path[:-1]].ravel())]
        z, total = znew, total + dv
        channel_cells |= (dbed > 0.01) & ~W
        built.append({"depression": int(k), "storage_m3": float(vol[k]), "max_depth_m": float(dmax[k]),
                      "outlet": int(outlet[k]), "dist_to_wetland_m": float(dmin[k]), "path_m": float(sdist[-1]),
                      "z_start": z_start, "z_end": z_end, "mesh_volume_m3": dv, "standalone_volume_m3": dv0,
                      "storage_per_m3_dug": float(eff), "max_cut_m": float(cut.max()) if cut.size else 0.0,
                      "nominal_volume_m3": float(NOMINAL_WIDTH_M * np.trapezoid(
                          np.maximum(bed[path] - inv, 0.0), sdist))})
    # verification: refill on the cut terrain; a connected depression should no longer hold water
    bed2 = z[tris].mean(axis=1)
    fill2, label2 = priority_flood(bed2, indptr, nbr, seeds, np.concatenate(
        [bed2[W], np.maximum(crest, bed2[bank_cells]), bed2[tide_cells]]), lab)
    resid = []
    for b in built:
        cells = comp == b["depression"]
        resid.append(float((area[cells] * np.maximum(fill2[cells] - bed2[cells], 0)).sum()))
        b["residual_storage_m3"] = resid[-1]
        b["drains_to_wetland"] = bool((label2[cells] == 1).mean() > 0.5)
    report = {"rule": {"min_depth_m": MIN_DEPTH_M, "min_volume_m3": MIN_VOLUME_M3, "radius_m": RADIUS_M,
                       "min_drop_m": MIN_DROP_M, "max_path_m": MAX_PATH_M, "max_cut_m": MAX_CUT_M, "spill_rule": SPILL_RULE, "cap_m3": cap_m3,
                       "allowed_classes": list(ALLOWED_CLASSES), "nominal_width_m": NOMINAL_WIDTH_M},
              "census": census, "connected": len(built), "skipped": skipped,
              "excavated_mesh_volume_m3": total,
              "excavated_nominal_3m_volume_m3": float(sum(b["nominal_volume_m3"] for b in built)),
              "connected_storage_m3": float(sum(b["storage_m3"] for b in built)),
              "residual_storage_m3": float(sum(resid)),
              "drain_to_wetland_after": int(sum(b["drains_to_wetland"] for b in built)),
              "channel_elements": int(channel_cells.sum()),
              "channel_area_km2": float(area[channel_cells].sum() / 1e6),
              "channel_length_km": float(sum(b["path_m"] for b in built) / 1e3),
              "channels": built}
    if verbose:
        print(json.dumps({k: v for k, v in report.items() if k != "channels"}, indent=1), flush=True)
    return z, report, channel_cells


def main() -> None:
    """Build the S4 layer on the S3 terrain and solve the S4-eq deepening d: d * V1 + V_channels(d) = V1 (V1 = S3
    1 m deepening volume on the mesh). Writes derived/s4_connection_layer.json."""
    import argparse

    import surat_case as sc
    from floodastra.io.mike_mesh import read_mike_mesh

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(sc.LAB / "irs_surat/derived/s4_connection_layer.json"))
    a = ap.parse_args()
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    base = read_mike_mesh(sc.BDIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    p = mesh.nodes_xy[mesh.triangles]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    v1 = float((area * (base.node_z - mesh.node_z)[mesh.triangles].mean(axis=1)).sum())
    _, s4, ch4 = sc.connection_layer(mesh, mesh.node_z.copy())
    d, hist = 1.0 - s4["excavated_mesh_volume_m3"] / v1, []
    for _ in range(6):
        z = base.node_z + d * (mesh.node_z - base.node_z)
        _, eq, cheq = sc.connection_layer(mesh, z)
        hist.append({"d": d, "channel_m3": eq["excavated_mesh_volume_m3"], "total_m3": d * v1 + eq["excavated_mesh_volume_m3"]})
        d_new = 1.0 - eq["excavated_mesh_volume_m3"] / v1
        if abs(d_new - d) < 5e-4:
            break
        d = d_new
    d = round(d, 3)
    z = base.node_z + d * (mesh.node_z - base.node_z)
    _, eq, cheq = sc.connection_layer(mesh, z)
    res = {"s3_deepening_volume_per_m_m3": v1, "S4": s4, "S4eq": {"deepening_m": d, "iterations": hist,
           "total_m3": d * v1 + eq["excavated_mesh_volume_m3"], **eq},
           "channel_elements_union": int((ch4 | cheq).sum())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    np.save(Path(a.out).with_suffix(".channels_union.npy"), ch4 | cheq)
    print(json.dumps({k: res[k] for k in ("s3_deepening_volume_per_m_m3", "channel_elements_union")}
                     | {"S4eq_deepening_m": d, "S4eq_total_m3": res["S4eq"]["total_m3"]}, indent=1))


if __name__ == "__main__":
    main()
