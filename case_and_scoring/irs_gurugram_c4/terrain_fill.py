"""Case c4 terrain conditioning: imagery-confirmed false terrain pits filled to their spill level (lock amendment A3).

Same rule as FloodAstraExpress (dss/model/express_frozen_v15/express_terrain.py, fill_seeds): each cell's spill level F is
found by a priority-flood from the domain outlets over open interior edges; a depression is the connected set of cells more
than 3 m below spill that contains its seed cell, and every cell of it is raised to F. Real ponds and johads are not filled
(no Express storage boxes). The sites and the second check are in pit_fill_c4.json.
"""
from __future__ import annotations

import heapq

import numpy as np

OUTLET_CODES = (1, 4)            # BOUNDARY_TRANSMISSIVE, BOUNDARY_OUTFLOW
DEEP_M = 3.0


def spill_levels(bed, left, right, open_frac, boundary_code):
    """Priority-flood spill elevation per cell; cells with no path to an outlet keep their own bed."""
    n = bed.size
    interior = (right >= 0) & (open_frac > 0)
    a, b = left[interior], right[interior]
    order = np.argsort(np.r_[a, b], kind='stable')
    nbr = np.r_[b, a][order]
    start = np.searchsorted(np.r_[a, b][order], np.arange(n + 1))
    F = np.full(n, np.inf)
    seeds = np.unique(left[(right < 0) & np.isin(boundary_code, OUTLET_CODES)])
    heap = [(float(bed[c]), int(c)) for c in seeds]
    heapq.heapify(heap)
    for z, c in heap:
        F[c] = z
    while heap:
        z, c = heapq.heappop(heap)
        if z > F[c]:
            continue
        for d in nbr[start[c]:start[c + 1]]:
            zd = max(float(bed[d]), z)
            if zd < F[d]:
                F[d] = zd
                heapq.heappush(heap, (zd, int(d)))
    unreached = ~np.isfinite(F)
    F[unreached] = bed[unreached]
    return F, int(unreached.sum())


def depressions(topo, seeds):
    """Spill level and, per seed cell, the cells of its depression (> DEEP_M below spill)."""
    bed = np.asarray(topo.bed_elevation_m, np.float64)
    left, right = np.asarray(topo.edge_left_cell), np.asarray(topo.edge_right_cell)
    open_frac = np.ones(left.size) if topo.edge_open_fraction is None else np.asarray(topo.edge_open_fraction, np.float64)
    F, _ = spill_levels(bed, left, right, open_frac, np.asarray(topo.boundary_code))
    deep = (F - bed) > DEEP_M
    e = (right >= 0) & deep[left] & deep[np.maximum(right, 0)]
    adj = {}
    for x, y in zip(left[e].tolist(), right[e].tolist()):
        adj.setdefault(x, []).append(y); adj.setdefault(y, []).append(x)
    out = {}
    for seed in seeds:
        if not deep[seed]:
            raise ValueError(f'seed cell {seed} is not inside a deep depression; case numbering differs')
        comp, stack = {seed}, [seed]
        while stack:
            for d in adj.get(stack.pop(), []):
                if d not in comp:
                    comp.add(d); stack.append(d)
        out[int(seed)] = np.fromiter(sorted(comp), np.int64)
    return F, out


def fill(topo, seeds):
    """Bed with each seed's depression raised to its spill level, and a receipt."""
    bed = np.asarray(topo.bed_elevation_m, np.float64).copy()
    F, comps = depressions(topo, seeds)
    area = np.asarray(topo.cell_area_m2, np.float64)
    por = np.ones_like(area) if topo.storage_porosity is None else np.asarray(topo.storage_porosity, np.float64)
    filled, per = np.zeros(bed.size, bool), []
    for seed, cells in comps.items():
        per.append({'seed_cell': seed, 'cells': int(cells.size), 'max_raise_m': round(float((F - bed)[cells].max()), 2),
                    'storage_removed_m3': round(float(((F - bed)[cells] * area[cells] * por[cells]).sum()))})
        filled[cells] = True
    new = np.where(filled, F, bed).astype(np.asarray(topo.bed_elevation_m).dtype)
    receipt = {'filled_depressions': per, 'filled_cells': int(filled.sum()),
               'storage_removed_m3': int(sum(d['storage_removed_m3'] for d in per))}
    return new, filled, receipt
