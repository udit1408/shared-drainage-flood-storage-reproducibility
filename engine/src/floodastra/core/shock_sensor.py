"""Hydrostatic pressure sensor for the HLLC tangential antidiffusion.

The SWE pressure ratio cubed is the depth ratio to the sixth power. Modulate
it by min(1, max(Fr_L**2, Fr_R**2)), with Fr = |u|/sqrt(g*h). This preserves
slow channel shear while retaining full pressure control in a supercritical
bore. The critical value Fr=1 is physical. The sensor is rotation invariant
and uses the stationary bed frame. Take the
minimum over three triangular edge hops, then share one weight per flux edge.
Recompute from cell-centred states at each Euler stage (including both Heun
stages). Equal-stage water over a bed step is not a pressure shock here.
"""
from __future__ import annotations

from typing import Any
import numpy as np

_NEIGHBORS: dict[int, tuple[tuple[Any, ...], Any]] = {}


def cell_neighbors(topology: Any, xp: Any):
    """Cache a three-neighbor gather stencil; boundary slots refer to self."""
    keys = (topology.edge_left_cell, topology.edge_right_cell, topology.cell_edges)
    hit = _NEIGHBORS.get(id(topology.edge_left_cell))
    if hit is not None and all(a is b for a, b in zip(keys, hit[0], strict=True)):
        return hit[1]
    n = topology.cell_count
    if topology.cell_edges is not None:
        edges = topology.cell_edges
        own = xp.arange(n, dtype=xp.int32)[:, None]
        safe_edges = xp.maximum(edges, 0)
        left, right = topology.edge_left_cell[safe_edges], topology.edge_right_cell[safe_edges]
        other = xp.where(left == own, right, left)
        neighbors = xp.where((edges >= 0) & (other >= 0), other, own).astype(xp.int32)
    else:
        # Legacy/custom topologies can omit cell_edges (the CUDA two-pass path).
        # Construct this static connectivity once, never once per timestep.
        host = lambda x: x.get() if xp.__name__ == 'cupy' else np.asarray(x)
        left, right = host(topology.edge_left_cell), host(topology.edge_right_cell)
        inside = right >= 0
        owner = np.concatenate([left, right[inside]])
        other = np.concatenate([np.where(inside, right, left), left[inside]])
        neighbors = other[np.argsort(owner, kind='stable')].reshape(n, 3)
        neighbors = xp.array(neighbors, dtype=xp.int32)
    if len(_NEIGHBORS) > 8:
        _NEIGHBORS.clear()
    _NEIGHBORS[id(topology.edge_left_cell)] = (keys, neighbors)
    return neighbors


def cell_shear_weights(state: Any, topology: Any, min_depth_m: float, xp: Any, gravity_mps2: float = 9.80665):
    """Return bounded cell weights, with two dilations after the initial 1-hop minimum."""
    neighbors = cell_neighbors(topology, xp)
    if xp.__name__ == 'mlx.core' and not getattr(xp, '__floodastra_cupy_shim__', False):
        from floodastra.kernels import metal_shock
        if metal_shock.enabled() and metal_shock.supported(state, topology):
            return metal_shock.weights(state, topology, neighbors, min_depth_m, gravity_mps2)
    if xp.__name__ == 'cupy':
        from floodastra.kernels import cuda_hll, cuda_shock
        if (cuda_hll.enabled() and state.h_m.dtype in (xp.float32, xp.float64)
                and state.hu_m2ps.dtype == state.h_m.dtype
                and state.hv_m2ps.dtype == state.h_m.dtype):
            return cuda_shock.weights(state, topology, neighbors, min_depth_m, gravity_mps2)
    if topology.active_mask is not None:
        own = xp.arange(topology.cell_count, dtype=xp.int32)[:, None]
        active = topology.active_mask > 0.5
        neighbors = xp.where(active[:, None] & active[neighbors], neighbors, own)
    h = xp.maximum(state.h_m, 0.0)
    bed = topology.bed_elevation_m
    zstar = xp.maximum(bed[:, None], bed[neighbors])
    hl = xp.maximum(h[:, None] + bed[:, None] - zstar, 0.0)
    hr = xp.maximum(h[neighbors] + bed[neighbors] - zstar, 0.0)
    depth_max = xp.maximum(hl, hr)
    ratio = xp.minimum(hl, hr) / xp.maximum(depth_max, min_depth_m)
    ratio2 = ratio * ratio
    pressure_ratio_cubed = ratio2 * ratio2 * ratio2
    wet = h > min_depth_m
    u = xp.where(wet, state.hu_m2ps / xp.maximum(h, min_depth_m), 0.0)
    v = xp.where(wet, state.hv_m2ps / xp.maximum(h, min_depth_m), 0.0)
    fr2 = (u*u+v*v) / xp.maximum(gravity_mps2*xp.maximum(h, min_depth_m), 1e-12)
    strength = xp.minimum(1.0, xp.maximum(fr2[:, None], fr2[neighbors]))
    sensor = xp.where(depth_max > min_depth_m, 1.0-strength*(1.0-pressure_ratio_cubed), 1.0)
    weights = xp.min(sensor, axis=1)
    for _ in range(2):
        weights = xp.minimum(weights, xp.min(weights[neighbors], axis=1))
    return weights
