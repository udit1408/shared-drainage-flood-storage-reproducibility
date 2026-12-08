"""Two CUDA passes for the cell-centred SWE shock-control stencil.

Reference twin: core.shock_sensor.cell_shear_weights. The first pass computes
the 1-hop minimum; the second gathers its two-hop minimum (3 hops in total).
No atomics, host transfers or global synchronizations are needed per stage.
"""
from functools import lru_cache
from typing import Any

_INITIAL = r"""
    T one = (T)1, zero = (T)0;
    T out = one;
    if (!has_active || active[i] > 0.5f) {
        T hi = max(h[i], zero), zi = bed[i];
        T ui = hi > md ? hu[i] / max(hi, md) : zero;
        T vi = hi > md ? hv[i] / max(hi, md) : zero;
        T fi = (ui*ui+vi*vi) / max(g*max(hi, md), (T)1.0e-12);
        for (int k = 0; k < 3; ++k) {
            int j = nb[3*i+k];
            if (has_active && !(active[j] > 0.5f)) continue;
            T hj = max(h[j], zero), zj = bed[j];
            T bst = max(zi, zj);
            T hl = max(hi+zi-bst, zero), hr = max(hj+zj-bst, zero);
            T depth = max(hl, hr);
            if (!(depth > md)) continue;
            T r = min(hl, hr) / max(depth, md), r2 = r*r;
            T uj = hj > md ? hu[j] / max(hj, md) : zero;
            T vj = hj > md ? hv[j] / max(hj, md) : zero;
            T fj = (uj*uj+vj*vj) / max(g*max(hj, md), (T)1.0e-12);
            T strength = min(one, max(fi, fj));
            out = min(out, one-strength*(one-r2*r2*r2));
        }
    }
    weight = out;
"""

_EXPAND = r"""
    T value = first[i];
    if (!has_active || active[i] > 0.5f) {
        for (int k = 0; k < 3; ++k) {
            int j = nb[3*i+k];
            if (has_active && !(active[j] > 0.5f)) continue;
            value = min(value, first[j]);
            for (int m = 0; m < 3; ++m) {
                int q = nb[3*j+m];
                if (has_active && !(active[q] > 0.5f)) continue;
                value = min(value, first[q]);
            }
        }
    }
    weight = value;
"""


@lru_cache(maxsize=1)
def _kernels():
    import cupy as cp
    first = cp.ElementwiseKernel(
        'raw int32 nb, raw T h, raw T hu, raw T hv, raw T bed, raw float32 active, int32 has_active, T md, T g',
        'T weight', _INITIAL, 'floodastra_shock_initial')
    expand = cp.ElementwiseKernel(
        'raw int32 nb, raw T first, raw float32 active, int32 has_active',
        'T weight', _EXPAND, 'floodastra_shock_expand')
    return first, expand


def weights(state: Any, topology: Any, neighbors: Any, min_depth_m: float, gravity_mps2: float):
    import cupy as cp
    import numpy as np
    first, expand = _kernels()
    dtype = state.h_m.dtype
    scalar = cp.dtype(dtype).type
    active = topology.active_mask
    if active is None:
        active = cp.zeros((1,), cp.float32)
    else:
        active = active.astype(cp.float32, copy=False)
    initial = first(neighbors, state.h_m, state.hu_m2ps, state.hv_m2ps,
        topology.bed_elevation_m.astype(dtype, copy=False), active,
        np.int32(topology.active_mask is not None), scalar(min_depth_m), scalar(gravity_mps2),
        size=topology.cell_count)
    return expand(neighbors, initial, active, np.int32(topology.active_mask is not None), size=topology.cell_count)
