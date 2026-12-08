"""Fused GPU kernels for the 1D-2D bank exchange (CUDA via CuPy, Metal via MLX).

Reference twin: ``CoupledChannelSurface.exchange_volumes`` (array code). Two passes:

  A (per pair): weir discharge (free + Villemonte submergence), volume q*dt,
     anti-overshoot cap (level-equalisation volume; optionally also the donor's volume above
     the crest) as a clip (explicit) or as the
     semi-implicit form q*dt / (1 + |q*dt|/cap) (implicit), donor requests (atomics);
  B (per pair): donor scaling, signed exchange volume per pair.

Inputs per pair are gathered from per-node / per-cell arrays inside the kernel.
Disable with FLOODASTRA_CUDA_FUSED=0 / FLOODASTRA_METAL_FUSED=0.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

_SQRT_2G = math.sqrt(2.0 * 9.80665)

_CUDA = r"""
extern "C" __global__ void exch_a(const int n, const int* __restrict__ node, const int* __restrict__ cell,
    const float* __restrict__ crest, const float* __restrict__ length, const float coef_sqrt2g,
    const float* __restrict__ level1d, const float* __restrict__ h2, const float* __restrict__ bed,
    const float* __restrict__ a1, const float* __restrict__ a2, const float dt, const int implicit,
    float* __restrict__ vol, float* __restrict__ out1, float* __restrict__ out2) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  int i = node[p], c = cell[p];
  float l1 = level1d[i], l2 = h2[c] + bed[c];
  float hi = fmaxf(l1, l2), lo = fminf(l1, l2);
  float hu = fmaxf(hi - crest[p], 0.f), hd = fmaxf(lo - crest[p], 0.f);
  float ratio = hu > 0.f ? hd / fmaxf(hu, 1e-12f) : 0.f;
  float sub = powf(fmaxf(1.f - powf(ratio, 1.5f), 0.f), 0.385f);
  float q = coef_sqrt2g * length[p] * powf(hu, 1.5f) * sub;
  q = l1 >= l2 ? q : -q;
  float v = q * dt;
  float A1 = a1[p], A2 = a2[p];
  float cap = fabsf(l1 - l2) * A1 * A2 / (A1 + A2);
  float Ad = l1 >= l2 ? A1 : A2;
  if (implicit & 2) cap = fminf(cap, hu * Ad);   // donor cannot drain below the crest
  float vraw = v;
  if (implicit & 1) v = cap > 0.f ? v / (1.f + fabsf(v) / cap) : 0.f;
  else v = fminf(fmaxf(v, -cap), cap);
  if ((implicit & 2) && lo <= crest[p] && hu > 0.f) {   // free overfall: exact head drainage over dt
    float hv = fmaxf(hu * Ad, 1e-30f), r = fabsf(vraw) / hv, t = 1.f + 0.5f * r;
    v = (vraw >= 0.f ? 1.f : -1.f) * fminf(hv * (1.f - 1.f / (t * t)), cap);   // never above the equalisation cap
  }
  vol[p] = v;
  if (v > 0.f) atomicAdd(&out1[i], v);
  else if (v < 0.f) atomicAdd(&out2[c], -v);
}

extern "C" __global__ void exch_b(const int n, const int* __restrict__ node, const int* __restrict__ cell,
    const float* __restrict__ avail1, const float* __restrict__ avail2,
    const float* __restrict__ out1, const float* __restrict__ out2, float* __restrict__ vol) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  float v = vol[p];
  if (v >= 0.f) { int i = node[p]; v *= fminf(1.f, avail1[i] / fmaxf(out1[i], 1e-12f)); }
  else { int c = cell[p]; v *= fminf(1.f, avail2[c] / fmaxf(out2[c], 1e-12f)); }
  vol[p] = v;
}
"""

_METAL_A = r"""
  uint p = thread_position_in_grid.x;
  if (p >= uint(ip[0])) return;
  float coef = fp[0], dt = fp[1];
  int implicit = ip[1];
  int i = node[p], c = cell[p];
  float l1 = level1d[i], l2 = h2[c] + bed[c];
  float hi = metal::max(l1, l2), lo = metal::min(l1, l2);
  float hu = metal::max(hi - crest[p], 0.f), hd = metal::max(lo - crest[p], 0.f);
  float ratio = hu > 0.f ? hd / metal::max(hu, 1e-12f) : 0.f;
  float sub = metal::pow(metal::max(1.f - metal::pow(ratio, 1.5f), 0.f), 0.385f);
  float q = coef * length[p] * metal::pow(hu, 1.5f) * sub;
  q = l1 >= l2 ? q : -q;
  float v = q * dt;
  float A1 = a1[p], A2 = a2[p];
  float cap = metal::abs(l1 - l2) * A1 * A2 / (A1 + A2);
  float Ad = l1 >= l2 ? A1 : A2;
  if (implicit & 2) cap = metal::min(cap, hu * Ad);   // donor cannot drain below the crest
  float vraw = v;
  if (implicit & 1) v = cap > 0.f ? v / (1.f + metal::abs(v) / cap) : 0.f;
  else v = metal::min(metal::max(v, -cap), cap);
  if ((implicit & 2) && lo <= crest[p] && hu > 0.f) {   // free overfall: exact head drainage over dt
    float hv = metal::max(hu * Ad, 1e-30f), r = metal::abs(vraw) / hv, t = 1.f + 0.5f * r;
    v = (vraw >= 0.f ? 1.f : -1.f) * metal::min(hv * (1.f - 1.f / (t * t)), cap);   // never above the equalisation cap
  }
  atomic_store_explicit(&vol[p], v, memory_order_relaxed);
  if (v > 0.f) atomic_fetch_add_explicit(&out1[i], v, memory_order_relaxed);
  else if (v < 0.f) atomic_fetch_add_explicit(&out2[c], -v, memory_order_relaxed);
"""

_METAL_B = r"""
  uint p = thread_position_in_grid.x;
  if (p >= uint(ip[0])) return;
  float v = vol[p];
  if (v >= 0.f) { int i = node[p]; v *= metal::min(1.f, avail1[i] / metal::max(out1[i], 1e-12f)); }
  else { int c = cell[p]; v *= metal::min(1.f, avail2[c] / metal::max(out2[c], 1e-12f)); }
  vol_out[p] = v;
"""


def enabled(xp: Any) -> bool:
    if xp.__name__ == "cupy":
        return os.environ.get("FLOODASTRA_CUDA_FUSED", "1") != "0"
    if xp.__name__ == "mlx.core":
        return os.environ.get("FLOODASTRA_METAL_FUSED", "1") != "0"
    return False


@lru_cache(maxsize=1)
def _cuda_module() -> Any:
    import cupy as cp

    return cp.RawModule(code=_CUDA, options=("-std=c++14",))


@lru_cache(maxsize=1)
def _metal_kernels() -> tuple[Any, Any]:
    import mlx.core as mx

    a = mx.fast.metal_kernel(name="floodastra_exch_a",
                             input_names=["node", "cell", "crest", "length", "level1d", "h2", "bed", "a1", "a2", "fp", "ip"],
                             output_names=["vol", "out1", "out2"], source=_METAL_A, atomic_outputs=True)
    b = mx.fast.metal_kernel(name="floodastra_exch_b",
                             input_names=["node", "cell", "avail1", "avail2", "out1", "out2", "vol", "ip"],
                             output_names=["vol_out"], source=_METAL_B)
    return a, b


def exchange(xp: Any, node: Any, cell: Any, crest: Any, length: Any, coefficient: float, level1d: Any, h2: Any,
             bed: Any, a1: Any, a2: Any, avail1: Any, avail2: Any, dt: float, n_nodes: int, n_cells: int,
             implicit: bool = False, crest_cap: bool = False) -> Any:
    """Per-pair limited exchange volumes (positive = channel -> floodplain).

    ``crest_cap``: the cap is also the donor's volume above the bank crest (ADR-0014 decision 8)."""
    n = int(node.shape[0])
    flags = int(bool(implicit)) | (2 if crest_cap else 0)
    coef = float(coefficient) * _SQRT_2G
    if xp.__name__ == "cupy":
        import cupy as cp
        import numpy as np

        mod = _cuda_module()
        vol = cp.empty((n,), cp.float32)
        out1 = cp.zeros((n_nodes,), cp.float32)
        out2 = cp.zeros((n_cells,), cp.float32)
        grid = ((n + 255) // 256,)
        mod.get_function("exch_a")(grid, (256,), (np.int32(n), node, cell, crest, length, np.float32(coef),
                                                  level1d, h2, bed, a1, a2, np.float32(dt), np.int32(flags),
                                                  vol, out1, out2))
        mod.get_function("exch_b")(grid, (256,), (np.int32(n), node, cell, avail1, avail2, out1, out2, vol))
        return vol
    import mlx.core as mx

    ka, kb = _metal_kernels()
    fp = mx.array([coef, dt], dtype=mx.float32)
    ip = mx.array([n, flags], dtype=mx.int32)
    vol, out1, out2 = ka(inputs=[node, cell, crest, length, level1d, h2, bed, a1, a2, fp, ip],
                         grid=(n, 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(n,), (n_nodes,), (n_cells,)], output_dtypes=[mx.float32] * 3, init_value=0)
    (vol_out,) = kb(inputs=[node, cell, avail1, avail2, out1, out2, vol, ip], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(n,)], output_dtypes=[mx.float32])
    return vol_out
