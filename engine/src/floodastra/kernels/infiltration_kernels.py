"""Fused soil-infiltration step (Metal via MLX, CUDA via CuPy), ADR-0012.

Reference twin: ``SoilInfiltration._apply_reference`` (``physics/soil_infiltration.py``,
array code, ADR-0008). One pass per cell replaces about 25 element-wise operations: the
Newton correction of t_p, the ponded increment, the limited loss, the compensated update
of F, the depth and momentum update, and per-threadgroup partial sums of the volume.

Parameters are read in one of three forms (``mode``):

  0  one row (every parameter scalar);
  1  a small table of distinct rows indexed by a uint8 code per cell (land-cover classes);
  2  one value per cell for each parameter (more than 256 distinct rows).

For modes 0 and 1 the per-row terms f_c dt and 1 - exp(-k dt) are evaluated on the host
in float64 each step. Float32 only. Disable with ``FLOODASTRA_METAL_FUSED=0`` /
``FLOODASTRA_CUDA_FUSED=0``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

THREADS = 256
TINY_RATE = 1.0e-30
ROW = 7      # fc, dfc, k, d, s_max, fc*dt, 1 - exp(-k dt)

# Shared per-cell body. Macros FA_EXP / FA_LOG / FA_MAX / FA_MIN select the platform maths.
_BODY = r"""
    float fc, dfc, kk, dd, smax, fcdt, decay;
    if (mode == 2) {
      fc = p_fc[c]; dfc = p_dfc[c]; kk = p_k[c]; dd = p_d[c]; smax = p_smax[c];
      fcdt = fc * dt;
      decay = -fa_expm1(-kk * dt);
    } else {
      int row = mode == 1 ? int(code[c]) * 7 : 0;
      fc = table[row]; dfc = table[row + 1]; kk = table[row + 2]; dd = table[row + 3];
      smax = table[row + 4]; fcdt = table[row + 5]; decay = table[row + 6];
    }
    float f_cum = cum_in[c], tp = tp_in[c], ro = ro_in[c], hh = h[c];
    float r = FA_EXP(-kk * tp);
    float rate = FA_MAX(fc + dfc * r, 1.0e-30f);
    tp = FA_MAX(tp + (f_cum - (fc * tp + dd * (1.f - r))) / rate, 0.f);
    r = FA_EXP(-kk * tp);
    float potential = fcdt + dd * r * decay;
    float room = FA_MAX(smax - f_cum, 0.f);
    loss = FA_MIN(FA_MIN(FA_MAX(hh, 0.f), potential), room);
    rate = FA_MAX(fc + dfc * r, 1.0e-30f);
    float tp_new = loss >= potential ? tp + dt : tp + loss / rate;
    float corrected = loss - ro;
    float f_new = f_cum + corrected;
    float ro_new = (f_new - f_cum) - corrected;
    float h_new = FA_MAX(hh - loss, 0.f);
    float scale = h_new > md ? h_new / FA_MAX(hh, md) : 0.f;
    bool changed = loss > 0.f;
    float qx = hu[c], qy = hv[c];
    h_out[c] = h_new;
    hu_out[c] = changed ? qx * scale : qx;
    hv_out[c] = changed ? qy * scale : qy;
    cum_out[c] = f_new;
    tp_out[c] = tp_new;
    ro_out[c] = ro_new;
    vol = loss * area[c];
"""

# Conservative variant: pending is capacity demand, not soil water. The original
# token stream stays available for frozen legacy comparisons.
_BODY_TRANSFER = _BODY.replace(
    '    rate = FA_MAX(fc + dfc * r, 1.0e-30f);\n    float tp_new',
    r"""    float eligible = FA_MIN(FA_MIN(potential + pending_in[c], FA_MAX(hh, 0.f)), room);
    float target = FA_MAX(eligible, 0.f);
    float h_pair = FA_MAX(hh - target, 0.f);
    loss = hh - h_pair;
    if (loss > room) {
      h_pair = FA_MIN(fa_next_up(h_pair), hh);
      loss = hh - h_pair;
    }
    pending_out[c] = h_pair > md && room > 0.f ? eligible - loss : 0.f;
    rate = FA_MAX(fc + dfc * r, 1.0e-30f);
    float tp_new""").replace('float h_new = FA_MAX(hh - loss, 0.f);', 'float h_new = h_pair;').replace('loss >= potential ? tp + dt', '(hh >= potential && room >= potential) ? tp + dt')

# expm1 by Kahan's method (accurate to a few ulp in float32 without a library expm1).
_METAL_HEADER = r"""
#define FA_EXP metal::precise::exp
#define FA_LOG metal::precise::log
#define FA_MAX metal::max
#define FA_MIN metal::min
inline float fa_expm1(float x) {
  float u = FA_EXP(x);
  if (u == 1.f) return x;
  float um1 = u - 1.f;
  if (um1 == -1.f) return -1.f;
  return um1 * x / FA_LOG(u);
}
"""

_METAL_SOURCE = r"""
  uint c = thread_position_in_grid.x;
  uint n = uint(ip[0]);
  int mode = ip[1];
  float dt = fp[0], md = fp[1];
  float loss = 0.f, vol = 0.f;
  if (c < n) {
""" + _BODY + r"""
  }
  threadgroup float buf[8];
  float s = simd_sum(vol);
  if (thread_index_in_simdgroup == 0) buf[simdgroup_index_in_threadgroup] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup_index_in_threadgroup == 0) {
    uint g = threadgroup_position_in_grid.x;
    uint here = metal::min(256u, n - g * 256u);
    uint nsg = (here + 31u) / 32u;
    float t = thread_index_in_simdgroup < nsg ? buf[thread_index_in_simdgroup] : 0.f;
    t = simd_sum(t);
    if (thread_index_in_simdgroup == 0) part[g] = t;
  }
"""

_CUDA_SOURCE = r"""
#define FA_EXP expf
#define FA_LOG logf
#define FA_MAX fmaxf
#define FA_MIN fminf
__device__ __forceinline__ float fa_expm1(float x) { return expm1f(x); }

extern "C" __global__ void soil_infiltration(
    const int n, const int mode, const float dt, const float md,
    const unsigned char* __restrict__ code, const float* __restrict__ table,
    const float* __restrict__ p_fc, const float* __restrict__ p_dfc, const float* __restrict__ p_k,
    const float* __restrict__ p_d, const float* __restrict__ p_smax,
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float* __restrict__ cum_in, const float* __restrict__ tp_in, const float* __restrict__ ro_in,
    const float* __restrict__ area,
    float* __restrict__ h_out, float* __restrict__ hu_out, float* __restrict__ hv_out,
    float* __restrict__ cum_out, float* __restrict__ tp_out, float* __restrict__ ro_out,
    float* __restrict__ part) {
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  float loss = 0.f, vol = 0.f;
  if (c < n) {
""" + _BODY + r"""
  }
  __shared__ float buf[8];
  for (int o = 16; o > 0; o >>= 1) vol += __shfl_down_sync(0xffffffff, vol, o);
  if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = vol;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? buf[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) part[blockIdx.x] = t;
  }
}
"""


def enabled(xp: Any) -> bool:
    if getattr(xp, "__floodastra_cupy_shim__", False):     # test-only mlx.core stand-in
        return False
    if xp.__name__ == "cupy":
        return os.environ.get("FLOODASTRA_CUDA_FUSED", "1") != "0"
    if xp.__name__ == "mlx.core":
        return os.environ.get("FLOODASTRA_METAL_FUSED", "1") != "0"
    return False


@lru_cache(maxsize=2)
def _metal_kernel(conservative: bool = False) -> Any:
    import mlx.core as mx

    inputs = ["code", "table", "p_fc", "p_dfc", "p_k", "p_d", "p_smax", "h", "hu", "hv",
              "cum_in", "tp_in", "ro_in", "area", "fp", "ip"]
    outputs = ["h_out", "hu_out", "hv_out", "cum_out", "tp_out", "ro_out", "part"]
    header, source = _METAL_HEADER, _METAL_SOURCE
    if conservative:
        inputs.append("pending_in"); outputs.append("pending_out")
        header = '#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n' + header
        header += '\ninline float fa_next_up(float x) { return as_type<float>(as_type<uint>(x) + 1u); }\n'
        source = source.replace(_BODY, _BODY_TRANSFER)
    return mx.fast.metal_kernel(
        name="floodastra_soil_infiltration" + ("_paired" if conservative else ""),
        input_names=inputs, output_names=outputs, header=header, source=source)


@lru_cache(maxsize=2)
def _cuda_module(conservative: bool = False) -> Any:
    import cupy as cp

    source=_CUDA_SOURCE; options=("-std=c++14",)
    if conservative:
        source=source.replace(_BODY,_BODY_TRANSFER)
        source=source.replace('    const float* __restrict__ area,',
            '    const float* __restrict__ pending_in, const float* __restrict__ area,')
        source=source.replace('    float* __restrict__ part) {',
            '    float* __restrict__ pending_out, float* __restrict__ part) {')
        source='__device__ __forceinline__ float fa_next_up(float x) { return __uint_as_float(__float_as_uint(x) + 1u); }\n'+source
        options+=("--fmad=false",)
    return cp.RawModule(code=source, options=options)


def apply(xp: Any, mode: int, code: Any, table: Any, per_cell: tuple[Any, ...], h: Any, hu: Any, hv: Any,
          cum: Any, tp: Any, ro: Any, area: Any, dt: float, min_depth_m: float, pending: Any = None) -> tuple[Any, ...]:
    """One fused step. Returns h, hu, hv, F, t_p, roundoff and the volume (device scalar).

    ``per_cell`` holds (f_c, f_0 - f_c, k, D, S_max) arrays for mode 2 and 1-element dummies
    otherwise; ``code`` is a uint8 array for mode 1 and a 1-element dummy otherwise.
    """
    conservative = pending is not None
    n = int(h.shape[0])
    blocks = (n + THREADS - 1) // THREADS
    if xp.__name__ == "cupy":
        import cupy as cp
        import numpy as np

        outs = [cp.empty((n,), cp.float32) for _ in range(7 if conservative else 6)]
        part = cp.empty((blocks,), cp.float32)
        _cuda_module(conservative).get_function("soil_infiltration")((blocks,), (THREADS,), (
            np.int32(n), np.int32(mode), np.float32(dt), np.float32(min_depth_m), code, table, *per_cell,
            h, hu, hv, cum, tp, ro, *((pending,) if conservative else ()), area, *outs, part))
        return (*outs, cp.sum(part, dtype=cp.float64) if conservative else cp.sum(part))
    import mlx.core as mx

    fp = mx.array([dt, min_depth_m], dtype=mx.float32)
    ip = mx.array([n, mode], dtype=mx.int32)
    outs = _metal_kernel(conservative)(
        inputs=[code, table, *per_cell, h, hu, hv, cum, tp, ro, area, fp, ip] + ([pending] if conservative else []),
        grid=(n, 1, 1), threadgroup=(THREADS, 1, 1),
        output_shapes=[(n,)] * 6 + [(blocks,)] + ([(n,)] if conservative else []), output_dtypes=[mx.float32] * (8 if conservative else 7))
    return (*outs[:6], *((outs[7],) if conservative else ()), mx.sum(outs[6]))
