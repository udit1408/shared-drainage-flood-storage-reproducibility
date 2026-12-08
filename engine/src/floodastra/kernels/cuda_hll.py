"""Fused CUDA kernel for the HLL shallow-water normal flux (CuPy backend).

Reference twin: ``floodastra.core.equations.hll_shallow_water_normal_flux``.
The arithmetic follows the reference line by line, in float32 when the inputs
are float32, so results agree to rounding. Enabled by default on CuPy; set
``FLOODASTRA_CUDA_FUSED=0`` to fall back to the reference array code.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

_HLL_BODY = r"""
    const T zero = 0;
    T h_l = max(hl, zero);
    T h_r = max(hr, zero);
    bool wet_l = h_l > min_depth;
    bool wet_r = h_r > min_depth;
    T u_l = wet_l ? hul / max(h_l, min_depth) : zero;
    T v_l = wet_l ? hvl / max(h_l, min_depth) : zero;
    T u_r = wet_r ? hur / max(h_r, min_depth) : zero;
    T v_r = wet_r ? hvr / max(h_r, min_depth) : zero;
    T un_l = u_l * nx + v_l * ny;
    T un_r = u_r * nx + v_r * ny;
    T c_l = sqrt(g * h_l);
    T c_r = sqrt(g * h_r);
    T p_l = (T)0.5 * g * h_l * h_l;
    T p_r = (T)0.5 * g * h_r * h_r;
    T fh_l = h_l * un_l;
    T fhu_l = hul * un_l + p_l * nx;
    T fhv_l = hvl * un_l + p_l * ny;
    T fh_r = h_r * un_r;
    T fhu_r = hur * un_r + p_r * nx;
    T fhv_r = hvr * un_r + p_r * ny;
    T s_l = min(un_l - c_l, un_r - c_r);
    T s_r = max(un_l + c_l, un_r + c_r);
    T diff = s_r - s_l;
    T denom = fabs(diff) > (T)1.0e-12 ? diff : (T)1.0;
    T hll_h = (s_r * fh_l - s_l * fh_r + s_l * s_r * (h_r - h_l)) / denom;
    T hll_hu = (s_r * fhu_l - s_l * fhu_r + s_l * s_r * (hur - hul)) / denom;
    T hll_hv = (s_r * fhv_l - s_l * fhv_r + s_l * s_r * (hvr - hvl)) / denom;
    T sden = h_r * (un_r - s_r) - h_l * (un_l - s_l);
    bool sok = fabs(sden) > (T)1.0e-12;
    T s_star = sok ? (s_l * h_r * (un_r - s_r) - s_r * h_l * (un_l - s_l)) / sden : zero;
    T ut_l = -u_l * ny + v_l * nx;
    T ut_r = -u_r * ny + v_r * nx;
    T d_t = (ut_l != zero || ut_r != zero) ? hll_h * (s_star >= zero ? ut_l : ut_r) - (-hll_hu * ny + hll_hv * nx) : zero;
    d_t = d_t * shear_blend;
    T hllc_hu = hll_hu - d_t * ny;
    T hllc_hv = hll_hv + d_t * nx;
    T out_h = s_l >= zero ? fh_l : (s_r <= zero ? fh_r : hll_h);
    T out_hu = s_l >= zero ? fhu_l : (s_r <= zero ? fhu_r : hllc_hu);
    T out_hv = s_l >= zero ? fhv_l : (s_r <= zero ? fhv_r : hllc_hv);
    bool dry = !(wet_l || wet_r);
    flux_h = dry ? zero : out_h;
    flux_hu = dry ? zero : out_hu;
    flux_hv = dry ? zero : out_hv;
"""


def enabled() -> bool:
    return os.environ.get("FLOODASTRA_CUDA_FUSED", "1") != "0"


@lru_cache(maxsize=1)
def _kernel() -> Any:
    import cupy as cp

    return cp.ElementwiseKernel(
        "T hl, T hul, T hvl, T hr, T hur, T hvr, T nx, T ny, T g, T min_depth, T shear_blend",
        "T flux_h, T flux_hu, T flux_hv",
        _HLL_BODY,
        "floodastra_hll_flux",
    )


def hll_flux(
    h_left: Any,
    hu_left: Any,
    hv_left: Any,
    h_right: Any,
    hu_right: Any,
    hv_right: Any,
    normal_x: Any,
    normal_y: Any,
    gravity_mps2: float,
    min_depth_m: float,
    shear_blend: Any = 1.0,
) -> tuple[Any, Any, Any]:
    import cupy as cp

    dtype = cp.result_type(h_left, hu_left, hv_left, h_right, hu_right, hv_right)
    if dtype not in (cp.float32, cp.float64):
        dtype = cp.float64
    args = [cp.asarray(a, dtype=dtype) for a in
            (h_left, hu_left, hv_left, h_right, hu_right, hv_right, normal_x, normal_y)]
    scalar = cp.dtype(dtype).type
    return _kernel()(*args, scalar(gravity_mps2), scalar(min_depth_m), cp.asarray(shear_blend, dtype=dtype))
