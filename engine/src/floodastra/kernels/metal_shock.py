"""Native Metal passes for the unchanged R1.8 hydrostatic shock sensor (MLX backend).

Same arithmetic, in the same order, as ``floodastra.core.shock_sensor.cell_shear_weights``:
pass 1 takes the 1-hop minimum of the pressure/Froude sensor, pass 2 the exact two-hop minimum
(equal to two dilations, min being associative). Inactive cells and inactive neighbours behave
as the reference's "replace by own" rule (a self pair gives sensor 1).

Floating-point contract: the reference runs as separate MLX array kernels, each rounding its own
result. An earlier draft that wrote 1 - s*(1 - r^6) as one expression differed by up to 15 ULP
(FMA contraction under cancellation). Here every product and difference is a named, separately
rounded value and FP contraction is off, so each operation matches one reference array op; the
standard divide already matches (measured bitwise, 0 ULP, on all parity fixtures). Selected by ``_MATH``; parity is checked in
tests/parity/test_metal_shock_parity.py.

Initial draft of the two passes and the stride-9 pack by Codex (perf/mlx-r181-gurugram); precision
contract, caching and tests by Claude.

NaN note: metal::max/min return the non-NaN operand, whereas MLX array max/min propagate NaN. On a
state that already contains NaN the native weight can be finite where the reference is NaN; the
surface state itself is still NaN, so the run fails either way. Bitwise parity holds for finite states.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

# "safe": FP contraction off (clang pragma), standard divide; bitwise with the MLX reference on the parity fixtures.
# "fast": Metal defaults (diagnostic only).
_MATH = os.environ.get("FLOODASTRA_METAL_SHOCK_MATH", "safe")
_MATH_MODES = ("safe", "fast")
if _MATH not in _MATH_MODES:
    raise ValueError(f"FLOODASTRA_METAL_SHOCK_MATH must be one of {_MATH_MODES}, got {_MATH!r}")

_HEADER_SAFE = r"""
#pragma clang fp contract(off)
inline float fa_div(float a, float b) { return a / b; }
"""
_HEADER_FAST = r"""
inline float fa_div(float a, float b) { return a / b; }
"""

_INITIAL = r"""
  uint i = thread_position_in_grid.x;
  if (i >= uint(ip[0])) return;
  bool has_active = ip[1] != 0;
  float md = fp[0], g = fp[1], value = 1.f;
  if (!has_active || active[i] > .5f) {
    float hi = metal::max(h[i], 0.f), zi = bed[i];
    bool wi = hi > md;
    float di = metal::max(hi, md);
    float ui = wi ? fa_div(hu[i], di) : 0.f;
    float vi = wi ? fa_div(hv[i], di) : 0.f;
    float uu = ui * ui, vv = vi * vi;
    float gi = g * di;
    float fi = fa_div(uu + vv, metal::max(gi, 1.e-12f));
    for (int k = 0; k < 3; ++k) {
      int j = nb[3 * i + k];
      if (has_active && !(active[j] > .5f)) continue;      // reference: neighbour -> own -> sensor 1
      float hj = metal::max(h[j], 0.f), zj = bed[j];
      float zstar = metal::max(zi, zj);
      float si = hi + zi, sj = hj + zj;
      float hl = metal::max(si - zstar, 0.f), hr = metal::max(sj - zstar, 0.f);
      float depth = metal::max(hl, hr);
      if (!(depth > md)) continue;                            // reference: sensor 1
      float r = fa_div(metal::min(hl, hr), metal::max(depth, md));
      float r2 = r * r;
      float r4 = r2 * r2;
      float p3 = r4 * r2;
      bool wj = hj > md;
      float dj = metal::max(hj, md);
      float uj = wj ? fa_div(hu[j], dj) : 0.f;
      float vj = wj ? fa_div(hv[j], dj) : 0.f;
      float uuj = uj * uj, vvj = vj * vj;
      float gj = g * dj;
      float fj = fa_div(uuj + vvj, metal::max(gj, 1.e-12f));
      float strength = metal::min(1.f, metal::max(fi, fj));
      float q = 1.f - p3;
      float sq = strength * q;
      value = metal::min(value, 1.f - sq);
    }
  }
  first[i] = value;
"""

_EXPAND = r"""
  uint i = thread_position_in_grid.x;
  if (i >= uint(ip[0])) return;
  bool has_active = ip[1] != 0;
  float value = first[i];
  if (!has_active || active[i] > .5f) {
    for (int k = 0; k < 3; ++k) {
      int j = nb[3 * i + k];
      if (has_active && !(active[j] > .5f)) continue;
      value = metal::min(value, first[j]);
      for (int m = 0; m < 3; ++m) {
        int q = nb[3 * j + m];
        if (has_active && !(active[q] > .5f)) continue;
        value = metal::min(value, first[q]);
      }
    }
  }
"""


def enabled() -> bool:
    return os.environ.get("FLOODASTRA_METAL_SHOCK", "1") != "0"


def supported(state: Any, topology: Any) -> bool:
    import mlx.core as mx
    if getattr(mx, "__floodastra_cupy_shim__", False):     # test-only mlx.core stand-in on CUDA
        return False
    return all(getattr(a, "dtype", None) == mx.float32
               for a in (state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m))


@lru_cache(maxsize=2)
def _kernels(math: str):
    import mlx.core as mx
    if math not in _MATH_MODES:
        raise ValueError(f"math must be one of {_MATH_MODES}, got {math!r}")
    header = _HEADER_SAFE if math == "safe" else _HEADER_FAST
    tag = "safe" if math == "safe" else "fast"
    initial = mx.fast.metal_kernel(name=f"floodastra_shock_initial_{tag}",
                                   input_names=["nb", "h", "hu", "hv", "bed", "active", "fp", "ip"],
                                   output_names=["first"], header=header, source=_INITIAL)
    expand = mx.fast.metal_kernel(name=f"floodastra_shock_expand_{tag}",
                                  input_names=["nb", "first", "active", "ip"], output_names=["weight"],
                                  source=_EXPAND + "\n  weight[i] = value;\n")
    pack = mx.fast.metal_kernel(name=f"floodastra_shock_pack_{tag}",
                                input_names=["nb", "first", "active", "grad", "ip"], output_names=["packed"],
                                source=_EXPAND + "\n  for (int k = 0; k < 8; ++k) packed[9 * i + k] = grad[8 * i + k];"
                                                 "\n  packed[9 * i + 8] = value;\n")
    return initial, expand, pack


_STATIC: dict[int, tuple[Any, ...]] = {}   # per topology: (key arrays, active f32, ip)
_PARAMS: dict[tuple[float, float], Any] = {}


def _static(topology: Any):
    import mlx.core as mx
    keys = (topology.active_mask, topology.edge_left_cell)
    hit = _STATIC.get(id(topology.edge_left_cell))
    if hit is not None and all(a is b for a, b in zip(keys, hit[0])):
        return hit[1], hit[2]
    active = topology.active_mask
    active = mx.zeros((1,), dtype=mx.float32) if active is None else active.astype(mx.float32)
    ip = mx.array([topology.cell_count, topology.active_mask is not None], dtype=mx.int32)
    if len(_STATIC) > 8:
        _STATIC.clear()
    _STATIC[id(topology.edge_left_cell)] = (keys, active, ip)
    return active, ip


def _params(min_depth_m: float, gravity_mps2: float):
    import mlx.core as mx
    key = (float(min_depth_m), float(gravity_mps2))
    hit = _PARAMS.get(key)
    if hit is None:
        if len(_PARAMS) > 8:
            _PARAMS.clear()
        hit = _PARAMS[key] = mx.array(list(key), dtype=mx.float32)
    return hit


def _first(state, topology, neighbors, min_depth_m, gravity_mps2, math):
    import mlx.core as mx
    initial = _kernels(math)[0]
    active, ip = _static(topology)
    (first,) = initial(inputs=[neighbors, state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
                               active, _params(min_depth_m, gravity_mps2), ip],
                       grid=(topology.cell_count, 1, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(topology.cell_count,)], output_dtypes=[mx.float32])
    return first, active, ip


def weights(state: Any, topology: Any, neighbors: Any, min_depth_m: float, gravity_mps2: float,
            math: str | None = None) -> Any:
    """Cell weights, identical in layout and meaning to ``cell_shear_weights`` (float32, n_c)."""
    import mlx.core as mx
    math = math or _MATH
    first, active, ip = _first(state, topology, neighbors, min_depth_m, gravity_mps2, math)
    (out,) = _kernels(math)[1](inputs=[neighbors, first, active, ip], grid=(topology.cell_count, 1, 1),
                               threadgroup=(256, 1, 1), output_shapes=[(topology.cell_count,)],
                               output_dtypes=[mx.float32])
    return out


def into_grad(state: Any, topology: Any, grad: Any, min_depth_m: float, gravity_mps2: float,
              math: str | None = None) -> Any:
    """Stride-9 buffer: 8 gradient slots copied unchanged plus the weight in slot 8 (as the concatenate)."""
    import mlx.core as mx
    from floodastra.core.shock_sensor import cell_neighbors
    math = math or _MATH
    neighbors = cell_neighbors(topology, mx)
    first, active, ip = _first(state, topology, neighbors, min_depth_m, gravity_mps2, math)
    (out,) = _kernels(math)[2](inputs=[neighbors, first, active, grad, ip], grid=(topology.cell_count, 1, 1),
                               threadgroup=(256, 1, 1), output_shapes=[(9 * topology.cell_count,)],
                               output_dtypes=[mx.float32])
    return out
