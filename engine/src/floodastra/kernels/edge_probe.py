"""Applied edge mass transfer at selected edges, from the fused kernels' own buffers.

The fused Metal surface advance (``metal_surface``) does not store the donor-limited
edge flux: edge pass B forms ``lf * scale`` and scatters it. (The CUDA advance writes the
applied volume from its own edge passes when probed edges are given, ADR-0011, and does
not use this module.) This module repeats
pass B's scale formula on the probed edges only, reading the buffers pass A and pass R
already wrote (``lf``, ``evt``, ``flags``, ``requested``) and the stage input depth. The
existing kernel sources are unchanged and nothing here feeds back into the state.

On MLX this is one small Metal kernel (``floodastra_edge_probe``) with the same float
expression as pass B, so the value equals the transfer pass B applied. Other backends use
plain ``xp`` operations.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

_PROBE = r"""
  uint i = thread_position_in_grid.x;
  if (i >= uint(ip[0])) return;
  int e = probe[i];
#ifdef FA_LTS
  int lts_hb = lts[1 + int(eclass[e])];
  if (((lts[0] - 1) % lts_hb) != 0) { out[i] = 0.f; return; }   // edge not evaluated in this LTS stage
#define FA_AV hav
#else
#define FA_AV h
#endif
  int L = left[e], R = right[e];
  int SR = R >= 0 ? R : L;
  bool ai = (int(flags[e]) & 1) != 0;
  float ev = evt[e];
  float scale = 1.f;
  if (ev > 0.f) {
    scale = metal::min(1.f, metal::max(FA_AV[L], 0.f) * sarea[L] / metal::max(requested[L], 1.0e-12f));
  } else if (ai && ev < 0.f) {
    scale = metal::min(1.f, metal::max(FA_AV[SR], 0.f) * sarea[SR] / metal::max(requested[SR], 1.0e-12f));
  }
  float l0 = lf[3 * e] * scale;
  float w = ip[1] ? elen[e] * open_frac[e] : elen[e];
#ifdef FA_LTS
  w *= float(lts_hb);
#endif
  out[i] = l0 * w * fp[0];   // volume over the stage: the expression pass B uses for boundary volumes
"""


@lru_cache(maxsize=1)
def _metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="floodastra_edge_probe",
        input_names=["probe", "left", "right", "lf", "evt", "flags", "h", "sarea", "requested", "elen",
                     "open_frac", "fp", "ip"],
        output_names=["out"],
        source=_PROBE,
    )


@lru_cache(maxsize=1)
def _metal_kernel_lts() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="floodastra_edge_probe_lts",
        input_names=["probe", "left", "right", "lf", "evt", "flags", "h", "sarea", "requested", "elen",
                     "open_frac", "eclass", "hav", "lts", "fp", "ip"],
        output_names=["out"],
        header="#define FA_LTS 1\n",
        source=_PROBE,
    )


def applied_volume_metal_lts(probe_edges: Any, left: Any, right: Any, lf: Any, evt: Any, flags: Any, hav: Any,
                             sarea: Any, requested: Any, elen: Any, open_frac: Any | None, timestep_s: float,
                             eclass: Any, lts: Any) -> Any:
    """MLX, local time stepping (ADR-0014): as ``applied_volume_metal`` for one LTS stage; edges
    not evaluated in the stage give 0, others carry their level weight, donors are limited by ``hav``."""
    import mlx.core as mx

    n = int(probe_edges.shape[0])
    dummy = mx.zeros((1,), dtype=mx.float32)
    (out,) = _metal_kernel_lts()(
        inputs=[probe_edges, left, right, lf, evt, flags, hav, sarea, requested, elen,
                dummy if open_frac is None else open_frac, eclass, hav, lts,
                mx.array([timestep_s, 0.0], dtype=mx.float32),
                mx.array([n, open_frac is not None], dtype=mx.int32)],
        grid=(max(n, 1), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.float32],
    )
    return out


def applied_volume_metal(probe_edges: Any, left: Any, right: Any, lf: Any, evt: Any, flags: Any, h: Any,
                         sarea: Any, requested: Any, elen: Any, open_frac: Any | None, timestep_s: float) -> Any:
    """MLX: volume (m3, along the edge normal) applied by pass B at ``probe_edges`` in one stage."""
    import mlx.core as mx

    n = int(probe_edges.shape[0])
    dummy = mx.zeros((1,), dtype=mx.float32)
    (out,) = _metal_kernel()(
        inputs=[probe_edges, left, right, lf, evt, flags, h, sarea, requested, elen,
                dummy if open_frac is None else open_frac, mx.array([timestep_s], dtype=mx.float32),
                mx.array([n, open_frac is not None], dtype=mx.int32)],
        grid=(max(n, 1), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.float32],
    )
    return out


def applied_volume(xp: Any, probe_edges: Any, left: Any, right: Any, l0: Any, evt: Any,
                   active_interior: Any, h: Any, sarea: Any, requested: Any, width: Any, timestep_s: float) -> Any:
    """Array version (CuPy): volume (m3) applied at ``probe_edges`` in one stage. ``l0``,
    ``evt``, ``active_interior`` and ``width`` are already gathered at the probed edges;
    ``h``, ``sarea`` and ``requested`` are per cell."""
    lc = xp.take(left, probe_edges)
    rc = xp.take(right, probe_edges)
    src = xp.where(rc >= 0, rc, lc)
    scale_l = xp.minimum(1.0, xp.maximum(xp.take(h, lc), 0.0) * xp.take(sarea, lc)
                         / xp.maximum(xp.take(requested, lc), 1.0e-12))
    scale_r = xp.minimum(1.0, xp.maximum(xp.take(h, src), 0.0) * xp.take(sarea, src)
                         / xp.maximum(xp.take(requested, src), 1.0e-12))
    scale = xp.where(evt > 0.0, scale_l, xp.where(active_interior & (evt < 0.0), scale_r, 1.0))
    return (l0 * scale) * width * timestep_s
