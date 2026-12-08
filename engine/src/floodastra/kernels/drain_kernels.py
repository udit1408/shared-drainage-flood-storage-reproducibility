"""Fused storm-drain sub-step kernels (Metal via MLX, CUDA via CuPy), ADR-0012.

Reference twin: ``DrainNetwork._core`` (``physics/drain_network.py``, array code, ADR-0010).

Each stage of the reference sub-step ends in a sum over an incidence set (inlets of a cell
or of a node, links of a node, return nodes of a cell). Here the thread that needs such a
sum gathers it over a fixed incidence list (CSR, built once on the host), so there are no
atomics, sums are taken in the order of the reference ``bincount`` and results are
reproducible run to run. One sub-step is four passes:

  N. nodes: finish the previous sub-step: continuity (inlet volumes and link transfers),
     outfall discharge (accumulated per outfall), surcharge above the rim (stored per node
     for the cells and accumulated); skipped on the first sub-step;
  A. touched cells and inlets: cells finish the previous sub-step (depth after inlet
     exchange and surcharge return, cumulative momentum scale); each inlet forms its
     request (weir / orifice by head, level-equalisation cap), recomputes the other requests
     on its cell and node for the donor limits, and stores its signed volume and its
     capture / backflow accumulators;
  B. links: heads after inlets, A and R at the mean end depth, local-inertial update,
     dry-end / flap-gate / capacity rules, transfer request q dt;
  C. links: donor-volume limit against the donor node's other requests, transfer, flow.

After the last sub-step pass N runs once more and a final pass over all cells writes h,
hu, hv (touched cells: depth after the last sub-step, hu and hv scaled by the product of
the per-sub-step scales; all other cells copied bit for bit) and reduces the ledger
accumulators (partial sums per threadgroup). Terms recomputed by several threads are
evaluated by the same code from the same inputs.

Merging pass C into pass N (each node recomputing its links' transfers) saves a launch
but makes high-degree nodes slow; on the Gurugram network (node degree up to 16, up to 14
nodes on one cell) four passes are faster (ADR-0012).

Float32 only. Disable with ``FLOODASTRA_METAL_FUSED=0`` / ``FLOODASTRA_CUDA_FUSED=0``.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

import numpy as np

THREADS = 256
GRAVITY = 9.80665

NODE_OUTFALL, NODE_RETURN = 1, 2
LINK_BLOCK_NEG, LINK_BLOCK_POS = 4, 8      # bits above the geometry code (1, 2, 3)


def _macro(signature: str, body: str) -> str:
    """A C preprocessor macro from a block of code (no // comments inside)."""
    lines = body.strip("\n").split("\n")
    return f"#define {signature} {{ \\\n" + " \\\n".join(lines) + " \\\n}\n"


# Node state after a sub-step from (vol at its start, inlet volumes v2, link transfers trans).
_FA_NODE = _macro("FA_NODE(n_, v_out, dl_out, e_out)", r"""
  int nd_n = (n_);
  float nd_dl = 0.f;
  for (int nd_k = nl_ptr[nd_n]; nd_k < nl_ptr[nd_n + 1]; ++nd_k) {
    int nd_e = nl_idx[nd_k];
    float nd_t = trans[nd_e >> 1];
    nd_dl += (nd_e & 1) ? nd_t : -nd_t;
  }
  float nd_s = 0.f;
  for (int nd_k = nin_ptr[nd_n]; nd_k < nin_ptr[nd_n + 1]; ++nd_k) nd_s += v2[nin_idx[nd_k]];
  float nd_v = (vol[nd_n] + nd_s) + nd_dl;
  if (nflag[nd_n] & 1) nd_v = 0.f;
  nd_v = FMAX(nd_v, 0.f);
  float nd_x = (nflag[nd_n] & 2) ? FMAX(nd_v - capacity[nd_n], 0.f) : 0.f;
  v_out = nd_v - nd_x;
  dl_out = nd_dl;
  e_out = nd_x;
""")

# Touched-cell depth after a sub-step (h1: after inlet exchange, h_out: after surcharge return).
_FA_CELL = _macro("FA_CELL(c_, h_out, h1_out)", r"""
  int cl_c = (c_);
  float cl_a = as_t[cl_c];
  float cl_s = 0.f;
  for (int cl_k = cin_ptr[cl_c]; cl_k < cin_ptr[cl_c + 1]; ++cl_k) cl_s += v2[cin_idx[cl_k]];
  float cl_h1 = FMAX(h_t[cl_c] - cl_s / cl_a, 0.f);
  float cl_r = 0.f;
  for (int cl_k = cret_ptr[cl_c]; cl_k < cret_ptr[cl_c + 1]; ++cl_k) cl_r += ex[cret_idx[cl_k]];
  h1_out = cl_h1;
  h_out = cl_h1 + cl_r / cl_a;
""")

# Depth of a touched cell at the start of the current sub-step.
_FA_HCELL = _macro("FA_HCELL(c_, h_out)", r"""
  if (pending) { float hc_h1; FA_CELL(c_, h_out, hc_h1); }
  else h_out = h[cells[c_]];
""")

# Inlet request (signed volume) from the cell depth hc_ and the node volume vn_.
_FA_REQ = _macro("FA_REQ(i_, hc_, vn_, out)", r"""
  int rq_i = (i_);
  int rq_n = in_node[rq_i];
  float rq_head = inv[rq_n] + FMAX(vn_, 0.f) / narea[rq_n];
  float rq_dh = bed_in[rq_i] + hc_ - rq_head;
  float rq_adh = FABS(rq_dh);
  float rq_or = cd_ao[rq_i] * FSQRT(g2 * rq_adh);
  float rq_hw = FMAX(hc_, 0.f);
  float rq_weir = cw_p[rq_i] * rq_hw * FSQRT(g2 * rq_hw);
  float rq_q = rq_dh > 0.f ? FMIN(rq_or, rq_weir) : -rq_or;
  float rq_sa = a_share[rq_i], rq_sn = an_share[rq_i];
  float rq_cap = rq_adh * rq_sa * rq_sn / (rq_sa + rq_sn);
  out = FMIN(FMAX(rq_q * dt, -rq_cap), rq_cap);
""")

# Link transfer request q dt after the local-inertial update and the dry / gate rules.
_FA_LREQ = _macro("FA_LREQ(l_, out)", r"""
  int lk_l = (l_);
  int lk_a = lf[lk_l], lk_b = lt[lk_l];
  int lk_kind = lkind[lk_l];
  int lk_code = lk_kind & 3;
  float lk_sa = 0.f, lk_sb = 0.f;
  for (int lk_k = nin_ptr[lk_a]; lk_k < nin_ptr[lk_a + 1]; ++lk_k) lk_sa += v2[nin_idx[lk_k]];
  for (int lk_k = nin_ptr[lk_b]; lk_k < nin_ptr[lk_b + 1]; ++lk_k) lk_sb += v2[nin_idx[lk_k]];
  float lk_hf = (nflag[lk_a] & 1) ? fixed_head[lk_a] : inv[lk_a] + FMAX(vol[lk_a] + lk_sa, 0.f) / narea[lk_a];
  float lk_ht = (nflag[lk_b] & 1) ? fixed_head[lk_b] : inv[lk_b] + FMAX(vol[lk_b] + lk_sb, 0.f) / narea[lk_b];
  float lk_zf = zf[lk_l], lk_zt = zt[lk_l];
  float lk_df = FMAX(lk_hf - lk_zf, 0.f), lk_dt = FMAX(lk_ht - lk_zt, 0.f);
  float lk_d = 0.5f * (lk_df + lk_dt);
  float lk_area, lk_rad;
  if (lk_code == 1) {
    float lk_dia = diam[lk_l];
    float lk_D = FMAX(lk_dia, 1.0e-12f);
    float lk_r = 0.5f * lk_D;
    float lk_dep = FMAX(lk_d, 0.f);
    float lk_od = FMIN(lk_dep, lk_D);
    float lk_th = 2.f * FACOS(FMIN(FMAX((lk_r - lk_od) / lk_r, -1.f), 1.f));
    float lk_full = QPI * lk_D * lk_D;
    float lk_base = lk_dep >= lk_D ? lk_full : 0.5f * lk_r * lk_r * (lk_th - FSIN(lk_th));
    float lk_per = lk_dep >= lk_D ? PI_F * lk_D : lk_r * lk_th;
    lk_rad = lk_base / FMAX(lk_per, 1.0e-12f);
    lk_area = lk_base + g * lk_full / wave2 * FMAX(lk_d - lk_dia, 0.f);
  } else if (lk_code == 2) {
    float lk_w = wid[lk_l];
    float lk_dop = FMIN(lk_d, hgt[lk_l]);
    lk_area = lk_w * lk_dop;
    lk_rad = lk_area / FMAX(lk_w + 2.f * lk_dop, 1.0e-12f);
  } else {
    float lk_W = FMAX(wid[lk_l], 1.0e-12f), lk_H = FMAX(hgt[lk_l], 1.0e-12f);
    float lk_dep = FMAX(lk_d, 0.f);
    lk_area = lk_W * FMIN(lk_dep, lk_H) + g * lk_W * lk_H / wave2 * FMAX(lk_dep - lk_H, 0.f);
    float lk_d2 = FMIN(lk_dep, lk_H);
    float lk_pr = lk_d >= lk_H ? 2.f * (lk_W + lk_H) : lk_W + 2.f * lk_d2;
    lk_rad = lk_W * lk_d2 / FMAX(lk_pr, 1.0e-12f);
  }
  float lk_L = FMAX(len[lk_l], 1.0e-6f);
  float lk_A = FMAX(lk_area, 1.0e-12f);
  float lk_R = FMAX(lk_rad, 1.0e-12f);
  float lk_Q = q_in[lk_l];
  float lk_slope = (FMAX(lk_hf, lk_zf) - FMAX(lk_ht, lk_zt)) / lk_L;
  float lk_n = FMAX(man[lk_l], 0.f);
  float lk_fr = g * (lk_n * lk_n) * FABS(lk_Q) / (FPOW(lk_R, 4.f / 3.f) * lk_A);
  float lk_mi = FMAX(kmin[lk_l], 0.f) * FABS(lk_Q) / (2.f * lk_L * lk_A);
  float lk_u = (lk_Q + g * lk_A * dt * lk_slope) / (1.f + dt * (lk_fr + lk_mi));
  if (has_qcap) { float lk_c = FMAX(qcap[lk_l], 0.f); lk_u = FMIN(FMAX(lk_u, -lk_c), lk_c); }
  bool lk_dry = (lk_d <= min_depth) || (lk_u > 0.f && lk_df <= 0.f) || (lk_u < 0.f && lk_dt <= 0.f)
                || (lk_u < 0.f && (lk_kind & 4) != 0) || (lk_u > 0.f && (lk_kind & 8) != 0);
  out = (lk_dry ? 0.f : lk_u) * dt;
""")

_MACROS = _FA_NODE + _FA_CELL + _FA_HCELL + _FA_REQ + _FA_LREQ

# N. nodes: finish the previous sub-step.
_PASS_N = r"""
  if (j < n_n) {
    float nv, ndl, ne;
    FA_NODE(j, nv, ndl, ne);
    vol_out[j] = nv;
    ex_out[j] = ne;
    ovf_out[j] = ovf[j] + ne;
    accex_out[j] = accex[j] + ne;
    if (nflag[j] & 1) {
      int ko = outidx[j];
      outvol_out[ko] = outvol[ko] + ndl;
      accof_out[ko] = accof[ko] + ndl;
    }
  }
"""

# A. touched cells (finish the previous sub-step) and inlets.
_PASS_A = r"""
  if (j < n_t) {
    float hn, sc = 1.f;
    if (pending) {
      float h1;
      FA_CELL(j, hn, h1);
      float hp = h_t[j];
      sc = scale_in[j] * (h1 < hp ? h1 / FMAX(hp, 1.0e-30f) : 1.f);
    } else {
      hn = h[cells[j]];
    }
    h_t_out[j] = hn;
    scale_out[j] = sc;
  }
  if (j < n_in) {
    int c = in_t[j], node = in_node[j];
    float hc, v;
    FA_HCELL(c, hc);
    float vn = vol[node];
    FA_REQ(j, hc, vn, v);
    float by_cell = 0.f, by_node = 0.f;
    for (int k = cin_ptr[c]; k < cin_ptr[c + 1]; ++k) {
      int i2 = cin_idx[k];
      float r2;
      if (i2 == j) r2 = v;
      else { float v2n = vol[in_node[i2]]; FA_REQ(i2, hc, v2n, r2); }
      by_cell += FMAX(r2, 0.f);
    }
    for (int k = nin_ptr[node]; k < nin_ptr[node + 1]; ++k) {
      int i2 = nin_idx[k];
      float r2;
      if (i2 == j) r2 = v;
      else { float h2c; FA_HCELL(in_t[i2], h2c); FA_REQ(i2, h2c, vn, r2); }
      by_node += FMAX(-r2, 0.f);
    }
    float got_in = FMAX(v, 0.f) * FMIN(1.f, FMAX(hc, 0.f) * as_t[c] / FMAX(by_cell, 1.0e-30f));
    float got_out = FMAX(-v, 0.f) * FMIN(1.f, vn / FMAX(by_node, 1.0e-12f));
    v2_out[j] = got_in - got_out;
    acc_in_out[j] = acc_in[j] + got_in;
    acc_ret_out[j] = acc_ret[j] + got_out;
  }
"""

# B. links: transfer request.
_PASS_B = r"""
  if (j < n_l) {
    float t;
    FA_LREQ(j, t);
    treq_out[j] = t;
  }
"""

# C. links: donor-volume limit, transfer and flow.
_PASS_C = r"""
  if (j < n_l) {
    float t = treq[j];
    bool pos = t >= 0.f;
    int dn = pos ? lf[j] : lt[j];
    float by_donor = 0.f;
    for (int k = nl_ptr[dn]; k < nl_ptr[dn + 1]; ++k) {
      int e = nl_idx[k];
      float t2 = treq[e >> 1];
      if ((t2 >= 0.f) == ((e & 1) == 0)) by_donor += FABS(t2);
    }
    float sd = 0.f;
    for (int k = nin_ptr[dn]; k < nin_ptr[dn + 1]; ++k) sd += v2[nin_idx[k]];
    float avail = FMAX(vol[dn] + sd, 0.f) + pad[dn];
    float lim = FABS(t) * FMIN(1.f, avail / FMAX(by_donor, 1.0e-12f));
    float tr = pos ? lim : -lim;
    trans_out[j] = tr;
    q_out[j] = tr / dt;
  }
"""

# F. all cells (finish the last sub-step and write back) and ledger partial sums.
_PASS_F = r"""
  int pending = 1;
  float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
  if (j < n_c) {
    int tc = cmap[j];
    float hh = h[j], qx = hu[j], qy = hv[j];
    if (tc >= 0) {
      float h1;
      FA_CELL(tc, hh, h1);
      float hp = h_t[tc];
      float sc = scale_in[tc] * (h1 < hp ? h1 / FMAX(hp, 1.0e-30f) : 1.f);
      qx = qx * sc;
      qy = qy * sc;
    }
    h_out[j] = hh;
    hu_out[j] = qx;
    hv_out[j] = qy;
  }
  if (j < n_in) { l0 = acc_in[j]; l1 = acc_ret[j]; }
  if (j < n_n) l2 = accex[j];
  if (j < n_o) l3 = accof[j];
"""

_COMMON_DEFS = f"#define QPI {0.25 * math.pi!r}f\n#define PI_F {math.pi!r}f\n"

_METAL_HEADER = _COMMON_DEFS + r"""
#define FMAX metal::max
#define FMIN metal::min
#define FABS metal::abs
#define FSQRT metal::precise::sqrt
#define FACOS metal::precise::acos
#define FSIN metal::precise::sin
#define FPOW metal::precise::pow
""" + _MACROS

_METAL_REDUCE = r"""
  threadgroup float buf[32];
  float vals[4] = {l0, l1, l2, l3};
  uint g = threadgroup_position_in_grid.x;
  uint here = metal::min(256u, uint(n_grid) - g * 256u);
  uint nsg = (here + 31u) / 32u;
  for (int q = 0; q < 4; ++q) {
    float s = simd_sum(vals[q]);
    if (thread_index_in_simdgroup == 0) buf[8 * q + simdgroup_index_in_threadgroup] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup_index_in_threadgroup == 0) {
    for (int q = 0; q < 4; ++q) {
      float t = thread_index_in_simdgroup < nsg ? buf[8 * q + thread_index_in_simdgroup] : 0.f;
      t = simd_sum(t);
      if (thread_index_in_simdgroup == 0) part[4 * g + q] = t;
    }
  }
"""

# Static per-network arrays, packed into one float and one int buffer for Metal (a Metal
# kernel takes at most 31 buffers); the kernels see them under these names.
_SF = ["capacity", "as_t", "inv", "narea", "bed_in", "cd_ao", "cw_p", "a_share", "an_share", "zf", "zt", "diam",
       "wid", "hgt", "len", "man", "kmin", "qcap", "pad"]
_SI = ["nflag", "nin_ptr", "nin_idx", "nl_ptr", "nl_idx", "outidx", "cin_ptr", "cin_idx", "cret_ptr", "cret_idx",
       "cells", "in_t", "in_node", "lf", "lt", "lkind", "cmap"]
_NSCALAR = 8                                   # ip[0:8]: counts and flags; then offsets

_METAL_IO = {
    "n": (["vol", "v2", "trans", "ovf", "outvol", "accex", "accof", "sf", "si", "ip"],
          ["vol_out", "ex_out", "ovf_out", "accex_out", "outvol_out", "accof_out"]),
    "a": (["vol", "v2", "ex", "h_t", "scale_in", "h", "acc_in", "acc_ret", "sf", "si", "fp", "ip"],
          ["h_t_out", "scale_out", "v2_out", "acc_in_out", "acc_ret_out"]),
    "b": (["vol", "v2", "q_in", "fixed_head", "sf", "si", "fp", "ip"], ["treq_out"]),
    "c": (["vol", "v2", "treq", "sf", "si", "fp", "ip"], ["trans_out", "q_out"]),
    "f": (["v2", "ex", "h_t", "scale_in", "h", "hu", "hv", "acc_in", "acc_ret", "accex", "accof", "sf", "si", "ip"],
          ["h_out", "hu_out", "hv_out", "part"]),
}


def _unpack(qual: str) -> str:
    """Local pointers into the packed static buffers (offsets in ip after the scalars)."""
    return "".join(f"  const {qual}float* {name} = sf + ip[{_NSCALAR + k}];\n" for k, name in enumerate(_SF)) + "".join(
        f"  const {qual}int* {name} = si + ip[{_NSCALAR + len(_SF) + k}];\n" for k, name in enumerate(_SI))


_SCALARS = {
    "n": "  int n_n = ip[0];\n",
    "a": "  int n_t = ip[0], n_in = ip[1], pending = ip[2];\n  float dt = fp[0], g2 = fp[1];\n",
    "b": "  int n_l = ip[0], has_qcap = ip[1];\n  float dt = fp[0], g = fp[1], wave2 = fp[2], min_depth = fp[3];\n",
    "c": "  int n_l = ip[0];\n  float dt = fp[0];\n",
    "f": "  int n_n = ip[0], n_c = ip[1], n_in = ip[2], n_o = ip[3], n_grid = ip[4];\n",
}

_BODIES = {"n": _PASS_N, "a": _PASS_A, "b": _PASS_B, "c": _PASS_C, "f": _PASS_F}

_CUDA_REDUCE = r"""
  __shared__ float buf[32];
  float vals[4] = {l0, l1, l2, l3};
  for (int q = 0; q < 4; ++q) {
    float s = vals[q];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) buf[8 * q + (threadIdx.x >> 5)] = s;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    for (int q = 0; q < 4; ++q) {
      float t = threadIdx.x < (blockDim.x >> 5) ? buf[8 * q + threadIdx.x] : 0.f;
      for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
      if (threadIdx.x == 0) part[4 * blockIdx.x + q] = t;
    }
  }
"""


def _metal_source(name: str) -> str:
    body = "  int j = int(thread_position_in_grid.x);\n" + _SCALARS[name] + _unpack("device ") + _BODIES[name]
    return body + (_METAL_REDUCE if name == "f" else "")


def _cuda_source() -> str:
    out = [_COMMON_DEFS, r"""
#define FMAX fmaxf
#define FMIN fminf
#define FABS fabsf
#define FSQRT sqrtf
#define FACOS acosf
#define FSIN sinf
#define FPOW powf
""", _MACROS]
    for name, (ins, outs) in _METAL_IO.items():
        params = [f"const {'int' if k in ('si', 'ip') else 'float'}* __restrict__ {k}" for k in ins]
        params += [f"float* __restrict__ {k}" for k in outs]
        out.append(f'extern "C" __global__ void drain_{name}({", ".join(params)}) {{\n'
                   "  int j = blockDim.x * blockIdx.x + threadIdx.x;\n" + _SCALARS[name] + _unpack("")
                   + _BODIES[name] + (_CUDA_REDUCE if name == "f" else "") + "}\n")
    return "\n".join(out)


def enabled(xp: Any) -> bool:
    if getattr(xp, "__floodastra_cupy_shim__", False):     # test-only mlx.core stand-in
        return False
    if xp.__name__ == "cupy":
        return os.environ.get("FLOODASTRA_CUDA_FUSED", "1") != "0"
    if xp.__name__ == "mlx.core":
        return os.environ.get("FLOODASTRA_METAL_FUSED", "1") != "0"
    return False


@lru_cache(maxsize=1)
def _metal_kernels() -> dict[str, Any]:
    import mlx.core as mx

    return {name: mx.fast.metal_kernel(name=f"floodastra_drain_{name}", input_names=ins, output_names=outs,
                                       header=_METAL_HEADER, source=_metal_source(name))
            for name, (ins, outs) in _METAL_IO.items()}


@lru_cache(maxsize=1)
def _cuda_module() -> Any:
    import cupy as cp

    return cp.RawModule(code=_cuda_source(), options=("-std=c++14",))


def _csr(keys: np.ndarray, values: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Incidence list: for each key, the values in their original order (stable)."""
    order = np.argsort(keys, kind="stable")
    ptr = np.zeros(size + 1, np.int64)
    np.cumsum(np.bincount(keys, minlength=size), out=ptr[1:])
    return ptr, values[order]


def _host(x: Any, dtype: Any) -> np.ndarray:
    if hasattr(x, "get"):
        x = x.get()
    return np.asarray(x, dtype=dtype)


def _pack(arrays: dict[str, np.ndarray], names: list[str], dtype: Any) -> tuple[np.ndarray, list[int]]:
    offsets, chunks, at = [], [], 0
    for name in names:
        a = np.asarray(arrays[name], dtype=dtype).ravel()
        offsets.append(at)
        chunks.append(a)
        at += a.size
    chunks.append(np.zeros(2, dtype))                   # never a 1-element (constant) buffer
    return np.concatenate(chunks), offsets


class FusedDrainStepper:
    """Runs n drain sub-steps on the touched cells with the fused kernels (one backend).

    Dynamic buffers passed to the kernels have at least two elements (MLX binds
    one-element inputs in the constant address space).
    """

    def __init__(self, net: Any) -> None:
        self.net = net
        xp = net.xp
        self.xp = xp
        self.is_mlx = xp.__name__ == "mlx.core"
        host = net.host
        n, m, n_t = net.n_nodes, net.n_links, net.n_touched
        ret_valid = (host.node_cell >= 0) & ~host.is_outfall
        gate = np.zeros(n, bool)
        gate[host.outfall_nodes] = host.flap_gate
        to_out = host.is_outfall[host.link_to] & gate[host.link_to]
        from_out = host.is_outfall[host.link_from] & gate[host.link_from]
        touched = _host(net._cells, np.int64)
        inlets, links = np.arange(net.n_inlets), np.arange(m)
        # incidence lists, each in the order of the reference bincount
        cin = _csr(np.searchsorted(touched, host.inlet_cell), inlets, n_t)
        nin = _csr(host.inlet_node, inlets, n)
        rnodes = np.flatnonzero(ret_valid)
        cret = _csr(np.searchsorted(touched, host.node_cell[rnodes]), rnodes, n_t)
        nl = _csr(np.concatenate([host.link_from, host.link_to]), np.concatenate([2 * links, 2 * links + 1]), n)
        outidx = np.full(n, -1, np.int64)
        outidx[host.outfall_nodes] = np.arange(host.outfall_nodes.size)
        cmap = np.full(net.n_cells, -1, np.int64)
        cmap[touched] = np.arange(n_t)
        ints = {
            "nflag": np.where(host.is_outfall, NODE_OUTFALL, 0) | np.where(ret_valid, NODE_RETURN, 0),
            "nin_ptr": nin[0], "nin_idx": nin[1], "nl_ptr": nl[0], "nl_idx": nl[1], "outidx": outidx,
            "cin_ptr": cin[0], "cin_idx": cin[1], "cret_ptr": cret[0], "cret_idx": cret[1], "cells": touched,
            "in_t": _host(net._ip, np.int64), "in_node": host.inlet_node, "lf": host.link_from, "lt": host.link_to,
            "lkind": host.code | np.where(to_out, LINK_BLOCK_NEG, 0) | np.where(from_out, LINK_BLOCK_POS, 0),
            "cmap": cmap,
        }
        f = np.float32
        floats = {
            "capacity": _host(net._capacity, f), "as_t": _host(net._as_t, f), "inv": _host(net._inv, f),
            "narea": _host(net._area, f), "bed_in": _host(net._bed_in, f), "cd_ao": _host(net._cd_ao, f),
            "cw_p": _host(net._cw_p, f), "a_share": _host(net._a_share, f), "an_share": _host(net._an_share, f),
            "zf": _host(net._zf, f), "zt": _host(net._zt, f), "diam": _host(net._diam, f), "wid": _host(net._w, f),
            "hgt": _host(net._ht, f), "len": _host(net._len, f), "man": _host(net._n, f),
            "kmin": _host(net._minor, f), "qcap": np.zeros(1, f) if net._qcap is None else _host(net._qcap, f),
            "pad": _host(net._avail_pad, f),
        }
        sf, off_f = _pack(floats, _SF, np.float32)
        si, off_i = _pack(ints, _SI, np.int32)
        self.sf, self.si = xp.array(sf), xp.array(si)
        self.offsets = off_f + off_i
        self.has_qcap = int(net._qcap is not None)
        self.n_out = int(host.outfall_nodes.size)
        self.n_o, self.n2, self.n_t2 = max(self.n_out, 2), max(n, 2), max(n_t, 2)
        self.n_in2, self.m2 = max(net.n_inlets, 2), max(m, 2)
        zeros = xp.zeros
        self.zero_in = zeros((self.n_in2,), dtype=xp.float32)
        self.zero_n = zeros((self.n2,), dtype=xp.float32)
        self.zero_l = zeros((self.m2,), dtype=xp.float32)
        self.zero_o = zeros((self.n_o,), dtype=xp.float32)
        self.dummy = zeros((2,), dtype=xp.float32)
        wave = max(float(net.spec.pressurized_wave_speed_mps), 1.0e-6)
        self.wave2 = wave * wave
        self.g2 = 2.0 * GRAVITY
        self.min_depth = float(net.spec.min_flow_depth_m)
        self._grid_f = max(net.n_cells, net.n_inlets, n)
        self._scalars: dict[float, dict[str, Any]] = {}

    def _params(self, dt: float) -> dict[str, Any]:
        """Scalar and offset arrays per dt (cached: the coupler keeps dt fixed between refreshes)."""
        hit = self._scalars.get(dt)
        if hit is None:
            net, xp = self.net, self.xp

            def ip(*scalars: int) -> Any:
                head = list(scalars) + [0] * (_NSCALAR - len(scalars))
                return xp.array(np.asarray(head + self.offsets, dtype=np.int32))

            def fp(*values: float) -> Any:
                return xp.array(np.asarray(values, dtype=np.float32))

            hit = {"ip_n": ip(net.n_nodes),
                   "fp_a": fp(dt, self.g2), "ip_a0": ip(net.n_touched, net.n_inlets, 0),
                   "ip_a1": ip(net.n_touched, net.n_inlets, 1),
                   "fp_b": fp(dt, GRAVITY, self.wave2, self.min_depth), "ip_b": ip(net.n_links, self.has_qcap),
                   "fp_c": fp(dt, 0.0), "ip_c": ip(net.n_links),
                   "ip_f": ip(net.n_nodes, net.n_cells, net.n_inlets, self.n_out, self._grid_f)}
            if len(self._scalars) > 64:
                self._scalars.clear()
            self._scalars[dt] = hit
        return hit

    def _pad(self, x: Any, size: int) -> Any:
        """At least ``size`` entries (zeros appended); no copy when already large enough."""
        k = int(x.shape[0])
        if k >= size:
            return x
        return self.xp.concatenate([x, self.xp.zeros((size - k,), dtype=self.xp.float32)])

    def advance(self, h: Any, hu: Any, hv: Any, t: float, dt: float, n_sub: int,
                head_fn: Any = None) -> tuple[Any, Any, Any, dict[str, Any]]:
        """n_sub >= 1 sub-steps of length dt; returns h, hu, hv and the summed ledger volumes."""
        net = self.net
        n, m, n_t, n_in = net.n_nodes, net.n_links, net.n_touched, net.n_inlets
        st = {
            "vol": self._pad(net.node_volume_m3, 2), "ovf": self._pad(net.node_overflow_m3, 2),
            "outvol": self._pad(net.outfall_volume_m3, self.n_o), "accex": self.zero_n, "accof": self.zero_o,
            "v2": self.zero_in, "ex": self.zero_n, "h_t": self.dummy, "scale_in": self.dummy,
            "acc_in": self.zero_in, "acc_ret": self.zero_in, "q": self._pad(net.link_flow_m3ps, 2),
        }
        prm = self._params(dt)
        run = self._run_mlx if self.is_mlx else self._run_cuda
        for k in range(max(int(n_sub), 1)):
            if head_fn is not None:
                head_fn(t + k * dt)
            if k:
                self._finish_nodes(st, prm, run)
            st["h_t"], st["scale_in"], st["v2"], st["acc_in"], st["acc_ret"] = run(
                "a", [st["vol"], st["v2"], st["ex"], st["h_t"], st["scale_in"], h, st["acc_in"], st["acc_ret"],
                      self.sf, self.si, prm["fp_a"], prm["ip_a1" if k else "ip_a0"]],
                max(n_t, n_in), [self.n_t2] * 2 + [self.n_in2] * 3)
            (treq,) = run("b", [st["vol"], st["v2"], st["q"], self._pad(net._fixed_head, 2), self.sf, self.si,
                                prm["fp_b"], prm["ip_b"]], m, [self.m2])
            st["trans"], st["q"] = run("c", [st["vol"], st["v2"], treq, self.sf, self.si, prm["fp_c"], prm["ip_c"]],
                                       m, [self.m2, self.m2])
        self._finish_nodes(st, prm, run)
        blocks = (self._grid_f + THREADS - 1) // THREADS
        h, hu, hv, part = run(
            "f", [st["v2"], st["ex"], st["h_t"], st["scale_in"], h, hu, hv, st["acc_in"], st["acc_ret"], st["accex"],
                  st["accof"], self.sf, self.si, prm["ip_f"]],
            self._grid_f, [net.n_cells] * 3 + [4 * blocks])
        net.node_volume_m3, net.node_overflow_m3 = st["vol"][:n], st["ovf"][:n]
        net.link_flow_m3ps = st["q"][:m]
        if self.n_out:
            net.outfall_volume_m3 = st["outvol"][: self.n_out]
        sums = part.reshape(blocks, 4).sum(axis=0)
        volumes = {"capture_m3": sums[0], "return_m3": sums[1] + sums[2], "outfall_m3": sums[3]}
        return h, hu, hv, volumes

    def _finish_nodes(self, st: dict[str, Any], prm: dict[str, Any], run: Any) -> None:
        st["vol"], st["ex"], st["ovf"], st["accex"], st["outvol"], st["accof"] = run(
            "n", [st["vol"], st["v2"], st["trans"], st["ovf"], st["outvol"], st["accex"], st["accof"], self.sf,
                  self.si, prm["ip_n"]],
            self.net.n_nodes, [self.n2] * 4 + [self.n_o] * 2)

    def _run_mlx(self, name: str, inputs: list[Any], grid: int, sizes: list[int]) -> list[Any]:
        import mlx.core as mx

        return _metal_kernels()[name](inputs=inputs, grid=(grid, 1, 1), threadgroup=(THREADS, 1, 1),
                                      output_shapes=[(k,) for k in sizes], output_dtypes=[mx.float32] * len(sizes))

    def _run_cuda(self, name: str, inputs: list[Any], grid: int, sizes: list[int]) -> list[Any]:
        import cupy as cp

        outs = [cp.empty((k,), cp.float32) for k in sizes]
        if name == "n":           # outfall padding entries (no node writes them) keep their input value
            outs[4][...] = inputs[4]
            outs[5][...] = inputs[6]
        _cuda_module().get_function(f"drain_{name}")(((grid + THREADS - 1) // THREADS,), (THREADS,),
                                                     (*inputs, *outs))
        return outs
