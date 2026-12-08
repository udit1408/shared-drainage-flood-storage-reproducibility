"""Fused multistep kernel for the 1D channel network (MLX / Metal and CuPy / CUDA), ADR-0016.

Reference twin: ``floodastra.physics.network1d.step`` (with ``physics.structures``). One kernel
launch advances the network ``n`` sub-steps of ``dt``. It runs as ONE threadgroup (block) of up
to 1024 threads: every sub-step is five barrier-separated passes over nodes and links (level,
link momentum with optional advection, Froude cap and structures, donor limit, limited
discharge, continuity with fixed-level nodes). The network state never leaves the GPU and there
is no launch per sub-step; the 1D cost becomes a few microseconds per sub-step instead of ~30
array launches. Node sums are gathers over a fixed incidence list (no atomics), so two runs are
bit-identical.

Fixed-level nodes take the level ``lerp(fix_start, fix_end, (k + 1) / n)`` at sub-step k: the
level series evaluated at both ends of the 2D step, linear in between. ``CoupledChannelSurface``
otherwise evaluates the series at every sub-step; the two agree whenever the series is linear
over the step (a piecewise-linear series with no break point inside it).

Float32 only. ``FLOODASTRA_METAL_FUSED=0`` / ``FLOODASTRA_CUDA_FUSED=0`` switch it off, together
with the other fused kernels.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

import numpy as np

MAX_THREADS = 1024

# Shared kernel body (Metal and CUDA). Packed static buffers (Metal binds at most 31 buffers):
#   sf: node_z0 | node_dz | node_vol (n_nodes*K) | link_len | link_n | link_z0 | link_dz |
#       link_area (n_links*K) | link_radius | link_conv | link_width | s_crest | s_width | s_coef | s_pump
#   si: link_up | link_dn | inc_ptr (n_nodes+1) | inc (link*2 + is_dn) | fixed_slot (n_nodes) |
#       link_struct (n_links) | s_kind
_BODY = r"""
#ifndef FA_INV_PLAN
// 1 / plan area dV/dH of node I at its current volume (0 for fixed-level nodes)
#define FA_INV_PLAN(I, OUT) { int fs_ = si[o_fix + (I)]; if (fs_ >= 0) OUT = 0.f; else { \
  float v_ = FMAX(v_out[(I)], 0.f); int b_ = o_nvol + (I) * K; int lo_ = 0, hi2_ = K; \
  while (lo_ < hi2_) { int md_ = (lo_ + hi2_) >> 1; if (sf[b_ + md_] <= v_) lo_ = md_ + 1; else hi2_ = md_; } \
  int j_ = lo_ - 1; j_ = j_ < 0 ? 0 : (j_ > K - 2 ? K - 2 : j_); \
  OUT = sf[o_ndz + (I)] / FMAX(sf[b_ + j_ + 1] - sf[b_ + j_], 1.0e-6f * sf[o_ndz + (I)]); } }
#define FA_STRUCT_RELAX(Q, U, D, HU, HD) { float iu_, id_; FA_INV_PLAN(U, iu_); FA_INV_PLAN(D, id_); \
  float cap_ = FABS((HU) - (HD)) / FMAX(iu_ + id_, 1.0e-30f); \
  Q = FMIN(FMAX(Q, -cap_ / dt), cap_ / dt); }
#endif
  const int n_nodes = ip[0], n_links = ip[1], K = ip[2], n_sub = ip[3];
  const int has_inflow = ip[4], has_conv = ip[5], advection = ip[6], face_upwind = ip[7];
  const int has_froude = ip[8], n_struct = ip[9];
  const int o_nz0 = ip[10], o_ndz = ip[11], o_nvol = ip[12], o_llen = ip[13], o_ln = ip[14];
  const int o_lz0 = ip[15], o_ldz = ip[16], o_larea = ip[17], o_lrad = ip[18], o_lconv = ip[19];
  const int o_lwid = ip[20], o_scr = ip[21], o_swid = ip[22], o_scoef = ip[23], o_spump = ip[24];
  const int o_up = ip[25], o_dn = ip[26], o_ptr = ip[27], o_inc = ip[28], o_fix = ip[29];
  const int o_lst = ip[30], o_skind = ip[31];
  const float dt = fp[0], md = fp[1], froude = fp[2], g = fp[3];
  const float sq2g = fp[4];
  const int slim = ip[32];             // structure flow relaxation (no overshoot of the level difference)
  float bsum = 0.f;
  for (int i = TID; i < n_nodes; i += NT) v_out[i] = vin[i];
  for (int l = TID; l < n_links; l += NT) q_out[l] = qin[l];
  BARRIER();
  for (int k = 0; k < n_sub; ++k) {
    const float wfix = (float)(k + 1) / (float)n_sub;
    // P1: node levels from the storage tables (upper bound search: count of vol <= v)
    for (int i = TID; i < n_nodes; i += NT) {
      int fs = si[o_fix + i];
      float h;
      if (fs >= 0) {
        float a = fixa[fs], b = fixb[fs];
        h = a + wfix * (b - a);
      } else {
        float v = FMAX(v_out[i], 0.f);
        int base = o_nvol + i * K;
        int lo = 0, hi = K;                  // first j with vol[j] > v
        while (lo < hi) { int mid = (lo + hi) >> 1; if (sf[base + mid] <= v) lo = mid + 1; else hi = mid; }
        int i0 = lo - 1; i0 = i0 < 0 ? 0 : (i0 > K - 2 ? K - 2 : i0);
        float v0 = sf[base + i0], v1 = sf[base + i0 + 1];
        float fr = (v - v0) / FMAX(v1 - v0, 1.0e-12f);
        h = sf[o_nz0 + i] + ((float)i0 + fr) * sf[o_ndz + i];
      }
      hn[i] = h;
    }
    BARRIER();
    // P2a: face level, area, wet (and the advection speed)
    for (int l = TID; l < n_links; l += NT) {
      int u = si[o_up + l], d = si[o_dn + l];
      float hu_ = hn[u], hd_ = hn[d];
      float q = q_out[l];
      float face;
      if (face_upwind) { bool fw = q != 0.f ? q > 0.f : hu_ >= hd_; face = fw ? hu_ : hd_; }
      else face = FMAX(hu_, hd_);
      float z0 = sf[o_lz0 + l], dz = sf[o_ldz + l];
      float s = FMAX((face - z0) / dz, 0.f);
      int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
      float fr = s - (float)i0;
      int base = l * K + i0;
      float a0 = sf[o_larea + base], a1 = sf[o_larea + base + 1];
      float area = FMAX(a0 + fr * (a1 - a0), 1.0e-9f);
      bool wet = face - z0 > md;
      la[l] = area;
      lwet[l] = wet ? 1.f : 0.f;
      ss[l] = wet ? FABS(q) / area : 0.f;
    }
    BARRIER();
    if (advection) {   // node speed of arriving water (flow-weighted), gathered over incident links
      for (int i = TID; i < n_nodes; i += NT) {
        float num = 0.f, den = 0.f;
        for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
          int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
          float q = q_out[l];
          float into = is_dn ? FMAX(q, 0.f) : FMAX(-q, 0.f);
          num += into * ss[l]; den += into;
        }
        nnum[i] = num; nden[i] = den;
      }
      BARRIER();
    }
    // P2b: link momentum (local inertial, semi-implicit friction), caps and structures
    for (int l = TID; l < n_links; l += NT) {
      int u = si[o_up + l], d = si[o_dn + l];
      float hu_ = hn[u], hd_ = hn[d];
      float q = q_out[l];
      float face;
      if (face_upwind) { bool fw = q != 0.f ? q > 0.f : hu_ >= hd_; face = fw ? hu_ : hd_; }
      else face = FMAX(hu_, hd_);
      float z0 = sf[o_lz0 + l], dz = sf[o_ldz + l];
      float s = FMAX((face - z0) / dz, 0.f);
      int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
      float fr = s - (float)i0;
      int base = l * K + i0;
      float area = la[l];
      bool wet = lwet[l] > 0.5f;
      float len = sf[o_llen + l];
      float slope = (hd_ - hu_) / len;
      float friction;
      if (has_conv) {
        float c0 = sf[o_lconv + base], c1 = sf[o_lconv + base + 1];
        float conv = c0 + fr * (c1 - c0);
        friction = 1.f + g * dt * FABS(q) * area / FMAX(conv * conv, 1.0e-12f);
      } else {
        float r0 = sf[o_lrad + base], r1 = sf[o_lrad + base + 1];
        float radius = FMAX(r0 + fr * (r1 - r0), 1.0e-6f);
        float nn = sf[o_ln + l];
        friction = 1.f + g * dt * nn * nn * FABS(q) / (area * FPOW(radius, 4.f / 3.f));
      }
      float mom = q - g * area * dt * slope;
      if (advection) {
        float sl = ss[l];
        int dnr = q >= 0.f ? u : d;
        float den = nden[dnr];
        float sup = den > 0.f ? nnum[dnr] / FMAX(den, 1.0e-12f) : sl;
        float adv = area * sl * (sl - sup) / len;
        mom = mom - (q >= 0.f ? adv : -adv) * dt;
      }
      float qn = wet ? mom / friction : 0.f;
      if (has_froude) {
        float w0 = sf[o_lwid + base], w1 = sf[o_lwid + base + 1];
        float top = FMAX(w0 + fr * (w1 - w0), 1.0e-3f);
        float cap = froude * area * FSQRT(g * area / top);
        qn = FMIN(FMAX(qn, -cap), cap);
      }
      int st = si[o_lst + l];
      if (st >= 0) {   // structure law (physics.structures.structure_discharge)
        int kind = si[o_skind + st];
        float crest = sf[o_scr + st], width = sf[o_swid + st], coef = sf[o_scoef + st];
        float opening = sopen[st];
        float hi_ = FMAX(hu_, hd_), lo_ = FMIN(hu_, hd_);
        bool forward = hu_ >= hd_;
        float hw = FMAX(hi_ - crest, 0.f), hdw = FMAX(lo_ - crest, 0.f);
        float ratio = hw > 0.f ? hdw / FMAX(hw, 1.0e-9f) : 0.f;
        float sub = FPOW(FMAX(1.f - FPOW(ratio, 1.5f), 0.f), 0.385f);
        float mag = 0.f;
        if (kind == 1 || kind == 2) {
          mag = (coef * sq2g) * width * FPOW(hw, 1.5f) * sub;
        } else if (kind == 3 || kind == 4) {
          float head = FMAX(hi_ - FMAX(lo_, crest + 0.5f * opening), 0.f);
          float qo = coef * width * opening * sq2g * FSQRT(head);
          float qw = (0.385f * sq2g) * width * FPOW(hw, 1.5f) * sub;
          mag = opening > 0.f ? FMIN(qw, qo) : 0.f;
        } else if (kind == 5) {
          float dup = FMAX(hi_ - crest, 0.f);
          float aeff = width * FMIN(dup, opening);
          mag = aeff * sq2g * FSQRT(FMAX(hi_ - FMAX(lo_, crest), 0.f) / FMAX(coef, 1.f));
        }
        float sg = forward ? mag : -mag;
        if (kind == 2 || kind == 4) sg = FMAX(sg, 0.f);
        qn = kind == 6 ? (hu_ > crest ? sf[o_spump + st] : 0.f) : sg;
      }
      qnew[l] = qn;
    }
    BARRIER();
    if (slim && ip[9] > 0) {   // structure head cap: monotone iterations to convergence + final clamp (S2/S3, N2)
      const int n_st = ip[9];
      for (int st = TID; st < n_st; st += NT) { int l = si[ip[33] + st]; la[l] = qnew[l]; ss[l] = 1.f; }
      BARRIER();
      for (int it = 0; it < 64; ++it) {
        float lmove = 0.f;
        for (int st = TID; st < n_st; st += NT) {
          int l = si[ip[33] + st];
          if (si[o_skind + st] == 6) continue;
          float q = la[l];
          if (q == 0.f) { ss[l] = 0.f; continue; }
          int uu = si[o_up + l], dd = si[o_dn + l];
          float iu_, id_; FA_INV_PLAN(uu, iu_); FA_INV_PLAN(dd, id_);
          float sinv = iu_ + id_;
          if (sinv <= 0.f) continue;
          float nu = 0.f, nd = 0.f, cu = 0.f, rq = 0.f;
          for (int p = si[o_ptr + uu]; p < si[o_ptr + uu + 1]; ++p) {
            int e = si[o_inc + p]; int k = e >> 1; bool is_dn = (e & 1) != 0;
            float qk = qnew[k], c = is_dn ? qk : -qk;
            nu += c;
            int sk = si[o_lst + k];
            if (sk >= 0 && si[o_skind + sk] != 6 && (is_dn ? si[o_up + k] : si[o_dn + k]) == dd) { cu += c; rq += FABS(la[k]) * dt; }
          }
          for (int p = si[o_ptr + dd]; p < si[o_ptr + dd + 1]; ++p) {
            int e = si[o_inc + p]; int k = e >> 1; bool is_dn = (e & 1) != 0;
            float qk = qnew[k];
            nd += is_dn ? qk : -qk;
          }
          if (has_inflow) { nu += inflow[uu]; nd += inflow[dd]; }
          float dh0 = hn[uu] - hn[dd];
          float dh = dh0 + dt * ((nu - cu) * iu_ - (nd + cu) * id_) - 0.5f * dh0;
          float vcap = FMAX(q > 0.f ? dh : -dh, 0.f) / sinv;
          float fnew = FMIN(ss[l], FMIN(1.f, vcap / FMAX(rq, 1.0e-30f)));
          lmove = FMAX(lmove, ss[l] - fnew);
          ss[l] = fnew;
        }
        BARRIER();
        for (int st = TID; st < n_st; st += NT) { int l = si[ip[33] + st]; if (si[o_skind + st] != 6) qnew[l] = la[l] * ss[l]; }
        red[TID] = lmove;
        BARRIER();
        for (int s2 = NT / 2; s2 > 0; s2 >>= 1) { if (TID < s2) red[TID] = FMAX(red[TID], red[TID + s2]); BARRIER(); }
        bool done_ = red[0] <= 1.0e-6f;
        BARRIER();
        if (done_) break;
      }
      // final clamp: a group whose head would still change sign over the sub-step passes nothing
      for (int st = TID; st < n_st; st += NT) {
        int l = si[ip[33] + st];
        if (si[o_skind + st] == 6 || qnew[l] == 0.f) continue;
        int uu = si[o_up + l], dd = si[o_dn + l];
        float iu_, id_; FA_INV_PLAN(uu, iu_); FA_INV_PLAN(dd, id_);
        if (iu_ + id_ <= 0.f) continue;
        float nu = 0.f, nd = 0.f;
        for (int p = si[o_ptr + uu]; p < si[o_ptr + uu + 1]; ++p) { int e = si[o_inc + p]; int k = e >> 1; nu += (e & 1) ? qnew[k] : -qnew[k]; }
        for (int p = si[o_ptr + dd]; p < si[o_ptr + dd + 1]; ++p) { int e = si[o_inc + p]; int k = e >> 1; nd += (e & 1) ? qnew[k] : -qnew[k]; }
        if (has_inflow) { nu += inflow[uu]; nd += inflow[dd]; }
        float dh0 = hn[uu] - hn[dd], after = dh0 + dt * (nu * iu_ - nd * id_);
        ss[l] = (after * dh0 < 0.f) ? 0.f : 1.f;
      }
      BARRIER();
      for (int st = TID; st < n_st; st += NT) { int l = si[ip[33] + st]; if (si[o_skind + st] != 6 && ss[l] == 0.f) qnew[l] = 0.f; }
      BARRIER();
    }
    // P3: donor limit per node
    for (int i = TID; i < n_nodes; i += NT) {
      float req = 0.f;
      for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
        int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
        float q = qnew[l];
        req += is_dn ? FMAX(-q, 0.f) * dt : FMAX(q, 0.f) * dt;
      }
      float vol = FMAX(v_out[i], 0.f);
      if (has_inflow) { float f = inflow[i]; vol += FMAX(f, 0.f) * dt; req += FMAX(-f, 0.f) * dt; }
      sc[i] = FMIN(1.f, vol / FMAX(req, 1.0e-12f));
    }
    BARRIER();
    // P4: limited discharge
    for (int l = TID; l < n_links; l += NT) {
      float q = qnew[l];
      int dnr = q >= 0.f ? si[o_up + l] : si[o_dn + l];
      q_out[l] = q * sc[dnr];
    }
    BARRIER();
    // P5: continuity; fixed-level nodes are reset to their level's volume (boundary inflow)
    for (int i = TID; i < n_nodes; i += NT) {
      float net = 0.f;
      for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
        int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
        float qd = q_out[l] * dt;
        net += is_dn ? qd : -qd;
      }
      if (has_inflow) { float f = inflow[i]; net += (f < 0.f ? f * sc[i] : f) * dt; }
      float vn = FMAX(v_out[i] + net, 0.f);
      if (si[o_fix + i] >= 0) {
        float h = hn[i];
        float z0 = sf[o_nz0 + i], dz = sf[o_ndz + i];
        float s = FMAX((h - z0) / dz, 0.f);
        int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
        float fr = s - (float)i0;
        int base = o_nvol + i * K + i0;
        float target = sf[base] + fr * (sf[base + 1] - sf[base]);
        bsum += target - vn;
        vn = target;
      }
      v_out[i] = vn;
    }
    BARRIER();
  }
  bpart[TID] = bsum;
"""

_METAL_PRE = r"""
  const int TID = int(thread_position_in_threadgroup.x);
  const int NT = int(threads_per_threadgroup.x);
  threadgroup float red[1024];
"""
_METAL_HEADER = r"""
#define BARRIER() threadgroup_barrier(metal::mem_flags::mem_device)
#define FMAX(a, b) metal::max((a), (b))
#define FMIN(a, b) metal::min((a), (b))
#define FABS(a) metal::abs(a)
#define FSQRT(a) metal::sqrt(a)
#define FPOW(a, b) metal::pow((a), (b))
#define FFLOOR(a) metal::floor(a)
"""

_CUDA_SOURCE = r"""
#define BARRIER() __syncthreads()
#define FMAX(a, b) fmaxf((a), (b))
#define FMIN(a, b) fminf((a), (b))
#define FABS(a) fabsf(a)
#define FSQRT(a) sqrtf(a)
#define FPOW(a, b) powf((a), (b))
#define FFLOOR(a) floorf(a)
extern "C" __global__ void network_multistep(
    const float* __restrict__ vin, const float* __restrict__ qin, const float* __restrict__ inflow,
    const float* __restrict__ fixa, const float* __restrict__ fixb, const float* __restrict__ sopen,
    const float* __restrict__ sf, const int* __restrict__ si, const float* __restrict__ fp, const int* __restrict__ ip,
    float* v_out, float* q_out, float* hn, float* la, float* lwet, float* ss, float* nnum, float* nden,
    float* qnew, float* sc, float* bpart) {
  const int TID = threadIdx.x;
  const int NT = blockDim.x;
  __shared__ float red[1024];
""" + _BODY + "\n}\n"

_NAMES_IN = ["vin", "qin", "inflow", "fixa", "fixb", "sopen", "sf", "si", "fp", "ip"]
_NAMES_OUT = ["v_out", "q_out", "hn", "la", "lwet", "ss", "nnum", "nden", "qnew", "sc", "bpart"]


def enabled(xp: Any) -> bool:
    name = xp.__name__
    if name == "mlx.core":
        if getattr(xp, "__floodastra_cupy_shim__", False):
            return False
        return os.environ.get("FLOODASTRA_METAL_FUSED", "1") != "0"
    if name == "cupy":
        return os.environ.get("FLOODASTRA_CUDA_FUSED", "1") != "0"
    return False


@lru_cache(maxsize=1)
def _metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(name="floodastra_network_multistep", input_names=_NAMES_IN,
                                output_names=_NAMES_OUT, header=_METAL_HEADER, source=_METAL_PRE + _BODY)


@lru_cache(maxsize=1)
def _cuda_kernel() -> Any:
    import cupy as cp

    return cp.RawModule(code=_CUDA_SOURCE, options=("-std=c++14",)).get_function("network_multistep")


def _host(x: Any) -> np.ndarray:
    return np.asarray(x.get() if hasattr(x, "get") else x)


class FusedNetwork:
    """Packed static network arrays for the multistep kernel (built once per network)."""

    def __init__(self, arr: Any, structures: Any | None, fixed_level_nodes: Any | None) -> None:
        xp = arr.xp
        self.xp = xp
        self.arr = arr
        n, m, K = arr.n_nodes, arr.n_links, arr.levels
        up = _host(arr.link_up).astype(np.int64)
        dn = _host(arr.link_dn).astype(np.int64)
        # incidence list per node: entries link * 2 + is_dn, links in increasing order
        owner = np.concatenate([up, dn])
        code = np.concatenate([np.arange(m) * 2, np.arange(m) * 2 + 1])
        order = np.lexsort((code, owner))
        inc = code[order]
        ptr = np.zeros(n + 1, np.int64)
        np.add.at(ptr, owner + 1, 1)
        ptr = np.cumsum(ptr)
        fixed_slot = np.full(n, -1, np.int64)
        self.n_fixed = 0
        if fixed_level_nodes is not None:
            fx = _host(fixed_level_nodes).astype(np.int64)
            fixed_slot[fx] = np.arange(fx.size)
            self.n_fixed = int(fx.size)
        link_struct = np.full(m, -1, np.int64)
        ns = 0 if structures is None else int(structures.link.shape[0])
        slink = np.zeros(1, np.int64)
        if ns:
            link_struct[_host(structures.link).astype(np.int64)] = np.arange(ns)
            slink = _host(structures.link).astype(np.int64)
            s_kind = _host(structures.kind).astype(np.int64)
            s_float = [_host(structures.crest), _host(structures.width), _host(structures.coef),
                       _host(structures.pump_rate)]
        else:
            s_kind = np.zeros(1, np.int64)
            s_float = [np.zeros(1)] * 4
        self.structures = structures if ns else None
        conv = arr.link_conveyance
        width = arr.link_width
        fparts = [_host(arr.node_z0), _host(arr.node_dz), _host(arr.node_vol).reshape(-1), _host(arr.link_len),
                  _host(arr.link_n), _host(arr.link_z0), _host(arr.link_dz), _host(arr.link_area).reshape(-1),
                  _host(arr.link_radius).reshape(-1),
                  np.zeros(1) if conv is None else _host(conv).reshape(-1),
                  np.zeros(1) if width is None else _host(width).reshape(-1), *s_float]
        foff = np.cumsum([0] + [p.size for p in fparts])
        iparts = [up, dn, ptr, inc, fixed_slot, link_struct, s_kind, slink]
        ioff = np.cumsum([0] + [p.size for p in iparts])
        self.o_slink = int(ioff[7])                           # structure -> link (appended to ip at launch)
        self.sf = xp.array(np.concatenate([np.asarray(p, np.float64) for p in fparts]).astype(np.float32))
        self.si = xp.array(np.concatenate(iparts).astype(np.int32))
        self.static_ip = [n, m, K, 0, 0, int(conv is not None), 0, 0, 0, ns,
                          *[int(o) for o in foff[:15]], *[int(o) for o in ioff[:7]]]
        self.has_width = width is not None
        threads = 32
        while threads < min(max(n, m), MAX_THREADS):
            threads *= 2
        self.threads = threads
        f32 = xp.float32
        self.dummy = xp.zeros((2,), dtype=f32)

    def advance(self, state: Any, dt: float, n_sub: int, node_inflow_m3ps: Any | None = None,
                fixed_start_m: Any | None = None, fixed_end_m: Any | None = None, min_depth_m: float = 1.0e-3,
                structure_limit: bool = False):
        """``n_sub`` network sub-steps of ``dt``; returns (NetworkState, boundary_in_m3 device scalar)."""
        from floodastra.physics import network1d as n1
        from floodastra.physics.structures import GRAVITY as SG

        xp = self.xp
        arr = self.arr
        if n1.FACE_LEVEL_MODE not in ("max", "upwind"):
            raise ValueError(f"unknown FACE_LEVEL_MODE {n1.FACE_LEVEL_MODE}")
        if n1.FROUDE_LIMIT is not None and not self.has_width:
            raise ValueError("FROUDE_LIMIT needs link_width tables")
        ip = list(self.static_ip)
        ip[3] = int(n_sub)
        ip[4] = int(node_inflow_m3ps is not None)
        ip[6] = int(bool(n1.ADVECTION))
        ip[7] = int(n1.FACE_LEVEL_MODE == "upwind")
        ip[8] = int(n1.FROUDE_LIMIT is not None)
        ip.append(int(bool(structure_limit)))
        ip.append(self.o_slink)
        fp = [dt, min_depth_m, 0.0 if n1.FROUDE_LIMIT is None else float(n1.FROUDE_LIMIT), n1.GRAVITY,
              math.sqrt(2.0 * SG)]
        n, m = arr.n_nodes, arr.n_links

        def pad(a: Any | None) -> Any:
            if a is None:
                return self.dummy
            a = a.astype(xp.float32)
            return a if int(a.shape[0]) >= 2 else xp.concatenate([a, xp.zeros((2 - int(a.shape[0]),), dtype=xp.float32)])

        if self.n_fixed and (fixed_start_m is None or fixed_end_m is None):
            raise ValueError("fixed-level nodes need fixed_start_m and fixed_end_m")
        fixa, fixb = pad(fixed_start_m), pad(fixed_end_m)
        sopen = self.dummy if self.structures is None else pad(self.structures.opening)
        inflow = self.dummy if node_inflow_m3ps is None else pad(node_inflow_m3ps)
        vin, qin = pad(state.volume_m3), pad(state.q_m3ps)
        nt = self.threads
        shapes = [(max(n, 2),), (max(m, 2),), (max(n, 2),), (max(m, 2),), (max(m, 2),), (max(m, 2),),
                  (max(n, 2),), (max(n, 2),), (max(m, 2),), (max(n, 2),), (nt,)]
        if xp.__name__ == "mlx.core":
            import mlx.core as mx

            outs = _metal_kernel()(
                inputs=[vin, qin, inflow, fixa, fixb, sopen, self.sf, self.si,
                        mx.array(fp, dtype=mx.float32), mx.array(ip, dtype=mx.int32)],
                grid=(nt, 1, 1), threadgroup=(nt, 1, 1),
                output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes))
            v, q, bpart = outs[0], outs[1], outs[10]
        else:
            import cupy as cp

            outs = [cp.empty(s, cp.float32) for s in shapes]
            kern = _cuda_kernel()
            cap = int(kern.max_threads_per_block)          # register-limited (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES)
            while nt > cap:
                nt //= 2
            outs[10] = cp.empty((nt,), cp.float32)
            kern((1,), (nt,), (vin, qin, inflow, fixa, fixb, sopen, self.sf, self.si,
                                         cp.asarray(np.asarray(fp, np.float32)), cp.asarray(np.asarray(ip, np.int32)),
                                         *outs))
            v, q, bpart = outs[0], outs[1], outs[10]
        v = v[:n] if int(v.shape[0]) != n else v
        q = q[:m] if int(q.shape[0]) != m else q
        return n1.NetworkState(v, q), xp.sum(bpart)


# ----------------------------------------------------------------------------------------------
# Semi-implicit network step, fused (ADR-0018): reference ``physics.network_implicit``. The same
# single-threadgroup layout; Newton on the storage law with a Jacobi-PCG inner solve; reductions
# in threadgroup memory. ip[3] = number of semi-implicit steps; fp[5..7] = Newton tol (m),
# CG relative tol, unused; ip[32], ip[33] = max Newton, max CG iterations.
_SI_BODY = r"""
#ifndef FA_INV_PLAN
// 1 / plan area dV/dH of node I at its current volume (0 for fixed-level nodes)
#define FA_INV_PLAN(I, OUT) { int fs_ = si[o_fix + (I)]; if (fs_ >= 0) OUT = 0.f; else { \
  float v_ = FMAX(v_out[(I)], 0.f); int b_ = o_nvol + (I) * K; int lo_ = 0, hi2_ = K; \
  while (lo_ < hi2_) { int md_ = (lo_ + hi2_) >> 1; if (sf[b_ + md_] <= v_) lo_ = md_ + 1; else hi2_ = md_; } \
  int j_ = lo_ - 1; j_ = j_ < 0 ? 0 : (j_ > K - 2 ? K - 2 : j_); \
  OUT = sf[o_ndz + (I)] / FMAX(sf[b_ + j_ + 1] - sf[b_ + j_], 1.0e-6f * sf[o_ndz + (I)]); } }
#define FA_STRUCT_RELAX(Q, U, D, HU, HD) { float iu_, id_; FA_INV_PLAN(U, iu_); FA_INV_PLAN(D, id_); \
  float cap_ = FABS((HU) - (HD)) / FMAX(iu_ + id_, 1.0e-30f); \
  Q = FMIN(FMAX(Q, -cap_ / dt), cap_ / dt); }
#endif
  const int n_nodes = ip[0], n_links = ip[1], K = ip[2], n_sub = ip[3];
  const int has_inflow = ip[4], has_conv = ip[5], advection = ip[6], face_upwind = ip[7];
  const int o_nz0 = ip[10], o_ndz = ip[11], o_nvol = ip[12], o_llen = ip[13], o_ln = ip[14];
  const int o_lz0 = ip[15], o_ldz = ip[16], o_larea = ip[17], o_lrad = ip[18], o_lconv = ip[19];
  const int o_scr = ip[21], o_swid = ip[22], o_scoef = ip[23], o_spump = ip[24];
  const int o_up = ip[25], o_dn = ip[26], o_ptr = ip[27], o_inc = ip[28], o_fix = ip[29];
  const int o_lst = ip[30], o_skind = ip[31];
  const int max_newton = ip[32], max_cg = ip[33], slim = ip[36];
  const float dt = fp[0], md = fp[1], g = fp[3], sq2g = fp[4], ntol = fp[5], cgtol = fp[6];
  float bsum = 0.f;
  for (int i = TID; i < n_nodes; i += NT) v_out[i] = vin[i];
  for (int l = TID; l < n_links; l += NT) q_out[l] = qin[l];
  BARRIER();
  for (int k = 0; k < n_sub; ++k) {
    const float wfix = (float)(k + 1) / (float)n_sub;
    // P1: node levels at time n (fixed nodes: the level at the end of this sub-step)
    for (int i = TID; i < n_nodes; i += NT) {
      int fs = si[o_fix + i];
      float h;
      if (fs >= 0) {
        float a = fixa[fs], b = fixb[fs];
        h = a + wfix * (b - a);
      } else {
        float v = FMAX(v_out[i], 0.f);
        int base = o_nvol + i * K;
        int lo = 0, hi = K;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (sf[base + mid] <= v) lo = mid + 1; else hi = mid; }
        int i0 = lo - 1; i0 = i0 < 0 ? 0 : (i0 > K - 2 ? K - 2 : i0);
        float v0 = sf[base + i0], v1 = sf[base + i0 + 1];
        h = sf[o_nz0 + i] + ((float)i0 + (v - v0) / FMAX(v1 - v0, 1.0e-12f)) * sf[o_ndz + i];
      }
      hn[i] = h;
    }
    BARRIER();
    // P2a: face area and advection speed
    for (int l = TID; l < n_links; l += NT) {
      float hu_ = hn[si[o_up + l]], hd_ = hn[si[o_dn + l]], q = q_out[l];
      float face;
      if (face_upwind) { bool fw = q != 0.f ? q > 0.f : hu_ >= hd_; face = fw ? hu_ : hd_; } else face = FMAX(hu_, hd_);
      float z0 = sf[o_lz0 + l], dz = sf[o_ldz + l];
      float s = FMAX((face - z0) / dz, 0.f);
      int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
      float fr = s - (float)i0;
      int base = l * K + i0;
      float area = FMAX(sf[o_larea + base] + fr * (sf[o_larea + base + 1] - sf[o_larea + base]), 1.0e-9f);
      bool wet = face - z0 > md;
      la[l] = area; lwet[l] = wet ? 1.f : 0.f; ss[l] = wet ? FABS(q) / area : 0.f;
    }
    BARRIER();
    if (advection) {
      for (int i = TID; i < n_nodes; i += NT) {
        float num = 0.f, den = 0.f;
        for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
          int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
          float q = q_out[l]; float into = is_dn ? FMAX(q, 0.f) : FMAX(-q, 0.f);
          num += into * ss[l]; den += into;
        }
        nnum[i] = num; nden[i] = den;
      }
      BARRIER();
    }
    // P2b: c (explicit part) and d (implicit head coefficient) per link
    for (int l = TID; l < n_links; l += NT) {
      int u = si[o_up + l], d_ = si[o_dn + l];
      float hu_ = hn[u], hd_ = hn[d_], q = q_out[l];
      float face;
      if (face_upwind) { bool fw = q != 0.f ? q > 0.f : hu_ >= hd_; face = fw ? hu_ : hd_; } else face = FMAX(hu_, hd_);
      float z0 = sf[o_lz0 + l], dz = sf[o_ldz + l];
      float s = FMAX((face - z0) / dz, 0.f);
      int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
      float fr = s - (float)i0;
      int base = l * K + i0;
      float area = la[l];
      bool wet = lwet[l] > 0.5f;
      float len = sf[o_llen + l];
      float friction;
      if (has_conv) {
        float conv = sf[o_lconv + base] + fr * (sf[o_lconv + base + 1] - sf[o_lconv + base]);
        friction = 1.f + g * dt * FABS(q) * area / FMAX(conv * conv, 1.0e-12f);
      } else {
        float radius = FMAX(sf[o_lrad + base] + fr * (sf[o_lrad + base + 1] - sf[o_lrad + base]), 1.0e-6f);
        float nn = sf[o_ln + l];
        friction = 1.f + g * dt * nn * nn * FABS(q) / (area * FPOW(radius, 4.f / 3.f));
      }
      float mom = q;
      if (advection) {
        float sl = ss[l]; int dnr = q >= 0.f ? u : d_;
        float den = nden[dnr];
        float sup = den > 0.f ? nnum[dnr] / FMAX(den, 1.0e-12f) : sl;
        float adv = area * sl * (sl - sup) / len;
        mom = mom - (q >= 0.f ? adv : -adv) * dt;
      }
      float cl = wet ? mom / friction : 0.f;
      float dl = wet ? g * area * dt / (len * friction) : 0.f;
      int st = si[o_lst + l];
      if (st >= 0) {
        int kind = si[o_skind + st];
        float crest = sf[o_scr + st], width = sf[o_swid + st], coef = sf[o_scoef + st], opening = sopen[st];
        float hi_ = FMAX(hu_, hd_), lo_ = FMIN(hu_, hd_);
        bool forward = hu_ >= hd_;
        float hw = FMAX(hi_ - crest, 0.f), hdw = FMAX(lo_ - crest, 0.f);
        float ratio = hw > 0.f ? hdw / FMAX(hw, 1.0e-9f) : 0.f;
        float sub = FPOW(FMAX(1.f - FPOW(ratio, 1.5f), 0.f), 0.385f);
        float mag = 0.f;
        if (kind == 1 || kind == 2) mag = (coef * sq2g) * width * FPOW(hw, 1.5f) * sub;
        else if (kind == 3 || kind == 4) {
          float head = FMAX(hi_ - FMAX(lo_, crest + 0.5f * opening), 0.f);
          float qo = coef * width * opening * sq2g * FSQRT(head);
          float qw = (0.385f * sq2g) * width * FPOW(hw, 1.5f) * sub;
          mag = opening > 0.f ? FMIN(qw, qo) : 0.f;
        } else if (kind == 5) {
          float dup = FMAX(hi_ - crest, 0.f);
          mag = width * FMIN(dup, opening) * sq2g * FSQRT(FMAX(hi_ - FMAX(lo_, crest), 0.f) / FMAX(coef, 1.f));
        }
        float sg = forward ? mag : -mag;
        if (kind == 2 || kind == 4) sg = FMAX(sg, 0.f);
        cl = kind == 6 ? (hu_ > crest ? sf[o_spump + st] : 0.f) : sg;
        dl = 0.f;
      }
      cq[l] = cl; dw[l] = dt * dl;     // dw: Laplacian weight dt * d
    }
    BARRIER();
    if (slim && ip[9] > 0) {   // structure head cap: monotone iterations to convergence + final clamp (S2/S3, N2)
      const int n_st = ip[9];
      for (int st = TID; st < n_st; st += NT) { int l = si[ip[37] + st]; la[l] = cq[l]; ss[l] = 1.f; }
      BARRIER();
      for (int it = 0; it < 64; ++it) {
        float lmove = 0.f;
        for (int st = TID; st < n_st; st += NT) {
          int l = si[ip[37] + st];
          if (si[o_skind + st] == 6) continue;
          float q = la[l];
          if (q == 0.f) { ss[l] = 0.f; continue; }
          int uu = si[o_up + l], dd = si[o_dn + l];
          float iu_, id_; FA_INV_PLAN(uu, iu_); FA_INV_PLAN(dd, id_);
          float sinv = iu_ + id_;
          if (sinv <= 0.f) continue;
          float nu = 0.f, nd = 0.f, cu = 0.f, rq = 0.f;
          for (int p = si[o_ptr + uu]; p < si[o_ptr + uu + 1]; ++p) {
            int e = si[o_inc + p]; int k = e >> 1; bool is_dn = (e & 1) != 0;
            float qk = cq[k], c = is_dn ? qk : -qk;
            nu += c;
            int sk = si[o_lst + k];
            if (sk >= 0 && si[o_skind + sk] != 6 && (is_dn ? si[o_up + k] : si[o_dn + k]) == dd) { cu += c; rq += FABS(la[k]) * dt; }
          }
          for (int p = si[o_ptr + dd]; p < si[o_ptr + dd + 1]; ++p) {
            int e = si[o_inc + p]; int k = e >> 1; bool is_dn = (e & 1) != 0;
            float qk = cq[k];
            nd += is_dn ? qk : -qk;
          }
          if (has_inflow) { nu += inflow[uu]; nd += inflow[dd]; }
          float dh0 = hn[uu] - hn[dd];
          float dh = dh0 + dt * ((nu - cu) * iu_ - (nd + cu) * id_) - 0.5f * dh0;
          float vcap = FMAX(q > 0.f ? dh : -dh, 0.f) / sinv;
          float fnew = FMIN(ss[l], FMIN(1.f, vcap / FMAX(rq, 1.0e-30f)));
          lmove = FMAX(lmove, ss[l] - fnew);
          ss[l] = fnew;
        }
        BARRIER();
        for (int st = TID; st < n_st; st += NT) { int l = si[ip[37] + st]; if (si[o_skind + st] != 6) cq[l] = la[l] * ss[l]; }
        red[TID] = lmove;
        BARRIER();
        for (int s2 = NT / 2; s2 > 0; s2 >>= 1) { if (TID < s2) red[TID] = FMAX(red[TID], red[TID + s2]); BARRIER(); }
        bool done_ = red[0] <= 1.0e-6f;
        BARRIER();
        if (done_) break;
      }
      // final clamp: a group whose head would still change sign over the sub-step passes nothing
      for (int st = TID; st < n_st; st += NT) {
        int l = si[ip[37] + st];
        if (si[o_skind + st] == 6 || cq[l] == 0.f) continue;
        int uu = si[o_up + l], dd = si[o_dn + l];
        float iu_, id_; FA_INV_PLAN(uu, iu_); FA_INV_PLAN(dd, id_);
        if (iu_ + id_ <= 0.f) continue;
        float nu = 0.f, nd = 0.f;
        for (int p = si[o_ptr + uu]; p < si[o_ptr + uu + 1]; ++p) { int e = si[o_inc + p]; int k = e >> 1; nu += (e & 1) ? cq[k] : -cq[k]; }
        for (int p = si[o_ptr + dd]; p < si[o_ptr + dd + 1]; ++p) { int e = si[o_inc + p]; int k = e >> 1; nd += (e & 1) ? cq[k] : -cq[k]; }
        if (has_inflow) { nu += inflow[uu]; nd += inflow[dd]; }
        float dh0 = hn[uu] - hn[dd], after = dh0 + dt * (nu * iu_ - nd * id_);
        ss[l] = (after * dh0 < 0.f) ? 0.f : 1.f;
      }
      BARRIER();
      for (int st = TID; st < n_st; st += NT) { int l = si[ip[37] + st]; if (si[o_skind + st] != 6 && ss[l] == 0.f) cq[l] = 0.f; }
      BARRIER();
    }

    // P3: explicit outflow limiter (positivity); avail kept in sc for the final limiter
    for (int i = TID; i < n_nodes; i += NT) {
      float out = 0.f;
      for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
        int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
        float c = cq[l];
        out += is_dn ? FMAX(-c, 0.f) * dt : FMAX(c, 0.f) * dt;
      }
      float av = FMAX(v_out[i], 0.f);
      if (has_inflow) { float f = inflow[i]; av += FMAX(f, 0.f) * dt; out += FMAX(-f, 0.f) * dt; }
      sc[i] = FMIN(1.f, av / FMAX(out, 1.0e-12f));
      avl[i] = av;
    }
    BARRIER();
    for (int l = TID; l < n_links; l += NT) {
      float c = cq[l];
      cq[l] = c * sc[c >= 0.f ? si[o_up + l] : si[o_dn + l]];
    }
    BARRIER();
    // P5: right-hand side b, free flag, Newton start x = h
    for (int i = TID; i < n_nodes; i += NT) {
      float bi = FMAX(v_out[i], 0.f);
      float net = 0.f;
      for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
        int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
        net += is_dn ? cq[l] : -cq[l];
      }
      if (has_inflow) { float f = inflow[i]; net += f < 0.f ? f * sc[i] : f; }
      bb[i] = bi + dt * net;
      xx[i] = hn[i];
    }
    BARRIER();
    for (int it = 0; it < max_newton; ++it) {
      // residual, plan area, diagonal
      float lmax = 0.f;
      for (int i = TID; i < n_nodes; i += NT) {
        float x = xx[i];
        float z0 = sf[o_nz0 + i], dz = sf[o_ndz + i];
        float s = FMAX((x - z0) / dz, 0.f);
        int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
        float fr = s - (float)i0;
        int base = o_nvol + i * K + i0;
        float vol = sf[base] + fr * (sf[base + 1] - sf[base]);
        float bp = FMAX((sf[base + 1] - sf[base]) / dz, 1.0e-6f);
        float lx = 0.f, wsum = 0.f;
        for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
          int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
          int other = is_dn ? si[o_up + l] : si[o_dn + l];
          float w = dw[l];
          lx += w * (x - xx[other]); wsum += w;
        }
        float fr_ = si[o_fix + i] >= 0 ? 0.f : 1.f;
        float res = (vol + lx - bb[i]) * fr_;
        rr[i] = -res; bpl[i] = bp; dg[i] = bp + wsum; ffl[i] = fr_; dx[i] = 0.f;
        lmax = FMAX(lmax, FABS(res) / bp);
      }
      red[TID] = lmax;
      BARRIER();
      for (int s2 = NT / 2; s2 > 0; s2 >>= 1) { if (TID < s2) red[TID] = FMAX(red[TID], red[TID + s2]); BARRIER(); }
      float rmax = red[0];
      BARRIER();
      if (rmax <= ntol) break;
      // PCG: (diag(bp) + L) dx = r
      float part = 0.f, part2 = 0.f;
      for (int i = TID; i < n_nodes; i += NT) {
        float zi = rr[i] / dg[i] * ffl[i]; zv[i] = zi; pv[i] = zi; part += rr[i] * zi; part2 += rr[i] * rr[i];
      }
      red[TID] = part; red2[TID] = part2;
      BARRIER();
      for (int s2 = NT / 2; s2 > 0; s2 >>= 1) { if (TID < s2) { red[TID] += red[TID + s2]; red2[TID] += red2[TID + s2]; } BARRIER(); }
      float rz = red[0], r0 = FSQRT(FMAX(red2[0], 1.0e-30f));
      BARRIER();
      for (int kk = 0; kk < max_cg; ++kk) {
        float pap_ = 0.f;
        for (int i = TID; i < n_nodes; i += NT) {
          float lp = 0.f, pi_ = pv[i];
          for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
            int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
            int other = is_dn ? si[o_up + l] : si[o_dn + l];
            lp += dw[l] * (pi_ - pv[other]);
          }
          float a = (bpl[i] * pi_ + lp) * ffl[i];
          apv[i] = a; pap_ += pi_ * a;
        }
        red[TID] = pap_;
        BARRIER();
        for (int s2 = NT / 2; s2 > 0; s2 >>= 1) { if (TID < s2) red[TID] += red[TID + s2]; BARRIER(); }
        float alpha = rz / FMAX(red[0], 1.0e-30f);
        BARRIER();
        float rr2 = 0.f, rzn = 0.f;
        for (int i = TID; i < n_nodes; i += NT) {
          dx[i] += alpha * pv[i];
          float r = rr[i] - alpha * apv[i];
          rr[i] = r;
          float zi = r / dg[i] * ffl[i];
          zv[i] = zi;
          rr2 += r * r; rzn += r * zi;
        }
        red[TID] = rr2; red2[TID] = rzn;
        BARRIER();
        for (int s2 = NT / 2; s2 > 0; s2 >>= 1) { if (TID < s2) { red[TID] += red[TID + s2]; red2[TID] += red2[TID + s2]; } BARRIER(); }
        float rnorm = FSQRT(red[0]), rz_new = red2[0];
        BARRIER();
        if (rnorm <= cgtol * r0) break;
        float beta = rz_new / FMAX(rz, 1.0e-30f);
        rz = rz_new;
        for (int i = TID; i < n_nodes; i += NT) pv[i] = zv[i] + beta * pv[i];
        BARRIER();
      }
      for (int i = TID; i < n_nodes; i += NT) xx[i] = FMAX(xx[i] + dx[i], sf[o_nz0 + i]);
      BARRIER();
    }
    // final flows from the heads, donor limit, exact continuity
    for (int l = TID; l < n_links; l += NT) {
      float dl = dw[l] / dt;
      q_out[l] = cq[l] - dl * (xx[si[o_dn + l]] - xx[si[o_up + l]]);
    }
    BARRIER();
    for (int i = TID; i < n_nodes; i += NT) {
      float out = 0.f;
      for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
        int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
        float q = q_out[l];
        out += is_dn ? FMAX(-q, 0.f) * dt : FMAX(q, 0.f) * dt;
      }
      if (has_inflow) out += FMAX(-inflow[i], 0.f) * dt;
      sc[i] = FMIN(1.f, avl[i] / FMAX(out, 1.0e-12f));
    }
    BARRIER();
    for (int l = TID; l < n_links; l += NT) {
      float q = q_out[l];
      q_out[l] = q * sc[q >= 0.f ? si[o_up + l] : si[o_dn + l]];
    }
    BARRIER();
    for (int i = TID; i < n_nodes; i += NT) {
      float net = 0.f;
      for (int p = si[o_ptr + i]; p < si[o_ptr + i + 1]; ++p) {
        int e = si[o_inc + p]; int l = e >> 1; bool is_dn = (e & 1) != 0;
        float qd = q_out[l] * dt;
        net += is_dn ? qd : -qd;
      }
      if (has_inflow) { float f = inflow[i]; net += (f < 0.f ? f * sc[i] : f) * dt; }
      float vn = FMAX(v_out[i] + net, 0.f);
      if (si[o_fix + i] >= 0) {
        float x = xx[i];
        float z0 = sf[o_nz0 + i], dz = sf[o_ndz + i];
        float s = FMAX((x - z0) / dz, 0.f);
        int i0 = (int)FFLOOR(s); i0 = i0 > K - 2 ? K - 2 : i0;
        float fr = s - (float)i0;
        int base = o_nvol + i * K + i0;
        float target = sf[base] + fr * (sf[base + 1] - sf[base]);
        bsum += target - vn;
        vn = target;
      }
      v_out[i] = vn;
    }
    BARRIER();
  }
  bpart[TID] = bsum;
"""

_SI_NODE_SCR = ["hn", "nnum", "nden", "sc", "avl", "bb", "xx", "rr", "bpl", "dg", "ffl", "dx", "zv", "pv", "apv"]
_SI_LINK_SCR = ["la", "lwet", "ss", "cq", "dw"]
_SI_NAMES_OUT = ["v_out", "q_out", "scr", "bpart"]


def _si_pointers(device_kw: str) -> str:
    """Scratch arrays as pointers into one buffer (Metal binds at most 31 buffers); offsets in ip[34], ip[35]."""
    lines = [f"  const int sn = ip[34], sm = ip[35];"]
    for k, name in enumerate(_SI_NODE_SCR):
        lines.append(f"  {device_kw}float* {name} = scr + {k} * sn;")
    base = len(_SI_NODE_SCR)
    for k, name in enumerate(_SI_LINK_SCR):
        lines.append(f"  {device_kw}float* {name} = scr + {base} * sn + {k} * sm;")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=1)
def _metal_si_kernel() -> Any:
    import mlx.core as mx

    pre = _METAL_PRE + "  threadgroup float red2[1024];\n" + _si_pointers("device ")
    return mx.fast.metal_kernel(name="floodastra_network_semi_implicit", input_names=_NAMES_IN,
                                output_names=_SI_NAMES_OUT, header=_METAL_HEADER.replace(
                                    "mem_flags::mem_device)", "mem_flags::mem_device | metal::mem_flags::mem_threadgroup)"),
                                source=pre + _SI_BODY)


@lru_cache(maxsize=1)
def _cuda_si_kernel() -> Any:
    import cupy as cp

    src = _CUDA_SOURCE.split('extern "C"')[0] + '''extern "C" __global__ void network_semi_implicit(
    const float* __restrict__ vin, const float* __restrict__ qin, const float* __restrict__ inflow,
    const float* __restrict__ fixa, const float* __restrict__ fixb, const float* __restrict__ sopen,
    const float* __restrict__ sf, const int* __restrict__ si, const float* __restrict__ fp, const int* __restrict__ ip,
    float* v_out, float* q_out, float* scr, float* bpart) {
  const int TID = threadIdx.x;
  const int NT = blockDim.x;
  __shared__ float red[1024];
  __shared__ float red2[1024];
''' + _si_pointers("") + _SI_BODY + "\n}\n"
    return cp.RawModule(code=src, options=("-std=c++14",)).get_function("network_semi_implicit")


def semi_implicit_advance(fn: FusedNetwork, state: Any, dt: float, n_sub: int, node_inflow_m3ps: Any | None = None,
                          fixed_start_m: Any | None = None, fixed_end_m: Any | None = None,
                          min_depth_m: float = 1.0e-3, tol: float = 1.0e-5, cg_tol: float = 1.0e-5,
                          max_newton: int = 8, max_cg: int = 400, structure_limit: bool = False):
    """``n_sub`` fused semi-implicit steps of ``dt`` (ADR-0018); returns (NetworkState, boundary_in_m3)."""
    from floodastra.physics import network1d as n1
    from floodastra.physics.structures import GRAVITY as SG

    xp = fn.xp
    arr = fn.arr
    ip = list(fn.static_ip)
    ip[3] = int(n_sub)
    ip[4] = int(node_inflow_m3ps is not None)
    ip[6] = int(bool(n1.ADVECTION))
    ip[7] = int(n1.FACE_LEVEL_MODE == "upwind")
    n, m = arr.n_nodes, arr.n_links
    sn, sm = max(n, 2), max(m, 2)
    ip += [int(max_newton), int(max_cg), sn, sm, int(bool(structure_limit)), fn.o_slink]
    fp = [dt, min_depth_m, 0.0, n1.GRAVITY, math.sqrt(2.0 * SG), tol, cg_tol]
    n, m = arr.n_nodes, arr.n_links

    def pad(a: Any | None) -> Any:
        if a is None:
            return fn.dummy
        a = a.astype(xp.float32)
        return a if int(a.shape[0]) >= 2 else xp.concatenate([a, xp.zeros((2 - int(a.shape[0]),), dtype=xp.float32)])

    if fn.n_fixed and (fixed_start_m is None or fixed_end_m is None):
        raise ValueError("fixed-level nodes need fixed_start_m and fixed_end_m")
    fixa, fixb = pad(fixed_start_m), pad(fixed_end_m)
    sopen = fn.dummy if fn.structures is None else pad(fn.structures.opening)
    inflow = fn.dummy if node_inflow_m3ps is None else pad(node_inflow_m3ps)
    vin, qin = pad(state.volume_m3), pad(state.q_m3ps)
    nt = fn.threads
    if xp.__name__ == "cupy":
        kern = _cuda_si_kernel()
        while nt > int(kern.max_threads_per_block):
            nt //= 2
    shapes = [(sn,), (sm,), (len(_SI_NODE_SCR) * sn + len(_SI_LINK_SCR) * sm,), (nt,)]
    if xp.__name__ == "mlx.core":
        import mlx.core as mx

        outs = _metal_si_kernel()(
            inputs=[vin, qin, inflow, fixa, fixb, sopen, fn.sf, fn.si, mx.array(fp, dtype=mx.float32),
                    mx.array(ip, dtype=mx.int32)],
            grid=(nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes))
    else:
        import cupy as cp

        outs = [cp.empty(s, cp.float32) for s in shapes]
        kern((1,), (nt,), (vin, qin, inflow, fixa, fixb, sopen, fn.sf, fn.si, cp.asarray(np.asarray(fp, np.float32)),
                           cp.asarray(np.asarray(ip, np.int32)), *outs))
    v, q, bpart = outs[0], outs[1], outs[-1]
    v = v[:n] if int(v.shape[0]) != n else v
    q = q[:m] if int(q.shape[0]) != m else q
    return n1.NetworkState(v, q), xp.sum(bpart)
