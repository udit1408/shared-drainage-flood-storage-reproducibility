"""Fused CUDA implementation of one triangular HLL surface advance (CuPy backend).

Reference twin: ``floodastra.core.triangular_backend._advance_triangular_swe`` (array
code). A few kernels replace ~200 element-wise launches per step (ADR-0011):

  E. edge pass ``edge_flux_scatter``: gather states, boundary state, hydrostatic
     reconstruction + HLL, outflow-only suppression (``edge_flux``); adds the requested
     outgoing volume of each donor cell and scatters the contributions at full scale
     (one float4 atomic per cell: dh, dhu, dhv); boundary in/out volumes (float64, one
     atomic per warp). Nothing is stored per edge. Two empty active cells (h == 0 on
     both sides) give exactly zero and are skipped.
  L. cell pass ``limit_fix``: donor-volume limiting as a correction. A cell whose
     requested volume exceeds its water recomputes the edges it donates through (the same
     ``edge_flux`` code on the same inputs) and adds contribution(scale) - contribution(1)
     to both cells; usually a handful of cells per step.
  C. cell pass ``cell_pass_c``: conservative update (optionally compensated float32),
     friction, Heun average (order 2) and, on the last stage of a step, the
     rainfall/infiltration/evaporation update (``apply_sources``) with in-kernel volume sums.

Without ``cell_edges`` E/L fall back to the two-pass form (``edge_request`` then
``edge_scatter``, which recomputes the edge flux and applies the limited scale directly);
``FLOODASTRA_CUDA_EDGE_PASSES=2`` forces it.

Second order (``topology.spatial_order == 2``) adds pass G first: Green-Gauss gradients
of level, u and v over wet interior faces. With ``cell_edges`` it is a gather over a
cell-major copy of the face geometry (``grad_slots``), stored already divided by the cell
area and written only for cells that pass E can read it for; the edge passes then
reconstruct limited edge states as ``_muscl_edge_states``.

Float32 only; other dtypes fall back to the reference. Disable with
``FLOODASTRA_CUDA_FUSED=0``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

_SOURCE = r"""
#define BC_CLOSED 0
#define BC_REFLECTIVE 2
#define BC_STAGE 3
#define BC_OUTFLOW 4
#define META_BED_LINEAR 16
#define META_SO 8   // bit 3 of meta: second-order states allowed; bits 0-2: boundary code + 1
// Local time stepping (ADR-0014): compiled a second time with FA_LTS defined. Each edge has a
// level (eclass); lts = [stage, hb[0..7]]: an edge is evaluated iff (stage - 1) % hb[level] == 0 and
// then weighted by hb[level]; donor limiting reads the available depth hav. Without FA_LTS the
// preprocessed source is the R1.5 one.
#ifdef FA_LTS
#define LTS_PARAMS , const unsigned char* __restrict__ eclass, const int* __restrict__ lts, \
    const float* __restrict__ hav, const float* __restrict__ dstage, const float* __restrict__ lfrac
#define LTS_ARGS , eclass, lts, hav, dstage, lfrac
#define FA_AV hav
#else
#define LTS_PARAMS
#define LTS_ARGS
#define FA_AV h
#endif

__device__ __forceinline__ void hll(
    float h_l, float hu_l, float hv_l, float h_r, float hu_r, float hv_r,
    float nx, float ny, float g, float md, float shear_blend, float* f) {
  h_l = fmaxf(h_l, 0.f); h_r = fmaxf(h_r, 0.f);
  bool wl = h_l > md, wr = h_r > md;
  float u_l = wl ? hu_l / fmaxf(h_l, md) : 0.f, v_l = wl ? hv_l / fmaxf(h_l, md) : 0.f;
  float u_r = wr ? hu_r / fmaxf(h_r, md) : 0.f, v_r = wr ? hv_r / fmaxf(h_r, md) : 0.f;
  float un_l = u_l * nx + v_l * ny, un_r = u_r * nx + v_r * ny;
  float c_l = sqrtf(g * h_l), c_r = sqrtf(g * h_r);
  float p_l = 0.5f * g * h_l * h_l, p_r = 0.5f * g * h_r * h_r;
  float fh_l = h_l * un_l, fhu_l = hu_l * un_l + p_l * nx, fhv_l = hv_l * un_l + p_l * ny;
  float fh_r = h_r * un_r, fhu_r = hu_r * un_r + p_r * nx, fhv_r = hv_r * un_r + p_r * ny;
  float s_l = fminf(un_l - c_l, un_r - c_r), s_r = fmaxf(un_l + c_l, un_r + c_r);
  float d = s_r - s_l; float den = fabsf(d) > 1.0e-12f ? d : 1.f;
  float hh = (s_r * fh_l - s_l * fh_r + s_l * s_r * (h_r - h_l)) / den;
  float hhu = (s_r * fhu_l - s_l * fhu_r + s_l * s_r * (hu_r - hu_l)) / den;
  float hhv = (s_r * fhv_l - s_l * fhv_r + s_l * s_r * (hv_r - hv_l)) / den;
  // HLLC tangential momentum (twin of core/equations.py)
  float sden = h_r * (un_r - s_r) - h_l * (un_l - s_l);
  float s_star = fabsf(sden) > 1.0e-12f ? (s_l * h_r * (un_r - s_r) - s_r * h_l * (un_l - s_l)) / sden : 0.f;
  float ut_l = -u_l * ny + v_l * nx, ut_r = -u_r * ny + v_r * nx;
  float d_t = (ut_l != 0.f || ut_r != 0.f) ? hh * (s_star >= 0.f ? ut_l : ut_r) - (-hhu * ny + hhv * nx) : 0.f;
  d_t *= shear_blend;
  hhu = hhu - d_t * ny;
  hhv = hhv + d_t * nx;
  bool dry = !(wl || wr);
  f[0] = dry ? 0.f : (s_l >= 0.f ? fh_l : (s_r <= 0.f ? fh_r : hh));
  f[1] = dry ? 0.f : (s_l >= 0.f ? fhu_l : (s_r <= 0.f ? fhu_r : hhu));
  f[2] = dry ? 0.f : (s_l >= 0.f ? fhv_l : (s_r <= 0.f ? fhv_r : hhv));
}

__device__ __forceinline__ float minmod(float a, float b) {
  return a * b > 0.f ? (fabsf(a) < fabsf(b) ? a : b) : 0.f;
}

__device__ __forceinline__ double warp_sum(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

extern "C" __global__ void edge_grad(
    const int n_edges,
    const int* __restrict__ left, const int* __restrict__ right,
    const float* __restrict__ nxs, const float* __restrict__ nys, const float* __restrict__ elen,
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float* __restrict__ bed, const float* __restrict__ active,       // may be null
    const float wd, const float md,
    float* __restrict__ grad) {                                            // 9*n_cells, slots 0-7
  int e = blockDim.x * blockIdx.x + threadIdx.x;
  if (e >= n_edges) return;
  int L = left[e], R = right[e];
  if (R < 0) return;
  if (active && !(active[L] > 0.5f && active[R] > 0.5f)) return;
  float hl = h[L], hr = h[R];
  if (!(hl > wd && hr > wd)) return;
  float je = (hr + bed[R]) - (hl + bed[L]);
  float ju = hu[R] / fmaxf(hr, md) - hu[L] / fmaxf(hl, md);
  float jv = hv[R] / fmaxf(hr, md) - hv[L] / fmaxf(hl, md);
  float wx = 0.5f * elen[e] * nxs[e], wy = 0.5f * elen[e] * nys[e];
  float c[8] = {wx * je, wy * je, wx * ju, wy * ju, wx * jv, wy * jv, wx * (hr-hl), wy * (hr-hl)};
  for (int k = 0; k < 8; ++k) { atomicAdd(&grad[9 * L + k], c[k]); atomicAdd(&grad[9 * R + k], c[k]); }
}

// Cell-major face geometry for the gradient gather (built once per topology).
// nbr: neighbour id if the cell is the edge's left cell, -(left + 2) if it is the right
// cell, -1 for boundary edges. wx, wy: 0.5 * length * normal (same expression as edge_grad).
extern "C" __global__ void grad_slots(
    const int n_cells, const int* __restrict__ cell_edges,
    const int* __restrict__ left, const int* __restrict__ right,
    const float* __restrict__ nxs, const float* __restrict__ nys, const float* __restrict__ elen,
    int* __restrict__ nbr, float* __restrict__ wxs, float* __restrict__ wys) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= 3 * n_cells) return;
  int c = i / 3;
  int e = cell_edges[i];
  if (e < 0) { nbr[i] = -1; wxs[i] = 0.f; wys[i] = 0.f; return; }   // edge outside an LTS sub-domain
  int L = left[e], R = right[e];
  nbr[i] = R < 0 ? -1 : (c == L ? R : -(L + 2));
  wxs[i] = 0.5f * elen[e] * nxs[e];
  wys[i] = 0.5f * elen[e] * nys[e];
}

// Gradient gather; the result is stored divided by the cell area (g * inv_area, the
// product pass A forms), so pass A/B read no per-cell area.
extern "C" __global__ void cell_grad(
    const int n_cells, const int* __restrict__ nbr,
    const float* __restrict__ wxs, const float* __restrict__ wys,
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float* __restrict__ bed, const float* __restrict__ active,       // may be null
    const float* __restrict__ inv_area,
    const float wd, const float md,
    float* __restrict__ grad                                               // 9*n_cells, slots 0-7
#ifdef FA_LTS
    , const unsigned char* __restrict__ cflag, const int* __restrict__ lts
#endif
    ) {
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  if (c >= n_cells) return;
#ifdef FA_LTS
  if (((lts[0] - 1) % lts[1 + cflag[c]]) != 0) return;  // no edge of this cell is evaluated in this stage
#endif
  // Pass A/B read a cell's gradient only when it is active and h > wd (in this same state);
  // other cells are left unwritten.
  if (active && !(active[c] > 0.5f)) return;
  if (!(h[c] > wd)) return;
  float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < 3; ++k) {
    int s = nbr[3 * c + k];
    if (s == -1) continue;
    int L = s >= 0 ? c : -s - 2, R = s >= 0 ? s : c;
    if (active && !(active[L] > 0.5f && active[R] > 0.5f)) continue;
    float hl = h[L], hr = h[R];
    if (!(hl > wd && hr > wd)) continue;
    float je = (hr + bed[R]) - (hl + bed[L]);
    float ju = hu[R] / fmaxf(hr, md) - hu[L] / fmaxf(hl, md);
    float jv = hv[R] / fmaxf(hr, md) - hv[L] / fmaxf(hl, md);
    float wx = wxs[3 * c + k], wy = wys[3 * c + k];
    g[0] += wx * je; g[1] += wy * je; g[2] += wx * ju; g[3] += wy * ju; g[4] += wx * jv; g[5] += wy * jv; g[6] += wx * (hr-hl); g[7] += wy * (hr-hl);
  }
  float ia = inv_area[c];
  for (int k = 0; k < 8; ++k) grad[9 * c + k] = g[k] * ia;
}

// HLLC pressure sensor (twin of kernels/cuda_shock.py, float32): 1-hop minimum into w1, then the two-hop
// minimum of w1 written straight into slot 8 of the stride-9 gradient array (R1.8.1: no per-stage
// allocation, strided copy or ElementwiseKernel dispatch). Same arithmetic as cuda_shock, term by term.
extern "C" __global__ void shock_initial(
    const int n, const int* __restrict__ nb, const float* __restrict__ h, const float* __restrict__ hu,
    const float* __restrict__ hv, const float* __restrict__ bed, const float* __restrict__ active,
    const float md, const float g, float* __restrict__ w1) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  float one = 1.f, zero = 0.f, out = one;
  if (!active || active[i] > 0.5f) {
    float hi = max(h[i], zero), zi = bed[i];
    float ui = hi > md ? hu[i] / max(hi, md) : zero;
    float vi = hi > md ? hv[i] / max(hi, md) : zero;
    float fi = (ui*ui+vi*vi) / max(g*max(hi, md), (float)1.0e-12);
    for (int k = 0; k < 3; ++k) {
      int j = nb[3*i+k];
      if (active && !(active[j] > 0.5f)) continue;
      float hj = max(h[j], zero), zj = bed[j];
      float bst = max(zi, zj);
      float hl = max(hi+zi-bst, zero), hr = max(hj+zj-bst, zero);
      float depth = max(hl, hr);
      if (!(depth > md)) continue;
      float r = min(hl, hr) / max(depth, md), r2 = r*r;
      float uj = hj > md ? hu[j] / max(hj, md) : zero;
      float vj = hj > md ? hv[j] / max(hj, md) : zero;
      float fj = (uj*uj+vj*vj) / max(g*max(hj, md), (float)1.0e-12);
      float strength = min(one, max(fi, fj));
      out = min(out, one-strength*(one-r2*r2*r2));
    }
  }
  w1[i] = out;
}

extern "C" __global__ void shock_expand(
    const int n, const int* __restrict__ nb, const float* __restrict__ first, const float* __restrict__ active,
    float* __restrict__ grad) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  float value = first[i];
  if (!active || active[i] > 0.5f) {
    for (int k = 0; k < 3; ++k) {
      int j = nb[3*i+k];
      if (active && !(active[j] > 0.5f)) continue;
      value = min(value, first[j]);
      for (int m = 0; m < 3; ++m) {
        int q = nb[3*j+m];
        if (active && !(active[q] > 0.5f)) continue;
        value = min(value, first[q]);
      }
    }
  }
  grad[9 * i + 8] = value;
}

struct EdgeFlux {
  int L, SR;
  bool interior, la, ai, zero;  // zero: both cells active and empty (h == 0); then only L..ai are set
  float l0, l1, l2, r1, r2;   // left flux; right momentum flux (right mass flux == l0)
  float nx, ny, w, h_l, h_r;  // h_l, h_r: cell-centre depths (open-fraction pressure correction, R1.6.1)
};

#define EDGE_PARAMS \
    const int n_edges, \
    const int* __restrict__ left, const int* __restrict__ right, \
    const float* __restrict__ nxs, const float* __restrict__ nys, \
    const float* __restrict__ wid, const unsigned char* __restrict__ meta, \
    const float* __restrict__ crest, \
    const float* __restrict__ stage, const int stage_is_array, const float stage_scalar, \
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv, \
    const float* __restrict__ bed, const float* __restrict__ active, \
    const int stage_mode, \
    const float* __restrict__ grad, const float* __restrict__ inv_area, \
    const float* __restrict__ dxl, const float* __restrict__ dyl, \
    const float* __restrict__ dxr, const float* __restrict__ dyr, \
    const float wd, const float bd, const float dt, const float g, const float md LTS_PARAMS

#define EDGE_ARGS left, right, nxs, nys, wid, meta, crest, stage, stage_is_array, stage_scalar, \
    h, hu, hv, bed, active, stage_mode, grad, inv_area, dxl, dyl, dxr, dyr, wd, bd, dt, g, md LTS_ARGS

// One edge flux, exactly the R1.4 pass-A expression. grad: null for first order;
// inv_area: null when grad is already divided by the cell area.
__device__ __forceinline__ void edge_flux(const int e,
    const int* __restrict__ left, const int* __restrict__ right,
    const float* __restrict__ nxs, const float* __restrict__ nys,
    const float* __restrict__ wid, const unsigned char* __restrict__ meta,
    const float* __restrict__ crest,
    const float* __restrict__ stage, const int stage_is_array, const float stage_scalar,
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float* __restrict__ bed, const float* __restrict__ active,
    const int stage_mode,
    const float* __restrict__ grad, const float* __restrict__ inv_area,
    const float* __restrict__ dxl, const float* __restrict__ dyl,
    const float* __restrict__ dxr, const float* __restrict__ dyr,
    const float wd, const float bd, const float dt, const float g, const float md LTS_PARAMS,
    EdgeFlux& o) {
  int L = left[e], R = right[e];
  bool interior = R >= 0;
  int SR = interior ? R : L;
  unsigned int m = meta[e];
  bool la = active ? active[L] > 0.5f : true;
  bool ra = active ? active[SR] > 0.5f : true;
  bool ai = interior && la && ra;
  bool irb = interior && la && !ra;
  float h_l = la ? h[L] : 0.f, h_rb = ra ? h[SR] : 0.f;
  float de_l = 0.f, de_r = 0.f;
  const float hc_l = h_l, hc_r = h_rb;   // cell-centre depths (blocked-face pressure, R1.6.1)
  o.L = L; o.SR = SR; o.interior = interior; o.la = la; o.ai = ai;
  o.zero = ai && h_l == 0.f && h_rb == 0.f;  // two empty active cells: zero flux and pressure
#ifdef FA_LTS
  if (((lts[0] - 1) % lts[1 + eclass[e]]) != 0) o.zero = true;  // edge not evaluated in this stage
#endif
  if (o.zero) return;
  float hu_l = la ? hu[L] : 0.f, hv_l = la ? hv[L] : 0.f;
  float b_l = bed[L];
  float hu_rb = ra ? hu[SR] : 0.f, hv_rb = ra ? hv[SR] : 0.f;
  float b_rb = bed[SR];
  if (grad && ai && (m & META_SO) && h_l > wd && h_rb > wd) {  // second-order edge states
    float il = inv_area ? inv_area[L] : 1.f, ir = inv_area ? inv_area[SR] : 1.f;
    float ul = hu_l / fmaxf(h_l, md), vl = hv_l / fmaxf(h_l, md);
    float ur = hu_rb / fmaxf(h_rb, md), vr = hv_rb / fmaxf(h_rb, md);
    float el = h_l + b_l, er = h_rb + b_rb;
    float je = er - el, ju = ur - ul, jv = vr - vl;
    const float* gl = grad + 9 * L; const float* gr = grad + 9 * SR;
    float ax = dxl[e], ay = dyl[e], bx = dxr[e], by = dyr[e];
    float bw = bd > 0.f ? fminf(fmaxf((fminf(h_l, h_rb) - bd) / bd, 0.f), 1.f) : 1.f;  // shallow blend
    float elf = el + bw * minmod((gl[0] * il) * ax + (gl[1] * il) * ay, je);
    float ulf = ul + bw * minmod((gl[2] * il) * ax + (gl[3] * il) * ay, ju);
    float vlf = vl + bw * minmod((gl[4] * il) * ax + (gl[5] * il) * ay, jv);
    float erf = er + bw * minmod((gr[0] * ir) * bx + (gr[1] * ir) * by, -je);
    float urf = ur + bw * minmod((gr[2] * ir) * bx + (gr[3] * ir) * by, -ju);
    float vrf = vr + bw * minmod((gr[4] * ir) * bx + (gr[5] * ir) * by, -jv);
    float hlf = fmaxf(h_l + bw * minmod((gl[6] * il) * ax + (gl[7] * il) * ay, h_rb-h_l), 0.f);
    float hrf = fmaxf(h_rb + bw * minmod((gr[6] * ir) * bx + (gr[7] * ir) * by, h_l-h_rb), 0.f);
    if (m & META_BED_LINEAR) {
      float zmin=fminf(b_l,b_rb), zmax=fmaxf(b_l,b_rb);
      float zlf=fminf(fmaxf(elf-hlf,zmin),zmax), zrf=fminf(fmaxf(erf-hrf,zmin),zmax);
      h_l=fmaxf(elf-zlf,0.f); h_rb=fmaxf(erf-zrf,0.f);
      b_l = elf-h_l; b_rb = erf-h_rb;
      de_l = elf-el; de_r = erf-er;
    } else {
      h_l = fmaxf(elf-b_l,0.f); h_rb = fmaxf(erf-b_rb,0.f);
    }
    hu_l = h_l*ulf; hv_l = h_l*vlf;
    hu_rb = h_rb*urf; hv_rb = h_rb*vrf;
  }
  int bc = irb ? BC_CLOSED : (int)(m & 7u) - 1;
  float nx = nxs[e], ny = nys[e];
  // boundary (ghost) state
  float nm = hu_l * nx + hv_l * ny;
  float hu_ref = hu_l - 2.f * nm * nx, hv_ref = hv_l - 2.f * nm * ny;
  float st = stage_is_array ? stage[e] : stage_scalar;
#ifdef FA_LTS
  // stage at the middle of the edge level's own sub-step: start + (end - start) * frac[level]
  if (lfrac[9] != 0.f) st += (stage_is_array ? dstage[e] : lfrac[8]) * lfrac[eclass[e]];
#endif
  float h_st = fmaxf(st - b_l, 0.f);
  bool reflective = (bc == BC_CLOSED) || (bc == BC_REFLECTIVE);
  bool stage_bc = bc == BC_STAGE;
  float h_b = stage_bc ? h_st : h_l;
  bool wl_ = h_l > 1.0e-5f;
  float us_ = 0.f, vs_ = 0.f;  // stage_mode: 0 zero, 1 extrapolate, 2 riemann
  if (stage_mode == 1 && wl_) {
    us_ = hu_l / fmaxf(h_l, 1.0e-5f) * h_st; vs_ = hv_l / fmaxf(h_l, 1.0e-5f) * h_st;
  } else if (stage_mode == 2) {
    float ui = wl_ ? hu_l / fmaxf(h_l, 1.0e-5f) : 0.f, vi = wl_ ? hv_l / fmaxf(h_l, 1.0e-5f) : 0.f;
    float un = ui * nx + vi * ny, ut = -ui * ny + vi * nx;
    float unb = un + 2.f * (sqrtf(g * fmaxf(h_l, 0.f)) - sqrtf(g * h_st));
    float utb = unb < 0.f ? 0.f : ut;
    us_ = h_st * (unb * nx - utb * ny); vs_ = h_st * (unb * ny + utb * nx);
  }
  float hu_b = stage_bc ? us_ : (reflective ? hu_ref : hu_l);
  float hv_b = stage_bc ? vs_ : (reflective ? hv_ref : hv_l);
  float h_r = ai ? h_rb : h_b, hu_r = ai ? hu_rb : hu_b, hv_r = ai ? hv_rb : hv_b;
  float b_r = ai ? b_rb : b_l;
  // hydrostatic reconstruction
  float hl0 = fmaxf(h_l, 0.f), hr0 = fmaxf(h_r, 0.f);
  float eta_l = hl0 + b_l, eta_r = hr0 + b_r;
  float bstar = fmaxf(b_l, b_r);
  if (crest) bstar = fmaxf(bstar, crest[e]);
  float hls = fmaxf(eta_l - bstar, 0.f), hrs = fmaxf(eta_r - bstar, 0.f);
  bool wl = hl0 > md, wr = hr0 > md;
  float u_l = wl ? hu_l / fmaxf(hl0, md) : 0.f, v_l = wl ? hv_l / fmaxf(hl0, md) : 0.f;
  float u_r = wr ? hu_r / fmaxf(hr0, md) : 0.f, v_r = wr ? hv_r / fmaxf(hr0, md) : 0.f;
  float f[3];
  float shear_blend = grad ? fminf(grad[9 * L + 8], grad[9 * SR + 8]) : 1.f;
  hll(hls, u_l * hls, v_l * hls, hrs, u_r * hrs, v_r * hrs, nx, ny, g, md, shear_blend, f);
  float pcl = 0.5f * g * (hl0 * hl0 - hls * hls), pcr = 0.5f * g * (hr0 * hr0 - hrs * hrs);
  float l0 = f[0], l1 = f[1] + pcl * nx, l2 = f[2] + pcl * ny;
  float r1 = f[1] + pcr * nx, r2 = f[2] + pcr * ny;
  // Face pressure plus centred source, combined before rounding.
  // h_face^2 + (h_cell+h_face)*dz = h_cell^2 + (h_cell+h_face)*deta.
  if (grad && (m & META_BED_LINEAR)) {
    float pl = 0.5f*g*(hc_l*hc_l+(hc_l+h_l)*de_l);
    float pr = 0.5f*g*(hc_r*hc_r+(hc_r+h_rb)*de_r);
    float psl = 0.5f*g*hls*hls, psr = 0.5f*g*hrs*hrs;
    l1 = (f[1]-psl*nx)+pl*nx; l2 = (f[2]-psl*ny)+pl*ny;
    r1 = (f[1]-psr*nx)+pr*nx; r2 = (f[2]-psr*ny)+pr*ny;
  }
  // outflow-only boundaries block inflow (left flux only, as in the reference)
  if (!interior && bc == BC_OUTFLOW && l0 < 0.f) { l0 = 0.f; l1 = 0.f; l2 = 0.f; }
  o.l0 = l0; o.l1 = l1; o.l2 = l2; o.r1 = r1; o.r2 = r2;
  o.nx = nx; o.ny = ny; o.w = wid[e]; o.h_l = hc_l; o.h_r = ai ? hc_r : h_r;
#ifdef FA_LTS
  o.w = wid[e] * (float)lts[1 + eclass[e]];  // weight: the edge stands for hb[level] finest stages
#endif
}

// Contributions of one edge to its cells with donor scale s (the R1.4 pass-B expression):
// cl to the left cell, cr to the right cell (used when f.ai), ob the boundary volume.
__device__ __forceinline__ void contributions(const EdgeFlux& f, const float s, const int open_pressure,
                                              const float g, const float dt, float* cl, float* cr, float& ob) {
  float l0 = f.l0 * s, l1 = f.l1 * s, l2 = f.l2 * s;
  float r0 = f.l0 * s, r1 = f.r1 * s, r2 = f.r2 * s;
  if (open_pressure) {
    float pl = 0.5f * g * f.h_l * f.h_l, pr = 0.5f * g * f.h_r * f.h_r;
    l1 -= pl * f.nx; l2 -= pl * f.ny;
    r1 -= pr * f.nx; r2 -= pr * f.ny;
  }
  float w = f.w;
  cl[0] = -l0 * w; cl[1] = -l1 * w; cl[2] = -l2 * w;
  cr[0] = r0 * w; cr[1] = r1 * w; cr[2] = r2 * w;
  ob = l0 * w * dt;
}

__device__ __forceinline__ void flush_boundary(double b_in, double b_out, double* __restrict__ bnd) {
  bool any = __any_sync(0xffffffffu, b_in != 0.0 || b_out != 0.0);
  if (any) {
    b_in = warp_sum(b_in); b_out = warp_sum(b_out);
    if ((threadIdx.x & 31) == 0) {
      if (b_in != 0.0) atomicAdd(&bnd[0], b_in);
      if (b_out != 0.0) atomicAdd(&bnd[1], b_out);
    }
  }
}

// Single edge pass (used when cell_edges exist): requested volumes plus the edge
// contributions at full scale (scale 1). Donor limiting is applied afterwards by
// limit_fix as a correction on the few limited donor cells. An edge whose left cell is
// inactive has no requested volume (no edge adds to it), so its scale is final here.
extern "C" __global__ void edge_flux_scatter(EDGE_PARAMS,
    const float* __restrict__ sarea, const int open_pressure,
    float* __restrict__ req, float4* __restrict__ acc,    // acc: (dh, dhu, dhv, unused)
    double* __restrict__ bnd,              // bnd[0] = inflow, bnd[1] = outflow
    float* __restrict__ applied) {         // may be null: applied volume per edge (probe output)
  int e = blockDim.x * blockIdx.x + threadIdx.x;
  double b_in = 0.0, b_out = 0.0;
  if (e < n_edges) {
    EdgeFlux f;
    edge_flux(e, EDGE_ARGS, f);
    if (f.zero) {  // both cells empty: every term is +-0, which leaves the sums unchanged
      if (applied) applied[e] = 0.f;
    } else {
      float ev = f.l0 * f.w * dt;
      float scale = 1.f;
      if (ev > 0.f) {
        if (f.la) atomicAdd(&req[f.L], ev);
        else scale = fminf(1.f, fmaxf(FA_AV[f.L], 0.f) * sarea[f.L] / fmaxf(0.f, 1.0e-12f));
      } else if (f.ai && ev < 0.f) {
        atomicAdd(&req[f.SR], -ev);
      }
      float cl[3], cr[3], ob;
      contributions(f, scale, open_pressure, g, dt, cl, cr, ob);
      atomicAdd(&acc[f.L], make_float4(cl[0], cl[1], cl[2], 0.f));
      if (f.ai) atomicAdd(&acc[f.SR], make_float4(cr[0], cr[1], cr[2], 0.f));
      else if (ob < 0.f) b_in = (double)(-ob);
      else if (ob > 0.f) b_out = (double)ob;
      if (applied) applied[e] = ob;
    }
  }
  flush_boundary(b_in, b_out, bnd);
}

// Donor limiting as a correction: a cell whose requested volume exceeds its water
// recomputes the edges it donates through (same edge_flux code, same inputs) and adds
// contribution(scale) - contribution(1) to both cells.
extern "C" __global__ void limit_fix(EDGE_PARAMS,
    const int n_cells, const int* __restrict__ cell_edges,
    const float* __restrict__ sarea, const int open_pressure,
    const float* __restrict__ req, float4* __restrict__ acc,
    double* __restrict__ bnd, float* __restrict__ applied) {
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  double b_in = 0.0, b_out = 0.0;
  if (c < n_cells) {
    float rq = req[c];
    float scale = rq > 0.f ? fminf(1.f, fmaxf(FA_AV[c], 0.f) * sarea[c] / fmaxf(rq, 1.0e-12f)) : 1.f;
    if (scale < 1.f) {
      for (int k = 0; k < 3; ++k) {
        int e = cell_edges[3 * c + k];
        if (e < 0) continue;                    // edge outside an LTS sub-domain
        EdgeFlux f;
        edge_flux(e, EDGE_ARGS, f);
        if (f.zero) continue;
        float ev = f.l0 * f.w * dt;
        bool donor = (ev > 0.f && f.la && f.L == c) || (f.ai && ev < 0.f && f.SR == c);
        if (!donor) continue;
        float cl1[3], cr1[3], ob1, cl[3], cr[3], ob;
        contributions(f, 1.f, open_pressure, g, dt, cl1, cr1, ob1);
        contributions(f, scale, open_pressure, g, dt, cl, cr, ob);
        atomicAdd(&acc[f.L], make_float4(cl[0] - cl1[0], cl[1] - cl1[1], cl[2] - cl1[2], 0.f));
        if (f.ai) atomicAdd(&acc[f.SR], make_float4(cr[0] - cr1[0], cr[1] - cr1[1], cr[2] - cr1[2], 0.f));
        else b_out += (double)ob - (double)ob1;  // a limited boundary edge is an outflow (ev > 0)
        if (applied) applied[e] = ob;
      }
    }
  }
  flush_boundary(b_in, b_out, bnd);
}

// Two-pass form (no cell_edges): pass A requested volumes, pass B limited contributions.
extern "C" __global__ void edge_request(EDGE_PARAMS, float* __restrict__ req) {
  int e = blockDim.x * blockIdx.x + threadIdx.x;
  if (e >= n_edges) return;
  EdgeFlux f;
  edge_flux(e, EDGE_ARGS, f);
  if (f.zero) return;
  float ev = f.l0 * f.w * dt;
  if (f.la && ev > 0.f) atomicAdd(&req[f.L], ev);
  if (f.ai && ev < 0.f) atomicAdd(&req[f.SR], -ev);
}

extern "C" __global__ void edge_scatter(EDGE_PARAMS,
    const float* __restrict__ sarea, const int open_pressure,
    const float* __restrict__ req, float4* __restrict__ acc,
    double* __restrict__ bnd, float* __restrict__ applied) {
  int e = blockDim.x * blockIdx.x + threadIdx.x;
  double b_in = 0.0, b_out = 0.0;
  if (e < n_edges) {
    EdgeFlux f;
    edge_flux(e, EDGE_ARGS, f);
    if (f.zero) {
      if (applied) applied[e] = 0.f;
    } else {
      int L = f.L, SR = f.SR;
      float ev = f.l0 * f.w * dt;
      float scale = 1.f;
      if (ev > 0.f) {
        scale = fminf(1.f, fmaxf(FA_AV[L], 0.f) * sarea[L] / fmaxf(req[L], 1.0e-12f));
      } else if (f.ai && ev < 0.f) {
        scale = fminf(1.f, fmaxf(FA_AV[SR], 0.f) * sarea[SR] / fmaxf(req[SR], 1.0e-12f));
      }
      float cl[3], cr[3], ob;
      contributions(f, scale, open_pressure, g, dt, cl, cr, ob);
      atomicAdd(&acc[L], make_float4(cl[0], cl[1], cl[2], 0.f));
      if (f.ai) atomicAdd(&acc[SR], make_float4(cr[0], cr[1], cr[2], 0.f));
      else if (ob < 0.f) b_in = (double)(-ob);
      else if (ob > 0.f) b_out = (double)ob;
      if (applied) applied[e] = ob;
    }
  }
  flush_boundary(b_in, b_out, bnd);
}

// Sources for one cell (reference: triangular_backend._apply_sources); updates hc, qx, qy
// and returns the four ledger volumes.
__device__ __forceinline__ void cell_sources(
    const int c, float& hc, float& hu_c, float& hv_c,
    const float* __restrict__ rain, const int rain_is_array, const float rain_scalar,
    const float* __restrict__ infil, const int infil_is_array, const float infil_scalar,
    const float* __restrict__ evap, const int evap_is_array, const float evap_scalar,
    const float* __restrict__ active, const float* __restrict__ porosity, const float* __restrict__ area,
    const float dt, const float md, double* v) {
  float act = active ? active[c] : 1.f;
  float por = porosity ? porosity[c] : 1.f;
  float a = area[c];
  float sa = a * por;
  float r = fmaxf(rain_is_array ? rain[c] : rain_scalar, 0.f);
  float fi = fmaxf(infil_is_array ? infil[c] : infil_scalar, 0.f);
  float ev = fmaxf(evap_is_array ? evap[c] : evap_scalar, 0.f);
  float rain_plan = r * dt * act;
  hc = hc + rain_plan / por;
  float h_before = hc;
  float infil_depth = fminf(hc, fi * dt * act / por);
  hc = hc - infil_depth;
  float evap_depth = fminf(hc, ev * dt * act);
  hc = hc - evap_depth;
  float scale = h_before > md ? hc / fmaxf(h_before, md) : 0.f;
  float qx = hu_c * scale, qy = hv_c * scale;
  bool wet = hc > md;
  hu_c = wet ? qx : 0.f;
  hv_c = wet ? qy : 0.f;
  v[0] = (double)(rain_plan * a);
  v[1] = (double)(infil_depth * sa);
  v[2] = (double)(evap_depth * sa);
  v[3] = (double)(hc * sa);
}

// Block sum of 4 doubles, one atomic each per block (blockDim.x a multiple of 32, <= 1024).
__device__ __forceinline__ void block_sum4(double* v, double* out) {
  __shared__ double part[32][4];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  for (int k = 0; k < 4; ++k) v[k] = warp_sum(v[k]);
  if (lane == 0) for (int k = 0; k < 4; ++k) part[wid][k] = v[k];
  __syncthreads();
  if (wid == 0) {
    int nw = blockDim.x >> 5;
    for (int k = 0; k < 4; ++k) {
      double s = lane < nw ? part[lane][k] : 0.0;
      s = warp_sum(s);
      if (lane == 0 && s != 0.0) atomicAdd(&out[k], s);
    }
  }
}

#define SOURCE_PARAMS \
    const float* __restrict__ rain, const int rain_is_array, const float rain_scalar, \
    const float* __restrict__ infil, const int infil_is_array, const float infil_scalar, \
    const float* __restrict__ evap, const int evap_is_array, const float evap_scalar, \
    const float* __restrict__ porosity, const float* __restrict__ area

#define SOURCE_ARGS rain, rain_is_array, rain_scalar, infil, infil_is_array, infil_scalar, \
    evap, evap_is_array, evap_scalar

extern "C" __global__ void cell_pass_c(
    const int n_cells,
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float4* __restrict__ acc,
    const float* __restrict__ sarea, const float* __restrict__ manning,
    const float* __restrict__ active,     // may be null
    const float* __restrict__ roundoff,   // may be null
    float* __restrict__ roundoff_out,     // may be null
    const float* __restrict__ hb, const float* __restrict__ hub, const float* __restrict__ hvb,  // Heun base, may be null
    const float dt, const float g, const float md,
    float* __restrict__ h_out, float* __restrict__ hu_out, float* __restrict__ hv_out,
    const int src_on, SOURCE_PARAMS, const float src_dt, double* __restrict__ vols) {
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  double v[4] = {0.0, 0.0, 0.0, 0.0};
  if (c < n_cells) {
    float h0 = h[c];
    bool act = active ? active[c] > 0.5f : (h0 == h0);
    float4 a4 = acc[c];
    float inc = dt * a4.x / sarea[c];
    float hn;
    if (roundoff) {
      float corrected = inc - roundoff[c];
      float upd = h0 + corrected;
      float resid = (upd - h0) - corrected;
      hn = act ? fmaxf(upd, 0.f) : 0.f;
      roundoff_out[c] = act ? (upd >= 0.f ? resid : 0.f) : 0.f;
    } else {
      hn = act ? fmaxf(h0 + inc, 0.f) : 0.f;
    }
    float qx = act ? hu[c] + dt * a4.y / sarea[c] : 0.f;
    float qy = act ? hv[c] + dt * a4.z / sarea[c] : 0.f;
    bool wet = hn > md;
    float hs = fmaxf(hn, md);
    float ux = qx / hs, uy = qy / hs;
    float speed = sqrtf(ux * ux + uy * uy);
    float n = manning[c];
    float damping = 1.f + dt * g * n * n * speed / powf(hs, 4.f / 3.f);
    float huo = wet ? qx / damping : 0.f, hvo = wet ? qy / damping : 0.f;
    if (hb) { hn = 0.5f * (hb[c] + hn); huo = 0.5f * (hub[c] + huo); hvo = 0.5f * (hvb[c] + hvo); }
    if (src_on) cell_sources(c, hn, huo, hvo, SOURCE_ARGS, active, porosity, area, src_dt, md, v);
    h_out[c] = hn;
    hu_out[c] = huo;
    hv_out[c] = hvo;
  }
  if (src_on) block_sum4(v, vols);
}

extern "C" __global__ void cell_pass_d_sources(
    const int n_cells,
    float* __restrict__ h, float* __restrict__ hu, float* __restrict__ hv,   // in/out
    SOURCE_PARAMS, const float* __restrict__ active,
    const float dt, const float md, double* __restrict__ vols) {           // vols[4]: rain, infil, evap, final
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  double v[4] = {0.0, 0.0, 0.0, 0.0};
  if (c < n_cells) {
    float hc = h[c], qx = hu[c], qy = hv[c];
    cell_sources(c, hc, qx, qy, SOURCE_ARGS, active, porosity, area, dt, md, v);
    h[c] = hc; hu[c] = qx; hv[c] = qy;
  }
  block_sum4(v, vols);
}

#ifdef FA_LTS
#define FMAX(a, b) fmaxf((a), (b))
#define FSQRT(a) sqrtf(a)
#define FPOW(a, b) powf((a), (b))
extern "C" __global__ void lts_cell(
    const int n_cells,
    const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float4* __restrict__ acc4,
    const float* __restrict__ sarea, const float* __restrict__ manning,
    const float* __restrict__ active, const unsigned char* __restrict__ clev,
    const float* __restrict__ ysh, const float* __restrict__ yshu, const float* __restrict__ yshv,
    const float* __restrict__ ah, const float* __restrict__ ahu, const float* __restrict__ ahv,
    const float* __restrict__ kh, const float* __restrict__ rho, const int* __restrict__ ip,
    const float dtf, const float g, const float md,
    float* __restrict__ h_out, float* __restrict__ hu_out, float* __restrict__ hv_out,
    float* __restrict__ ysh_out, float* __restrict__ yshu_out, float* __restrict__ yshv_out,
    float* __restrict__ ah_out, float* __restrict__ ahu_out, float* __restrict__ ahv_out,
    float* __restrict__ hav_out, float* __restrict__ kh_out, float* __restrict__ rho_out) {
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  if (c >= n_cells) return;
  const int has_active = active != 0, s = ip[2], m = ip[3], finish = ip[4], comp = ip[5], order2 = ip[6];
  const float4 a4 = acc4[c];
  // One LTS stage's cell update (reference: stepping.lts.LocalTimeStepper._cell_reference).
  // A level-l cell takes Heun steps of dtf * hb[l] (B = 2 hb[l] stages; Euler: B = hb[l]). It
  // holds its step start ys through the first half and its Euler predictor through the second,
  // accumulates every edge evaluation's flux sum in a, and updates at the half ends:
  //   predictor  Y = ys + dtf a / A   (Euler over its step; kh keeps the first half's h sum),
  //   final      0.5 (ys + Euler(Y, a))  = ys + 0.5 dtf (kh + a) / A for h (compensated, carry rho).
  // Cells of a level below the domain's (m) only accumulate here; a finishing pass (finish > 0, zero
  // rates) processes the levels m .. finish - 1 (as the Metal body and the reference).
  const int lvl = (int)(clev[c]);
  const int hbl = ip[7 + lvl];
  const int B = order2 ? 2 * hbl : hbl;
  const int p = ((s - 1) % B) + 1;
  const float h0 = h[c], q0x = hu[c], q0y = hv[c];
  const bool act = has_active ? active[c] > 0.5f : (h0 == h0);
  const float sa = sarea[c];
  const float n = manning[c];
  float a0 = ah[c] + a4.x, a1 = ahu[c] + a4.y, a2 = ahv[c] + a4.z;
  float ko = kh[c], ro = rho[c];
  float ysh_ = ysh[c], ysx = yshu[c], ysy = yshv[c];
  float ho = h0, huo = q0x, hvo = q0y, av;
  const bool owned = finish ? (lvl >= m && lvl < finish) : (lvl >= m);   // finish: levels m .. finish - 1
  const bool pred = order2 && 2 * p == B;
  const bool fin = p == B;
  if (owned && (pred || fin)) {
    const float dtl = dtf * (float)hbl;
    const bool from_ys = pred || !order2;
    const float bh = from_ys ? ysh_ : h0, bx = from_ys ? ysx : q0x, by = from_ys ? ysy : q0y;
    const float he = bh + dtf * a0 / sa;
    float hn = act ? FMAX(he, 0.f) : 0.f;
    float qx = act ? bx + dtf * a1 / sa : 0.f;
    float qy = act ? by + dtf * a2 / sa : 0.f;
    bool wet = hn > md;
    float hs = FMAX(hn, md);
    float ux = qx / hs, uy = qy / hs;
    float damping = 1.f + dtl * g * n * n * FSQRT(ux * ux + uy * uy) / FPOW(hs, 4.f / 3.f);
    ho = hn; huo = wet ? qx / damping : 0.f; hvo = wet ? qy / damping : 0.f;
    if (pred) {
      ko = a0;
    } else {
      float inc = order2 ? 0.5f * dtf * (ko + a0) / sa : dtf * a0 / sa;
      if (order2) {
        huo = 0.5f * (ysx + huo); hvo = 0.5f * (ysy + hvo);
      }
      if (comp && act && he >= 0.f) {
        float corr = inc - ro;
        float upd = ysh_ + corr;
        ro = (upd - ysh_) - corr;
        if (upd < 0.f) { upd = 0.f; ro = 0.f; }
        ho = upd;
      } else if (order2) {
        ho = 0.5f * (ysh_ + ho);
      }
      if (!act) ro = 0.f;
      ysh_ = ho; ysx = huo; ysy = hvo;
    }
    a0 = 0.f; a1 = 0.f; a2 = 0.f;
    av = ho;
  } else {
    av = FMAX(h0 + dtf * a0 / sa, 0.f);
  }
  h_out[c] = ho; hu_out[c] = huo; hv_out[c] = hvo;
  ysh_out[c] = ysh_; yshu_out[c] = ysx; yshv_out[c] = ysy;
  ah_out[c] = a0; ahu_out[c] = a1; ahv_out[c] = a2;
  hav_out[c] = av; kh_out[c] = ko; rho_out[c] = ro;
}

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// Macro-step limit (stepping.lts._limit): min over cells of dt_i * hb[0] / hb[level] (finest level:
// own speed; others: the fastest of the cell and its neighbours). Positive floats compare as their int
// bits, so atomicMin on the bits gives the float minimum.
extern "C" __global__ void lts_limit_levels(
    const int n, const float* __restrict__ h, const float* __restrict__ hu, const float* __restrict__ hv,
    const float* __restrict__ length, const int* __restrict__ nb, const unsigned char* __restrict__ clev,
    const int* __restrict__ ip, const float cfl, const float g, const float md, int* __restrict__ out) {
  __shared__ float sm_[256];
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  float v = INFINITY;
  if (c < n) {
    float sp[4];
    int ids[4] = {c, nb[3 * c], nb[3 * c + 1], nb[3 * c + 2]};
    for (int k = 0; k < 4; ++k) {
      int j = ids[k];
      float hs = fmaxf(h[j], md);
      float ux = hu[j] / hs, uy = hv[j] / hs;
      sp[k] = sqrtf(ux * ux + uy * uy) + sqrtf(g * hs);
    }
    int lvl = (int)clev[c], K = ip[1];
    float spn = lvl == K - 1 ? sp[0] : fmaxf(fmaxf(sp[0], sp[1]), fmaxf(sp[2], sp[3]));
    float dt = cfl * length[c] / fmaxf(spn, 1.0e-12f);
    if (!isfinite(dt)) dt = INFINITY;
    v = dt * ((float)ip[2] / (float)ip[2 + lvl]);
  }
  sm_[threadIdx.x] = v;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm_[threadIdx.x] = fminf(sm_[threadIdx.x], sm_[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMin(&out[0], __float_as_int(sm_[0]));
}
#endif
"""

_THREADS = 256

# step_triangular_surface may ask the last stage to apply the sources (advance(with_sources=True)).
STAGE_SOURCES = True


@lru_cache(maxsize=1)
def _module() -> Any:
    import cupy as cp

    return cp.RawModule(code=_SOURCE, options=("-std=c++14",), name_expressions=None)


@lru_cache(maxsize=1)
def _module_lts() -> Any:
    import cupy as cp

    return cp.RawModule(code=_SOURCE, options=("-std=c++14", "-DFA_LTS=1"), name_expressions=None)


def _stage_mode() -> int:
    from floodastra.core import triangular_backend as tb

    return tb.STAGE_VELOCITY_CODES[tb.STAGE_BOUNDARY_VELOCITY]


def tb_muscl_wet_depth() -> float:
    from floodastra.core import triangular_backend as tb

    return tb.MUSCL_WET_DEPTH_M


def tb_muscl_blend_depth() -> float:
    from floodastra.core import triangular_backend as tb

    return tb.MUSCL_BLEND_DEPTH_M


def supported(state: Any, topology: Any) -> bool:
    import cupy as cp

    if topology.spatial_order == 2 and (topology.edge_left_dx_m is None or topology.edge_second_order is None):
        return False
    return all(
        getattr(a, "dtype", None) == cp.float32
        for a in (state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m, topology.cell_area_m2)
    )


def _single_edge_pass() -> bool:
    """One edge pass + limiter correction (default) or the two-pass form (``FLOODASTRA_CUDA_EDGE_PASSES=2``)."""
    import os

    return os.environ.get("FLOODASTRA_CUDA_EDGE_PASSES", "1") != "2"


def _ptr(a: Any) -> Any:
    import cupy as cp

    return a if a is not None else cp.uint64(0)


class _Derived:
    """Static per-topology arrays derived on the device once (kept while the topology's
    arrays are alive; checked by identity)."""

    def __init__(self, topology: Any) -> None:
        import cupy as cp
        import numpy as np

        self.bed_reconstruction = topology.bed_reconstruction
        self.keys = (topology.edge_left_cell, topology.boundary_code, topology.edge_second_order,
                     topology.edge_length_m, topology.edge_open_fraction, topology.cell_area_m2,
                     topology.storage_porosity, topology.manning_n, topology.cell_edges)
        n_c = int(topology.cell_area_m2.shape[0])
        bcode = topology.boundary_code.astype(cp.int32, copy=False)
        lo, hi = int(bcode.min()), int(bcode.max())
        if lo < -1 or hi > 6:
            raise ValueError(f"boundary codes outside [-1, 6]: {lo}..{hi}")
        meta = (bcode + 1).astype(cp.uint8)
        if topology.edge_second_order is not None:
            meta |= (topology.edge_second_order > 0.5).astype(cp.uint8) << 3
        if topology.bed_reconstruction == "linear":
            meta |= cp.uint8(16)
        self.meta = meta
        open_frac = topology.edge_open_fraction
        self.width = topology.edge_length_m if open_frac is None else topology.edge_length_m * open_frac
        self.sarea = (topology.cell_area_m2 if topology.storage_porosity is None
                      else topology.cell_area_m2 * topology.storage_porosity)
        manning = topology.manning_n
        if getattr(manning, "ndim", 0) == 0:
            manning = cp.full((n_c,), manning, dtype=cp.float32)
        self.manning = manning
        self.inv_area = 1.0 / topology.cell_area_m2
        self.nbr = self.wx = self.wy = None
        self.shock_nb = self.shock_nb_src = self.shock_w1 = None  # filled on first use (_shear_into_grad)
        self.cell_edges = (None if topology.cell_edges is None
                           else topology.cell_edges.astype(cp.int32, copy=False).reshape(-1))
        if topology.cell_edges is not None:
            self.nbr = cp.empty((3 * n_c,), cp.int32)
            self.wx = cp.empty((3 * n_c,), cp.float32)
            self.wy = cp.empty((3 * n_c,), cp.float32)
            _module().get_function("grad_slots")(((3 * n_c + _THREADS - 1) // _THREADS,), (_THREADS,), (
                np.int32(n_c), topology.cell_edges.astype(cp.int32, copy=False),
                topology.edge_left_cell.astype(cp.int32, copy=False),
                topology.edge_right_cell.astype(cp.int32, copy=False),
                topology.edge_normal_x, topology.edge_normal_y, topology.edge_length_m,
                self.nbr, self.wx, self.wy))

    def matches(self, topology: Any) -> bool:
        now = (topology.edge_left_cell, topology.boundary_code, topology.edge_second_order,
               topology.edge_length_m, topology.edge_open_fraction, topology.cell_area_m2,
               topology.storage_porosity, topology.manning_n, topology.cell_edges)
        return self.bed_reconstruction == topology.bed_reconstruction and all(a is b for a, b in zip(self.keys, now, strict=True))


def _shear_into_grad(mod: Any, d: "_Derived", state: Any, topology: Any, forcing: Any, grad: Any, n_c: int) -> None:
    """Slot 8 of ``grad`` = core.shock_sensor.cell_shear_weights (pressure sensor), in two raw kernels."""
    import cupy as cp
    import numpy as np

    from floodastra.kernels import cuda_hll
    if not cuda_hll.enabled():  # reference path (FLOODASTRA_CUDA_FUSED=0)
        from floodastra.core.shock_sensor import cell_shear_weights
        grad.reshape(n_c, 9)[:, 8] = cell_shear_weights(state, topology, forcing.min_depth_m, cp, forcing.gravity_mps2)
        return
    from floodastra.core.shock_sensor import cell_neighbors
    nb = cell_neighbors(topology, cp)  # cached there, keyed on edge_left/right_cell and cell_edges
    if d.shock_nb_src is not nb:
        d.shock_nb = nb.astype(cp.int32, copy=False).reshape(-1)
        d.shock_nb_src = nb
    if d.shock_w1 is None or d.shock_w1.shape[0] != n_c:
        d.shock_w1 = cp.empty((n_c,), cp.float32)  # scratch shared per topology: single-stream use only
    blocks = ((n_c + _THREADS - 1) // _THREADS,)
    active = None if topology.active_mask is None else topology.active_mask.astype(cp.float32, copy=False)
    mod.get_function("shock_initial")(blocks, (_THREADS,), (
        np.int32(n_c), d.shock_nb, state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
        _ptr(active), np.float32(forcing.min_depth_m), np.float32(forcing.gravity_mps2), d.shock_w1))
    mod.get_function("shock_expand")(blocks, (_THREADS,), (np.int32(n_c), d.shock_nb, d.shock_w1, _ptr(active), grad))


_DERIVED: dict[int, _Derived] = {}


def _derived(topology: Any) -> _Derived:
    key = id(topology.edge_left_cell)
    hit = _DERIVED.get(key)
    if hit is None or not hit.matches(topology):
        if len(_DERIVED) > 8:
            _DERIVED.clear()
        hit = _Derived(topology)
        _DERIVED[key] = hit
    return hit


def _rate(value, n, cp, np):
    if value is None:
        return None, 0, 0.0
    if getattr(value, "ndim", 0) > 0:
        return cp.asarray(value, dtype=cp.float32), 1, 0.0
    return None, 0, float(value)


def _source_args(topology: Any, forcing: Any, n_c: int) -> tuple:
    import cupy as cp
    import numpy as np

    rain, rain_arr, rain_s = _rate(forcing.rainfall_rate_mps, n_c, cp, np)
    inf, inf_arr, inf_s = _rate(forcing.infiltration_capacity_mps, n_c, cp, np)
    eva, eva_arr, eva_s = _rate(forcing.evaporation_rate_mps, n_c, cp, np)
    return (_ptr(rain), np.int32(rain_arr), np.float32(rain_s), _ptr(inf), np.int32(inf_arr), np.float32(inf_s),
            _ptr(eva), np.int32(eva_arr), np.float32(eva_s), _ptr(topology.storage_porosity),
            topology.cell_area_m2)


def _volumes(vols: Any) -> tuple:
    v = vols.astype("float32")
    return v[0], v[1], v[2], v[3]


def advance(state: Any, topology: Any, forcing: Any, timestep_s: float, depth_roundoff_m: Any | None,
            heun_base: tuple | None = None, probe_edges: Any | None = None, with_sources: bool = False):
    """One fused advance. With ``heun_base`` = (h, hu, hv), the output is the Heun average
    0.5 * (base + advanced state), computed inside the cell pass. With ``probe_edges`` the
    result gains an element: the volume moved across those edges in this stage (output
    only). With ``with_sources`` the forcing's rainfall/infiltration/evaporation are applied
    to the output state in the same cell pass (as ``apply_sources`` would after it) and the
    result gains a last element (rain_m3, infil_m3, evap_m3, final_volume_m3)."""
    import cupy as cp
    import numpy as np

    mod = _module()
    d = _derived(topology)
    f32 = np.float32
    n_e = int(topology.edge_left_cell.shape[0])
    n_c = int(state.h_m.shape[0])
    left = topology.edge_left_cell.astype(cp.int32, copy=False)
    right = topology.edge_right_cell.astype(cp.int32, copy=False)
    stage = forcing.boundary_stage_m
    stage_is_array = stage is not None and not np.isscalar(stage) and getattr(stage, "ndim", 0) > 0
    stage_arr = cp.asarray(stage, dtype=cp.float32) if stage_is_array else None
    stage_scalar = 0.0 if (stage is None or stage_is_array) else float(stage)
    if stage_arr is not None and stage_arr.shape[0] != n_e:
        stage_arr = cp.broadcast_to(stage_arr, (n_e,)).copy()
    open_frac = topology.edge_open_fraction
    zbuf = cp.zeros((5 * n_c,), cp.float32)  # one memset: acc (dh, dhu, dhv, pad) per cell, requested
    acc, requested = zbuf[:4 * n_c], zbuf[4 * n_c:]
    small = cp.zeros((6,), cp.float64)      # boundary in, out; source volumes
    bnd, vols = small[:2], small[2:]
    g, md, dt = f32(forcing.gravity_mps2), f32(forcing.min_depth_m), f32(timestep_s)
    blocks_e = ((n_e + _THREADS - 1) // _THREADS,)
    blocks_c = ((n_c + _THREADS - 1) // _THREADS,)
    grad = inv_area = None
    wd = f32(tb_muscl_wet_depth())
    if topology.spatial_order == 2:
        grad = cp.empty((9 * n_c,), cp.float32)
        if d.nbr is not None:  # gather: no atomics; stored divided by the cell area
            mod.get_function("cell_grad")(blocks_c, (_THREADS,), (
                np.int32(n_c), d.nbr, d.wx, d.wy, state.h_m, state.hu_m2ps, state.hv_m2ps,
                topology.bed_elevation_m, _ptr(topology.active_mask), d.inv_area, wd, md, grad))
        else:
            grad.fill(0)
            inv_area = d.inv_area
            mod.get_function("edge_grad")(blocks_e, (_THREADS,), (
                np.int32(n_e), left, right, topology.edge_normal_x, topology.edge_normal_y,
                topology.edge_length_m, state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
                _ptr(topology.active_mask), wd, md, grad))
    if grad is not None:
        # Ninth slot packs the pressure sensor beside eight gradient components.
        # Keep the public kernel argument list and the LTS edge interface unchanged.
        _shear_into_grad(mod, d, state, topology, forcing, grad, n_c)  # gradient kernels write slots 0-7 at stride 9
    edge_args = (
        np.int32(n_e), left, right, topology.edge_normal_x, topology.edge_normal_y,
        d.width, d.meta, _ptr(topology.edge_barrier_crest_m),
        _ptr(stage_arr), np.int32(1 if stage_arr is not None else 0), f32(stage_scalar),
        state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m, _ptr(topology.active_mask),
        np.int32(_stage_mode()),
        _ptr(grad), _ptr(inv_area), _ptr(topology.edge_left_dx_m), _ptr(topology.edge_left_dy_m),
        _ptr(topology.edge_right_dx_m), _ptr(topology.edge_right_dy_m), wd, f32(tb_muscl_blend_depth()),
        dt, g, md)
    applied = cp.empty((n_e,), cp.float32) if probe_edges is not None else None
    open_p = np.int32(1 if open_frac is not None else 0)
    if d.cell_edges is not None and _single_edge_pass():
        mod.get_function("edge_flux_scatter")(blocks_e, (_THREADS,), (
            *edge_args, d.sarea, open_p, requested, acc, bnd, _ptr(applied)))
        mod.get_function("limit_fix")(blocks_c, (_THREADS,), (
            *edge_args, np.int32(n_c), d.cell_edges, d.sarea, open_p, requested, acc, bnd, _ptr(applied)))
    else:
        mod.get_function("edge_request")(blocks_e, (_THREADS,), (*edge_args, requested))
        mod.get_function("edge_scatter")(blocks_e, (_THREADS,), (
            *edge_args, d.sarea, open_p, requested, acc, bnd, _ptr(applied)))
    h_new = cp.empty_like(state.h_m)
    hu_new = cp.empty_like(state.hu_m2ps)
    hv_new = cp.empty_like(state.hv_m2ps)
    roundoff_in = None if depth_roundoff_m is None else depth_roundoff_m.astype(cp.float32, copy=False)
    roundoff = None if depth_roundoff_m is None else cp.empty((n_c,), cp.float32)
    src = _source_args(topology, forcing, n_c) if with_sources else (
        _ptr(None), np.int32(0), f32(0), _ptr(None), np.int32(0), f32(0), _ptr(None), np.int32(0), f32(0),
        _ptr(None), topology.cell_area_m2)
    mod.get_function("cell_pass_c")(blocks_c, (_THREADS,), (
        np.int32(n_c), state.h_m, state.hu_m2ps, state.hv_m2ps, acc, d.sarea,
        d.manning, _ptr(topology.active_mask), _ptr(roundoff_in), _ptr(roundoff),
        *(tuple(_ptr(None) for _ in range(3)) if heun_base is None else heun_base),
        dt, g, md, h_new, hu_new, hv_new,
        np.int32(1 if with_sources else 0), *src, dt, vols))
    b = bnd.astype(cp.float32)
    b_in, b_out = b[0], b[1]
    result = (h_new, hu_new, hv_new, b_in - b_out, b_in, b_out)
    if roundoff is not None:
        result = (*result, roundoff)
    if probe_edges is not None:
        result = (*result, cp.take(applied, probe_edges))
    if with_sources:
        result = (*result, _volumes(vols))
    return result


def apply_sources(h, hu, hv, topology, forcing, timestep_s, inplace=False):
    """Fused rainfall/infiltration/evaporation (reference: triangular_backend._apply_sources).
    Returns (h, hu, hv, rain_m3, infil_m3, evap_m3, final_volume_m3) with device scalars."""
    import cupy as cp
    import numpy as np

    mod = _module()
    n_c = int(h.shape[0])
    if not inplace:
        h = h.copy(); hu = hu.copy(); hv = hv.copy()
    vols = cp.zeros((4,), cp.float64)
    blocks = ((n_c + _THREADS - 1) // _THREADS,)
    mod.get_function("cell_pass_d_sources")(blocks, (_THREADS,), (
        np.int32(n_c), h, hu, hv, *_source_args(topology, forcing, n_c), _ptr(topology.active_mask),
        np.float32(timestep_s), np.float32(forcing.min_depth_m), vols))
    return (h, hu, hv, *_volumes(vols))


# ----------------------------------------------------------------------------------------------
# Local time stepping (ADR-0014): the stage edge passes from the FA_LTS module and the LTS cell pass.

class _LtsContext:
    def __init__(self, topology: Any, plan: Any, manning: Any) -> None:
        import cupy as cp
        import numpy as np

        self.plan = plan
        self.topology = topology
        self.d = _derived(topology)
        self.eclass = plan.elev.astype(cp.uint8)
        self.cflag = plan.glev.astype(cp.uint8)
        self.clev = plan.clev.astype(cp.uint8)
        self.hb = [int(x) for x in plan.hb] + [1] * (8 - len(plan.hb))
        self._lts = {}
        self.left = topology.edge_left_cell.astype(cp.int32, copy=False)
        self.right = topology.edge_right_cell.astype(cp.int32, copy=False)
        self._np = np

    def lts(self, stage: int) -> Any:
        import cupy as cp

        key = (stage - 1) % self.hb[0]
        hit = self._lts.get(key)
        if hit is None:
            hit = cp.asarray(self._np.array([stage, *self.hb], self._np.int32))
            self._lts[key] = hit
        return hit


_LTS_CTX: list = []


def lts_context(topology: Any, plan: Any, manning: Any) -> _LtsContext:
    """Cached per (topology, plan): the full mesh and its nested domains."""
    for hit in _LTS_CTX:
        if hit.plan is plan and hit.topology is topology and hit.d.matches(topology):
            return hit
    hit = _LtsContext(topology, plan, manning)
    _LTS_CTX[:] = [hit, *_LTS_CTX[:7]]
    return hit


def lts_rates(ctx: _LtsContext, state: Any, hav: Any, topology: Any, forcing: Any, dtf: float, stage: int,
              probe_edges: Any | None = None, dstage: Any = None, frac: Any = None):
    """One LTS stage's edge passes (FA_LTS module): the float4 flux sums per cell, boundary in/out
    volumes and (optionally) the applied volume at ``probe_edges``."""
    import cupy as cp
    import numpy as np

    mod = _module_lts()
    d = ctx.d
    f32 = np.float32
    n_e = int(topology.edge_left_cell.shape[0])
    n_c = int(state.h_m.shape[0])
    left, right = ctx.left, ctx.right
    lts = ctx.lts(stage)
    stage_v = forcing.boundary_stage_m
    stage_is_array = stage_v is not None and not np.isscalar(stage_v) and getattr(stage_v, "ndim", 0) > 0
    stage_arr = cp.asarray(stage_v, dtype=cp.float32) if stage_is_array else None
    stage_scalar = 0.0 if (stage_v is None or stage_is_array) else float(stage_v)
    if stage_arr is not None and stage_arr.shape[0] != n_e:
        stage_arr = cp.broadcast_to(stage_arr, (n_e,)).copy()
    open_frac = topology.edge_open_fraction
    zbuf = cp.zeros((5 * n_c,), cp.float32)
    acc, requested = zbuf[:4 * n_c], zbuf[4 * n_c:]
    bnd = cp.zeros((2,), cp.float64)
    g, md, dt = f32(forcing.gravity_mps2), f32(forcing.min_depth_m), f32(dtf)
    fr = [0.0] * 8 if frac is None else [float(x) for x in frac] + [0.0] * (8 - len(frac))
    dst_arr = None
    if dstage is not None and stage_arr is not None:
        dst_arr = cp.asarray(dstage, dtype=cp.float32)
        if dst_arr.shape[0] != n_e:
            dst_arr = cp.broadcast_to(dst_arr, (n_e,)).copy()
        fr += [0.0, 1.0]
    else:
        fr += [0.0 if dstage is None else float(dstage), 0.0 if dstage is None else 1.0]
    lfrac = cp.asarray(np.asarray(fr, np.float32))
    blocks_e = ((n_e + _THREADS - 1) // _THREADS,)
    blocks_c = ((n_c + _THREADS - 1) // _THREADS,)
    grad = None
    wd = f32(tb_muscl_wet_depth())
    if topology.spatial_order == 2:
        grad = cp.empty((9 * n_c,), cp.float32)
        mod.get_function("cell_grad")(blocks_c, (_THREADS,), (
            np.int32(n_c), d.nbr, d.wx, d.wy, state.h_m, state.hu_m2ps, state.hv_m2ps,
            topology.bed_elevation_m, _ptr(topology.active_mask), d.inv_area, wd, md, grad, ctx.cflag, lts))
    if grad is not None:
        # Ninth slot packs the pressure sensor beside eight gradient components.
        # Keep the public kernel argument list and the LTS edge interface unchanged.
        _shear_into_grad(mod, d, state, topology, forcing, grad, n_c)  # gradient kernels write slots 0-7 at stride 9
    edge_args = (
        np.int32(n_e), left, right, topology.edge_normal_x, topology.edge_normal_y,
        d.width, d.meta, _ptr(topology.edge_barrier_crest_m),
        _ptr(stage_arr), np.int32(1 if stage_arr is not None else 0), f32(stage_scalar),
        state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m, _ptr(topology.active_mask),
        np.int32(_stage_mode()),
        _ptr(grad), _ptr(None), _ptr(topology.edge_left_dx_m), _ptr(topology.edge_left_dy_m),
        _ptr(topology.edge_right_dx_m), _ptr(topology.edge_right_dy_m), wd, f32(tb_muscl_blend_depth()),
        dt, g, md, ctx.eclass, lts, hav, _ptr(dst_arr) if dst_arr is not None else lfrac, lfrac)
    applied = cp.empty((n_e,), cp.float32) if probe_edges is not None else None
    open_p = np.int32(1 if open_frac is not None else 0)
    if _single_edge_pass():
        mod.get_function("edge_flux_scatter")(blocks_e, (_THREADS,), (
            *edge_args, d.sarea, open_p, requested, acc, bnd, _ptr(applied)))
        mod.get_function("limit_fix")(blocks_c, (_THREADS,), (
            *edge_args, np.int32(n_c), d.cell_edges, d.sarea, open_p, requested, acc, bnd, _ptr(applied)))
    else:
        mod.get_function("edge_request")(blocks_e, (_THREADS,), (*edge_args, requested))
        mod.get_function("edge_scatter")(blocks_e, (_THREADS,), (
            *edge_args, d.sarea, open_p, requested, acc, bnd, _ptr(applied)))
    b = bnd.astype(cp.float32)
    probe = None if probe_edges is None else cp.take(applied, probe_edges)
    return acc, b[0], b[1], probe


def lts_zero_rates(ctx: _LtsContext, state: Any):
    import cupy as cp

    n_c = int(state.h_m.shape[0])
    z = getattr(ctx, "_zero", None)
    if z is None or int(z.shape[0]) != 4 * n_c:
        z = cp.zeros((4 * n_c,), cp.float32)
        ctx._zero = z
    return z


def lts_cell(ctx: _LtsContext, state: Any, rates: Any, ys: Any, acc: Any, stage: int, domain_level: int,
             finish: int, dtf: float, g: float, md: float, compensated: bool, order2: bool):
    """One LTS stage's cell update (see ``stepping.lts.LocalTimeStepper._cell_reference``)."""
    import cupy as cp
    import numpy as np

    from floodastra.core.triangular_backend import TriangularSurfaceState

    mod = _module_lts()
    d = ctx.d
    n_c = int(state.h_m.shape[0])
    out = cp.empty((12, n_c), cp.float32)
    ip = cp.asarray(np.array([n_c, 0, stage, domain_level, int(finish), int(compensated), int(order2), *ctx.hb],
                             np.int32))
    mod.get_function("lts_cell")(((n_c + _THREADS - 1) // _THREADS,), (_THREADS,), (
        np.int32(n_c), state.h_m, state.hu_m2ps, state.hv_m2ps, rates, d.sarea, d.manning,
        _ptr(ctx.topology.active_mask), ctx.clev, *ys, *acc, ip, np.float32(dtf), np.float32(g), np.float32(md),
        *[out[k] for k in range(12)]))
    return (TriangularSurfaceState(h_m=out[0], hu_m2ps=out[1], hv_m2ps=out[2]), (out[3], out[4], out[5]),
            (out[6], out[7], out[8], out[10], out[11]), out[9])


def lts_limit_levels(state: Any, length: Any, nb: Any, clev: Any, hb: tuple, cfl: float, g: float,
                     md: float) -> Any:
    """Macro-step limit (one fused pass); see ``stepping.lts.LocalTimeStepper._limit``."""
    import cupy as cp
    import numpy as np

    n = int(state.h_m.shape[0])
    out = cp.full((1,), np.float32(np.inf).view(np.int32), cp.int32)
    hbp = [int(x) for x in hb] + [1] * (8 - len(hb))
    _module_lts().get_function("lts_limit_levels")(((n + 255) // 256,), (256,), (
        np.int32(n), state.h_m, state.hu_m2ps, state.hv_m2ps, length, nb, clev.astype(cp.uint8),
        cp.asarray(np.array([n, len(hb), *hbp], np.int32)), np.float32(cfl), np.float32(g), np.float32(md), out))
    return out.view(cp.float32)[0]
