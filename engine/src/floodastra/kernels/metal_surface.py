"""Fused Metal implementation of one triangular HLL surface advance (MLX backend).

Same three-pass structure and arithmetic as ``cuda_surface`` (edge pass A, edge pass B,
cell pass C, plus gradient pass G for second order). Reference twin: ``floodastra.core.triangular_backend._advance_triangular_swe``.
Float32 only. Disable with ``FLOODASTRA_METAL_FUSED=0``.

MLX custom kernels cannot take null pointers, so optional fields are passed as
1-element dummies plus integer flags.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

_HEADER = r"""
#define BC_CLOSED 0
#define BC_REFLECTIVE 2
#define BC_STAGE 3
#define BC_OUTFLOW 4
inline void fa_hll(float h_l, float hu_l, float hv_l, float h_r, float hu_r, float hv_r,
                   float nx, float ny, float g, float md, float shear_blend, thread float* f) {
  h_l = metal::max(h_l, 0.f); h_r = metal::max(h_r, 0.f);
  bool wl = h_l > md, wr = h_r > md;
  float u_l = wl ? hu_l / metal::max(h_l, md) : 0.f, v_l = wl ? hv_l / metal::max(h_l, md) : 0.f;
  float u_r = wr ? hu_r / metal::max(h_r, md) : 0.f, v_r = wr ? hv_r / metal::max(h_r, md) : 0.f;
  float un_l = u_l * nx + v_l * ny, un_r = u_r * nx + v_r * ny;
  float c_l = metal::sqrt(g * h_l), c_r = metal::sqrt(g * h_r);
  float p_l = 0.5f * g * h_l * h_l, p_r = 0.5f * g * h_r * h_r;
  float fh_l = h_l * un_l, fhu_l = hu_l * un_l + p_l * nx, fhv_l = hv_l * un_l + p_l * ny;
  float fh_r = h_r * un_r, fhu_r = hu_r * un_r + p_r * nx, fhv_r = hv_r * un_r + p_r * ny;
  float s_l = metal::min(un_l - c_l, un_r - c_r), s_r = metal::max(un_l + c_l, un_r + c_r);
  float d = s_r - s_l; float den = metal::abs(d) > 1.0e-12f ? d : 1.f;
  float hh = (s_r * fh_l - s_l * fh_r + s_l * s_r * (h_r - h_l)) / den;
  float hhu = (s_r * fhu_l - s_l * fhu_r + s_l * s_r * (hu_r - hu_l)) / den;
  float hhv = (s_r * fhv_l - s_l * fhv_r + s_l * s_r * (hv_r - hv_l)) / den;
  // HLLC tangential momentum (twin of core/equations.py)
  float sden = h_r * (un_r - s_r) - h_l * (un_l - s_l);
  float s_star = metal::abs(sden) > 1.0e-12f ? (s_l * h_r * (un_r - s_r) - s_r * h_l * (un_l - s_l)) / sden : 0.f;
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
inline float fa_minmod(float a, float b) {
  return a * b > 0.f ? (metal::abs(a) < metal::abs(b) ? a : b) : 0.f;
}
"""

_PASS_G = r"""
  uint e = thread_position_in_grid.x;
  if (e >= uint(ip[0])) return;
  int has_active = ip[1];
  float wd = fp[0], md = fp[1];
  int L = left[e], R = right[e];
  if (R < 0) return;
  if (has_active && !(active[L] > 0.5f && active[R] > 0.5f)) return;
  float hl = h[L], hr = h[R];
  if (!(hl > wd && hr > wd)) return;
  float je = (hr + bed[R]) - (hl + bed[L]);
  float ju = hu[R] / metal::max(hr, md) - hu[L] / metal::max(hl, md);
  float jv = hv[R] / metal::max(hr, md) - hv[L] / metal::max(hl, md);
  float wx = 0.5f * elen[e] * nxs[e], wy = 0.5f * elen[e] * nys[e];
  float c[8] = {wx * je, wy * je, wx * ju, wy * ju, wx * jv, wy * jv, wx * (hr-hl), wy * (hr-hl)};
  for (int k = 0; k < 8; ++k) {
    atomic_fetch_add_explicit(&grad[8 * L + k], c[k], memory_order_relaxed);
    atomic_fetch_add_explicit(&grad[8 * R + k], c[k], memory_order_relaxed);
  }
"""

_PASS_GC = r"""
  uint c = thread_position_in_grid.x;
  if (c >= uint(ip[0])) return;
#ifdef FA_LTS
  if (((lts[0] - 1) % lts[1 + int(cflag[c])]) != 0) return;  // no edge of this cell is evaluated in this stage
#endif
  int has_active = ip[1];
  float wd = fp[0], md = fp[1];
  float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < 3; ++k) {
    int e = cell_edges[3 * c + k];
    if (e < 0) continue;                          // edge outside an LTS sub-domain
    int L = left[e], R = right[e];
    if (R < 0) continue;
    if (has_active && !(active[L] > 0.5f && active[R] > 0.5f)) continue;
    float hl = h[L], hr = h[R];
    if (!(hl > wd && hr > wd)) continue;
    float je = (hr + bed[R]) - (hl + bed[L]);
    float ju = hu[R] / metal::max(hr, md) - hu[L] / metal::max(hl, md);
    float jv = hv[R] / metal::max(hr, md) - hv[L] / metal::max(hl, md);
    float wx = 0.5f * elen[e] * nxs[e], wy = 0.5f * elen[e] * nys[e];
    g[0] += wx * je; g[1] += wy * je; g[2] += wx * ju; g[3] += wy * ju; g[4] += wx * jv; g[5] += wy * jv; g[6] += wx * (hr-hl); g[7] += wy * (hr-hl);
  }
  for (int k = 0; k < 8; ++k) grad[8 * c + k] = g[k];
"""

_PASS_A = r"""
  uint e = thread_position_in_grid.x;
  if (e >= uint(ip[0])) return;
#ifdef FA_LTS
  int lts_lvl = int(eclass[e]);
  int lts_hb = ip[9 + lts_lvl];                 // stages per half step of the edge's level (ip[8] = stage)
  if (((ip[8] - 1) % lts_hb) != 0) return;      // not evaluated in this stage
#endif
  int has_open = ip[1], has_crest = ip[2], stage_is_array = ip[3], has_active = ip[4];
  int stage_mode = ip[5], has_grad = ip[6];
  float dt = fp[0], g = fp[1], md = fp[2], stage_scalar = fp[3], wd = fp[4], bd = fp[5];
  int L = left[e], R = right[e];
  bool interior = R >= 0;
  int SR = interior ? R : L;
  bool la = has_active ? active[L] > 0.5f : true;
  bool ra = has_active ? active[SR] > 0.5f : true;
  bool ai = interior && la && ra;
  bool irb = interior && la && !ra;
  float h_l = la ? h[L] : 0.f, hu_l = la ? hu[L] : 0.f, hv_l = la ? hv[L] : 0.f;
  float b_l = bed[L];
  float h_rb = ra ? h[SR] : 0.f, hu_rb = ra ? hu[SR] : 0.f, hv_rb = ra ? hv[SR] : 0.f;
  float b_rb = bed[SR];
  float de_l = 0.f, de_r = 0.f;
  const float hc_l = h_l, hc_r = h_rb;   // cell-centre depths (blocked-face pressure, R1.6.1)
  if (has_grad && ai && so[e] > 0.5f && h_l > wd && h_rb > wd) {  // second-order edge states
    float il = inv_area[L], ir = inv_area[SR];
    float ul = hu_l / metal::max(h_l, md), vl = hv_l / metal::max(h_l, md);
    float ur = hu_rb / metal::max(h_rb, md), vr = hv_rb / metal::max(h_rb, md);
    float el = h_l + b_l, er = h_rb + b_rb;
    float je = er - el, ju = ur - ul, jv = vr - vl;
    int gl = 9 * L, gr = 9 * SR;
    float ax = dxl[e], ay = dyl[e], bx = dxr[e], by = dyr[e];
    float bw = bd > 0.f ? metal::min(metal::max((metal::min(h_l, h_rb) - bd) / bd, 0.f), 1.f) : 1.f;  // shallow blend
    float elf = el + bw * fa_minmod((grad[gl] * il) * ax + (grad[gl + 1] * il) * ay, je);
    float ulf = ul + bw * fa_minmod((grad[gl + 2] * il) * ax + (grad[gl + 3] * il) * ay, ju);
    float vlf = vl + bw * fa_minmod((grad[gl + 4] * il) * ax + (grad[gl + 5] * il) * ay, jv);
    float erf = er + bw * fa_minmod((grad[gr] * ir) * bx + (grad[gr + 1] * ir) * by, -je);
    float urf = ur + bw * fa_minmod((grad[gr + 2] * ir) * bx + (grad[gr + 3] * ir) * by, -ju);
    float vrf = vr + bw * fa_minmod((grad[gr + 4] * ir) * bx + (grad[gr + 5] * ir) * by, -jv);
    float hlf = metal::max(h_l + bw * fa_minmod((grad[gl + 6] * il) * ax + (grad[gl + 7] * il) * ay, h_rb-h_l), 0.f);
    float hrf = metal::max(h_rb + bw * fa_minmod((grad[gr + 6] * ir) * bx + (grad[gr + 7] * ir) * by, h_l-h_rb), 0.f);
    if (ip[7]) {
      float zmin=metal::min(b_l,b_rb), zmax=metal::max(b_l,b_rb);
      float zlf=metal::min(metal::max(elf-hlf,zmin),zmax), zrf=metal::min(metal::max(erf-hrf,zmin),zmax);
      h_l=metal::max(elf-zlf,0.f); h_rb=metal::max(erf-zrf,0.f);
      b_l = elf-h_l; b_rb = erf-h_rb;
      de_l = elf-el; de_r = erf-er;
    } else {
      h_l = metal::max(elf-b_l,0.f); h_rb = metal::max(erf-b_rb,0.f);
    }
    hu_l = h_l*ulf; hv_l = h_l*vlf;
    hu_rb = h_rb*urf; hv_rb = h_rb*vrf;
  }
  int bc = irb ? BC_CLOSED : bcode[e];
  float nx = nxs[e], ny = nys[e];
  float nm = hu_l * nx + hv_l * ny;
  float hu_ref = hu_l - 2.f * nm * nx, hv_ref = hv_l - 2.f * nm * ny;
  float st = stage_is_array ? stage[e] : stage_scalar;
#ifdef FA_LTS
  // stage at the middle of the edge level's own sub-step: start + (end - start) * frac[level]
  if (fp[16] != 0.f) st += (stage_is_array ? dstage[e] : fp[7]) * fp[8 + lts_lvl];
#endif
  float h_st = metal::max(st - b_l, 0.f);
  bool reflective = (bc == BC_CLOSED) || (bc == BC_REFLECTIVE);
  bool stage_bc = bc == BC_STAGE;
  float h_b = stage_bc ? h_st : h_l;
  bool wl_ = h_l > 1.0e-5f;
  float us_ = 0.f, vs_ = 0.f;  // stage_mode: 0 zero, 1 extrapolate, 2 riemann
  if (stage_mode == 1 && wl_) {
    us_ = hu_l / metal::max(h_l, 1.0e-5f) * h_st; vs_ = hv_l / metal::max(h_l, 1.0e-5f) * h_st;
  } else if (stage_mode == 2) {
    float ui = wl_ ? hu_l / metal::max(h_l, 1.0e-5f) : 0.f, vi = wl_ ? hv_l / metal::max(h_l, 1.0e-5f) : 0.f;
    float un = ui * nx + vi * ny, ut = -ui * ny + vi * nx;
    float unb = un + 2.f * (metal::sqrt(g * metal::max(h_l, 0.f)) - metal::sqrt(g * h_st));
    float utb = unb < 0.f ? 0.f : ut;
    us_ = h_st * (unb * nx - utb * ny); vs_ = h_st * (unb * ny + utb * nx);
  }
  float hu_b = stage_bc ? us_ : (reflective ? hu_ref : hu_l);
  float hv_b = stage_bc ? vs_ : (reflective ? hv_ref : hv_l);
  float h_r = ai ? h_rb : h_b, hu_r = ai ? hu_rb : hu_b, hv_r = ai ? hv_rb : hv_b;
  float b_r = ai ? b_rb : b_l;
  float hl0 = metal::max(h_l, 0.f), hr0 = metal::max(h_r, 0.f);
  float bstar = metal::max(b_l, b_r);
  if (has_crest) bstar = metal::max(bstar, crest[e]);
  float hls = metal::max(hl0 + b_l - bstar, 0.f), hrs = metal::max(hr0 + b_r - bstar, 0.f);
  bool wl = hl0 > md, wr = hr0 > md;
  float u_l = wl ? hu_l / metal::max(hl0, md) : 0.f, v_l = wl ? hv_l / metal::max(hl0, md) : 0.f;
  float u_r = wr ? hu_r / metal::max(hr0, md) : 0.f, v_r = wr ? hv_r / metal::max(hr0, md) : 0.f;
  float f[3];
  float shear_blend = has_grad ? metal::min(grad[9 * L + 8], grad[9 * SR + 8]) : 1.f;
  fa_hll(hls, u_l * hls, v_l * hls, hrs, u_r * hrs, v_r * hrs, nx, ny, g, md, shear_blend, f);
  float pcl = 0.5f * g * (hl0 * hl0 - hls * hls), pcr = 0.5f * g * (hr0 * hr0 - hrs * hrs);
  float l0 = f[0], l1 = f[1] + pcl * nx, l2 = f[2] + pcl * ny;
  float r1 = f[1] + pcr * nx, r2 = f[2] + pcr * ny;
  // Face pressure plus centred source, combined before rounding.
  // h_face^2 + (h_cell+h_face)*dz = h_cell^2 + (h_cell+h_face)*deta.
  if (has_grad && ip[7]) {
    float pl = 0.5f*g*(hc_l*hc_l+(hc_l+h_l)*de_l);
    float pr = 0.5f*g*(hc_r*hc_r+(hc_r+h_rb)*de_r);
    float psl = 0.5f*g*hls*hls, psr = 0.5f*g*hrs*hrs;
    l1 = (f[1]-psl*nx)+pl*nx; l2 = (f[2]-psl*ny)+pl*ny;
    r1 = (f[1]-psr*nx)+pr*nx; r2 = (f[2]-psr*ny)+pr*ny;
  }
  if (!interior && bc == BC_OUTFLOW && l0 < 0.f) { l0 = 0.f; l1 = 0.f; l2 = 0.f; }
  float w = has_open ? elen[e] * open_frac[e] : elen[e];
#ifdef FA_LTS
  w *= float(lts_hb);           // weight: the edge stands for lts_hb finest stages
#endif
  float ev = l0 * w * dt;
  // plain stores (no atomics, no zero-fill); donor requests are summed in pass R
  lf[3 * e] = l0; lf[3 * e + 1] = l1; lf[3 * e + 2] = l2;
  rf[2 * e] = r1; rf[2 * e + 1] = r2;   // r0 == l0: not stored
  evt[e] = ev;
  flags[e] = (ai ? 1.f : 0.f) + (la ? 2.f : 0.f);
  if (has_open) {  // blocked-face pressure terms only when open fractions are used
    pl[e] = 0.5f * g * hc_l * hc_l;   // one depth per cell (the identity sum_faces p n L = 0)
    pr[e] = 0.5f * g * (ai ? hc_r : h_r) * (ai ? hc_r : h_r);
  }
"""

_PASS_R = r"""
  uint e = thread_position_in_grid.x;
  if (e >= uint(ip[0])) return;
#ifdef FA_LTS
  if (((lts[0] - 1) % lts[1 + int(eclass[e])]) != 0) return;
#endif
  float ev = evt[e];
  int f = int(flags[e]);
  if ((f & 2) && ev > 0.f) atomic_fetch_add_explicit(&requested[left[e]], ev, memory_order_relaxed);
  if ((f & 1) && ev < 0.f) atomic_fetch_add_explicit(&requested[right[e]], -ev, memory_order_relaxed);
"""

_PASS_B = r"""
  uint e = thread_position_in_grid.x;
  if (e >= uint(ip[0])) return;
#ifdef FA_LTS
  int lts_hb = lts[1 + int(eclass[e])];
  if (((lts[0] - 1) % lts_hb) != 0) return;
#define FA_AV hav
#else
#define FA_AV h
#endif
  int has_open = ip[1];
  float dt = fp[0];
  int L = left[e], R = right[e];
  bool interior = R >= 0;
  int SR = interior ? R : L;
  bool ai = (int(flags[e]) & 1) != 0;
  float ev = evt[e];
  float scale = 1.f;
  if (ev > 0.f) {
    scale = metal::min(1.f, metal::max(FA_AV[L], 0.f) * sarea[L] / metal::max(requested[L], 1.0e-12f));
  } else if (ai && ev < 0.f) {
    scale = metal::min(1.f, metal::max(FA_AV[SR], 0.f) * sarea[SR] / metal::max(requested[SR], 1.0e-12f));
  }
  float l0 = lf[3 * e] * scale, l1 = lf[3 * e + 1] * scale, l2 = lf[3 * e + 2] * scale;
  float r0 = lf[3 * e] * scale, r1 = rf[2 * e] * scale, r2 = rf[2 * e + 1] * scale;
  float nx = nxs[e], ny = nys[e];
  if (has_open) {
    l1 -= pl[e] * nx; l2 -= pl[e] * ny;
    r1 -= pr[e] * nx; r2 -= pr[e] * ny;
  }
  float w = has_open ? elen[e] * open_frac[e] : elen[e];
#ifdef FA_LTS
  w *= float(lts_hb);
#endif
  atomic_fetch_add_explicit(&dh[L], -l0 * w, memory_order_relaxed);
  atomic_fetch_add_explicit(&dhu[L], -l1 * w, memory_order_relaxed);
  atomic_fetch_add_explicit(&dhv[L], -l2 * w, memory_order_relaxed);
  if (ai) {
    atomic_fetch_add_explicit(&dh[R], r0 * w, memory_order_relaxed);
    atomic_fetch_add_explicit(&dhu[R], r1 * w, memory_order_relaxed);
    atomic_fetch_add_explicit(&dhv[R], r2 * w, memory_order_relaxed);
    atomic_store_explicit(&outward[e], 0.f, memory_order_relaxed);
  } else {
    atomic_store_explicit(&outward[e], l0 * w * dt, memory_order_relaxed);
  }
"""

_PASS_C = r"""
  uint c = thread_position_in_grid.x;
  if (c >= uint(ip[0])) return;
  int has_active = ip[1], has_roundoff = ip[2], has_heun = ip[3];
  float dt = fp[0], g = fp[1], md = fp[2];
  float h0 = h[c];
  bool act = has_active ? active[c] > 0.5f : (h0 == h0);
  float inc = dt * dh[c] / sarea[c];
  float hn;
  if (has_roundoff) {
    float corrected = inc - roundoff_in[c];
    float upd = h0 + corrected;
    float resid = (upd - h0) - corrected;
    hn = act ? metal::max(upd, 0.f) : 0.f;
    roundoff_out[c] = act ? (upd >= 0.f ? resid : 0.f) : 0.f;
  } else {
    hn = act ? metal::max(h0 + inc, 0.f) : 0.f;
    roundoff_out[c] = 0.f;
  }
  float qx = act ? hu[c] + dt * dhu[c] / sarea[c] : 0.f;
  float qy = act ? hv[c] + dt * dhv[c] / sarea[c] : 0.f;
  bool wet = hn > md;
  float hs = metal::max(hn, md);
  float ux = qx / hs, uy = qy / hs;
  float speed = metal::sqrt(ux * ux + uy * uy);
  float n = manning[c];
  float damping = 1.f + dt * g * n * n * speed / metal::pow(hs, 4.f / 3.f);
  float huo = wet ? qx / damping : 0.f, hvo = wet ? qy / damping : 0.f;
  if (has_heun) { hn = 0.5f * (hb[c] + hn); huo = 0.5f * (hub[c] + huo); hvo = 0.5f * (hvb[c] + hvo); }
  h_out[c] = hn;
  hu_out[c] = huo;
  hv_out[c] = hvo;
"""


_PASS_D = r"""
  uint c = thread_position_in_grid.x;
  if (c >= uint(ip[0])) return;
  int rain_arr = ip[1], inf_arr = ip[2], eva_arr = ip[3], has_active = ip[4], has_por = ip[5];
  float dt = fp[0], md = fp[1], rain_s = fp[2], inf_s = fp[3], eva_s = fp[4];
  float act = has_active ? active[c] : 1.f;
  float por = has_por ? porosity[c] : 1.f;
  float a = area[c];
  float sa = a * por;
  float r = metal::max(rain_arr ? rain[c] : rain_s, 0.f);
  float fi = metal::max(inf_arr ? infil[c] : inf_s, 0.f);
  float ev = metal::max(eva_arr ? evap[c] : eva_s, 0.f);
  float hc = h[c];
  float rain_plan = r * dt * act;
  hc = hc + rain_plan / por;
  float h_before = hc;
  float infil_depth = metal::min(hc, fi * dt * act / por);
  hc = hc - infil_depth;
  float evap_depth = metal::min(hc, ev * dt * act);
  hc = hc - evap_depth;
  float scale = h_before > md ? hc / metal::max(h_before, md) : 0.f;
  float qx = hu[c] * scale, qy = hv[c] * scale;
  bool wet = hc > md;
  h_out[c] = hc;
  hu_out[c] = wet ? qx : 0.f;
  hv_out[c] = wet ? qy : 0.f;
  vol_rain[c] = rain_plan * a;
  vol_infil[c] = infil_depth * sa;
  vol_evap[c] = evap_depth * sa;
  vol_final[c] = hc * sa;
"""


def enabled() -> bool:
    return os.environ.get("FLOODASTRA_METAL_FUSED", "1") != "0"


@lru_cache(maxsize=1)
def _kernels() -> tuple[Any, Any, Any]:
    import mlx.core as mx

    a = mx.fast.metal_kernel(
        name="floodastra_surface_a",
        input_names=["left", "right", "nxs", "nys", "elen", "open_frac", "crest", "bcode", "stage",
                     "h", "hu", "hv", "bed", "active", "grad", "inv_area", "dxl", "dyl", "dxr", "dyr", "so",
                     "fp", "ip"],
        output_names=["lf", "rf", "evt", "flags", "pl", "pr"],
        header=_HEADER, source=_PASS_A,
    )
    _REQUEST_KERNEL[:] = [mx.fast.metal_kernel(
        name="floodastra_surface_r",
        input_names=["left", "right", "evt", "flags", "ip"],
        output_names=["requested"],
        source=_PASS_R, atomic_outputs=True,
    )]
    b = mx.fast.metal_kernel(
        name="floodastra_surface_b",
        input_names=["left", "right", "nxs", "nys", "elen", "open_frac", "h", "sarea", "requested",
                     "lf", "rf", "evt", "flags", "pl", "pr", "fp", "ip"],
        output_names=["dh", "dhu", "dhv", "outward"],
        source=_PASS_B, atomic_outputs=True,
    )
    c = mx.fast.metal_kernel(
        name="floodastra_surface_c",
        input_names=["h", "hu", "hv", "dh", "dhu", "dhv", "sarea", "manning", "active",
                     "roundoff_in", "hb", "hub", "hvb", "fp", "ip"],
        output_names=["h_out", "hu_out", "hv_out", "roundoff_out"],
        source=_PASS_C,
    )
    d = mx.fast.metal_kernel(
        name="floodastra_surface_d",
        input_names=["h", "hu", "hv", "rain", "infil", "evap", "active", "porosity", "area", "fp", "ip"],
        output_names=["h_out", "hu_out", "hv_out", "vol_rain", "vol_infil", "vol_evap", "vol_final"],
        source=_PASS_D,
    )
    gk = mx.fast.metal_kernel(
        name="floodastra_surface_g",
        input_names=["left", "right", "nxs", "nys", "elen", "h", "hu", "hv", "bed", "active", "fp", "ip"],
        output_names=["grad"],
        source=_PASS_G, atomic_outputs=True,
    )
    gc = mx.fast.metal_kernel(
        name="floodastra_surface_gc",
        input_names=["cell_edges", "left", "right", "nxs", "nys", "elen", "h", "hu", "hv", "bed", "active",
                     "fp", "ip"],
        output_names=["grad"],
        source=_PASS_GC,
    )
    return a, b, c, d, gk, gc


def supported(state: Any, topology: Any) -> bool:
    import mlx.core as mx

    if topology.spatial_order == 2 and (topology.edge_left_dx_m is None or topology.edge_second_order is None):
        return False
    return all(
        getattr(a, "dtype", None) == mx.float32
        for a in (state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m, topology.cell_area_m2)
    )


_INV_AREA: dict[int, tuple[Any, Any]] = {}
_REQUEST_KERNEL: list = []


def _pack_shear_grad(state, topology, grad, forcing, mx):
    from floodastra.kernels import metal_shock
    if metal_shock.enabled() and metal_shock.supported(state, topology):
        return metal_shock.into_grad(state, topology, grad, forcing.min_depth_m, forcing.gravity_mps2)
    from floodastra.core.shock_sensor import cell_shear_weights
    shear = cell_shear_weights(state, topology, forcing.min_depth_m, mx, forcing.gravity_mps2)
    return mx.concatenate((grad.reshape(topology.cell_count, 8), shear[:, None]), axis=1).reshape(-1)


def advance(state: Any, topology: Any, forcing: Any, timestep_s: float, depth_roundoff_m: Any | None,
            heun_base: tuple | None = None, probe_edges: Any | None = None):
    """One fused advance; with ``heun_base`` the cell pass writes the Heun average (see cuda_surface).
    With ``probe_edges`` the result gains a last element: the volume moved across those edges
    in this stage (``kernels.edge_probe``; output only)."""
    import mlx.core as mx
    import numpy as np

    ka, kb, kc, _, kg, kgc = _kernels()
    f32 = mx.float32
    n_e = int(topology.edge_left_cell.shape[0])
    n_c = int(state.h_m.shape[0])
    dummy = mx.zeros((1,), dtype=f32)
    left = topology.edge_left_cell.astype(mx.int32)
    right = topology.edge_right_cell.astype(mx.int32)
    bcode = topology.boundary_code.astype(mx.int32)
    stage = forcing.boundary_stage_m
    stage_is_array = stage is not None and not np.isscalar(stage) and getattr(stage, "ndim", 0) > 0
    stage_arr = mx.broadcast_to(mx.array(stage, dtype=f32), (n_e,)) if stage_is_array else dummy
    stage_scalar = 0.0 if (stage is None or stage_is_array) else float(stage)
    sarea = topology.cell_area_m2 if topology.storage_porosity is None else topology.cell_area_m2 * topology.storage_porosity
    open_frac = topology.edge_open_fraction
    crest = topology.edge_barrier_crest_m
    active = topology.active_mask
    manning = topology.manning_n
    if getattr(manning, "ndim", 0) == 0:
        manning = mx.full((n_c,), manning, dtype=f32)
    from floodastra.core import triangular_backend as tb

    fp = mx.array([timestep_s, forcing.gravity_mps2, forcing.min_depth_m, stage_scalar, tb.MUSCL_WET_DEPTH_M,
                   tb.MUSCL_BLEND_DEPTH_M], dtype=f32)
    second = topology.spatial_order == 2
    if second:
        gfp = mx.array([tb.MUSCL_WET_DEPTH_M, forcing.min_depth_m], dtype=f32)
        common = [left, right, topology.edge_normal_x, topology.edge_normal_y, topology.edge_length_m,
                  state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
                  dummy if active is None else active, gfp]
        if topology.cell_edges is not None:  # gather: no atomics
            (grad,) = kgc(
                inputs=[topology.cell_edges, *common, mx.array([n_c, active is not None], dtype=mx.int32)],
                grid=(n_c, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(8 * n_c,)], output_dtypes=[f32],
            )
        else:
            (grad,) = kg(
                inputs=[*common, mx.array([n_e, active is not None], dtype=mx.int32)],
                grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(8 * n_c,)], output_dtypes=[f32], init_value=0,
            )
        hit = _INV_AREA.get(id(topology.cell_area_m2))
        if hit is None or hit[0] is not topology.cell_area_m2:
            hit = (topology.cell_area_m2, 1.0 / topology.cell_area_m2)
            _INV_AREA[id(topology.cell_area_m2)] = hit
        inv_area = hit[1]
        offsets = [topology.edge_left_dx_m, topology.edge_left_dy_m, topology.edge_right_dx_m,
                   topology.edge_right_dy_m, topology.edge_second_order]
    else:
        grad = inv_area = dummy
        offsets = [dummy] * 5
    if second:
        # Packing the sensor in the gradient buffer preserves Metal's 31-buffer LTS limit.
        grad = _pack_shear_grad(state, topology, grad, forcing, mx)
    ip_a = mx.array([n_e, open_frac is not None, crest is not None, bool(stage_is_array), active is not None,
                     tb.STAGE_VELOCITY_CODES[tb.STAGE_BOUNDARY_VELOCITY], second, topology.bed_reconstruction == "linear"], dtype=mx.int32)
    lf, rf, evt, flags, pl, pr = ka(
        inputs=[left, right, topology.edge_normal_x, topology.edge_normal_y, topology.edge_length_m,
                dummy if open_frac is None else open_frac, dummy if crest is None else crest, bcode,
                stage_arr, state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
                dummy if active is None else active, grad, inv_area, *offsets, fp, ip_a],
        grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(3 * n_e,), (2 * n_e,), (n_e,), (n_e,), (n_e if open_frac is not None else 1,),
                       (n_e if open_frac is not None else 1,)],
        output_dtypes=[f32] * 6,
    )
    (requested,) = _REQUEST_KERNEL[0](
        inputs=[left, right, evt, flags, mx.array([n_e], dtype=mx.int32)],
        grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_c,)], output_dtypes=[f32], init_value=0,
    )
    ip_b = mx.array([n_e, open_frac is not None], dtype=mx.int32)
    dh, dhu, dhv, outward = kb(
        inputs=[left, right, topology.edge_normal_x, topology.edge_normal_y, topology.edge_length_m,
                dummy if open_frac is None else open_frac, state.h_m, sarea, requested,
                lf, rf, evt, flags, pl, pr, fp, ip_b],
        grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_c,), (n_c,), (n_c,), (n_e,)],
        output_dtypes=[f32] * 4, init_value=0,
    )
    ip_c = mx.array([n_c, active is not None, depth_roundoff_m is not None, heun_base is not None],
                    dtype=mx.int32)
    hb = (dummy, dummy, dummy) if heun_base is None else heun_base
    h_new, hu_new, hv_new, roundoff = kc(
        inputs=[state.h_m, state.hu_m2ps, state.hv_m2ps, dh, dhu, dhv, sarea, manning,
                dummy if active is None else active,
                dummy if depth_roundoff_m is None else depth_roundoff_m.astype(f32), *hb, fp, ip_c],
        grid=(n_c, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_c,)] * 4, output_dtypes=[f32] * 4,
    )
    b_in = mx.sum(mx.maximum(-outward, 0.0))
    b_out = mx.sum(mx.maximum(outward, 0.0))
    result = (h_new, hu_new, hv_new, b_in - b_out, b_in, b_out)
    if depth_roundoff_m is not None:
        result = (*result, roundoff)
    if probe_edges is not None:
        from floodastra.kernels.edge_probe import applied_volume_metal

        result = (*result, applied_volume_metal(
            probe_edges.astype(mx.int32), left, right, lf, evt, flags, state.h_m, sarea, requested,
            topology.edge_length_m, open_frac, timestep_s))
    return result


def apply_sources(h, hu, hv, topology, forcing, timestep_s, inplace=False):  # Metal writes new outputs
    """Fused rainfall/infiltration/evaporation (reference: triangular_backend._apply_sources)."""
    import mlx.core as mx

    _, _, _, kd, _, _ = _kernels()
    f32 = mx.float32
    n_c = int(h.shape[0])
    dummy = mx.zeros((1,), dtype=f32)

    def rate(v):
        if v is not None and getattr(v, "ndim", 0) > 0:
            return mx.array(v, dtype=f32), 1, 0.0
        return dummy, 0, 0.0 if v is None else float(v)

    rain, ra, rs = rate(forcing.rainfall_rate_mps)
    inf, ia, is_ = rate(forcing.infiltration_capacity_mps)
    eva, ea, es = rate(forcing.evaporation_rate_mps)
    active, por = topology.active_mask, topology.storage_porosity
    fp = mx.array([timestep_s, forcing.min_depth_m, rs, is_, es], dtype=f32)
    ip = mx.array([n_c, ra, ia, ea, active is not None, por is not None], dtype=mx.int32)
    outs = kd(inputs=[h, hu, hv, rain, inf, eva, dummy if active is None else active,
                      dummy if por is None else por, topology.cell_area_m2, fp, ip],
              grid=(n_c, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[(n_c,)] * 7, output_dtypes=[f32] * 7)
    h2, hu2, hv2, vr, vi, ve, vf = outs
    return h2, hu2, hv2, mx.sum(vr), mx.sum(vi), mx.sum(ve), mx.sum(vf)


# ----------------------------------------------------------------------------------------------
# Local time stepping (ADR-0014). The edge kernels above are compiled a second time with
# FA_LTS defined: an edge class (A / D) selects the edges of a stage and weights D edges by the
# level ratio, and donor limiting reads the available depth ``hav``. Without FA_LTS the token
# stream is unchanged, so the global-step kernels are those of R1.5. The cell pass is LTS-only.

_LTS_CELL_BODY = r"""
  // One LTS stage's cell update (reference: stepping.lts.LocalTimeStepper._cell_reference).
  // A level-l cell takes Heun steps of dtf * hb[l] (B = 2 hb[l] stages; Euler: B = hb[l]). It
  // holds its step start ys through the first half and its Euler predictor through the second,
  // accumulates every edge evaluation's flux sum in a, and updates at the half ends:
  //   predictor  Y = ys + dtf a / A   (Euler over its step; kh keeps the first half's h sum),
  //   final      0.5 (ys + Euler(Y, a))  = ys + 0.5 dtf (kh + a) / A for h (compensated, carry rho).
  // Cells of a level below the domain's (m) only accumulate here; a finishing pass (finish > 0, zero
  // rates) processes the levels m .. finish - 1 only.
  const int lvl = int(clev[c]);
  const int hbl = ip[7 + lvl];
  const int B = order2 ? 2 * hbl : hbl;
  const int p = ((s - 1) % B) + 1;
  const float h0 = h[c], q0x = hu[c], q0y = hv[c];
  const bool act = has_active ? active[c] > 0.5f : (h0 == h0);
  const float sa = sarea[c];
  const float n = manning[c];
  float a0 = ah[c] + dh[c], a1 = ahu[c] + dhu[c], a2 = ahv[c] + dhv[c];
  float ko = kh[c], ro = rho[c];
  float ysh_ = ysh[c], ysx = yshu[c], ysy = yshv[c];
  float ho = h0, huo = q0x, hvo = q0y, av;
  const bool owned = finish ? (lvl >= m && lvl < finish) : (lvl >= m);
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
"""
_PASS_LTS_CELL = r"""
  uint c = thread_position_in_grid.x;
  if (c >= uint(ip[0])) return;
  const int has_active = ip[1], s = ip[2], m = ip[3], finish = ip[4], comp = ip[5], order2 = ip[6];
  // float parameters travel bit-cast in ip (Metal binds at most 31 buffers)
  const float dtf = as_type<float>(ip[15]), g = as_type<float>(ip[16]), md = as_type<float>(ip[17]);
""" + _LTS_CELL_BODY
_LTS_CELL_HEADER = r"""
#define FMAX(a, b) metal::max((a), (b))
#define FSQRT(a) metal::sqrt(a)
#define FPOW(a, b) metal::pow((a), (b))
"""


@lru_cache(maxsize=1)
def _kernels_lts() -> tuple[Any, ...]:
    import mlx.core as mx

    hdr = "#define FA_LTS 1\n"
    a = mx.fast.metal_kernel(
        name="floodastra_surface_a_lts",
        input_names=["left", "right", "nxs", "nys", "elen", "open_frac", "crest", "bcode", "stage",
                     "h", "hu", "hv", "bed", "active", "grad", "inv_area", "dxl", "dyl", "dxr", "dyr", "so",
                     "eclass", "dstage", "fp", "ip"],
        output_names=["lf", "rf", "evt", "flags", "pl", "pr"],
        header=hdr + _HEADER, source=_PASS_A,
    )
    r = mx.fast.metal_kernel(
        name="floodastra_surface_r_lts",
        input_names=["left", "right", "evt", "flags", "eclass", "lts", "ip"],
        output_names=["requested"],
        header=hdr, source=_PASS_R, atomic_outputs=True,
    )
    b = mx.fast.metal_kernel(
        name="floodastra_surface_b_lts",
        input_names=["left", "right", "nxs", "nys", "elen", "open_frac", "h", "sarea", "requested",
                     "lf", "rf", "evt", "flags", "pl", "pr", "eclass", "hav", "lts", "fp", "ip"],
        output_names=["dh", "dhu", "dhv", "outward"],
        header=hdr, source=_PASS_B, atomic_outputs=True,
    )
    gc = mx.fast.metal_kernel(
        name="floodastra_surface_gc_lts",
        input_names=["cell_edges", "left", "right", "nxs", "nys", "elen", "h", "hu", "hv", "bed", "active",
                     "cflag", "lts", "fp", "ip"],
        output_names=["grad"],
        header=hdr, source=_PASS_GC,
    )
    cell = mx.fast.metal_kernel(
        name="floodastra_lts_cell",
        input_names=["h", "hu", "hv", "dh", "dhu", "dhv", "sarea", "manning", "active", "clev",
                     "ysh", "yshu", "yshv", "ah", "ahu", "ahv", "kh", "rho", "ip"],
        output_names=["h_out", "hu_out", "hv_out", "ysh_out", "yshu_out", "yshv_out", "ah_out", "ahu_out",
                      "ahv_out", "hav_out", "kh_out", "rho_out"],
        header=_LTS_CELL_HEADER, source=_PASS_LTS_CELL,
    )
    return a, r, b, gc, cell


class _LtsContext:
    """Per (topology, plan) device arrays for the LTS kernels (built once per re-level)."""

    def __init__(self, topology: Any, plan: Any, manning: Any) -> None:
        import mlx.core as mx

        f32 = mx.float32
        self.plan = plan
        self.topology = topology
        self.dummy = mx.zeros((2,), dtype=f32)
        self.left = topology.edge_left_cell.astype(mx.int32)
        self.right = topology.edge_right_cell.astype(mx.int32)
        self.bcode = topology.boundary_code.astype(mx.int32)
        self.sarea = (topology.cell_area_m2 if topology.storage_porosity is None
                      else topology.cell_area_m2 * topology.storage_porosity)
        self.manning = manning.astype(f32)
        self.inv_area = 1.0 / topology.cell_area_m2
        self.eclass = plan.elev.astype(mx.uint8)        # stencil level per edge
        self.cflag = plan.glev.astype(mx.uint8)         # finest incident edge level per cell
        self.clev = plan.clev.astype(mx.uint8)          # level per cell
        self.hb = [int(x) for x in plan.hb] + [1] * (8 - len(plan.hb))
        self.cell_edges = topology.cell_edges.astype(mx.int32)
        mx.eval(self.left, self.right, self.bcode, self.sarea, self.manning, self.inv_area, self.eclass,
                self.cflag, self.clev, self.cell_edges)

    def lts(self, stage: int) -> Any:
        import mlx.core as mx

        return mx.array([stage, *self.hb], dtype=mx.int32)


_LTS_CTX: list = []


def lts_context(topology: Any, plan: Any, manning: Any) -> _LtsContext:
    """Cached per (topology, plan): the full mesh and its A-zone patch."""
    for hit in _LTS_CTX:
        if hit.plan is plan and hit.topology is topology:
            return hit
    hit = _LtsContext(topology, plan, manning)
    _LTS_CTX[:] = [hit, *_LTS_CTX[:3]]
    return hit


def lts_rates(ctx: _LtsContext, state: Any, hav: Any, topology: Any, forcing: Any, dtf: float, stage: int,
              probe_edges: Any | None = None, dstage: Any = None, frac: Any = None):
    """One LTS stage's edge passes: per-cell flux sums (dh, dhu, dhv), boundary in/out volumes and
    (optionally) the applied volume at ``probe_edges``. Only the edges whose level is evaluated at
    ``stage`` take part, each weighted by its level's stages per half step."""
    import mlx.core as mx
    import numpy as np

    from floodastra.core import triangular_backend as tb

    ka, kr, kb, kgc, _ = _kernels_lts()
    f32 = mx.float32
    n_e = int(topology.edge_left_cell.shape[0])
    n_c = int(state.h_m.shape[0])
    dummy = ctx.dummy
    lts = ctx.lts(stage)
    stage_no = stage
    stage = forcing.boundary_stage_m
    stage_is_array = stage is not None and not np.isscalar(stage) and getattr(stage, "ndim", 0) > 0
    stage_arr = mx.broadcast_to(mx.array(stage, dtype=f32), (n_e,)) if stage_is_array else dummy
    stage_scalar = 0.0 if (stage is None or stage_is_array) else float(stage)
    open_frac = topology.edge_open_fraction
    crest = topology.edge_barrier_crest_m
    active = topology.active_mask
    dst_arr, dst_scalar = dummy, 0.0
    if dstage is not None:
        if stage_is_array:
            dst_arr = mx.broadcast_to(mx.array(dstage, dtype=f32), (n_e,))
        else:
            dst_scalar = float(dstage)
    fr = [0.0] * 8 if frac is None else [float(x) for x in frac] + [0.0] * (8 - len(frac))
    fp = mx.array([dtf, forcing.gravity_mps2, forcing.min_depth_m, stage_scalar, tb.MUSCL_WET_DEPTH_M,
                   tb.MUSCL_BLEND_DEPTH_M, 1.0, dst_scalar, *fr, 0.0 if dstage is None else 1.0], dtype=f32)
    second = topology.spatial_order == 2
    if second:
        gfp = mx.array([tb.MUSCL_WET_DEPTH_M, forcing.min_depth_m], dtype=f32)
        (grad,) = kgc(
            inputs=[ctx.cell_edges, ctx.left, ctx.right, topology.edge_normal_x, topology.edge_normal_y,
                    topology.edge_length_m, state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
                    dummy if active is None else active, ctx.cflag, lts, gfp,
                    mx.array([n_c, active is not None], dtype=mx.int32)],
            grid=(n_c, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(8 * n_c,)], output_dtypes=[f32],
        )
        inv_area = ctx.inv_area
        offsets = [topology.edge_left_dx_m, topology.edge_left_dy_m, topology.edge_right_dx_m,
                   topology.edge_right_dy_m, topology.edge_second_order]
    else:
        grad = inv_area = dummy
        offsets = [dummy] * 5
    if second:
        # Packing the sensor in the gradient buffer preserves Metal's 31-buffer LTS limit.
        grad = _pack_shear_grad(state, topology, grad, forcing, mx)
    ip_a = mx.array([n_e, open_frac is not None, crest is not None, bool(stage_is_array), active is not None,
                     tb.STAGE_VELOCITY_CODES[tb.STAGE_BOUNDARY_VELOCITY], second, topology.bed_reconstruction == "linear", stage_no, *ctx.hb],
                    dtype=mx.int32)                 # LTS stage and level table travel in ip (31-buffer limit)
    lf, rf, evt, flags, pl, pr = ka(
        inputs=[ctx.left, ctx.right, topology.edge_normal_x, topology.edge_normal_y, topology.edge_length_m,
                dummy if open_frac is None else open_frac, dummy if crest is None else crest, ctx.bcode,
                stage_arr, state.h_m, state.hu_m2ps, state.hv_m2ps, topology.bed_elevation_m,
                dummy if active is None else active, grad, inv_area, *offsets, ctx.eclass, dst_arr, fp, ip_a],
        grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(3 * n_e,), (2 * n_e,), (n_e,), (n_e,), (n_e if open_frac is not None else 1,),
                       (n_e if open_frac is not None else 1,)],
        output_dtypes=[f32] * 6,
    )
    (requested,) = kr(
        inputs=[ctx.left, ctx.right, evt, flags, ctx.eclass, lts, mx.array([n_e], dtype=mx.int32)],
        grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_c,)], output_dtypes=[f32], init_value=0,
    )
    dh, dhu, dhv, outward = kb(
        inputs=[ctx.left, ctx.right, topology.edge_normal_x, topology.edge_normal_y, topology.edge_length_m,
                dummy if open_frac is None else open_frac, state.h_m, ctx.sarea, requested,
                lf, rf, evt, flags, pl, pr, ctx.eclass, hav, lts, fp,
                mx.array([n_e, open_frac is not None], dtype=mx.int32)],
        grid=(n_e, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_c,), (n_c,), (n_c,), (n_e,)],
        output_dtypes=[f32] * 4, init_value=0,
    )
    b_in = mx.sum(mx.maximum(-outward, 0.0))
    b_out = mx.sum(mx.maximum(outward, 0.0))
    probe = None
    if probe_edges is not None:
        from floodastra.kernels.edge_probe import applied_volume_metal_lts

        probe = applied_volume_metal_lts(probe_edges.astype(mx.int32), ctx.left, ctx.right, lf, evt, flags, hav,
                                         ctx.sarea, requested, topology.edge_length_m, open_frac, dtf,
                                         ctx.eclass, lts)
    return (dh, dhu, dhv), b_in, b_out, probe


def lts_zero_rates(ctx: _LtsContext, state: Any):
    """Zero flux sums (finishing pass after the patch stages)."""
    import mlx.core as mx

    n_c = int(state.h_m.shape[0])
    z = getattr(ctx, "_zero", None)
    if z is None or int(z.shape[0]) != n_c:
        z = mx.zeros((n_c,), dtype=mx.float32)
        ctx._zero = z
    return (z, z, z)


def lts_cell(ctx: _LtsContext, state: Any, rates: Any, ys: Any, acc: Any, stage: int, domain_level: int,
             finish: int, dtf: float, g: float, md: float, compensated: bool, order2: bool):
    """One LTS stage's cell update (see ``stepping.lts.LocalTimeStepper._cell_reference``).
    ``ys`` = step-start state (h, hu, hv); ``acc`` = (ah, ahu, ahv, kh, rho)."""
    import mlx.core as mx
    import numpy as np

    from floodastra.core.triangular_backend import TriangularSurfaceState

    *_, kcell = _kernels_lts()
    f32 = mx.float32
    n_c = int(state.h_m.shape[0])
    dummy = ctx.dummy
    active = ctx.topology.active_mask
    ip = np.concatenate([
        np.array([n_c, active is not None, stage, domain_level, int(finish), int(compensated), int(order2)], np.int32),
        np.asarray(ctx.hb, np.int32), np.array([dtf, g, md], np.float32).view(np.int32)])
    outs = kcell(
        inputs=[state.h_m, state.hu_m2ps, state.hv_m2ps, *rates, ctx.sarea, ctx.manning,
                dummy if active is None else active, ctx.clev, *ys, *acc, mx.array(ip)],
        grid=(n_c, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_c,)] * 12, output_dtypes=[f32] * 12,
    )
    h, hu, hv, y1, y2, y3, ah, ahu, ahv, hav, kh, rho = outs
    return TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv), (y1, y2, y3), (ah, ahu, ahv, kh, rho), hav


_PASS_LTS_LIMIT = r"""
  uint c = thread_position_in_grid.x;
  uint lid = thread_position_in_threadgroup.x;
  uint tg = threadgroup_position_in_grid.x;
  threadgroup float sm_[256];
  float v = INFINITY;
  if (c < uint(ip[0])) {
    float cfl = fp[0], g = fp[1], md = fp[2];
    float sp[4];
    int ids[4] = {int(c), nb[3 * c], nb[3 * c + 1], nb[3 * c + 2]};
    for (int k = 0; k < 4; ++k) {
      int j = ids[k];
      float hs = metal::max(h[j], md);
      float ux = hu[j] / hs, uy = hv[j] / hs;
      sp[k] = metal::sqrt(ux * ux + uy * uy) + metal::sqrt(g * hs);
    }
    float L = length[c];
    int lvl = int(clev[c]), K = ip[1];
    float spn = lvl == K - 1 ? sp[0] : metal::max(metal::max(sp[0], sp[1]), metal::max(sp[2], sp[3]));
    float dt = cfl * L / metal::max(spn, 1.0e-12f);
    if (!metal::isfinite(dt)) dt = INFINITY;
    v = dt * (float(ip[2]) / float(ip[2 + lvl]));
  }
  sm_[lid] = v;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (lid < s) sm_[lid] = metal::min(sm_[lid], sm_[lid + s]);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
  if (lid == 0) part[tg] = sm_[0];
"""


@lru_cache(maxsize=1)
def _limit_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(name="floodastra_lts_limit_levels",
                                input_names=["h", "hu", "hv", "length", "nb", "clev", "fp", "ip"],
                                output_names=["part"], source=_PASS_LTS_LIMIT)


def lts_limit_levels(state: Any, length: Any, nb: Any, clev: Any, hb: tuple, cfl: float, g: float,
                     md: float) -> Any:
    """Macro-step limit: min over cells of dt_i x hb[0] / hb[level_i] (finest level: own wave
    speed; others: the fastest of the cell and its edge neighbours). One fused pass."""
    import mlx.core as mx

    n = int(state.h_m.shape[0])
    groups = (n + 255) // 256
    hbp = [int(x) for x in hb] + [1] * (8 - len(hb))
    (part,) = _limit_kernel()(
        inputs=[state.h_m, state.hu_m2ps, state.hv_m2ps, length, nb, clev.astype(mx.uint8),
                mx.array([cfl, g, md], dtype=mx.float32), mx.array([n, len(hb), *hbp], dtype=mx.int32)],
        grid=(groups * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(groups,)], output_dtypes=[mx.float32])
    return mx.min(part)
