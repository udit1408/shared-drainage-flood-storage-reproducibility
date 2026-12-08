"""R1.8 flux unit tests: HLLC tangential momentum (Toro) on top of the R1.6.1 HLL flux.

Reference: the R1.6.1 plain HLL flux, reproduced here verbatim (``_hll_r161``). The R1.8 flux must keep the mass and normal
momentum fluxes, be bit-identical when neither side has tangential velocity, carry no tangential flux across a pure-shear face,
handle dry sides, leave the supersonic branches unchanged and be rotation invariant.
"""

from __future__ import annotations

import numpy as np

from floodastra.core.equations import hll_shallow_water_normal_flux as hllc

G = 9.80665


def _hll_r161(h_left, hu_left, hv_left, h_right, hu_right, hv_right, nx, ny, g=G, md=1.0e-5):
    xp = np
    h_l, h_r = xp.maximum(h_left, 0.0), xp.maximum(h_right, 0.0)
    wl, wr = h_l > md, h_r > md
    u_l = xp.where(wl, hu_left / xp.maximum(h_l, md), 0.0); v_l = xp.where(wl, hv_left / xp.maximum(h_l, md), 0.0)
    u_r = xp.where(wr, hu_right / xp.maximum(h_r, md), 0.0); v_r = xp.where(wr, hv_right / xp.maximum(h_r, md), 0.0)
    un_l, un_r = u_l * nx + v_l * ny, u_r * nx + v_r * ny
    c_l, c_r = xp.sqrt(g * h_l), xp.sqrt(g * h_r)
    p_l, p_r = 0.5 * g * h_l * h_l, 0.5 * g * h_r * h_r
    f = [(h_l * un_l, h_r * un_r), (hu_left * un_l + p_l * nx, hu_right * un_r + p_r * nx),
         (hv_left * un_l + p_l * ny, hv_right * un_r + p_r * ny)]
    s_l, s_r = xp.minimum(un_l - c_l, un_r - c_r), xp.maximum(un_l + c_l, un_r + c_r)
    den = xp.where(xp.abs(s_r - s_l) > 1e-12, s_r - s_l, 1.0)
    U = [(h_l, h_r), (hu_left, hu_right), (hv_left, hv_right)]
    out = []
    for (fl, fr), (ul, ur) in zip(f, U):
        mid = (s_r * fl - s_l * fr + s_l * s_r * (ur - ul)) / den
        out.append(xp.where(s_l >= 0, fl, xp.where(s_r <= 0, fr, mid)))
    dry = ~(wl | wr)
    return tuple(xp.where(dry, 0.0, o) for o in out)


def _states(n=20000, seed=3, zero_ut=False):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0, 5, (2, n)); h[0, ::9] = 0; h[1, ::11] = 0; h[:, ::13] = 0
    un = rng.normal(0, 3, (2, n)); ut = 0 * un if zero_ut else rng.normal(0, 3, (2, n))
    th = rng.uniform(0, 2 * np.pi, n); nx, ny = np.cos(th), np.sin(th)
    q = lambda k: (h[k] * (un[k] * nx - ut[k] * ny), h[k] * (un[k] * ny + ut[k] * nx))  # noqa: E731
    return h, q(0), q(1), nx, ny


def test_mass_and_normal_momentum_unchanged():
    h, qa, qb, nx, ny = _states()
    a = _hll_r161(h[0], *qa, h[1], *qb, nx, ny)
    b = hllc(h[0], *qa, h[1], *qb, nx, ny)
    assert np.max(np.abs(a[0] - b[0])) <= 1e-13
    na, nb = a[1] * nx + a[2] * ny, b[1] * nx + b[2] * ny
    assert np.max(np.abs(na - nb)) <= 1e-13 * max(1.0, float(np.max(np.abs(na))))


def test_bit_identical_without_tangential_velocity():
    # exactly zero tangential velocity (1D problems, lake at rest): bit for bit the R1.6.1 flux
    rng = np.random.default_rng(5)
    n = 5000
    h = rng.uniform(0, 5, (2, n)); h[0, ::9] = 0
    un = rng.normal(0, 3, (2, n))
    for nx, ny in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)):
        nxa, nya = np.full(n, nx), np.full(n, ny)
        qa = (h[0] * un[0] * nx, h[0] * un[0] * ny); qb = (h[1] * un[1] * nx, h[1] * un[1] * ny)
        a = _hll_r161(h[0], *qa, h[1], *qb, nxa, nya)
        b = hllc(h[0], *qa, h[1], *qb, nxa, nya)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    # arbitrary normals with zero tangential velocity: identical to round-off
    h, qa, qb, nx, ny = _states(zero_ut=True)
    a = _hll_r161(h[0], *qa, h[1], *qb, nx, ny)
    b = hllc(h[0], *qa, h[1], *qb, nx, ny)
    assert all(np.max(np.abs(x - y)) <= 1e-12 * max(1.0, float(np.max(np.abs(x)))) for x, y in zip(a, b))


def test_pure_shear_face_carries_no_tangential_flux():
    hh = np.full(3, 3.0); z = np.zeros(3); one = np.ones(3)
    a = _hll_r161(hh, z, hh * 0.5, hh, z, hh * 2.5, one, z)
    b = hllc(hh, z, hh * 0.5, hh, z, hh * 2.5, one, z)
    assert np.allclose(a[2], -0.5 * np.sqrt(G * 3.0) * 3.0 * 2.0)        # HLL: -(c/2) h du (numerical viscosity)
    assert np.all(b[2] == 0.0) and np.all(b[0] == 0.0)


def test_upwind_tangential_velocity_and_dry_sides():
    one, z = np.ones(1), np.zeros(1)
    # flow left -> right: tangential flux = mass flux x left tangential velocity
    f = hllc(np.array([2.0]), np.array([2.0]), np.array([1.0]), np.array([2.0]), np.array([2.0]), np.array([-3.0]), one, z)
    assert np.isclose(f[2][0], f[0][0] * 0.5)
    for hl, hr in ((0.0, 1.0), (1.0, 0.0)):
        hl_, hr_ = np.array([hl]), np.array([hr])
        f = hllc(hl_, hl_ * 0.5, hl_ * 0.7, hr_, hr_ * -0.2, hr_ * 0.3, one, z)
        assert np.all(np.isfinite(np.concatenate(f)))
    f = hllc(z, z, z, z, z, z, one, z)
    assert all(np.all(x == 0.0) for x in f)


def test_supersonic_branches_unchanged():
    one, z = np.ones(2), np.zeros(2)
    h = np.array([0.5, 0.5])
    a = _hll_r161(h, h * 8.0, h * 1.5, h, h * 9.0, h * -2.0, one, z)                    # supercritical to the right
    b = hllc(h, h * 8.0, h * 1.5, h, h * 9.0, h * -2.0, one, z)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_rotation_invariance():
    h, qa, qb, nx, ny = _states()
    rot = 0.7
    c, s = np.cos(rot), np.sin(rot)
    R = lambda x, y: (c * x - s * y, s * x + c * y)                                       # noqa: E731
    f = hllc(h[0], *qa, h[1], *qb, nx, ny)
    g = hllc(h[0], *R(*qa), h[1], *R(*qb), *R(nx, ny))
    assert np.max(np.abs(np.array(R(f[1], f[2])) - np.array(g[1:]))) <= 1e-9
    assert np.max(np.abs(f[0] - g[0])) <= 1e-12
