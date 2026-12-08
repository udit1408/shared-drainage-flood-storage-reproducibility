"""Semi-implicit 1D node-link network step (ADR-0018).

Local-inertial momentum with the head gradient implicit (theta = 1) and friction / minor losses
linearised at Q^n (the explicit scheme's semi-implicit friction):

    Q_l^{n+1} = c_l - d_l (H_dn^{n+1} - H_up^{n+1}),
    c_l = (Q_l^n - dt * advection_l) / D_l,   d_l = g A_l dt / (L_l D_l),
    D_l = 1 + g dt |Q_l^n| A_l / K_l^2        (conveyance tables; or n^2 / (A R^{4/3}) without them),

with A_l, K_l at the face level of time n (``network1d.FACE_LEVEL_MODE``). Continuity per node with
the node's own storage law V_i(H):

    V_i(H_i^{n+1}) + dt sum_l d_l (H_i - H_j)^{n+1} = V_i(H_i^n) + dt (sum_in c - sum_out c + q_i) = b_i,

a symmetric M-matrix system plus a monotone V(H). It is solved by Newton (Jacobian
diag(B_i) + dt L_d, B_i = dV/dH the plan area) with a Jacobi-preconditioned conjugate gradient on
each Newton step (matrix-free, plain ``xp``: NumPy, CuPy and MLX). Fixed-level nodes are
Dirichlet. Structure links keep their explicit discharge law at time n (their flow is part of c,
d = 0), as in the explicit scheme.

Exact conservation: after the solve the link flows Q^{n+1} are formed from the heads, donor-limited
as in ``network1d.step``, and the node volumes are updated explicitly from them,
V^{n+1} = V^n + dt (sum Q + q). The heads only decide the flows, so the volume balance is exact to
round-off whatever the solver tolerance.

There is no gravity-wave / storage CFL: the step is chosen for accuracy (``dt_max``). The scheme is
first order in time in the wave terms (backward Euler), dissipative, monotone for the heads
(M-matrix), and stable for any dt with the friction linearisation.

Provenance: the formulation follows the Navsari prototype
``flood_Agent_parallel/Navsari/module_02/revisions/dual_outlet_20261014/claude_design/
performance_acceleration_20261016/semi_implicit_network.py`` (sha256 083f735a...e0629, read only):
Casulli-type semi-implicit network, implicit head gradient, Newton on the storage law, explicit
outflow limiter. Differences here: matrix-free PCG on the device instead of scipy spsolve, the
engine's tabulated sections and conveyance, structures and advection, exact volume update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from floodastra.physics import network1d as n1

G = n1.GRAVITY


@dataclass
class ImplicitStats:
    newton: int = 0
    cg: int = 0
    residual_m3: float = 0.0


def _scatter(xp: Any, idx: Any, values: Any, size: int) -> Any:
    from floodastra.core.network_kernels import scatter_add_1d

    return scatter_add_1d(idx, values, size)


def _set_rows(xp: Any, a: Any, idx: Any, values: Any) -> Any:
    return n1._set_rows(xp, a, idx, values)


def _plan_area(arr: n1.NetworkArrays, level: Any) -> Any:
    """dV/dH at ``level`` from the node's volume table (piecewise linear V -> piecewise constant B)."""
    xp = arr.xp
    s = xp.maximum((level - arr.node_z0) / arr.node_dz, 0.0)
    i0 = xp.minimum(xp.floor(s), arr.levels - 2).astype(xp.int32)
    rows = xp.arange(arr.n_nodes, dtype=xp.int32)
    flat = arr.node_vol.reshape(-1)
    base = rows * arr.levels + i0
    return (xp.take(flat, base + 1) - xp.take(flat, base)) / arr.node_dz


def semi_implicit_step(arr: n1.NetworkArrays, state: n1.NetworkState, dt: float,
                       node_inflow_m3ps: Any | None = None, fixed_level_nodes: Any | None = None,
                       fixed_level_m: Any | None = None, structures: Any | None = None,
                       min_depth_m: float = 1.0e-3, tol: float = 1.0e-6, cg_tol: float = 1.0e-8,
                       max_newton: int = 8, max_cg: int = 400, stats: ImplicitStats | None = None,
                       structure_limit: bool = False):
    """One semi-implicit network step of ``dt`` (see the module docstring).

    Returns (NetworkState, {"boundary_in_m3": ..., "level_m": H^{n+1}}). ``tol``: Newton stop on
    max |residual| / max(B) (m); the volume balance does not depend on it."""
    xp = arr.xp
    m, n = arr.n_links, arr.n_nodes
    up, dn = arr.link_up, arr.link_dn
    h = n1.level_from_volume(arr, state.volume_m3)
    fixed = fixed_level_nodes
    if fixed is not None:
        h = _set_rows(xp, h, fixed, fixed_level_m)
    h_up, h_dn = xp.take(h, up), xp.take(h, dn)
    q = state.q_m3ps
    if n1.FACE_LEVEL_MODE == "upwind":
        forward = xp.where(q != 0.0, q > 0.0, h_up >= h_dn)
        face = xp.where(forward, h_up, h_dn)
    else:
        face = xp.maximum(h_up, h_dn)
    wet = (face - arr.link_z0) > min_depth_m
    area = xp.maximum(n1._table_at(xp, arr.link_area, arr.link_z0, arr.link_dz, face, arr.levels), 1e-9)
    if arr.link_conveyance is not None:
        conv = n1._table_at(xp, arr.link_conveyance, arr.link_z0, arr.link_dz, face, arr.levels)
        fric = 1.0 + G * dt * xp.abs(q) * area / xp.maximum(conv * conv, 1e-12)
    else:
        radius = xp.maximum(n1._table_at(xp, arr.link_radius, arr.link_z0, arr.link_dz, face, arr.levels), 1e-6)
        fric = 1.0 + G * dt * arr.link_n * arr.link_n * xp.abs(q) / (area * radius ** (4.0 / 3.0))
    mom = q
    if n1.ADVECTION:
        mom = mom - n1._advection(xp, arr, q, area, wet) * dt
    c = xp.where(wet, mom / fric, 0.0)
    d = xp.where(wet, G * area * dt / (arr.link_len * fric), 0.0)
    if structures is not None and int(structures.link.shape[0]) > 0:
        from floodastra.physics.structures import structure_discharge

        s_up, s_dn = xp.take(h_up, structures.link), xp.take(h_dn, structures.link)
        sq = structure_discharge(xp, structures, s_up, s_dn)
        c = _set_rows(xp, c, structures.link, sq)
        if structure_limit:
            sq = n1.relax_structures(arr, structures, state.volume_m3, h, c, dt, fixed, node_inflow_m3ps)
            c = _set_rows(xp, c, structures.link, sq)
        d = _set_rows(xp, d, structures.link, 0.0 * sq)
    # explicit part limited for positivity (as the explicit outflow limiter)
    v0 = xp.maximum(state.volume_m3, 0.0)
    inflow = node_inflow_m3ps
    out_c = _scatter(xp, up, xp.maximum(c, 0.0) * dt, n) + _scatter(xp, dn, xp.maximum(-c, 0.0) * dt, n)
    avail = v0 + (0.0 if inflow is None else xp.maximum(inflow, 0.0) * dt)
    if inflow is not None:
        out_c = out_c + xp.maximum(-inflow, 0.0) * dt
    scale = xp.minimum(1.0, avail / xp.maximum(out_c, 1e-12))
    donor = xp.where(c >= 0.0, up, dn)
    c = c * xp.take(scale, donor)
    q_in = 0.0 if inflow is None else xp.where(inflow < 0.0, inflow * scale, inflow)
    b = v0 + dt * (q_in + _scatter(xp, dn, c, n) - _scatter(xp, up, c, n))
    w = dt * d                                                    # Laplacian weights (m2)
    free = xp.ones((n,), dtype=v0.dtype)
    if fixed is not None:
        free = _set_rows(xp, free, fixed, 0.0 * xp.take(free, fixed))

    def lap(x):
        dx = xp.take(x, up) - xp.take(x, dn)
        return _scatter(xp, up, w * dx, n) - _scatter(xp, dn, w * dx, n)

    def host(v):
        return np.asarray(v.get() if hasattr(v, "get") else v)

    def dot(a, bb):
        return float(host(xp.sum(a * bb)))

    x = h
    st = stats if stats is not None else ImplicitStats()
    for it in range(max_newton):
        vol = n1.volume_from_level(arr, x)
        res = (vol + lap(x) - b) * free
        bplan = xp.maximum(_plan_area(arr, x), 1e-6)
        rmax = float(host(xp.max(xp.abs(res) / bplan)))
        st.newton = it + 1
        if rmax <= tol:
            break
        # J dx = -res on free nodes (fixed nodes: dx = 0); Jacobi-preconditioned CG
        diag = bplan + _scatter(xp, up, w, n) + _scatter(xp, dn, w, n)
        rhs = -res
        dxv = 0.0 * x
        r = rhs
        zz = r / diag * free
        p = zz
        rz = dot(r, zz)
        r0 = max(np.sqrt(dot(r, r)), 1e-30)
        for k in range(max_cg):
            ap = (bplan * p + lap(p)) * free
            alpha = rz / max(dot(p, ap), 1e-300)
            dxv = dxv + alpha * p
            r = r - alpha * ap
            st.cg += 1
            if np.sqrt(dot(r, r)) <= cg_tol * r0:
                break
            zz = r / diag * free
            rz_new = dot(r, zz)
            p = zz + (rz_new / max(rz, 1e-300)) * p
            rz = rz_new
        x = x + dxv
        x = xp.maximum(x, arr.node_z0)                     # no head below the node bed (V = 0 there)
    st.residual_m3 = rmax
    q1 = c - d * (xp.take(x, dn) - xp.take(x, up))
    # donor limiting of the final flows, then the exact volume update
    out_q = _scatter(xp, up, xp.maximum(q1, 0.0) * dt, n) + _scatter(xp, dn, xp.maximum(-q1, 0.0) * dt, n)
    if inflow is not None:
        out_q = out_q + xp.maximum(-inflow, 0.0) * dt
    sc = xp.minimum(1.0, avail / xp.maximum(out_q, 1e-12))
    q1 = q1 * xp.take(sc, xp.where(q1 >= 0.0, up, dn))
    net = _scatter(xp, dn, q1 * dt, n) - _scatter(xp, up, q1 * dt, n)
    if inflow is not None:
        net = net + xp.where(inflow < 0.0, inflow * sc, inflow) * dt
    new_volume = xp.maximum(state.volume_m3 + net, 0.0)
    boundary_in = xp.zeros((), dtype=new_volume.dtype)
    if fixed is not None:
        target = xp.take(n1.volume_from_level(arr, x), fixed)
        boundary_in = xp.sum(target - xp.take(new_volume, fixed))
        new_volume = _set_rows(xp, new_volume, fixed, target)
    return n1.NetworkState(new_volume, q1), {"boundary_in_m3": boundary_in, "level_m": x}
