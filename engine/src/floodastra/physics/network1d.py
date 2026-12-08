"""1D open-channel network on irregular cross-sections (backend-neutral array code).

Node-link (staggered) scheme for rivers and creeks:
  * nodes hold storage V and water level H (computational sections, junctions);
  * links between two nodes hold discharge Q.

Momentum is the local-inertial (Bates-type) form with semi-implicit friction:

    Q* = (Q - g A_f dt (H_dn - H_up) / L) / (1 + g dt n^2 |Q| / (A_f R_f^(4/3)))

with the face flow area A_f and hydraulic radius R_f taken at the face water depth
h_f = max(H_up, H_dn) - z_face. This is exactly well-balanced (still water stays still
over any bed) and stable for dt <= cfl * L / sqrt(g D). Advection is neglected, which
is appropriate for tidal rivers and creeks at low Froude number (engineering use).

Irregular sections are represented by per-element tables at K equally spaced levels
above the element's lowest point, evaluated by vectorised linear interpolation, so
the same code runs on NumPy, MLX and CuPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

GRAVITY = 9.80665
# Face water level used for link conveyance: "max" (max of the two node levels, LISFLOOD-style)
# or "upwind" (level of the donor node by the sign of the previous discharge / slope).
FACE_LEVEL_MODE = "max"
# Convective acceleration in link momentum (full dynamic instead of local inertial): upwind
# u du/dx with the upstream speed taken as the flow-weighted speed of water arriving at the donor
# node (handles junctions). Off by default (local inertial, unchanged results).
ADVECTION = False
# Critical-flow cap on link discharge, |Q| <= FROUDE_LIMIT * A sqrt(g A / B) at the face (None = off).
# A subcritical channel cannot pass more than critical flow over a controlling (sill) section;
# without the cap an explicit scheme over-drains through shallow sections.
FROUDE_LIMIT: float | None = None


# --------------------------------------------------------------------------- sections


def section_properties(station_m: np.ndarray, elevation_m: np.ndarray, levels_m: np.ndarray):
    """Area, top width and wetted perimeter of one cross-section at given water levels.

    The section is a polyline (station, elevation) across the channel, left to right.
    Water is assumed contained between the section ends (vertical walls beyond them).
    """

    x = np.asarray(station_m, dtype=np.float64)
    z = np.asarray(elevation_m, dtype=np.float64)
    if x.ndim != 1 or x.shape != z.shape or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("section stations must be strictly increasing with matching elevations.")
    area = np.zeros(len(levels_m))
    width = np.zeros(len(levels_m))
    perim = np.zeros(len(levels_m))
    x0, x1, z0, z1 = x[:-1], x[1:], z[:-1], z[1:]
    for i, level in enumerate(np.asarray(levels_m, dtype=np.float64)):
        d0, d1 = level - z0, level - z1
        both = (d0 > 0) & (d1 > 0)
        one0 = (d0 > 0) & (d1 <= 0)
        one1 = (d0 <= 0) & (d1 > 0)
        dx = x1 - x0
        dz = z1 - z0
        seg_len = np.hypot(dx, dz)
        # fully wet segments
        a = np.where(both, 0.5 * (d0 + d1) * dx, 0.0)
        w = np.where(both, dx, 0.0)
        p = np.where(both, seg_len, 0.0)
        # partially wet segments
        frac0 = np.where(one0, d0 / np.where(one0, d0 - d1, 1.0), 0.0)
        frac1 = np.where(one1, d1 / np.where(one1, d1 - d0, 1.0), 0.0)
        a += 0.5 * d0 * frac0 * dx * one0 + 0.5 * d1 * frac1 * dx * one1
        w += frac0 * dx * one0 + frac1 * dx * one1
        p += frac0 * seg_len * one0 + frac1 * seg_len * one1
        # vertical walls at the ends if water is above the end points
        p_wall = max(level - z[0], 0.0) + max(level - z[-1], 0.0)
        area[i], width[i], perim[i] = a.sum(), w.sum(), p.sum() + p_wall
    return area, width, perim


@dataclass(frozen=True)
class SectionTable:
    """Tabulated geometry at K levels: invert z0, spacing dz, area, width, hydraulic radius,
    and optionally conveyance K = A R^(2/3) / n (processed tables that embed section roughness)."""

    invert_m: float
    dz_m: float
    area_m2: np.ndarray
    width_m: np.ndarray
    radius_m: np.ndarray
    conveyance: np.ndarray | None = None

    @classmethod
    def from_processed(cls, level_m, area_m2, width_m, radius_m, conveyance=None, levels: int = 48,
                       extra_height_m: float = 2.0, above_top: str = "walls"):
        """Resample a processed table (non-uniform levels, e.g. MIKE xns11 processed data) onto
        `levels` uniform levels from its lowest level, up to `extra_height_m` above its top.

        Above the top processed level the section continues with vertical walls at its ends (the
        convention of `section_properties`): width stays at the top width, area grows by
        top width x height, the wetted perimeter by twice the height, so R = A / (P_top + 2 dh) and
        K = K_top (A / A_top) (R / R_top)^(2/3). ``above_top="linear"`` restores the R1.0 behaviour
        (width, radius and conveyance extrapolated with the slope of the last two levels while the
        area is prismatic), whose storage width is inconsistent with its area (dA/dh != width)."""
        if above_top not in ("walls", "linear"):
            raise ValueError("above_top must be 'walls' or 'linear'.")
        lv = np.asarray(level_m, dtype=np.float64)
        order = np.argsort(lv)
        lv = lv[order]
        lv, uniq = np.unique(lv, return_index=True)

        def col(a):
            return None if a is None else np.asarray(a, dtype=np.float64)[order][uniq]

        a, w, r, k = col(area_m2), col(width_m), col(radius_m), col(conveyance)
        top = lv[-1] + extra_height_m
        grid = np.linspace(lv[0], top, levels)

        def resample(v):
            if v is None:
                return None
            out = np.interp(grid, lv, v)
            above = grid > lv[-1]
            if len(lv) >= 2 and np.any(above):
                slope = (v[-1] - v[-2]) / max(lv[-1] - lv[-2], 1e-9)
                out[above] = v[-1] + slope * (grid[above] - lv[-1])
            return np.maximum(out, 0.0)

        # area above the top: extend with the top width (prismatic continuation)
        area = np.interp(grid, lv, a)
        above = grid > lv[-1]
        dh = grid[above] - lv[-1]
        area[above] = a[-1] + w[-1] * dh
        width, radius, conv = resample(w), resample(r), resample(k)
        if above_top == "walls" and np.any(above):
            width[above] = w[-1]
            if r[-1] > 0 and a[-1] > 0:
                radius[above] = area[above] / (a[-1] / r[-1] + 2.0 * dh)
                if conv is not None:
                    conv[above] = k[-1] * (area[above] / a[-1]) * (radius[above] / r[-1]) ** (2.0 / 3.0)
        return cls(float(lv[0]), (top - lv[0]) / (levels - 1), area, width, radius, conv)

    def at(self, level_m: np.ndarray, column: str) -> np.ndarray:
        """Host evaluation of a column at absolute levels (0 below the invert, linear above the top)."""
        v = getattr(self, column)
        grid = self.invert_m + self.dz_m * np.arange(len(v))
        out = np.interp(level_m, grid, v)
        above = level_m > grid[-1]
        if np.any(above):
            out[above] = v[-1] + (v[-1] - v[-2]) / self.dz_m * (level_m[above] - grid[-1])
        return np.where(level_m <= self.invert_m, 0.0, np.maximum(out, 0.0))

    @classmethod
    def series(cls, a: "SectionTable", b: "SectionTable", manning_n: float, levels: int = 48) -> "SectionTable":
        """Link table between two end sections acting in series over two half-lengths: invert = the
        higher invert (a sill controls), area/width/radius = mean of the two sections at the same
        level, conveyance from friction in series, 1/K^2 = (1/K_a^2 + 1/K_b^2) / 2,
        with K = A R^(2/3) / n of each section."""
        invert = max(a.invert_m, b.invert_m)
        top = max(a.invert_m + a.dz_m * (len(a.area_m2) - 1), b.invert_m + b.dz_m * (len(b.area_m2) - 1))
        grid = np.linspace(invert, max(top, invert + 1.0), levels)
        cols = {}
        for c in ("area_m2", "width_m", "radius_m"):
            cols[c] = 0.5 * (a.at(grid, c) + b.at(grid, c))
        ka = a.at(grid, "area_m2") * a.at(grid, "radius_m") ** (2.0 / 3.0) / manning_n
        kb = b.at(grid, "area_m2") * b.at(grid, "radius_m") ** (2.0 / 3.0) / manning_n
        with np.errstate(divide="ignore"):
            k = np.where((ka > 0) & (kb > 0), np.sqrt(2.0 / (1.0 / np.maximum(ka, 1e-12) ** 2 + 1.0 / np.maximum(kb, 1e-12) ** 2)), 0.0)
        return cls(float(invert), float(grid[1] - grid[0]), cols["area_m2"], cols["width_m"], cols["radius_m"], k)

    @classmethod
    def from_section(cls, station_m, elevation_m, top_m: float | None = None, levels: int = 48):
        z = np.asarray(elevation_m, dtype=np.float64)
        invert = float(z.min())
        top = float(z.max()) + 2.0 if top_m is None else float(top_m)
        lv = np.linspace(invert, top, levels)
        a, w, p = section_properties(station_m, elevation_m, lv)
        r = np.where(p > 0, a / np.maximum(p, 1e-12), 0.0)
        return cls(invert, (top - invert) / (levels - 1), a, w, r)

    @classmethod
    def trapezoid(cls, bottom_width_m: float, side_slope: float, invert_m: float, height_m: float,
                  levels: int = 48):
        """Trapezoid with side slope (horizontal:vertical) and given height above invert."""
        half = 0.5 * bottom_width_m
        st = np.array([-half - side_slope * height_m, -half, half, half + side_slope * height_m])
        el = np.array([invert_m + height_m, invert_m, invert_m, invert_m + height_m])
        st = st - st[0]
        return cls.from_section(st, el, top_m=invert_m + height_m + 2.0, levels=levels)


# --------------------------------------------------------------------------- network


@dataclass
class ChannelNetwork:
    """Host description of a node-link channel network."""

    node_invert_m: np.ndarray          # (n_nodes,)
    node_plan_length_m: np.ndarray     # (n_nodes,) channel length represented by each node
    node_tables: list[SectionTable]    # section at each node (storage width)
    link_up: np.ndarray                # (n_links,) node index
    link_dn: np.ndarray                # (n_links,) node index
    link_length_m: np.ndarray          # (n_links,)
    link_manning_n: np.ndarray         # (n_links,)
    link_tables: list[SectionTable]    # section at each link face (conveyance)


@dataclass
class NetworkArrays:
    """Device arrays for the network (one backend)."""

    xp: Any
    n_nodes: int
    n_links: int
    levels: int
    node_z0: Any
    node_dz: Any
    node_width: Any        # (n_nodes, K) top width at table levels
    node_vol: Any          # (n_nodes, K) storage volume at table levels
    node_plan_len: Any
    link_up: Any
    link_dn: Any
    link_len: Any
    link_n: Any
    link_z0: Any
    link_dz: Any
    link_area: Any         # (n_links, K)
    link_radius: Any       # (n_links, K)
    link_conveyance: Any = None  # (n_links, K) when every link table carries conveyance
    link_width: Any = None       # (n_links, K) top width (critical-flow cap)


def to_arrays(net: ChannelNetwork, xp: Any) -> NetworkArrays:
    levels = len(net.node_tables[0].area_m2)
    if any(len(t.area_m2) != levels for t in net.node_tables + net.link_tables):
        raise ValueError("all section tables must have the same number of levels.")
    nz0 = np.array([t.invert_m for t in net.node_tables])
    ndz = np.array([t.dz_m for t in net.node_tables])
    nwidth = np.stack([t.width_m for t in net.node_tables])
    plan = np.asarray(net.node_plan_length_m, dtype=np.float64)
    # storage volume V(level) = plan_length * cumulative integral of width over level
    nvol = np.zeros_like(nwidth)
    nvol[:, 1:] = np.cumsum(0.5 * (nwidth[:, 1:] + nwidth[:, :-1]) * ndz[:, None], axis=1)
    nvol *= plan[:, None]
    lz0 = np.array([t.invert_m for t in net.link_tables])
    ldz = np.array([t.dz_m for t in net.link_tables])
    larea = np.stack([t.area_m2 for t in net.link_tables])
    lrad = np.stack([t.radius_m for t in net.link_tables])
    lwid = np.stack([t.width_m for t in net.link_tables])
    has_k = all(t.conveyance is not None for t in net.link_tables)
    lconv = np.stack([t.conveyance for t in net.link_tables]) if has_k else None
    f32 = np.float32

    def dev(a, dtype=f32):
        return xp.array(np.ascontiguousarray(np.asarray(a, dtype=dtype)))

    return NetworkArrays(
        xp=xp, n_nodes=len(net.node_tables), n_links=len(net.link_tables), levels=levels,
        node_z0=dev(nz0), node_dz=dev(ndz), node_width=dev(nwidth), node_vol=dev(nvol),
        node_plan_len=dev(plan), link_up=dev(net.link_up, np.int32), link_dn=dev(net.link_dn, np.int32),
        link_len=dev(net.link_length_m), link_n=dev(net.link_manning_n), link_z0=dev(lz0),
        link_dz=dev(ldz), link_area=dev(larea), link_radius=dev(lrad),
        link_conveyance=None if lconv is None else dev(lconv), link_width=dev(lwid),
    )


def _table_at(xp: Any, table: Any, z0: Any, dz: Any, level: Any, levels: int) -> Any:
    """Linear interpolation of per-row tables at a per-row level (clamped at the bottom,
    linearly extrapolated above the top using the last slope)."""
    s = (level - z0) / dz
    s = xp.maximum(s, 0.0)
    i0 = xp.minimum(xp.floor(s), levels - 2).astype(xp.int32)
    frac = s - i0.astype(s.dtype)
    rows = xp.arange(table.shape[0], dtype=xp.int32)
    flat = table.reshape(-1)
    base = rows * levels + i0
    lo = xp.take(flat, base)
    hi = xp.take(flat, base + 1)
    return lo + frac * (hi - lo)


def level_from_volume(arr: NetworkArrays, volume: Any) -> Any:
    """Invert the monotone storage table V(level) per node (vectorised over K levels)."""
    xp = arr.xp
    v = xp.maximum(volume, 0.0)
    vol = arr.node_vol
    count = xp.sum((vol <= v[:, None]).astype(xp.int32), axis=1)
    i0 = xp.clip(count - 1, 0, arr.levels - 2)
    rows = xp.arange(arr.n_nodes, dtype=xp.int32)
    flat = vol.reshape(-1)
    base = rows * arr.levels + i0
    v0 = xp.take(flat, base)
    v1 = xp.take(flat, base + 1)
    frac = (v - v0) / xp.maximum(v1 - v0, 1e-12)
    return arr.node_z0 + (i0.astype(v.dtype) + frac) * arr.node_dz


def volume_from_level(arr: NetworkArrays, level: Any) -> Any:
    return _table_at(arr.xp, arr.node_vol, arr.node_z0, arr.node_dz, level, arr.levels)


@dataclass
class NetworkState:
    volume_m3: Any   # (n_nodes,)
    q_m3ps: Any      # (n_links,)


def chain_network(sections: list[SectionTable], spacing_m: float, manning_n: float) -> ChannelNetwork:
    """A single reach of equally spaced sections (node i -> node i+1); links use the mean section."""
    n = len(sections)
    if n < 2:
        raise ValueError("a reach needs at least two sections.")
    plan = np.full(n, spacing_m)
    plan[0] = plan[-1] = 0.5 * spacing_m
    links = []
    for a, b in zip(sections[:-1], sections[1:], strict=True):
        links.append(SectionTable(0.5 * (a.invert_m + b.invert_m), 0.5 * (a.dz_m + b.dz_m),
                                  0.5 * (a.area_m2 + b.area_m2), 0.5 * (a.width_m + b.width_m),
                                  0.5 * (a.radius_m + b.radius_m)))
    return ChannelNetwork(
        node_invert_m=np.array([t.invert_m for t in sections]), node_plan_length_m=plan,
        node_tables=list(sections), link_up=np.arange(n - 1), link_dn=np.arange(1, n),
        link_length_m=np.full(n - 1, spacing_m), link_manning_n=np.full(n - 1, manning_n),
        link_tables=links,
    )


def stable_timestep_s(arr: NetworkArrays, state: NetworkState, cfl: float = 0.7, storage: bool = False,
                      structures: Any | None = None, fixed_level_nodes: Any | None = None,
                      structure_bound: bool = False, structure_courant: bool = True) -> float:
    """Explicit sub-step limit: link Courant (cfl L / (sqrt(g d) + |u|)), the R1.5 rule; with
    ``storage`` also the node-storage bound (ADR-0014, used with LTS only by the coupler).

    Storage bound: the explicit continuity / local-inertial momentum pair of a node i of plan area
    B_i = dV/dH (its storage-table segment, floored at 1 m2 as in the bank exchange) and its
    momentum links l (area A_l at the face level, length L_l) oscillates with
    omega_i^2 <= 2 g sum_l (A_l / L_l) / B_i (Gershgorin bound); the forward-backward update is
    stable for omega dt <= 2, so dt <= cfl x 2 / max omega_i. Dry nodes (depth < 1 cm) and links
    dry on both sides hold no water to oscillate and are skipped; fixed-level nodes have B = inf.
    It binds when a wet node's storage is small against its links' conveyance (a 1 m node between
    20 m links), which the link Courant number does not see.

    ``structures``: structure links are excluded from the momentum sum, and with
    ``structure_courant=False`` also from the Courant limit (they pass Q(H_up, H_dn) with no
    inertia; the coupler does this only when their flows are capped, ``structure_limit``).
    ``structure_bound`` adds dt <= cfl B_i / sum_s k_s, k = |dQ/dH_up| + |dQ/dH_dn| (one-sided
    differences over 1 cm); very small at small heads (sqrt laws), so it is off by default."""
    xp = arr.xp
    h = level_from_volume(arr, state.volume_m3)
    depth_up = xp.take(h, arr.link_up) - arr.link_z0
    depth_dn = xp.take(h, arr.link_dn) - arr.link_z0
    d = xp.maximum(xp.maximum(depth_up, depth_dn), 0.01)
    speed = xp.sqrt(GRAVITY * d)
    face = xp.maximum(xp.take(h, arr.link_up), xp.take(h, arr.link_dn))
    has_s = structures is not None and int(structures.link.shape[0]) > 0
    if ADVECTION or storage:
        area = xp.maximum(_table_at(xp, arr.link_area, arr.link_z0, arr.link_dz, face, arr.levels), 1e-3)
    if ADVECTION:
        speed = speed + xp.abs(state.q_m3ps) / area
    dt_link = cfl * arr.link_len / speed
    if has_s and not structure_courant:
        dt_link = _set_rows(xp, dt_link, structures.link, 0.0 * xp.take(dt_link, structures.link) + 1.0e30)
    dt = xp.min(dt_link)
    if storage or (has_s and structure_bound):
        from floodastra.core.network_kernels import scatter_add_1d

        inv = inverse_plan_area(arr, state.volume_m3, fixed_level_nodes)
        inv = xp.minimum(inv, 1.0)                                  # B >= 1 m2 (as the exchange)
        wet_node = (h - arr.node_z0) >= 0.01
        inv = xp.where(wet_node, inv, 0.0 * inv)                    # dry nodes: no bound
    if storage:
        k = xp.where((depth_up >= 0.01) | (depth_dn >= 0.01), area / arr.link_len, 0.0 * area)
        if has_s:
            k = _set_rows(xp, k, structures.link, 0.0 * xp.take(k, structures.link))
        sk = scatter_add_1d(arr.link_up, k, arr.n_nodes) + scatter_add_1d(arr.link_dn, k, arr.n_nodes)
        omega2 = xp.max(2.0 * GRAVITY * sk * inv)
        dt = xp.minimum(dt, cfl * 2.0 / xp.sqrt(xp.maximum(omega2, 1e-30)))
    if has_s and structure_bound:
        from floodastra.physics.structures import structure_discharge

        su, sd = xp.take(arr.link_up, structures.link), xp.take(arr.link_dn, structures.link)
        hu_, hd_ = xp.take(h, su), xp.take(h, sd)
        eps = 0.01
        q0 = structure_discharge(xp, structures, hu_, hd_)
        ks = (xp.abs(structure_discharge(xp, structures, hu_ + eps, hd_) - q0)
              + xp.abs(structure_discharge(xp, structures, hu_, hd_ + eps) - q0)) / eps
        kn = scatter_add_1d(su, ks, arr.n_nodes) + scatter_add_1d(sd, ks, arr.n_nodes)
        dt = xp.minimum(dt, cfl / xp.maximum(xp.max(kn * inv), 1e-30))
    return float(np.asarray(dt.get() if hasattr(dt, "get") else dt))


def inverse_plan_area(arr: NetworkArrays, volume: Any, fixed_level_nodes: Any | None = None) -> Any:
    """1 / (dV/dH) per node at its volume (the storage-table segment containing it); 0 at fixed nodes."""
    xp = arr.xp
    h = level_from_volume(arr, volume)
    s = xp.maximum((h - arr.node_z0) / arr.node_dz, 0.0)
    i0 = xp.minimum(xp.floor(s), arr.levels - 2).astype(xp.int32)
    base = xp.arange(arr.n_nodes, dtype=xp.int32) * arr.levels + i0
    flat = arr.node_vol.reshape(-1)
    dv = xp.take(flat, base + 1) - xp.take(flat, base)
    inv = arr.node_dz / xp.maximum(dv, 1.0e-6 * arr.node_dz)
    if fixed_level_nodes is not None:
        inv = _set_rows(xp, inv, fixed_level_nodes, 0.0 * xp.take(inv, fixed_level_nodes))
    return inv


def relax_structures(arr: NetworkArrays, structures: Any, volume: Any, h: Any, q_links: Any, dt: float,
                     fixed_level_nodes: Any | None = None, node_inflow_m3ps: Any | None = None) -> Any:
    """Structure discharges capped so that no sub-step reverses a structure's head (cold review
    S2/S3; ``step``'s ``structure_limit``). For the group P of parallel structures between nodes u
    and d (same node pair, either orientation), with every other flow of the step (momentum links,
    other structures, inflows: net_u, net_d without P), dH' = H_u - H_d + dt (net_u / B_u -
    net_d / B_d) is the head P would leave by passing nothing; P may reduce it to (1 - c) of the current head
    H_u - H_d (c = STRUCTURE_CAP_CLOSURE = 0.5: never reversed, no on/off cycle):
    V_cap = max(sign(Q_s) (dH' - (1 - c)(H_u - H_d)), 0) / (1/B_u + 1/B_d), shared in proportion to the requests,
    Q_s <- Q_s min(1, V_cap / sum_P |Q| dt). Steady through-flow (including structures in series)
    is unchanged, a structure between small nodes equalises the levels instead of chattering, and
    N parallel structures share one volume. The caps are iterated with the other structures' capped
    flows, factors non-increasing (monotone, converges; up to STRUCTURE_CAP_ITERATIONS), then a final
    clamp: a group whose head would still change sign over the sub-step passes nothing (cold review
    2, N2: series chains of 4-7 short nodes). Pumps are not capped. ``q_links``: all link flows of the
    step before the donor limit (structure entries are their law values)."""
    from floodastra.physics.structures import PUMP

    xp = arr.xp
    inv = inverse_plan_area(arr, volume, fixed_level_nodes)
    sl = structures.link
    su_h = np.asarray(_host_arr(xp.take(arr.link_up, sl))).astype(np.int64)
    sd_h = np.asarray(_host_arr(xp.take(arr.link_dn, sl))).astype(np.int64)
    kind_h = np.asarray(_host_arr(structures.kind))
    key = np.minimum(su_h, sd_h) * (int(arr.n_nodes) + 1) + np.maximum(su_h, sd_h)
    key = np.where(kind_h == PUMP, -1 - np.arange(key.size), key)          # pumps: own group, never capped
    _, grp = np.unique(key, return_inverse=True)
    ng = int(grp.max()) + 1 if grp.size else 0
    g = xp.array(grp.astype(np.int32))
    gu = np.zeros(ng, np.int64)
    gu[grp] = su_h                                                       # the group's reference orientation
    sign_h = np.where(su_h == gu[grp], 1.0, -1.0).astype(np.float32)     # +1: link oriented as the group
    sgn = xp.array(sign_h)
    q0 = xp.take(q_links, sl)
    gu_d = xp.array(gu.astype(np.int32))
    gd_h = np.zeros(ng, np.int64)
    gd_h[grp] = np.where(sign_h > 0, sd_h, su_h)
    gd_d = xp.array(gd_h.astype(np.int32))
    iu, idn = xp.take(inv, gu_d), xp.take(inv, gd_d)
    sinv = iu + idn
    pump = structures.kind == PUMP
    rq = _scatter(xp, g, xp.abs(q0) * dt, ng)
    qdir = q0 * sgn
    dh0 = xp.take(h, gu_d) - xp.take(h, gd_d)
    f = xp.ones(q0.shape, dtype=q0.dtype)

    def group_heads(fac):
        """(head left by the group with the others' capped flows, head after the step with all flows)."""
        qs_ = xp.where(pump, q0, q0 * fac)
        cur = _set_rows(xp, q_links, sl, qs_)
        net = _scatter(xp, arr.link_dn, cur, arr.n_nodes) - _scatter(xp, arr.link_up, cur, arr.n_nodes)
        if node_inflow_m3ps is not None:
            net = net + node_inflow_m3ps
        qg = _scatter(xp, g, qs_ * sgn, ng)                              # group flow, group orientation
        nu, nd = xp.take(net, gu_d), xp.take(net, gd_d)
        left = dh0 + dt * ((nu + qg) * iu - (nd - qg) * idn)             # without the group's own flow
        after = dh0 + dt * (nu * iu - nd * idn)
        return left, after

    # Jacobi iterations with non-increasing factors (monotone, so they converge), until no factor moves
    for _ in range(STRUCTURE_CAP_ITERATIONS):
        left, _a = group_heads(f)
        dh = left - (1.0 - STRUCTURE_CAP_CLOSURE) * dh0
        vcap = xp.maximum(xp.where(qdir > 0.0, xp.take(dh, g), -xp.take(dh, g)), 0.0) / xp.maximum(xp.take(sinv, g), 1e-30)
        fn = xp.where(xp.take(sinv, g) > 0.0, xp.minimum(1.0, vcap / xp.maximum(xp.take(rq, g), 1e-30)), 1.0)
        fn = xp.minimum(f, fn)
        moved = float(_host_arr(xp.max(xp.abs(fn - f)))) if int(fn.shape[0]) else 0.0
        f = fn
        if moved <= 1e-6:
            break
    # final clamp: a group whose head would still change sign passes nothing this sub-step
    _l, after = group_heads(f)
    rev = (xp.take(after, g) * xp.take(dh0, g) < 0.0) & (xp.take(sinv, g) > 0.0)
    f = xp.where(rev, 0.0 * f, f)
    return xp.where(pump, q0, q0 * f)


STRUCTURE_CAP_ITERATIONS = 64   # upper bound; stops when no factor moves (> 1e-6)
STRUCTURE_CAP_CLOSURE = 0.5     # a sub-step may close at most this fraction of the current head (no on/off cycle)


def _host_arr(a: Any) -> Any:
    return a.get() if hasattr(a, "get") else a


def step(
    arr: NetworkArrays,
    state: NetworkState,
    dt: float,
    node_inflow_m3ps: Any | None = None,
    fixed_level_nodes: Any | None = None,
    fixed_level_m: Any | None = None,
    min_depth_m: float = 1.0e-3,
    structures: Any | None = None,
    structure_limit: bool = False,
) -> tuple[NetworkState, dict[str, Any]]:
    """Advance the network by dt.

    structures: ``physics.structures.StructureArrays``; their links use the structure
    discharge law instead of channel momentum.

    structure_limit: structure discharges capped per node so that no sub-step reverses a
    structure's head given the other flows (``relax_structures``); a structure between small nodes
    then cannot chatter (+Q / -Q on alternate steps, amplitude growing with dt; ADR-0014, Navsari).

    node_inflow_m3ps: external inflow per node (lateral/boundary), may be negative.
    fixed_level_nodes / fixed_level_m: nodes held at a stage (e.g. tide at the river mouth);
    the volume needed to hold them is reported as boundary exchange.
    """

    xp = arr.xp
    h = level_from_volume(arr, state.volume_m3)
    if fixed_level_nodes is not None:
        h = _set_rows(xp, h, fixed_level_nodes, fixed_level_m)
    h_up = xp.take(h, arr.link_up)
    h_dn = xp.take(h, arr.link_dn)
    if FACE_LEVEL_MODE == "upwind":
        forward = xp.where(state.q_m3ps != 0.0, state.q_m3ps > 0.0, h_up >= h_dn)
        face_level = xp.where(forward, h_up, h_dn)
    else:
        face_level = xp.maximum(h_up, h_dn)
    depth_face = face_level - arr.link_z0
    wet = depth_face > min_depth_m
    area = _table_at(xp, arr.link_area, arr.link_z0, arr.link_dz, face_level, arr.levels)
    radius = _table_at(xp, arr.link_radius, arr.link_z0, arr.link_dz, face_level, arr.levels)
    area = xp.maximum(area, 1e-9)
    radius = xp.maximum(radius, 1e-6)
    slope = (h_dn - h_up) / arr.link_len
    q = state.q_m3ps
    if arr.link_conveyance is not None:
        # tabulated conveyance K = A R^(2/3)/n (section roughness embedded): n^2/(A R^(4/3)) = A/K^2
        conv = _table_at(xp, arr.link_conveyance, arr.link_z0, arr.link_dz, face_level, arr.levels)
        friction = 1.0 + GRAVITY * dt * xp.abs(q) * area / xp.maximum(conv * conv, 1e-12)
    else:
        friction = 1.0 + GRAVITY * dt * arr.link_n * arr.link_n * xp.abs(q) / (area * radius ** (4.0 / 3.0))
    momentum = q - GRAVITY * area * dt * slope
    if ADVECTION:
        momentum = momentum - _advection(xp, arr, q, area, wet) * dt
    q_new = xp.where(wet, momentum / friction, 0.0)
    if FROUDE_LIMIT is not None:
        top = xp.maximum(_table_at(xp, arr.link_width, arr.link_z0, arr.link_dz, face_level, arr.levels), 1e-3)
        cap = FROUDE_LIMIT * area * xp.sqrt(GRAVITY * area / top)
        q_new = xp.clip(q_new, -cap, cap)
    if structures is not None and int(structures.link.shape[0]) > 0:
        from floodastra.physics.structures import structure_discharge

        s_up = xp.take(h_up, structures.link)
        s_dn = xp.take(h_dn, structures.link)
        qs = structure_discharge(xp, structures, s_up, s_dn)
        q_new = _set_rows(xp, q_new, structures.link, qs)
        if structure_limit:
            qs = relax_structures(arr, structures, state.volume_m3, h, q_new, dt, fixed_level_nodes, node_inflow_m3ps)
            q_new = _set_rows(xp, q_new, structures.link, qs)

    # donor limiting: a node cannot send more than it holds
    vol = xp.maximum(state.volume_m3, 0.0)
    out_req = _scatter(xp, arr.link_up, xp.maximum(q_new, 0.0) * dt, arr.n_nodes) + _scatter(
        xp, arr.link_dn, xp.maximum(-q_new, 0.0) * dt, arr.n_nodes)
    if node_inflow_m3ps is not None:
        vol = vol + xp.maximum(node_inflow_m3ps, 0.0) * dt
        out_req = out_req + xp.maximum(-node_inflow_m3ps, 0.0) * dt
    scale_node = xp.minimum(1.0, vol / xp.maximum(out_req, 1e-12))
    donor = xp.where(q_new >= 0.0, arr.link_up, arr.link_dn)
    q_new = q_new * xp.take(scale_node, donor)

    net = _scatter(xp, arr.link_dn, q_new * dt, arr.n_nodes) - _scatter(xp, arr.link_up, q_new * dt, arr.n_nodes)
    if node_inflow_m3ps is not None:
        inflow = xp.where(node_inflow_m3ps < 0.0, node_inflow_m3ps * scale_node, node_inflow_m3ps)
        net = net + inflow * dt
    new_volume = xp.maximum(state.volume_m3 + net, 0.0)
    boundary_in = xp.zeros((), dtype=new_volume.dtype)
    if fixed_level_nodes is not None:
        held = volume_from_level(arr, h)
        idx = fixed_level_nodes
        before = xp.take(new_volume, idx)
        target = xp.take(held, idx)
        boundary_in = xp.sum(target - before)
        new_volume = _set_rows(xp, new_volume, idx, target)
    return NetworkState(new_volume, q_new), {"boundary_in_m3": boundary_in, "level_m": h}


def _advection(xp: Any, arr: NetworkArrays, q: Any, area: Any, wet: Any) -> Any:
    """Signed convective term A u du/dx per link (same sign convention as q), upwind."""
    s_link = xp.where(wet, xp.abs(q) / area, 0.0)                 # speed along the flow
    into_dn = xp.maximum(q, 0.0)                                   # discharge delivered to link_dn
    into_up = xp.maximum(-q, 0.0)                                  # discharge delivered to link_up
    num = _scatter(xp, arr.link_dn, into_dn * s_link, arr.n_nodes) + _scatter(xp, arr.link_up, into_up * s_link, arr.n_nodes)
    den = _scatter(xp, arr.link_dn, into_dn, arr.n_nodes) + _scatter(xp, arr.link_up, into_up, arr.n_nodes)
    donor = xp.where(q >= 0.0, arr.link_up, arr.link_dn)
    num_d, den_d = xp.take(num, donor), xp.take(den, donor)
    s_up = xp.where(den_d > 0.0, num_d / xp.maximum(den_d, 1e-12), s_link)   # no inflow: zero gradient
    adv = area * s_link * (s_link - s_up) / arr.link_len
    return xp.where(q >= 0.0, adv, -adv)


def _scatter(xp: Any, idx: Any, values: Any, size: int) -> Any:
    from floodastra.core.network_kernels import scatter_add_1d

    return scatter_add_1d(idx, values, size)


def _set_rows(xp: Any, a: Any, idx: Any, values: Any) -> Any:
    if xp.__name__ == "mlx.core":
        out = a * 1.0
        out[idx] = values
        return out
    out = a.copy()
    out[idx] = values
    return out


def fused_available(arr: NetworkArrays) -> bool:
    """True when the fused multistep kernel can run this network (MLX / CuPy, float32; ADR-0016)."""
    from floodastra.kernels import network_fused

    return network_fused.enabled(arr.xp) and getattr(arr.node_vol, "dtype", None) == arr.xp.float32


def advance(
    arr: NetworkArrays,
    state: NetworkState,
    dt: float,
    n_sub: int,
    node_inflow_m3ps: Any | None = None,
    fixed_level_nodes: Any | None = None,
    fixed_start_m: Any | None = None,
    fixed_end_m: Any | None = None,
    min_depth_m: float = 1.0e-3,
    structures: Any | None = None,
    fused: bool | None = None,
    structure_limit: bool = False,
) -> tuple[NetworkState, Any]:
    """``n_sub`` sub-steps of ``dt``; fixed-level nodes follow ``lerp(fixed_start_m, fixed_end_m,
    (k + 1) / n_sub)``. Returns (state, boundary inflow volume). Uses the fused multistep kernel
    (``kernels.network_fused``) when available, else ``n_sub`` calls of ``step``."""
    use = fused_available(arr) if fused is None else fused
    if use:
        return _fused_net(arr, structures, fixed_level_nodes).advance(
            state, dt, n_sub, node_inflow_m3ps, fixed_start_m, fixed_end_m, min_depth_m, structure_limit=structure_limit)
    xp = arr.xp
    b_in = None
    for k in range(n_sub):
        levels = None
        if fixed_level_nodes is not None:
            w = (k + 1) / n_sub
            levels = fixed_start_m + w * (fixed_end_m - fixed_start_m)
        state, d = step(arr, state, dt, node_inflow_m3ps=node_inflow_m3ps, fixed_level_nodes=fixed_level_nodes,
                        fixed_level_m=levels, min_depth_m=min_depth_m, structures=structures,
                        structure_limit=structure_limit)
        b_in = d["boundary_in_m3"] if b_in is None else b_in + d["boundary_in_m3"]
    return state, (xp.zeros((), dtype=xp.float32) if b_in is None else b_in)


def _fused_net(arr: NetworkArrays, structures: Any, fixed_level_nodes: Any) -> Any:
    """Cached packed network for the fused kernels."""
    if True:
        key = (id(arr), id(structures), id(fixed_level_nodes))
        cache = _FUSED_CACHE.get(key)
        if cache is None or cache[0] is not arr or cache[1] is not structures or cache[2] is not fixed_level_nodes:
            from floodastra.kernels.network_fused import FusedNetwork

            cache = (arr, structures, fixed_level_nodes, FusedNetwork(arr, structures, fixed_level_nodes))
            if len(_FUSED_CACHE) > 4:
                _FUSED_CACHE.clear()
            _FUSED_CACHE[key] = cache
        return cache[3]


_FUSED_CACHE: dict = {}
