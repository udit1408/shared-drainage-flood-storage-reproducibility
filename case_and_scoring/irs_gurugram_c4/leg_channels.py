"""Main drain legs (Legs 1-4) as 1D open channels exchanging with the 2D surface (A5, exploratory; `--legs channel`).

Default (`--legs drain`) keeps the legs as trunk links of the stage-1 drain network, fed only through node inlets.
With `--legs channel`, as the Surat creeks:

* Channel: the 515 trunk links of derived/drains/storm_trunk_network.npz (4 connected pieces = Legs 1-4; production
  inverts, rectangular width, Manning n), split into sub-links of <= LEG_NODE_SPACING_M. Sections are rectangles of the
  link width with vertical walls up to (and above) the bank: the v73 DTM does not carve the legs (its ground is a median
  3.9 m above the production channel top), so the channel holds water up to the 2D bank level before it overtops.
* Footprint: case cells crossed by the leg centreline or with centroid within half the leg width. Their edges are
  closed and they get no rain on the 2D surface; the rain on them goes straight into the channel (nearest node). The
  leg is therefore represented once (1D), like a MIKE creek exclusion area.
* Bank exchange (engine CoupledChannelSurface.exchange_volumes; weir C = 1.838 as Surat, Villemonte submergence,
  implicit anti-overshoot), pairs between a channel node and the bank cells just outside the footprint:
    - wall pairs on every bank cell, length = shared edge length, crest = sill + LEG_WALL_M (bank wall / parapet;
      0 = open low bank, i.e. continuous exchange): overland water enters only above the wall and a full leg overtops
      along its whole length;
    - side-inlet pairs every LEG_INLET_SPACING_M along each bank (greedy, Euclidean spacing per leg and side), opening
      length LEG_INLET_LENGTH_M, crest = sill (opening at ground level, no flap: a full leg flows back out).
    sill = max(bank cell bed, channel invert + design height): where the bank ground is below the design channel top
    (embanked stretches, pits and quarries) the channel wall stands to its design top.
  One owner per bank cell (the channel node nearest to the footprint cell it borders), so no exchange is counted twice.
* Street drains: trunk links and the 292 storm links joining two trunk nodes (parallel duplicates of the leg path) are
  removed from the drain network; trunk nodes become drain outfalls whose head is the channel level at that node
  (refreshed every 20 steps, flap gate as the other outfalls), and their outfall volume is added to the channel node.
  Underpass inlets whose node is a trunk node become channel pairs (sag cell, crest = sag bed, perimeter of 1 m2).
* Leg outlets: one downstream receiver node per leg, held at the production tailwater head (or at the outlet invert
  with --outfall-head free), joined by a flap weir (engine structure FLAP_WEIR, crest = outlet invert, width = leg
  width): water leaves when the leg is above the tailwater, nothing flows back in (as the drain outfalls' flap gate).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from floodastra.coupling.channel_surface import BankCoupling, CoupledChannelSurface
from floodastra.core.network_kernels import scatter_add_1d
from floodastra.physics import network1d as n1
from floodastra.physics import structures as stc

LEG_NODE_SPACING_M = 30.0
WEIR_COEF = 1.838 / math.sqrt(2 * 9.80665)          # MIKE/Surat weir C = 1.838 in the engine's C sqrt(2g) form
LEG_NAMES = {419: "Leg 1", 307: "Leg 2", 202: "Leg 3 (Badshahpur)", 486: "Leg 4"}   # production terminal node
KIND = {"wall": 0, "inlet": 1, "underpass": 2}
UNDERPASS_PERIMETER_M = 2.0 * math.sqrt(math.pi * 1.0)


@dataclass
class Legs:
    network: n1.ChannelNetwork
    node_xy: np.ndarray
    node_leg: np.ndarray            # leg index 0-3 (LEG_NAMES order), -1 = outlet receiver
    trunk_node: np.ndarray          # drain-network node index -> channel node (-1 = not a trunk node)
    terminal: dict                  # leg index -> (outlet channel node, receiver node, structure link, production node)
    footprint: np.ndarray           # case cell mask
    cell_node: np.ndarray           # footprint cell -> channel node (-1 elsewhere)
    node_rain_area: np.ndarray      # rain factor x area of the footprint cells per node (m2)
    pairs: dict                     # node, cell, crest, length, kind
    info: dict


def _trunk(arr: dict):
    tr = np.flatnonzero(arr["link_family"] == "trunk")
    lf, lt = arr["link_from"][tr], arr["link_to"][tr]
    nodes = np.unique(np.concatenate([lf, lt]))
    parent = {int(n): int(n) for n in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in zip(lf.tolist(), lt.tolist()):
        parent[find(u)] = find(v)
    prod = arr["production_node_index"]
    leg_root = {find(int(np.flatnonzero(prod == p)[0])): i for i, p in enumerate(LEG_NAMES)}
    leg_of = {int(n): leg_root[find(int(n))] for n in nodes}
    return tr, nodes, leg_of


def build_network(arr: dict, spacing: float = LEG_NODE_SPACING_M):
    """Channel nodes/links from the trunk links (sub-links <= spacing), one receiver node per leg outlet."""
    tr, tnodes, leg_of = _trunk(arr)
    xy0 = np.column_stack([arr["node_x_m"], arr["node_y_m"]])
    inv0 = arr["node_invert_m"].astype(np.float64)
    trunk_node = np.full(xy0.shape[0], -1, np.int64)
    trunk_node[tnodes] = np.arange(tnodes.size)
    xy, inv, leg = list(xy0[tnodes]), list(inv0[tnodes]), [leg_of[int(n)] for n in tnodes]
    width = np.zeros(tnodes.size).tolist()
    height = np.zeros(tnodes.size).tolist()
    up, dn, length, man, lwidth = [], [], [], [], []
    for j in tr:
        a, b = int(arr["link_from"][j]), int(arr["link_to"][j])
        ia, ib = trunk_node[a], trunk_node[b]
        L, w, n = float(arr["link_length_m"][j]), float(arr["link_rect_width_m"][j]), float(arr["link_manning_n"][j])
        hgt = float(arr["link_rect_height_m"][j])
        k = max(1, int(math.ceil(L / spacing)))
        chain = [ia]
        for s in range(1, k):
            f = s / k
            xy.append(xy0[a] + f * (xy0[b] - xy0[a]))
            inv.append(inv0[a] + f * (inv0[b] - inv0[a]))
            leg.append(leg_of[a])
            width.append(0.0)
            height.append(0.0)
            chain.append(len(xy) - 1)
        chain.append(ib)
        for u, v in zip(chain[:-1], chain[1:]):
            up.append(u); dn.append(v); length.append(L / k); man.append(n); lwidth.append(w)
            width[u] = max(width[u], w); width[v] = max(width[v], w)
            height[u] = max(height[u], hgt); height[v] = max(height[v], hgt)
    xy, inv, leg, width, height = np.array(xy), np.array(inv), np.array(leg), np.array(width), np.array(height)
    terminal = {}
    prod = arr["production_node_index"]
    for i, p in enumerate(LEG_NAMES):                       # receiver node beyond each outlet
        t = int(trunk_node[int(np.flatnonzero(prod == p)[0])])
        r = len(xy)
        xy = np.vstack([xy, xy[t]]); inv = np.append(inv, inv[t] - 1.0); leg = np.append(leg, -1)
        width = np.append(width, width[t]); height = np.append(height, height[t])
        terminal[i] = (t, r, len(up), p)
        up.append(t); dn.append(r); length.append(10.0); man.append(0.013); lwidth.append(width[t])
    up, dn, length = np.array(up), np.array(dn), np.array(length)
    plan = np.bincount(up, 0.5 * length, xy.shape[0]) + np.bincount(dn, 0.5 * length, xy.shape[0])
    return dict(xy=xy, inv=inv, leg=leg, width=width, height=height, up=up, dn=dn, length=length, manning=np.array(man),
                lwidth=np.array(lwidth), plan=plan, trunk_node=trunk_node, terminal=terminal, tnodes=tnodes)


def _rect(width: float, invert: float, top: float, manning: float | None = None) -> n1.SectionTable:
    t = n1.SectionTable.from_section(np.array([0.0, width]), np.array([invert, invert]), top_m=top)
    if manning is None:
        return t
    return n1.SectionTable(t.invert_m, t.dz_m, t.area_m2, t.width_m, t.radius_m,
                           t.area_m2 * t.radius_m ** (2.0 / 3.0) / manning)


def footprint(g: dict, cent: np.ndarray, tri_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Case cells crossed by a channel link or with centroid within half the link width; nearest channel node."""
    import shapely

    polys = shapely.polygons(tri_xy)
    tree = shapely.STRtree(polys)
    real = g["leg"][g["dn"]] >= 0
    lines = shapely.linestrings(np.stack([g["xy"][g["up"][real]], g["xy"][g["dn"][real]]], axis=1))
    fp = np.zeros(cent.shape[0], bool)
    hit = tree.query(lines, predicate="intersects")
    fp[hit[1]] = True
    pts = shapely.points(cent)
    ptree = shapely.STRtree(pts)
    hw = 0.5 * g["lwidth"][real]
    for ln, w in zip(lines, hw):
        cand = ptree.query(ln.buffer(w))
        fp[cand[shapely.distance(pts[cand], ln) <= w]] = True
    cells = np.flatnonzero(fp)
    nodes = np.flatnonzero(g["leg"] >= 0)
    near = shapely.STRtree(shapely.points(g["xy"][nodes])).query_nearest(pts[cells], all_matches=False)
    cell_node = np.full(cent.shape[0], -1, np.int64)
    cell_node[cells[near[0]]] = nodes[near[1]]
    return fp, cell_node


def _distance_to_outlet(g: dict) -> np.ndarray:
    n = g["xy"].shape[0]
    adj = [[] for _ in range(n)]
    for u, v, L in zip(g["up"], g["dn"], g["length"]):
        if g["leg"][v] >= 0:
            adj[u].append((v, L)); adj[v].append((u, L))
    d = np.full(n, np.inf)
    heap = [(0.0, t) for t, *_ in g["terminal"].values()]
    for _, t in heap:
        d[t] = 0.0
    while heap:
        dist, u = heapq.heappop(heap)
        if dist > d[u]:
            continue
        for v, L in adj[u]:
            if dist + L < d[v]:
                d[v] = dist + L
                heapq.heappush(heap, (dist + L, v))
    return d


def bank_pairs(g: dict, fp: np.ndarray, cell_node: np.ndarray, cent: np.ndarray, bed: np.ndarray, left: np.ndarray,
               right: np.ndarray, elen: np.ndarray, wall_m: float, spacing_m: float, inlet_len_m: float) -> tuple[dict, dict]:
    """Wall pairs on every bank cell and side-inlet pairs every spacing_m along each bank (see module docstring)."""
    r = np.maximum(right, 0)
    e = (right >= 0) & (fp[left] ^ fp[r])
    bank = np.where(fp[left[e]], r[e], left[e])
    fcell = np.where(fp[left[e]], left[e], r[e])
    L = elen[e]
    order = np.lexsort((-L, bank))                      # owner = footprint neighbour with the longest shared edge
    bank, fcell, L = bank[order], fcell[order], L[order]
    cells, first = np.unique(bank, return_index=True)
    blen = np.add.reduceat(L, first)
    node = cell_node[fcell[first]]
    # side of the channel: sign of tangent x (cell - node)
    n_all = g["xy"].shape[0]
    real = g["leg"][g["dn"]] >= 0
    d = g["xy"][g["dn"][real]] - g["xy"][g["up"][real]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    tan = np.zeros((n_all, 2))
    np.add.at(tan, g["up"][real], d); np.add.at(tan, g["dn"][real], d)
    rel = cent[cells] - g["xy"][node]
    side = np.sign(tan[node, 0] * rel[:, 1] - tan[node, 1] * rel[:, 0]).astype(int)
    s = _distance_to_outlet(g)[node]
    inlets = []
    leg = g["leg"][node]
    for lg in np.unique(leg):
        for sd in (-1, 1):
            idx = np.flatnonzero((leg == lg) & (side == sd))
            idx = idx[np.argsort(s[idx], kind="stable")]
            acc = np.empty((0, 2))
            for i in idx:
                p = cent[cells[i]]
                if acc.shape[0] == 0 or np.min(np.hypot(*(acc - p).T)) >= spacing_m:
                    inlets.append(i)
                    acc = np.vstack([acc, p])
    inlets = np.array(inlets, np.int64)
    top = g["inv"][node] + g["height"][node]          # design channel top: where the bank ground is lower (embanked
    sill = np.maximum(bed[cells], top)                # stretches, pits) the channel wall still stands to its top
    pairs = {"node": np.concatenate([node, node[inlets]]), "cell": np.concatenate([cells, cells[inlets]]),
             "crest": np.concatenate([sill + wall_m, sill[inlets]]),
             "length": np.concatenate([blen, np.full(inlets.size, inlet_len_m)]),
             "kind": np.concatenate([np.full(cells.size, KIND["wall"]), np.full(inlets.size, KIND["inlet"])])}
    ground = np.full(n_all, np.nan)
    gsum = np.bincount(node, bed[cells] * blen, n_all)
    glen = np.bincount(node, blen, n_all)
    ground[glen > 0] = gsum[glen > 0] / glen[glen > 0]
    per_leg = {}
    for lg in range(len(LEG_NAMES)):
        m = leg == lg
        per_leg[list(LEG_NAMES.values())[lg]] = {
            "bank_cells": int(m.sum()), "bank_length_km": float(blen[m].sum() / 1e3),
            "inlets_left": int(((side[inlets] < 0) & (leg[inlets] == lg)).sum()),
            "inlets_right": int(((side[inlets] > 0) & (leg[inlets] == lg)).sum())}
    return pairs, {"ground": ground, "per_leg": per_leg, "bank_cells": int(cells.size), "inlets": int(inlets.size),
                   "bank_cells_below_invert": int((bed[cells] < g["inv"][node]).sum()),
                   "bank_cells_below_channel_top": int((bed[cells] < top).sum())}


def finish(g: dict, ground: np.ndarray) -> n1.ChannelNetwork:
    """Section tables once the bank ground per node is known (nodes without bank cells: nearest node of the leg)."""
    n = g["xy"].shape[0]
    gr = ground.copy()
    for i in np.flatnonzero(~np.isfinite(gr)):
        same = np.flatnonzero((g["leg"] == g["leg"][i]) & np.isfinite(ground)) if g["leg"][i] >= 0 else np.array([], int)
        if g["leg"][i] < 0:
            same = np.array([g["up"][np.flatnonzero(g["dn"] == i)[0]]])
        gr[i] = ground[same[np.argmin(np.hypot(*(g["xy"][same] - g["xy"][i]).T))]] if np.isfinite(ground[same]).any() \
            else g["inv"][i] + 3.0
    g["ground"] = gr
    top = np.maximum(gr, g["inv"] + 3.0) + 3.0
    nodes = [_rect(g["width"][i], g["inv"][i], top[i]) for i in range(n)]
    links = []
    for u, v, w, m in zip(g["up"], g["dn"], g["lwidth"], g["manning"]):
        zl = max(g["inv"][u], g["inv"][v])
        links.append(_rect(w, zl, max(top[u], top[v], zl + 1.0), m))
    return n1.ChannelNetwork(g["inv"], np.maximum(g["plan"], 1.0), nodes, g["up"], g["dn"], g["length"],
                             g["manning"], links)


class LegRuntime:
    """1D legs + bank exchange advanced inside run_case.py's 2D loop (same operator order as CoupledChannelSurface)."""

    def __init__(self, legs: Legs, topo, storage, forcing, xp, heads: dict, outfall_head: str):
        self.legs, self.xp = legs, xp
        net = legs.network
        self.arr = n1.to_arrays(net, xp)
        p = legs.pairs
        self.coupling = BankCoupling(p["node"], p["cell"], p["crest"], p["length"], coefficient=WEIR_COEF)
        self.system = CoupledChannelSurface(topo, storage, forcing, self.arr, self.coupling, xp, exchange_scheme="implicit")
        self.storage = storage
        n = self.arr.n_nodes
        term = legs.terminal
        self.fixed = np.array([r for _t, r, _l, _h in term.values()])
        lv = np.array([heads[p] if outfall_head == "production" else net.node_invert_m[t] for t, _r, _l, p in term.values()])
        self.fixed_dev, self.fixed_lv = xp.array(self.fixed.astype(np.int32)), xp.array(lv.astype(np.float32))
        sl = np.array([lk for _t, _r, lk, _h in term.values()])
        crest = np.array([net.node_invert_m[t] for t, *_ in term.values()])
        wid = np.array([net.node_tables[t].width_m[-1] for t, *_ in term.values()])
        self.struct_links = xp.array(sl.astype(np.int32))
        self.structures = stc.to_arrays(stc.Structures(sl, np.full(sl.size, stc.FLAP_WEIR), crest, wid,
                                                       np.full(sl.size, 0.385), np.zeros(sl.size), np.zeros(sl.size)), xp)
        host_arr = n1.to_arrays(net, np)
        vol0 = np.zeros(n, np.float32)                       # legs start dry; receivers at their held level
        lv_full = np.asarray(host_arr.node_z0, dtype=np.float64).copy()
        lv_full[self.fixed] = lv
        vol0[self.fixed] = np.asarray(n1.volume_from_level(host_arr, lv_full))[self.fixed]
        self.initial_m3 = float(vol0.sum())
        self.state = n1.NetworkState(xp.array(vol0), xp.zeros((self.arr.n_links,), dtype=xp.float32))
        self.rain_area = xp.array(legs.node_rain_area.astype(np.float32))
        self.rain_area_total = float(legs.node_rain_area.sum())
        self.max_vol = xp.array(vol0)
        npair = p["node"].size
        self.cum_in = xp.zeros((npair,), dtype=xp.float32)        # 2D -> 1D per pair
        self.cum_out = xp.zeros((npair,), dtype=xp.float32)       # 1D -> 2D per pair
        self.from_drains = xp.zeros((n,), dtype=xp.float32)       # street drains -> leg per node
        self.outlet = xp.zeros((sl.size,), dtype=xp.float32)      # leg outlet volume per leg
        self.led = {"leg_exchange_1d_to_2d_m3": 0.0, "leg_rain_m3": 0.0, "leg_from_drains_m3": 0.0,
                    "leg_boundary_in_m3": 0.0}
        self._dt1, self._calls = None, 0
        self._drain_prev = None

    # -- street drains
    def bind_drains(self, drain, trunk_outfall_mask: np.ndarray):
        """drain outfalls that are trunk nodes deliver into the channel; their head follows the channel level."""
        xp = self.xp
        out_nodes = np.asarray(drain.host.outfall_nodes)
        ch = self.legs.trunk_node[out_nodes]
        self._drain_sel = np.flatnonzero((ch >= 0) & trunk_outfall_mask[out_nodes])
        self._drain_sel_dev = xp.array(self._drain_sel.astype(np.int32))
        self._drain_ch = xp.array(ch[self._drain_sel].astype(np.int32))
        self._drain_ch_host = ch[self._drain_sel]
        self._head0 = np.asarray(drain.host.outfall_head, dtype=np.float64).copy()
        self._drain_prev = xp.zeros((self._drain_sel.size,), dtype=xp.float32)
        self.update_drain_heads(drain)

    def update_drain_heads(self, drain):
        """Outfall head of the trunk-node outfalls = channel level at that node (one host sync)."""
        lvl = np.asarray(n1.level_from_volume(self.arr, self.state.volume_m3))
        head = self._head0.copy()
        head[self._drain_sel] = lvl[self._drain_ch_host]
        drain._set_outfall_head(head)        # R1.5 DrainNetwork; outfall_head_fn would re-upload every sub-step

    def take_drain_outfall(self, drain):
        xp = self.xp
        cur = xp.take(drain.outfall_volume_m3, self._drain_sel_dev)
        dv = cur - self._drain_prev
        self._drain_prev = cur
        add = scatter_add_1d(self._drain_ch, dv, self.arr.n_nodes)
        self.from_drains = self.from_drains + add
        self.state = n1.NetworkState(self.state.volume_m3 + add, self.state.q_m3ps)
        self.led["leg_from_drains_m3"] = self.led["leg_from_drains_m3"] + xp.sum(dv)

    # -- bank exchange (engine step part 1)
    def exchange(self, surface, dt):
        from floodastra.core.triangular_backend import TriangularSurfaceState

        xp = self.xp
        vol = self.system.exchange_volumes(surface, self.state, dt)
        node_vol = scatter_add_1d(self.system._node, vol, self.arr.n_nodes)
        self.state = n1.NetworkState(self.state.volume_m3 - node_vol, self.state.q_m3ps)
        h = surface.h_m + scatter_add_1d(self.system._cell, vol, int(self.storage.shape[0])) / self.storage
        self.cum_in = self.cum_in + xp.maximum(-vol, 0.0)
        self.cum_out = self.cum_out + xp.maximum(vol, 0.0)
        self.led["leg_exchange_1d_to_2d_m3"] = self.led["leg_exchange_1d_to_2d_m3"] + xp.sum(vol)
        return TriangularSurfaceState(h_m=xp.maximum(h, 0.0), hu_m2ps=surface.hu_m2ps, hv_m2ps=surface.hv_m2ps)

    # -- 1D sub-steps with rain on the channel footprint
    def advance(self, dt: float, rain_rate_mps: float):
        xp = self.xp
        if self._calls % 25 == 0:
            self._dt1 = n1.stable_timestep_s(self.arr, self.state, cfl=0.7)
        self._calls += 1
        n_sub = max(1, int(math.ceil(dt / (0.9 * self._dt1))))
        sub = dt / n_sub
        inflow = self.rain_area * rain_rate_mps
        self.led["leg_rain_m3"] += rain_rate_mps * dt * self.rain_area_total
        for _ in range(n_sub):
            self.state, d1 = n1.step(self.arr, self.state, sub, node_inflow_m3ps=inflow,
                                     fixed_level_nodes=self.fixed_dev, fixed_level_m=self.fixed_lv,
                                     structures=self.structures)
            self.led["leg_boundary_in_m3"] = self.led["leg_boundary_in_m3"] + d1["boundary_in_m3"]
            self.outlet = self.outlet + xp.take(self.state.q_m3ps, self.struct_links) * sub
        self.max_vol = xp.maximum(self.max_vol, self.state.volume_m3)

    def device_arrays(self) -> tuple:
        return (self.state.volume_m3, self.state.q_m3ps, self.max_vol, self.cum_in, self.cum_out, self.from_drains,
                self.outlet, *[v for v in self.led.values() if not isinstance(v, float)])

    def storage_m3(self) -> float:
        """Water in the legs (receiver nodes excluded)."""
        v = np.asarray(self.state.volume_m3, dtype=np.float64)
        return float(v.sum() - v[self.fixed].sum())

    def storage_by_leg(self) -> dict:
        v = np.asarray(self.state.volume_m3, dtype=np.float64)
        leg = self.legs.node_leg
        return {name: float(v[leg == i].sum()) for i, name in enumerate(LEG_NAMES.values())}

    def _host(self, x) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def outputs(self) -> dict:
        """Per node and per pair arrays for legs.npz."""
        lg, net, p = self.legs, self.legs.network, self.legs.pairs
        host_arr = n1.to_arrays(net, np)
        max_level = np.asarray(n1.level_from_volume(host_arr, self._host(self.max_vol)))
        level = np.asarray(n1.level_from_volume(host_arr, self._host(self.state.volume_m3)))
        n = lg.node_xy.shape[0]
        wall = p["kind"] == KIND["wall"]
        crest_min = np.full(n, np.nan)
        np.fmin.at(crest_min, p["node"][wall], p["crest"][wall])
        width = np.array([t.width_m[0] for t in net.node_tables])
        return {"node_xy": lg.node_xy, "node_leg": lg.node_leg, "node_invert_m": net.node_invert_m, "node_width_m": width,
                "node_plan_length_m": net.node_plan_length_m, "node_wall_crest_min_m": crest_min,
                "node_max_level_m": max_level, "node_final_level_m": level, "node_max_volume_m3": self._host(self.max_vol),
                "node_from_drains_m3": self._host(self.from_drains), "node_rain_area_m2": lg.node_rain_area,
                "pair_node": p["node"], "pair_cell": p["cell"], "pair_crest_m": p["crest"], "pair_length_m": p["length"],
                "pair_kind": p["kind"], "pair_in_m3": self._host(self.cum_in), "pair_out_m3": self._host(self.cum_out),
                "footprint_cells": np.flatnonzero(lg.footprint), "outlet_m3": self._host(self.outlet),
                "link_up": net.link_up, "link_dn": net.link_dn}

    def results(self) -> dict:
        """Per leg volumes (m3): lateral inflow by pair kind, street drains, rain, overtopping out, outlet; peak fill."""
        o = self.outputs()
        leg = self.legs.node_leg
        pl = leg[o["pair_node"]]
        over = o["node_max_level_m"] - o["node_wall_crest_min_m"]
        depth = o["node_max_level_m"] - o["node_invert_m"]
        out = {}
        for i, name in enumerate(LEG_NAMES.values()):
            m, pm = leg == i, pl == i
            r = {f"in_{k}_m3": float(o["pair_in_m3"][pm & (o["pair_kind"] == v)].sum()) for k, v in KIND.items()}
            r.update({f"out_{k}_m3": float(o["pair_out_m3"][pm & (o["pair_kind"] == v)].sum()) for k, v in KIND.items()})
            r.update({"from_drains_m3": float(o["node_from_drains_m3"][m].sum()),
                      "rain_m3_per_mm": float(o["node_rain_area_m2"][m].sum() / 1e3),
                      "outlet_m3": float(o["outlet_m3"][i]), "nodes": int(m.sum()),
                      "length_km": float(o["node_plan_length_m"][m].sum() / 1e3),
                      "max_depth_m_p50_p90_max": np.nanpercentile(depth[m], [50, 90, 100]).tolist(),
                      "nodes_above_wall_crest": int(np.sum(over[m] > 0)),
                      "length_above_wall_crest_km": float(o["node_plan_length_m"][m & (over > 0)].sum() / 1e3),
                      "max_storage_sum_of_node_peaks_m3": float(o["node_max_volume_m3"][m].sum())})
            out[name] = r
        return out
