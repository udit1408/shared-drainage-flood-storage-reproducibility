"""Conservative coupling of the 1D channel network with the 2D surface (bank exchange).

Each coupling pair joins a 1D node to a 2D bank cell over a bank crest of given
length. Per coupler step:

  1. exchange discharge Q_c (positive = channel -> floodplain) from a weir law:
     free flow Q = C L sqrt(2g) h_u^1.5 with Villemonte submergence
     (1 - (h_d/h_u)^1.5)^0.385, h measured above the crest;
  2. limit |Q_c dt| by the donor's available volume and by the volume V_eq that would
     equalise the two water levels (no overshoot): clipped (``exchange_scheme='explicit'``)
     or semi-implicit Q dt / (1 + |Q dt| / V_eq) (``'implicit'``), which follows the
     linearised level relaxation over the step and never overshoots;
  3. apply the SAME volumes with opposite signs to both sides (exactly conservative);
  4. advance the 2D surface one step and the 1D network in sub-steps over the same dt.

Optional infiltration (``infiltration=InfiltrationParams(...)``; default None = off) is a
separate operator applied to the 2D surface once per step, after rainfall and sources,
with finite soil storage (``physics.soil_infiltration``). Its volume is ledger entry
``infiltration_m3``; the per-cell state is ``soil_infiltration.cumulative_m``.

Optional control sections (``control_sections=ControlSections(...)``; default None = off)
accumulate the volume across 2D flux lines and the bank exchange per group of coupling
pairs (``outputs.flux_lines``). They are outputs only: the state is the same with them on
or off. Read them with ``flux_line_volumes``, ``exchange_group_volumes`` and
``control_section_series``.

Optional storm-drain network (``drain_network=DrainNetworkSpec(...)``; default None = off)
is a node-storage pipe / open-drain network exchanging with the 2D surface through inlets
and rim surcharge (``physics.drain_network``, ADR-0010). It is advanced after infiltration
in sub-steps of the 2D step. Ledger entries ``drain_capture_m3`` (surface -> drains),
``drain_return_m3`` (drains -> surface), ``drain_outfall_m3`` (net out at outfalls) and
``drain_storage_m3`` (current node storage; ``drain_initial_storage_m3`` at t = 0). The
network state is ``drain.node_volume_m3`` and ``drain.link_flow_m3ps``.

Optional two-level local time stepping of the 2D surface (``lts_levels=2``; default 1 = one
global time step, ADR-0014): ``stable_dt`` then returns the macro step and ``step`` advances
fast cells ``lts_ratio`` times per macro step (``stepping.lts``). Every coupled operator above
runs once per macro step over its full length. The level plan is ``system.lts.plan``.

The channel is assumed excluded from the 2D mesh (as with MIKE "creek exclusion
areas"), so channel storage is not double counted.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from floodastra.core.triangular_backend import (
    TriangularSurfaceState,
    TriangularSurfaceTopology,
    stable_triangular_timestep_s,
    step_triangular_surface,
)
from floodastra.forcing.sources import SurfaceForcingBuilder
from floodastra.outputs.flux_lines import ControlSectionAccounting, ControlSections
from floodastra.physics import network1d as n1
from floodastra.physics.drain_network import DrainNetwork, DrainNetworkSpec
from floodastra.physics.soil_infiltration import InfiltrationParams, SoilInfiltration
from floodastra.stepping.lts import LocalTimeStepper, LtsOptions

GRAVITY = 9.80665
VILLEMONTE_EXPONENT = 0.385


def _materialize(xp: Any, *arrays: Any) -> None:
    """Evaluate lazy MLX graphs once per coupler step (no-op for eager backends).

    Without this, MLX keeps extending one computation graph across time steps and
    memory grows without bound over a long run.
    """
    if xp.__name__ == "mlx.core":
        xp.eval(*arrays)


def weir_discharge(xp: Any, level_a: Any, level_b: Any, crest: Any, length: Any, coefficient: Any) -> Any:
    """Signed discharge from a to b over a broad-crested bank (free + submerged)."""
    hu = xp.maximum(xp.maximum(level_a, level_b) - crest, 0.0)
    hd = xp.maximum(xp.minimum(level_a, level_b) - crest, 0.0)
    q_free = (coefficient * math.sqrt(2.0 * GRAVITY)) * length * hu ** 1.5  # Python float: keeps float32
    ratio = xp.where(hu > 0.0, hd / xp.maximum(hu, 1e-12), 0.0)
    submergence = xp.maximum(1.0 - ratio ** 1.5, 0.0) ** VILLEMONTE_EXPONENT
    q = q_free * submergence
    return xp.where(level_a >= level_b, q, -q)  # no float64 constants (keeps float32)


@dataclass
class BankCoupling:
    """Coupling pairs (host arrays)."""

    node: np.ndarray        # 1D node index per pair
    cell: np.ndarray        # 2D cell index per pair
    crest_m: np.ndarray     # bank crest elevation
    length_m: np.ndarray    # bank length represented by the pair
    coefficient: float = 0.385


def couple_nodes_to_cells(node_xy: np.ndarray, node_spacing_m: np.ndarray, cell_centroids: np.ndarray,
                          crest_m: np.ndarray, radius_m: float) -> BankCoupling:
    """Pair each 1D node with the 2D cells within radius (both banks); split the node's
    bank length (2 x spacing) equally among them."""
    nodes, cells, crests, lengths = [], [], [], []
    c = np.asarray(cell_centroids, dtype=np.float64)
    for i, (xy, spacing) in enumerate(zip(np.asarray(node_xy), np.asarray(node_spacing_m), strict=True)):
        near = np.flatnonzero(np.hypot(*(c - xy).T) <= radius_m)
        if near.size == 0:
            continue
        nodes += [i] * near.size
        cells += near.tolist()
        crests += [float(crest_m[i])] * near.size
        lengths += [2.0 * float(spacing) / near.size] * near.size
    return BankCoupling(np.array(nodes), np.array(cells), np.array(crests), np.array(lengths))


class _LtsBankExchange:
    """Bank exchange inside a local-time-stepping macro step (``lts_exchange="substep"``, ADR-0014).

    The pairs of a level-l cell exchange at the start of each of that cell's own steps, over that
    step (dtf x hb[l]), with the cell's current depth. ``lts_network="costep"`` (default): the 1D
    network is advanced to the time of each exchange before it is computed, and the exchange is
    applied to the node at once, so every pair sees the node level of its own time and the network
    carries the exchanged water away in between, as in the global step (the network then moves in
    chunks of the finest bank level's step). ``"macro"`` (a82430a behaviour, kept for comparison):
    node levels follow only the exchange during the macro step and the network moves once after it;
    a small node then accepts at most its level-equalisation volume per macro step instead of per
    fine step, which under-states spill from short, fast-filling nodes (Navsari DR112, ADR-0014).
    Volumes are limited as in ``exchange_volumes`` (level equalisation, donors) and applied to the
    cell with the momentum rule of ADR-0017 and the stepper's compensated carry; node and cell get
    the same volumes, so the exchange is exactly conservative."""

    def __init__(self, system: "CoupledChannelSurface", net: n1.NetworkState, t: float = 0.0,
                 costep: bool = False) -> None:
        self.sys = system
        xp = system.xp
        self.costep = costep
        self.net = net
        self.t_net = self.t_next = self.t_base = float(t)
        self.chunks = 0
        self.V = net.volume_m3
        self.total = xp.zeros(system._node.shape, dtype=xp.float32)
        arr = system.network
        # node level and plan area at the start of the macro step; within it the level follows the
        # provisional volume linearly (level0 + (V - V0) / B), so no table search per sub-step
        self.level0 = n1.level_from_volume(arr, self.V)
        width = n1._table_at(xp, arr.node_width, arr.node_z0, arr.node_dz, self.level0, arr.levels)
        self.plan_area = xp.maximum(width * arr.node_plan_len, 1.0)
        self.V0 = self.V
        self._cache: dict = {}
        self._pc_host = np.asarray(system.coupling.cell, dtype=np.int64)

    def begin(self, dt: float, dtf: float | None = None) -> None:
        """Start of one (possibly split) LTS macro step of length dt, finest sub-step dtf."""
        self.t_base = self.t_next
        self.t_next = self.t_base + float(dt)
        if dtf is not None and self.sys._multirate and self.sys.lts_network_substep == "fine":
            self.sys._sub_cap = float(dtf)     # the sub-step actually used, after guard splits / re-levels

    def advance_to(self, t: float) -> None:
        """Co-stepping: move the 1D network to time t (no-op when it is there already)."""
        if self.costep and t > self.t_net + 1e-9 * max(1.0, abs(t)):
            self.net = self.sys._advance_network(self.net, self.t_net, t)
            self.t_net = t
            self.chunks += 1

    def _subset(self, lts: Any, d: Any, lb: int):
        key = (id(lts.plan), id(d), lb)
        hit = self._cache.get(key)
        if hit is None:
            xp = self.sys.xp
            plan = lts.plan
            clev = np.asarray(plan.clev.get() if hasattr(plan.clev, "get") else plan.clev).astype(np.int64)
            g2l = np.full(clev.size, -1, np.int64)
            g2l[d.gcells_host] = np.arange(d.gcells_host.size)
            pc = self._pc_host
            idx = np.flatnonzero((clev[pc] >= lb) & (g2l[pc] >= 0))
            hb = np.asarray(plan.hb, np.float32)[clev[pc[idx]]]
            hit = (idx.size, xp.array(idx.astype(np.int32)), xp.array(g2l[pc[idx]].astype(np.int32)), xp.array(hb))
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = hit
        return hit

    def apply(self, lts: Any, d: Any, st: dict, lb: int, dtf: float, t_off: float = 0.0) -> None:
        from floodastra.core.network_kernels import scatter_add_1d

        n, idx, local, hbp = self._subset(lts, d, lb)
        if n == 0:
            return
        sy = self.sys
        xp, arr = sy.xp, sy.network
        if not hasattr(sy, "_a2"):
            sy._pair_constants()
        if self.costep:
            self.advance_to(self.t_base + t_off)
            self.V = self.net.volume_m3
            level = n1.level_from_volume(arr, self.V)
            width = n1._table_at(xp, arr.node_width, arr.node_z0, arr.node_dz, level, arr.levels)
            plan_area = xp.maximum(width * arr.node_plan_len, 1.0)
        else:
            level = self.level0 + (self.V - self.V0) / self.plan_area
            plan_area = self.plan_area
        node = xp.take(sy._node, idx)
        h = st["cur"].h_m
        n_dom = int(h.shape[0])
        sa = d.sarea
        level_1d = xp.take(level, node)
        hc = xp.take(h, local)
        level_2d = hc + xp.take(d.topology.bed_elevation_m, local)
        # Python float coefficient: a NumPy float64 scalar would promote the float32 state (NEP 50)
        q = weir_discharge(xp, level_1d, level_2d, xp.take(sy._crest, idx), xp.take(sy._length, idx),
                           float(sy.coupling.coefficient))
        vol = (q * (dtf * hbp)).astype(h.dtype)
        a1 = xp.take(plan_area, node) * xp.take(sy._inv_ppn_pair, idx)
        a2 = xp.take(sy._a2, idx)
        vol = limit_exchange(xp, vol, level_1d, level_2d, xp.take(sy._crest, idx), a1, a2,
                             sy.exchange_scheme == "implicit", sy.crest_cap)
        out_1d = scatter_add_1d(node, xp.maximum(vol, 0.0), arr.n_nodes)
        out_2d = scatter_add_1d(local, xp.maximum(-vol, 0.0), n_dom)
        s1 = xp.minimum(1.0, xp.maximum(self.V, 0.0) / xp.maximum(out_1d, 1e-12))
        s2 = xp.minimum(1.0, xp.maximum(h, 0.0) * sa / xp.maximum(out_2d, 1e-12))
        vol = xp.where(vol >= 0.0, vol * xp.take(s1, node), vol * xp.take(s2, local))
        inc = (scatter_add_1d(local, vol, n_dom) / sa).astype(h.dtype)
        acc = st["acc"]
        if lts.options.compensated:
            h_new, rho = tb_compensated_add(h, inc, acc[4], xp)
            st["acc"] = (*acc[:4], rho)
        else:
            h_new = xp.maximum(h + inc, 0.0)
        hu, hv = st["cur"].hu_m2ps, st["cur"].hv_m2ps
        if sy.exchange_momentum == "scale":
            md = sy.surface_forcing_min_depth_m
            scale = xp.where(h_new > md, h_new / xp.maximum(h, md), 0.0)
            take = inc < 0.0
            hu = xp.where(take, hu * scale, hu)
            hv = xp.where(take, hv * scale, hv)
        touched = inc != 0.0
        st["cur"] = TriangularSurfaceState(h_m=h_new, hu_m2ps=hu, hv_m2ps=hv)
        ys = st["ys"]                      # touched cells are at the start of their step: ys = cur
        st["ys"] = (xp.where(touched, h_new, ys[0]), xp.where(touched, hu, ys[1]), xp.where(touched, hv, ys[2]))
        st["hav"] = xp.where(touched, h_new, st["hav"])
        self.V = self.V - scatter_add_1d(node, vol, arr.n_nodes)
        if self.costep:                    # the node gets its volume now; the network carries it on
            self.net = n1.NetworkState(self.V, self.net.q_m3ps)
        self.total = self.total + scatter_add_1d(idx, vol, int(self.total.shape[0]))


EXCHANGE_ONSET_M = 0.05     # exchange_dt_cap: pairs this close below the crest count as overtopping


def _host_np(a: Any) -> np.ndarray:
    return np.asarray(a.get() if hasattr(a, "get") else a)


def limit_exchange(xp: Any, vol: Any, level_1d: Any, level_2d: Any, crest: Any, a1: Any, a2: Any,
                   implicit: bool, crest_cap: bool) -> Any:
    """Anti-overshoot limit of the per-pair weir volume q dt (positive = 1D -> 2D).

    cap = level-equalisation volume |l1 - l2| a1 a2 / (a1 + a2); ``implicit``: q dt / (1 + |q dt| / cap),
    else a clip. ``crest_cap`` (ADR-0014 decision 8, with LTS): in free overfall (the lower level at or
    below the crest) the volume is the exact drainage of the donor's head over the step,
    dh/dt = -k h^1.5 => h(dt) = h0 / (1 + k sqrt(h0) dt / 2)^2, i.e. V = A h0 (1 - 1 / (1 + r / 2)^2)
    with r = |q dt| / (A h0), A the donor's storage share (cold review S4: the implicit form with the
    head as cap was 4-11 % low), capped at the equalisation / head cap so the receiver never rises above
    the donor (cold review 2, N1: a receiver at the crest); submerged pairs keep the equalisation form."""
    cap = xp.abs(level_1d - level_2d) * a1 * a2 / (a1 + a2)
    if crest_cap:
        hw = xp.maximum(xp.maximum(level_1d, level_2d) - crest, 0.0)
        ad = xp.where(level_1d >= level_2d, a1, a2)
        cap = xp.minimum(cap, hw * ad)
    if implicit:
        lim = xp.where(cap > 0.0, vol / (1.0 + xp.abs(vol) / xp.maximum(cap, 1e-30)), 0.0 * vol)
    else:
        lim = xp.clip(vol, -cap, cap)
    if crest_cap:
        head_v = xp.maximum(hw * ad, 1e-30)
        r = xp.abs(vol) / head_v
        # never more than the level-equalisation (and head) cap: the receiver may sit at the crest
        exact = xp.sign(vol) * xp.minimum(head_v * (1.0 - 1.0 / ((1.0 + 0.5 * r) * (1.0 + 0.5 * r))), cap)
        free = (xp.minimum(level_1d, level_2d) <= crest) & (hw > 0.0)
        lim = xp.where(free, exact, lim)
    return lim


def _head_volume(xp: Any, level_1d: Any, level_2d: Any, crest: Any, a1: Any, a2: Any) -> Any:
    """Donor's volume above the bank crest: the most a weir can pass before the donor reaches the crest."""
    return xp.maximum(xp.maximum(level_1d, level_2d) - crest, 0.0) * xp.where(level_1d >= level_2d, a1, a2)


def tb_compensated_add(h: Any, inc: Any, rho: Any, xp: Any) -> tuple[Any, Any]:
    from floodastra.core.triangular_backend import _compensated_depth_add

    return _compensated_depth_add(h, inc, rho, xp)


@dataclass
class CoupledChannelSurface:
    """2D surface + 1D channel network + bank coupling, advanced on one clock."""

    surface_topology: TriangularSurfaceTopology      # backend arrays
    surface_storage_area_m2: Any                    # backend array (cell area x porosity)
    surface_forcing: SurfaceForcingBuilder
    network: n1.NetworkArrays
    coupling: BankCoupling
    xp: Any
    node_inflow_m3ps: Any | None = None              # constant 1D inflows (e.g. river), backend
    fixed_level_nodes: Any | None = None
    fixed_level_fn: Any | None = None                # t -> backend array of levels
    structures: Any | None = None                    # physics.structures.StructureArrays
    cfl_2d: float = 0.45
    cfl_1d: float = 0.7
    exchange_scheme: str = "explicit"     # or "implicit" (see module docstring)
    substep_refresh: int = 25            # recompute the 1D sub-step count every N coupler steps
    infiltration: InfiltrationParams | None = None   # None = no infiltration (default)
    control_sections: ControlSections | None = None  # None = no flux-line / group accounting (default)
    drain_network: DrainNetworkSpec | None = None    # None = no storm-drain network (default)
    exchange_momentum: str = "scale"     # "scale": capture removes its share of momentum (ADR-0017); "legacy": R1.5
    surface_forcing_min_depth_m: float = 1.0e-5
    lts_levels: int | str = 1            # >= 2 or "auto": multi-level local time stepping of the 2D surface (ADR-0014)
    lts_ratio: int | str = 2             # fast sub-steps per macro step, or "auto" (cost model, ADR-0014)
    lts_relevel_every: int = 10          # re-level every N calls of stable_dt
    network_fused: bool | None = None    # fused multistep 1D kernel (ADR-0016); None = on MLX / CuPy float32
    lts_exchange: str = "substep"        # with LTS: exchange at each cell's own steps; "macro": once per macro step
    lts_exchange_cfl: float | None = 1.0  # with LTS: bank cells' step <= this x the exchange time scale; None: off
    lts_network_substep: str = "fine"     # with LTS: 1D sub-step <= finest surface step; "courant": 1D limit only
    lts_network: str = "costep"          # with substep exchange: 1D network advanced to each exchange time; "macro": a82430a
    network_solver: str = "explicit"     # or "semi_implicit" (ADR-0018): no 1D wave CFL; steps <= network_dt_max_s
    network_dt_max_s: float = 1.0
    surface_compensated: bool = False   # without LTS: global Heun step with a Kahan carry on depth (ADR-0014 d. 9)
    network_storage_dt: bool | None = None  # 1D sub-step also bounded by node storage; None: with LTS only (ADR-0014)
    structure_relaxation: bool | None = None  # structure flows capped at the level-equalisation volume per step; None: on with LTS (ADR-0014)
    exchange_crest_cap: bool | None = None   # cap also = donor volume above the crest; None: on with LTS (ADR-0014)
    soil_storage_options: Any | None = None  # SoilStorageOptions: optional named storage/drainage law
    _dev_ledger: dict[str, Any] = field(default_factory=dict)
    _host_ledger: dict[str, float] = field(default_factory=lambda: {
        "sources_m3": 0.0, "network_inflow_m3": 0.0})

    @property
    def ledger(self) -> dict[str, float]:
        """Running volumes (m3). Reading this synchronises with the device."""
        out = dict(self._host_ledger)
        for k, v in self._dev_ledger.items():
            out[k] = self._host_scalar(v)
        for k in ("exchange_1d_to_2d_m3", "surface_boundary_net_m3", "network_boundary_in_m3"):
            out.setdefault(k, 0.0)
        if self.soil_infiltration is not None:
            out.setdefault("infiltration_m3", 0.0)
            if self.soil_storage_options is not None:
                soil_balance=self.soil_infiltration.balance()
                out['infiltration_m3']=soil_balance['cumulative_infiltration_m3']
                out['deep_percolation_m3']=soil_balance['deep_percolation_m3']
                out['soil_retained_m3']=soil_balance['retained_m3']
                out['soil_initial_retained_m3']=soil_balance['initial_retained_m3']
                out['soil_balance_residual_m3']=soil_balance['soil_balance_residual_m3']
                out['soil_unrealised_demand_m3']=soil_balance['unrealised_demand_m3']
            else:
                out['soil_unrealised_demand_m3']=self._host_scalar(self.soil_infiltration.unrealised_demand_m3())
        if self.drain is not None:
            for k in ("drain_capture_m3", "drain_return_m3", "drain_outfall_m3"):
                out.setdefault(k, 0.0)
            out["drain_storage_m3"] = self._host_scalar(self.drain.storage_m3())
            out["drain_initial_storage_m3"] = self.drain.initial_storage_m3
        return out

    def _add(self, key: str, value: Any) -> None:
        self._dev_ledger.add(key, value)

    def __post_init__(self) -> None:
        xp = self.xp
        from floodastra.outputs.flux_ledger import FluxLedger
        previous_ledger = self._dev_ledger
        self._dev_ledger = FluxLedger(xp)
        for key, value in previous_ledger.items():
            self._dev_ledger.add(key, value)
        self._node = xp.array(self.coupling.node.astype(np.int32))
        self._cell = xp.array(self.coupling.cell.astype(np.int32))
        self._crest = xp.array(self.coupling.crest_m.astype(np.float32))
        self._length = xp.array(self.coupling.length_m.astype(np.float32))
        self._bed = self.surface_topology.bed_elevation_m
        self._n_sub = 1
        self._dt1 = None
        self._sub_cap = None
        self._calls = 0
        self._total_area = self._host_scalar(xp.sum(self.surface_topology.cell_area_m2))
        factor = getattr(self.surface_forcing, "rainfall_cell_factor", None)
        if factor is not None:                       # rain falls only where the factor is non-zero
            self._total_area = self._host_scalar(
                xp.sum(self.surface_topology.cell_area_m2 * xp.array(np.asarray(factor, dtype=np.float32))))
        if self.soil_storage_options is None:
            self.soil_infiltration = (None if self.infiltration is None else SoilInfiltration(
                self.infiltration, self.surface_storage_area_m2, xp))
        else:
            from floodastra.physics.soil_storage import SoilStorageOptions, StorageDrivenInfiltration
            if self.infiltration is None or not isinstance(self.soil_storage_options,SoilStorageOptions):
                raise ValueError('Soil storage requires infiltration parameters and SoilStorageOptions.')
            self.soil_infiltration=StorageDrivenInfiltration(
                self.infiltration,self.surface_storage_area_m2,xp,
                self.soil_storage_options.field_capacity_m,self.soil_storage_options.drainage_rate_mps)
        self.control_accounting = (None if self.control_sections is None else ControlSectionAccounting(
            self.control_sections, xp, self.surface_topology.edge_count, int(self.coupling.node.shape[0])))
        self.drain = (None if self.drain_network is None else DrainNetwork(
            self.drain_network, self.surface_storage_area_m2, self._bed, xp))
        self.lts = None
        self._multirate = self.lts_levels != 1
        if self.lts_levels == 1 and self.surface_compensated:
            # one level, ratio 1: the global step (same stages, fluxes and sources) through the LTS
            # path, whose depth updates carry a per-cell Kahan compensation; dt = the global limit
            self.lts = LocalTimeStepper(self.surface_topology, LtsOptions(
                levels=1, ratio=1, guard=False, compensated=True), cfl=self.cfl_2d)
        if self.lts_levels != 1:
            auto_levels = self.lts_levels == "auto"
            self.lts = LocalTimeStepper(self.surface_topology, LtsOptions(
                levels=2 if auto_levels else int(self.lts_levels),
                ratio=2 if self.lts_ratio == "auto" else int(self.lts_ratio),
                auto_ratio=self.lts_ratio == "auto", auto_levels=auto_levels,
                relevel_every=self.lts_relevel_every), cfl=self.cfl_2d)
        if self.lts is not None:
            if self.lts.options.compensated and self.soil_infiltration is not None:
                # The strict compensated surface path already carries its depth
                # debit in add_depth below. Do not apply a second local quantiser.
                soil = (self.soil_infiltration if self.soil_storage_options is None
                        else self.soil_infiltration._soil)
                soil.conservative_transfer = False
            # the stepper's storage area (cell area x porosity) must be the coupler's (cold review M1)
            a = np.asarray(_host_np(self.lts._sarea), np.float64)
            b = np.asarray(_host_np(self.surface_storage_area_m2), np.float64)
            if a.shape != b.shape or np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)) > 1e-5:
                raise ValueError("with LTS, surface_storage_area_m2 must equal cell_area_m2 x storage_porosity "
                                 "of the topology (the stepper's storage area)")

    @property
    def structure_limit(self) -> bool:
        """Structure discharges capped at the level-equalisation volume per sub-step (default: with LTS only)."""
        return self._multirate if self.structure_relaxation is None else bool(self.structure_relaxation)

    @property
    def crest_cap(self) -> bool:
        """Exchange cap includes the donor's volume above the crest (default: with LTS only)."""
        return self._multirate if self.exchange_crest_cap is None else bool(self.exchange_crest_cap)

    @property
    def flux_line_volumes(self) -> dict[str, dict[str, float]]:
        """{line: {"net_m3", "gross_pos_m3", "gross_neg_m3"}} since the start (host sync)."""
        return {} if self.control_accounting is None else self.control_accounting.line_volumes()

    @property
    def exchange_group_volumes(self) -> dict[str, dict[str, float]]:
        """{group: {"net_m3", "gross_pos_m3", "gross_neg_m3"}}, positive = 1D -> 2D (host sync)."""
        return {} if self.control_accounting is None else self.control_accounting.exchange_group_volumes()

    def snapshot_control_sections(self, t_s: float) -> None:
        """Store the cumulative control-section totals at ``t_s`` (host sync)."""
        if self.control_accounting is not None:
            self.control_accounting.snapshot(t_s)

    def control_section_series(self) -> dict[str, Any]:
        """Stored snapshots as host arrays (see ``ControlSectionAccounting.series``)."""
        return {} if self.control_accounting is None else self.control_accounting.series()

    def _host_scalar(self, x: Any) -> float:
        return float(np.asarray(x.get() if hasattr(x, "get") else x))

    def _pair_constants(self) -> None:
        """Per-pair constants (computed once): share of node / cell storage per pair."""
        from floodastra.core.network_kernels import scatter_add_1d

        xp, arr = self.xp, self.network
        n_cells = int(self.surface_storage_area_m2.shape[0])
        ones = xp.ones(self._node.shape, dtype=xp.float32)
        self._pairs_per_node = scatter_add_1d(self._node, ones, arr.n_nodes)
        pairs_per_cell = scatter_add_1d(self._cell, ones, n_cells)
        self._a2 = xp.take(self.surface_storage_area_m2, self._cell) / xp.take(pairs_per_cell, self._cell)
        self._inv_ppn_pair = 1.0 / xp.take(self._pairs_per_node, self._node)

    def exchange_volumes(self, surface: TriangularSurfaceState, net: n1.NetworkState, dt: float,
                         node_level: Any | None = None):
        """Per-pair exchange volume (positive = channel -> floodplain), limited by donor volume
        and by the level-equalisation volume. Fused GPU kernels when available."""
        from floodastra.core.network_kernels import scatter_add_1d

        xp, arr = self.xp, self.network
        if not hasattr(self, "_a2"):
            self._pair_constants()
        n_cells = int(self.surface_storage_area_m2.shape[0])
        level = n1.level_from_volume(arr, net.volume_m3) if node_level is None else node_level
        width = n1._table_at(xp, arr.node_width, arr.node_z0, arr.node_dz, level, arr.levels)
        a1 = xp.take(xp.maximum(width * arr.node_plan_len, 1.0), self._node) * self._inv_ppn_pair
        avail_1d = xp.maximum(net.volume_m3, 0.0)
        avail_2d = xp.maximum(surface.h_m, 0.0) * self.surface_storage_area_m2
        from floodastra.kernels import coupling_kernels

        if coupling_kernels.enabled(xp):
            return coupling_kernels.exchange(
                xp, self._node, self._cell, self._crest, self._length, self.coupling.coefficient, level,
                surface.h_m, self._bed, a1, self._a2, avail_1d, avail_2d, dt, arr.n_nodes, n_cells,
                implicit=self.exchange_scheme == "implicit", crest_cap=self.crest_cap)
        level_1d = xp.take(level, self._node)
        level_2d = xp.take(surface.h_m, self._cell) + xp.take(self._bed, self._cell)
        q = weir_discharge(xp, level_1d, level_2d, self._crest, self._length, self.coupling.coefficient)
        vol = q * dt
        a2 = self._a2
        vol = limit_exchange(xp, vol, level_1d, level_2d, self._crest, a1, a2, self.exchange_scheme == "implicit",
                             self.crest_cap)
        out_1d = scatter_add_1d(self._node, xp.maximum(vol, 0.0), arr.n_nodes)
        out_2d = scatter_add_1d(self._cell, xp.maximum(-vol, 0.0), n_cells)
        s1 = xp.minimum(1.0, avail_1d / xp.maximum(out_1d, 1e-12))
        s2 = xp.minimum(1.0, avail_2d / xp.maximum(out_2d, 1e-12))
        return xp.where(vol >= 0.0, vol * xp.take(s1, self._node), vol * xp.take(s2, self._cell))

    def exchange_dt_cap(self, surface: TriangularSurfaceState, net: n1.NetworkState) -> Any:
        """Per-cell step cap (s) from the bank exchange (ADR-0014 decision 8): lts_exchange_cfl x the
        exchange time scale tau_p = A_eff / |dQ/d(level)| of the cell's stiffest pair, A_eff =
        a1 a2 / (a1 + a2) the pair's node / cell storage shares. The exchange of a pair is explicit over
        its cell's step; with dt >> tau_p the limiter (level equalisation) caps it at A_eff x level
        difference per step, a conductance A_eff / dt instead of the weir's dQ/dh, so a submerged bank
        between near-equal levels exchanges too little (Navsari Outlet 2). Cells without pairs: inf."""
        from floodastra.core.network_kernels import scatter_add_1d

        xp, arr = self.xp, self.network
        if not hasattr(self, "_a2"):
            self._pair_constants()
        n_cells = int(self.surface_storage_area_m2.shape[0])
        level = n1.level_from_volume(arr, net.volume_m3)
        width = n1._table_at(xp, arr.node_width, arr.node_z0, arr.node_dz, level, arr.levels)
        a1 = xp.take(xp.maximum(width * arr.node_plan_len, 1.0), self._node) * self._inv_ppn_pair
        a2 = self._a2
        l1 = xp.take(level, self._node)
        l2 = xp.take(surface.h_m, self._cell) + xp.take(self._bed, self._cell)
        c = float(self.coupling.coefficient)
        eps = 0.002
        # pairs about to overtop (higher level within ONSET_M below the crest) are evaluated as if at
        # the crest, so their cells are already on a short step when overtopping starts (cold review S5)
        hi = xp.maximum(l1, l2)
        lift = xp.where((hi < self._crest) & (hi > self._crest - EXCHANGE_ONSET_M), self._crest - hi, 0.0 * hi)
        l1, l2 = l1 + lift, l2 + lift
        q0 = weir_discharge(xp, l1, l2, self._crest, self._length, c)
        k = xp.maximum(xp.abs(weir_discharge(xp, l1 + eps, l2, self._crest, self._length, c) - q0),
                       xp.abs(weir_discharge(xp, l1, l2 + eps, self._crest, self._length, c) - q0)) / eps
        tau = float(self.lts_exchange_cfl) * a1 * a2 / ((a1 + a2) * xp.maximum(k, 1e-12))
        if not hasattr(self, "_cell_pair_order"):
            order = np.argsort(np.asarray(self.coupling.cell), kind="stable")
            cells_sorted = np.asarray(self.coupling.cell)[order]
            first = np.r_[0, np.flatnonzero(np.diff(cells_sorted)) + 1]
            self._cell_pair_order = (xp.array(order.astype(np.int32)), first, cells_sorted[first])
        order, first, ucells = self._cell_pair_order
        ts = _host_np(xp.take(tau, order))
        mins = np.minimum.reduceat(ts, first) if ts.size else ts
        cap = np.full(n_cells, np.inf, np.float32)
        cap[ucells] = mins
        return xp.array(cap)

    def apply_exchange(self, surface: TriangularSurfaceState, vol: Any) -> TriangularSurfaceState:
        """Apply per-pair exchange volumes (positive = 1D -> 2D) to the 2D cells.

        ``exchange_momentum="scale"`` (ADR-0017): water leaving a cell takes its share of the cell's
        momentum (hu, hv scaled by h_new / h_old, velocity unchanged); arriving water brings none.
        ``"legacy"`` keeps hu, hv (R1.2-R1.5), which accelerates a draining cell."""
        from floodastra.core.network_kernels import scatter_add_1d

        xp = self.xp
        n_cells = int(self.surface_storage_area_m2.shape[0])
        inc = scatter_add_1d(self._cell, vol, n_cells) / self.surface_storage_area_m2
        h = surface.h_m + inc if self.lts is None else self.lts.add_depth(surface.h_m, inc)
        h = xp.maximum(h, 0.0)
        hu, hv = surface.hu_m2ps, surface.hv_m2ps
        if self.exchange_momentum == "scale":
            # Water leaving a cell to the 1D network takes its share of the cell's momentum with it
            # (velocity unchanged); water arriving from the network brings no 2D momentum (ADR-0017).
            md = self.surface_forcing_min_depth_m
            scale = xp.where(h > md, h / xp.maximum(surface.h_m, md), 0.0)
            take = inc < 0.0
            hu = xp.where(take, hu * scale, hu)
            hv = xp.where(take, hv * scale, hv)
        elif self.exchange_momentum != "legacy":
            raise ValueError("exchange_momentum must be 'scale' or 'legacy'")
        surface = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
        return surface

    def step(self, surface: TriangularSurfaceState, net: n1.NetworkState, t: float, dt: float):
        from floodastra.core.network_kernels import scatter_add_1d

        xp, arr = self.xp, self.network
        n_cells = int(self.surface_storage_area_m2.shape[0])
        acc = self.control_accounting
        probe_kw = {} if acc is None or acc.probe_edges is None else {"probe_edges": acc.probe_edges}
        hook = None
        if (self._multirate and self.lts_exchange_cfl is not None and self.lts.dt_cap_s is None):
            # first step (e.g. a hot start before any stable_dt saw the network): cap now, re-level
            self.lts.dt_cap_s = self.exchange_dt_cap(surface, net)
            self.lts.relevel(surface)
        if self._multirate:                 # 1D sub-steps no longer than the finest surface step (as the global step)
            if self.lts_network_substep not in ("fine", "courant"):
                raise ValueError("lts_network_substep must be 'fine' or 'courant'")
            hb0 = self.lts.plan.hb[0] if self.lts.plan is not None else 1
            self._sub_cap = dt / hb0 if self.lts_network_substep == "fine" else None
        if self.lts is not None and self.lts_exchange == "substep":
            if self.lts_network not in ("costep", "macro"):
                raise ValueError("lts_network must be 'costep' or 'macro'")
            if self.lts_network == "costep":
                self._refresh_dt1(net)
            hook = _LtsBankExchange(self, net, t, costep=self.lts_network == "costep")  # inside the LTS macro step
        elif self.lts is not None and self.lts_exchange != "macro":
            raise ValueError("lts_exchange must be 'substep' or 'macro'")
        else:
            vol = self.exchange_volumes(surface, net, dt)
            node_vol = scatter_add_1d(self._node, vol, arr.n_nodes)
            self.node_exchange_m3 = node_vol if getattr(self, "node_exchange_m3", None) is None else self.node_exchange_m3 + node_vol
            net = n1.NetworkState(net.volume_m3 - node_vol, net.q_m3ps)
            surface = self.apply_exchange(surface, vol)
            self._add("exchange_1d_to_2d_m3", xp.sum(vol))
            if acc is not None:
                acc.add_exchange_volumes(vol)

        forcing = self.surface_forcing.forcing(t, dt, xp)
        if self.lts is None:
            surface, diag = step_triangular_surface(surface, self.surface_topology, forcing, timestep_s=dt, **probe_kw)
        else:
            span = None
            if forcing.boundary_stage_m is not None and hasattr(self.surface_forcing, "stage_at"):
                span = (self.surface_forcing.stage_at(t, xp), self.surface_forcing.stage_at(t + dt, xp))
            surface, diag = self.lts.step(surface, forcing, dt, exchange=hook, stage_span=span, **probe_kw)
            if hook is not None:
                vol = hook.total
                node_vol = scatter_add_1d(self._node, vol, arr.n_nodes)
                self.node_exchange_m3 = (node_vol if getattr(self, "node_exchange_m3", None) is None
                                         else self.node_exchange_m3 + node_vol)
                if hook.costep:            # exchange already applied to the nodes; finish the network step
                    if self._multirate and self.lts_network_substep == "fine" and self.lts.dtf_min is not None:
                        self._sub_cap = self.lts.dtf_min
                    hook.advance_to(t + dt)
                    net = hook.net
                else:
                    net = n1.NetworkState(net.volume_m3 - node_vol, net.q_m3ps)
                self._add("exchange_1d_to_2d_m3", xp.sum(vol))
                if acc is not None:
                    acc.add_exchange_volumes(vol)
        self._add("surface_boundary_net_m3", diag.boundary_net_flux_m3)
        if acc is not None:
            acc.add_line_volumes(diag.probe_edge_volume_m3)
        soil_state: tuple[Any, ...] = ()
        if self.soil_infiltration is not None:
            f_old = (self.soil_infiltration.cumulative_m if self.soil_storage_options is None else None)
            h, hu, hv, infiltrated_m3 = self.soil_infiltration.apply(
                surface.h_m, surface.hu_m2ps, surface.hv_m2ps, dt, min_depth_m=forcing.min_depth_m)
            if self.lts is not None and self.lts.options.compensated:
                # the depth loss is the change of the (small, precise) cumulative infiltration; apply it
                # with the stepper's Kahan carry instead of the rounded h - loss
                loss = (self.soil_infiltration.cumulative_m - f_old if self.soil_storage_options is None
                        else self.soil_infiltration.gross_infiltration_depth_m)
                h = xp.where(loss != 0.0, xp.maximum(self.lts.add_depth(surface.h_m, -loss), 0.0), h)
            surface = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
            if self.soil_storage_options is None:
                self._add("infiltration_m3", infiltrated_m3)
            soil_state = self.soil_infiltration.state_arrays()
        drain_state: tuple[Any, ...] = ()
        if self.drain is not None:
            n_drain = self.drain.substeps(dt)
            sub_d = dt / n_drain
            h, hu, hv = surface.h_m, surface.hu_m2ps, surface.hv_m2ps
            if self.drain.fused:              # fused kernels: all sub-steps at once (ADR-0012)
                h, hu, hv, dv = self.drain.advance(h, hu, hv, t, sub_d, n_drain)
                for k in ("capture", "return", "outfall"):
                    self._add(f"drain_{k}_m3", dv[f"{k}_m3"])
            else:
                for k in range(n_drain):
                    h, hu, hv, dv = self.drain.step(h, hu, hv, t + k * sub_d, sub_d)
                    self._add("drain_capture_m3", dv["capture_m3"])
                    self._add("drain_return_m3", dv["return_m3"])
                    self._add("drain_outfall_m3", dv["outfall_m3"])
            surface = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
            drain_state = self.drain.device_arrays()
        self._host_ledger["sources_m3"] += self.surface_forcing.source_volume_m3(t, t + dt)
        self._host_ledger["sources_m3"] += self.surface_forcing.rainfall_mps.integral(t, t + dt) * self._total_area

        if self.node_inflow_m3ps is not None:
            if not hasattr(self, "_inflow_total"):
                self._inflow_total = self._host_scalar(xp.sum(self.node_inflow_m3ps))
            self._host_ledger["network_inflow_m3"] += self._inflow_total * dt
        if hook is None or not hook.costep:
            if self._multirate and self.lts_network_substep == "fine" and self.lts.dtf_min is not None:
                self._sub_cap = self.lts.dtf_min
            self._refresh_dt1(net)
            net = self._advance_network(net, t, t + dt)
        self._last_net = net
        _materialize(xp, surface.h_m, surface.hu_m2ps, surface.hv_m2ps, net.volume_m3, net.q_m3ps,
                     self.node_exchange_m3, *self._dev_ledger.state_arrays(), *soil_state, *drain_state,
                     *(() if acc is None else acc.device_arrays()))
        if acc is not None:
            acc.maybe_snapshot(t + dt)
        return surface, net

    def _refresh_dt1(self, net: n1.NetworkState) -> None:
        """1D sub-step stability limit, refreshed every ``substep_refresh`` steps (one host sync)."""
        every = 1 if self._multirate else self.substep_refresh     # LTS macro steps are long: every call
        if self._calls % every == 0 and self.network_solver == "explicit":
            storage = self._multirate if self.network_storage_dt is None else bool(self.network_storage_dt)
            # without LTS (defaults): the R1.5 rule exactly (link Courant over every link)
            self._dt1 = n1.stable_timestep_s(self.network, net, cfl=self.cfl_1d, storage=storage,
                                             structures=self.structures, fixed_level_nodes=self.fixed_level_nodes,
                                             structure_courant=not self.structure_limit)
        elif self._dt1 is None:
            self._dt1 = self.network_dt_max_s
        self._calls += 1

    def _advance_network(self, net: n1.NetworkState, t: float, t1: float) -> n1.NetworkState:
        """Advance the 1D network from t to t1 (explicit sub-steps or semi-implicit steps)."""
        xp, arr = self.xp, self.network
        dt = t1 - t
        if self._sub_cap is None:
            n_sub = max(1, int(np.ceil(dt / (0.9 * self._dt1))))      # R1.5 arithmetic
        else:
            n_sub = max(1, int(np.ceil(dt / min(0.9 * self._dt1, self._sub_cap) - 1e-9)))
        sub = dt / n_sub
        fused_1d = n1.fused_available(arr) if self.network_fused is None else self.network_fused
        if self.network_solver == "semi_implicit":
            from floodastra.physics.network_implicit import semi_implicit_step

            n_si = max(1, int(np.ceil(dt / self.network_dt_max_s - 1e-9)))
            sub_si = dt / n_si
            if fused_1d:                     # one fused launch for all semi-implicit steps (ADR-0018)
                from floodastra.kernels.network_fused import semi_implicit_advance

                fixed = self.fixed_level_nodes
                lv0 = lv1 = None
                if fixed is not None:
                    lv0, lv1 = self.fixed_level_fn(t), self.fixed_level_fn(t + dt)
                net, b_in = semi_implicit_advance(n1._fused_net(arr, self.structures, fixed), net, sub_si, n_si,
                                                  node_inflow_m3ps=self.node_inflow_m3ps, fixed_start_m=lv0,
                                                  fixed_end_m=lv1, structure_limit=self.structure_limit)
                if fixed is not None:
                    self._add("network_boundary_in_m3", b_in)
            for k in range(0 if fused_1d else n_si):
                levels = None if self.fixed_level_fn is None else self.fixed_level_fn(t + (k + 1) * sub_si)
                net, d1 = semi_implicit_step(arr, net, sub_si, node_inflow_m3ps=self.node_inflow_m3ps,
                                             fixed_level_nodes=self.fixed_level_nodes, fixed_level_m=levels,
                                             structures=self.structures, structure_limit=self.structure_limit)
                if self.fixed_level_nodes is not None:
                    self._add("network_boundary_in_m3", d1["boundary_in_m3"])
        elif self.network_solver != "explicit":
            raise ValueError("network_solver must be 'explicit' or 'semi_implicit'")
        elif fused_1d:          # all sub-steps in one kernel launch; fixed levels linear over the step
            fixed = self.fixed_level_nodes
            lv0 = lv1 = None
            if fixed is not None:
                lv0, lv1 = self.fixed_level_fn(t), self.fixed_level_fn(t + dt)
            net, b_in = n1.advance(arr, net, sub, n_sub, node_inflow_m3ps=self.node_inflow_m3ps,
                                   fixed_level_nodes=fixed, fixed_start_m=lv0, fixed_end_m=lv1,
                                   structures=self.structures, fused=True, structure_limit=self.structure_limit)
            if fixed is not None:
                self._add("network_boundary_in_m3", b_in)
        else:
            for k in range(n_sub):
                levels = None if self.fixed_level_fn is None else self.fixed_level_fn(t + (k + 1) * sub)
                net, d1 = n1.step(arr, net, sub, node_inflow_m3ps=self.node_inflow_m3ps,
                                  fixed_level_nodes=self.fixed_level_nodes, fixed_level_m=levels,
                                  structures=self.structures, structure_limit=self.structure_limit)
                if self.fixed_level_nodes is not None:
                    self._add("network_boundary_in_m3", d1["boundary_in_m3"])
        return net

    def stable_dt(self, surface: TriangularSurfaceState) -> float:
        """Global 2D step, or the LTS macro step (``lts_levels=2``; may re-level, host sync)."""
        if self._multirate:
            if self.lts_exchange_cfl is not None and getattr(self, "_last_net", None) is not None:
                self.lts.dt_cap_s = self.exchange_dt_cap(surface, self._last_net)
            return self.lts.stable_dt(surface)
        return stable_triangular_timestep_s(self.surface_topology, surface, cfl=self.cfl_2d)
