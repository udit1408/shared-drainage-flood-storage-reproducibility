"""Multi-level local time stepping (LTS) for the 2D triangular surface (ADR-0014).

Cells are binned into K time-step levels by their own CFL limit. Level 0 is the coarsest;
a level-l cell takes steps of ``dt * hb[l] / hb[0]`` within one macro step ``dt``, where the
"half-block" table ``hb`` is decreasing and each entry divides the previous one:

* ``levels=2, ratio=r``: hb = [r, 1] (two levels, ratio r);
* ``levels=K >= 3``: hb = [2^(K-1), ..., 2, 1] (dyadic classes; ``auto_levels`` chooses K).

Time integration is a multirate partitioned Runge-Kutta method in the sense of Constantinescu
and Sandu (2007, J. Sci. Comput. 33:239), built on the engine's Heun (SSP-RK2) stage. The macro
step has S = 2 hb[0] finest stages (S = hb[0] for first order). In stage s:

* an edge of (stencil) level e is evaluated iff (s - 1) % hb[e] == 0, with weight hb[e]: it stands
  for the hb[e] finest stages of its level's half step. The stencil level is the finest level
  among the cells whose values enter the edge flux (the two cells; second order also their edge
  neighbours, through the MUSCL gradients);
* a level-l cell (Heun step = B = 2 hb[l] stages) holds its step start through the first half
  and its Euler predictor through the second; it accumulates every evaluated edge flux, and at
  the end of the first half forms the predictor, at the end of the step the Heun final value.

Every edge evaluation is applied with the same weight to the two cells it joins, so mass is
conserved exactly (to round-off) at every level interface: coarse cells accumulate the interface
fluxes of all the finer stages. With one level the method is the global Heun step (the NumPy
reference reproduces ``step_triangular_surface`` bit for bit with ``compensated=False``).

The cost per macro step is sum over levels of (edges of the level) x (stages it is evaluated in),
so it scales as sum_k N_k / dt_k instead of N / dt_min. Stages that evaluate only finer levels run
on nested compact sub-meshes ("domains"); entering and leaving one costs a gather and a scatter.

Stability and accuracy
----------------------
* Each cell's step satisfies the CFL condition with the wave speed of the cell and its edge
  neighbours (an interface edge carries the finer side's waves): level l is allowed when
  dt_l <= dt_i^nbr / margin, with hysteresis margins (``LtsOptions``).
* Wetting fronts: a shallow cell that a front can reach within one step of its level is moved to
  the level of the water it is next to (``front_depth_m``).
* Guard (``guard``): every macro step is checked against the current limits (one fused pass, one
  host sync); a step that has become too long re-levels the cells and, if needed, is split.
* Positivity: donor limiting uses the depth a cell would have if its partial sum were applied now
  (``hav``), so the final update never draws more water than the cell holds.
* Compensated updates (``compensated``, default on): the final depth of every step is
  start + increment with a Kahan carry per cell (also used for the sources and, in the coupler,
  the bank exchange), so float32 rounding does not accumulate in deep cells.

Sources (rain, infiltration capacity, evaporation) are applied once per macro step over ``dt``,
as in ``step_triangular_surface``; coupled operators run once per macro step in
``CoupledChannelSurface``.

Provenance: the idea of a conservative fast/slow split of the 2D faces (no face duplicated,
friction once per macro step) follows the two-level split of the Navsari native runner,
``flood_Agent_parallel/Navsari/module_02/scripts/native_local_surface_step.py``
(``advance(compact_fast=True)``, read only). That runner splits faces with Strang splitting;
this module integrates by stages and accumulates the interface fluxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from floodastra.core import triangular_backend as tb

MAX_LEVELS = 8


@dataclass(frozen=True)
class LtsOptions:
    """Local time stepping settings (ADR-0014). ``levels=1`` is the global time step."""

    levels: int = 2
    ratio: int = 2                # two levels: steps of the fine level per coarse step
    auto_levels: bool = False     # choose the number of dyadic levels (1..max_levels) by cost
    auto_ratio: bool = False      # two levels: choose the ratio from ratio_choices by cost
    max_levels: int = 7
    ratio_choices: tuple[int, ...] = (2, 4, 8, 16, 32)
    relevel_every: int = 10       # re-level every N calls of ``stable_dt``
    slow_margin: float = 1.2      # level l allowed when dt_i^nbr >= slow_margin * dt_l (fresh plan)
    keep_margin: float = 1.05     # a cell keeps its level while dt_i^nbr >= keep_margin * dt_l
    fast_margin: float = 1.3      # a cell moves to a coarser level only when dt_i^nbr >= fast_margin * dt_l
    stage_overhead: float = 0.03  # cost model: a stage's fixed cost as a fraction of a full-mesh stage
    choose_every: int = 10        # auto: re-choose levels / ratio every N re-levels
    patch: bool = True            # run stages of the finer levels on nested compact domains
    patch_shrink: float = 0.6     # a nested domain is made only when it has < this share of its parent's edges
    guard: bool = True            # check every macro step against the current CFL limits (see step)
    guard_relevel_factor: float = 2.0  # guard re-levels when the step exceeds this x the limit, else splits
    compensated: bool = True      # compensated (Kahan) depth updates with a per-cell carry
    front_depth_m: float | None = 0.05  # wetting fronts: see module doc
    front_max_rings: int = 128          # bound on the front-arrival relaxation (unreached cells get its lower bound)
    track_substep_max: bool = True  # step_max_depth_m: max depth over the sub-steps of the step

    def __post_init__(self) -> None:
        if not 1 <= self.levels <= MAX_LEVELS:
            raise ValueError(f"lts levels must be between 1 and {MAX_LEVELS}")
        if self.ratio < 1 or int(self.ratio) != self.ratio:
            raise ValueError("lts ratio must be a positive integer")
        if not 1 <= self.max_levels <= MAX_LEVELS:
            raise ValueError(f"max_levels must be between 1 and {MAX_LEVELS}")
        if not (1.0 <= self.keep_margin <= self.slow_margin <= self.fast_margin):
            raise ValueError("lts margins must satisfy 1 <= keep_margin <= slow_margin <= fast_margin")
        if self.relevel_every < 1:
            raise ValueError("relevel_every must be >= 1")

    def table(self, levels: int | None = None, ratio: int | None = None) -> tuple[int, ...]:
        """Half-block table hb for ``levels`` (default: the option's)."""
        k = self.levels if levels is None else levels
        if k == 1:
            return (1,)
        if k == 2:
            return (int(self.ratio if ratio is None else ratio), 1)
        return tuple(2 ** (k - 1 - i) for i in range(k))


@dataclass(frozen=True)
class LtsPlan:
    """Level assignment on the backend (rebuilt at each re-level)."""

    hb: tuple[int, ...]           # half-block table (stages per half step, by level)
    clev: Any                     # uint8 level per cell
    elev: Any                     # uint8 stencil level per edge
    glev: Any                     # uint8 finest incident edge level per cell
    weights: dict = field(default_factory=dict, compare=False, hash=False)   # reference: stage -> edge weight
    n_cells: int = 0
    n_edges: int = 0
    cells_per_level: tuple[int, ...] = ()
    edges_per_level: tuple[int, ...] = ()

    @property
    def levels(self) -> int:
        return len(self.hb)

    @property
    def ratio(self) -> int:
        return int(self.hb[0])

    @property
    def n_fast(self) -> int:
        return int(sum(self.cells_per_level[1:]))

    @property
    def fast_fraction(self) -> float:
        return self.n_fast / max(self.n_cells, 1)

    @property
    def active_edge_fraction(self) -> float:
        return float(sum(self.edges_per_level[1:])) / max(self.n_edges, 1)

    @property
    def fast(self) -> Any:
        return self.clev > 0

    def stages(self, order2: bool) -> int:
        return (2 if order2 else 1) * int(self.hb[0])

    def coarsest_active(self, s: int) -> int:
        """Coarsest level evaluated in stage s (1-based)."""
        for e, h in enumerate(self.hb):
            if (s - 1) % h == 0:
                return e
        return len(self.hb) - 1

    def finishing_level(self, s: int, order2: bool) -> int:
        """Coarsest level whose step ends with stage s (len(hb) when none)."""
        for e, h in enumerate(self.hb):
            if s % ((2 if order2 else 1) * h) == 0:
                return e
        return len(self.hb)

    def modelled_work(self, order2: bool) -> float:
        """Edge evaluations per macro step / edges."""
        reps = 2 if order2 else 1
        return sum(n * reps * (self.hb[0] // h) for n, h in zip(self.edges_per_level, self.hb, strict=True)) / max(
            self.n_edges, 1)


def _host(x: Any) -> np.ndarray:
    return np.asarray(x.get() if hasattr(x, "get") else x)


def _scalar(x: Any) -> float:
    return float(_host(x))


def cell_neighbours(topology: Any) -> np.ndarray:
    """(n_cells, 3) host table of each cell's edge neighbours (the cell itself across boundary edges)."""
    left = _host(topology.edge_left_cell).astype(np.int64)
    right = _host(topology.edge_right_cell).astype(np.int64)
    n = int(_host(topology.cell_area_m2).shape[0])
    ce = _cell_edges_host(topology)
    cells = np.arange(n)[:, None]
    lft, rgt = left[ce], right[ce]
    other = np.where(lft == cells, rgt, lft)
    return np.where(other >= 0, other, cells).astype(np.int32)


def _cell_edges_host(topology: Any) -> np.ndarray:
    left = _host(topology.edge_left_cell).astype(np.int64)
    right = _host(topology.edge_right_cell).astype(np.int64)
    n = int(_host(topology.cell_area_m2).shape[0])
    if topology.cell_edges is not None:
        return _host(topology.cell_edges).astype(np.int64).reshape(n, 3)
    interior = np.flatnonzero(right >= 0)
    owner = np.concatenate([left, right[interior]])
    edge_of = np.concatenate([np.arange(left.shape[0]), interior])
    return edge_of[np.argsort(owner, kind="stable")].reshape(n, 3)


def _fused_module(xp: Any, state: Any, topology: Any) -> Any:
    """Fused LTS kernels for this backend, or None for the reference array path."""
    if topology.cell_edges is None:
        return None
    if xp.__name__ == "cupy":
        from floodastra.kernels import cuda_hll, cuda_surface

        if cuda_hll.enabled() and cuda_surface.supported(state, topology):
            return cuda_surface
    elif xp.__name__ == "mlx.core" and not getattr(xp, "__floodastra_cupy_shim__", False):
        from floodastra.kernels import metal_surface

        if metal_surface.enabled() and metal_surface.supported(state, topology):
            return metal_surface
    return None


def _scatter_into(xp: Any, a: Any, idx: Any, values: Any) -> Any:
    if xp.__name__ == "mlx.core":
        out = a * 1
        out[idx] = values
        return out
    out = a.copy()
    out[idx] = values
    return out


def _sum_diagnostics(diags: list) -> Any:
    """Diagnostics of consecutive macro steps: volumes add, the final volume is the last one's."""
    first = diags[0]
    keys = ("rainfall_input_m3", "infiltration_loss_m3", "evaporation_loss_m3", "boundary_net_flux_m3",
            "boundary_inflow_m3", "boundary_outflow_m3")
    sums = {k: sum((getattr(d, k) for d in diags[1:]), getattr(first, k)) for k in keys}
    probe = None
    if first.probe_edge_volume_m3 is not None:
        probe = sum((d.probe_edge_volume_m3 for d in diags[1:]), first.probe_edge_volume_m3)
    return tb.TriangularSurfaceDiagnostics(**sums, final_surface_volume_m3=diags[-1].final_surface_volume_m3,
                                           probe_edge_volume_m3=probe)


@dataclass
class _Domain:
    """The full mesh or a nested compact sub-mesh, with its plan arrays and cell constants.

    ``cells`` / ``edges``: indices into the PARENT domain (None for the full mesh); ``gcells`` /
    ``gedges``: indices into the full mesh (host). ``level``: the coarsest level whose stages run here.
    """

    topology: Any
    plan: LtsPlan
    sarea: Any
    act: Any
    manning: Any
    level: int = 0
    cells: Any = None
    edges: Any = None
    gedges_host: np.ndarray | None = None
    gcells_host: np.ndarray | None = None
    child: _Domain | None = None
    _probe_key: Any = None
    _probe_val: Any = None

    def forcing(self, forcing: Any) -> Any:
        if self.cells is None:
            return forcing
        from dataclasses import replace

        st = forcing.boundary_stage_m
        if st is not None and getattr(st, "ndim", 0) > 0 and int(st.shape[0]) > 1:
            xp = tb._xp_from_array(self.sarea)
            return replace(forcing, boundary_stage_m=xp.take(st, self.edges))
        return forcing

    def probe(self, probe_edges: Any) -> tuple[Any, Any] | None:
        """(domain edge ids of the probed global edges inside, their positions in ``probe_edges``)."""
        if self._probe_key is not probe_edges:
            xp = tb._xp_from_array(self.sarea)
            pe = _host(probe_edges).astype(np.int64)
            ge = self.gedges_host
            size = int(max(ge.max() if ge.size else 0, pe.max() if pe.size else 0)) + 1
            loc = np.full(size, -1, np.int64)
            loc[ge] = np.arange(ge.size)
            where = loc[pe]
            pos = np.flatnonzero(where >= 0)
            self._probe_key = probe_edges
            self._probe_val = None if pos.size == 0 else (xp.array(where[pos].astype(np.int32)),
                                                          xp.array(pos.astype(np.int32)))
        return self._probe_val


def _sub_domain(xp: Any, parent: _Domain, level: int, glev_h: np.ndarray, elev_h: np.ndarray,
                left_h: np.ndarray, right_h: np.ndarray, ce_h: np.ndarray, gcells_h: np.ndarray) -> _Domain | None:
    """Nested domain for the stages of levels >= ``level``: every cell with an incident edge of
    level >= level (``glev``), their edge neighbours (read only in these stages) and every edge of
    the former. Host arrays are the PARENT domain's. Returns None when it would not shrink enough."""
    from dataclasses import fields as dc_fields
    from dataclasses import replace

    topology = parent.topology
    n = glev_h.size
    grad = glev_h >= level
    interior = right_h >= 0
    safe_r = np.where(interior, right_h, left_h)
    e_sel = grad[left_h] | (interior & grad[safe_r])
    edges = np.flatnonzero(e_sel)
    in_dom = np.zeros(n, bool)
    in_dom[left_h[edges]] = True
    in_dom[right_h[edges][interior[edges]]] = True
    cells = np.flatnonzero(in_dom)
    remap = np.full(n, -1, np.int64)
    remap[cells] = np.arange(cells.size)
    eremap = np.full(left_h.size, -1, np.int64)
    eremap[edges] = np.arange(edges.size)
    pl = remap[left_h[edges]]
    pr = np.where(interior[edges], remap[safe_r[edges]], -1)
    ce = ce_h[cells]
    # a read-only neighbour cell's edges outside the domain: -1 (the gathers skip them; they were mapped to
    # edge 0 before, which put an unrelated jump into that cell's gradient)
    # (the parent's own -1 entries are kept as -1: eremap[-1] would read the parent's last edge)
    ce_safe = np.maximum(ce, 0)
    ce = np.where((ce >= 0) & (eremap[ce_safe] >= 0), eremap[ce_safe], -1).astype(np.int32)
    ci, ei = xp.array(cells.astype(np.int32)), xp.array(edges.astype(np.int32))
    cell_fields = ("bed_elevation_m", "cell_area_m2", "characteristic_length_m", "active_mask", "storage_porosity")
    edge_fields = ("edge_normal_x", "edge_normal_y", "edge_length_m", "boundary_code", "edge_open_fraction",
                   "edge_barrier_crest_m", "edge_left_dx_m", "edge_left_dy_m", "edge_right_dx_m", "edge_right_dy_m",
                   "edge_second_order")
    kw: dict[str, Any] = {}
    for f in dc_fields(topology):
        v = getattr(topology, f.name)
        if f.name in cell_fields and v is not None:
            kw[f.name] = xp.take(v, ci)
        elif f.name in edge_fields and v is not None:
            kw[f.name] = xp.take(v, ei)
    man = xp.take(parent.manning, ci)
    kw.update(manning_n=man, edge_left_cell=xp.array(pl.astype(np.int32)),
              edge_right_cell=xp.array(pr.astype(np.int32)), cell_edges=xp.array(ce))
    topo = replace(topology, **kw)
    pp = parent.plan
    plan = LtsPlan(hb=pp.hb, clev=xp.take(pp.clev, ci), elev=xp.take(pp.elev, ei), glev=xp.take(pp.glev, ci),
                   n_cells=int(cells.size), n_edges=int(edges.size), cells_per_level=pp.cells_per_level,
                   edges_per_level=pp.edges_per_level)
    sarea = tb.triangular_surface_storage_area_m2(topo)
    act = None if topo.active_mask is None else topo.active_mask > 0.5
    gedges = parent.gedges_host[edges] if parent.gedges_host is not None else edges
    dom = _Domain(topo, plan, sarea, act, man, level=level, cells=ci, edges=ei, gedges_host=gedges,
                  gcells_host=gcells_h[cells])
    dom._host = (glev_h[cells], elev_h[edges], pl, pr, ce.astype(np.int64), gcells_h[cells])  # type: ignore[attr-defined]
    return dom


class LocalTimeStepper:
    """Multi-level LTS driver for one surface topology (state-free apart from the plan and carry).

    ``stable_dt(state)`` returns the macro time step (and re-levels when due);
    ``step(state, forcing, dt)`` advances one macro step and returns
    ``(state, TriangularSurfaceDiagnostics)`` like ``step_triangular_surface``.
    """

    def __init__(self, topology: Any, options: LtsOptions | None = None, cfl: float = 0.45,
                 gravity_mps2: float = 9.80665, min_depth_m: float = 1.0e-5) -> None:
        self.topology = topology
        self.options = options or LtsOptions()
        self.cfl = cfl
        self.g = gravity_mps2               # stable_dt; step() uses the forcing's values
        self.md = min_depth_m
        self._cfl_g, self._cfl_md = gravity_mps2, min_depth_m
        self.xp = tb._xp_from_array(topology.cell_area_m2)
        xp = self.xp
        nb = cell_neighbours(topology)
        self._nb_host = nb
        self._nb = [xp.array(nb[:, k]) for k in range(3)]
        self._ce_host = _cell_edges_host(topology)
        self._ce = [xp.array(self._ce_host[:, k].astype(np.int32)) for k in range(3)]
        self._length = tb.triangular_hydraulic_characteristic_length_m(topology)
        self._sarea = tb.triangular_surface_storage_area_m2(topology)
        self._left = topology.edge_left_cell
        right = topology.edge_right_cell
        self._safe_right = xp.where(right >= 0, right, topology.edge_left_cell)
        self._act = None if topology.active_mask is None else topology.active_mask > 0.5
        manning = topology.manning_n
        if getattr(manning, "ndim", 0) == 0:
            manning = xp.full((topology.cell_count,), float(manning), dtype=xp.float32)
        self._manning = manning
        self.plan: LtsPlan | None = None
        self._root: _Domain | None = None
        o = self.options
        self._k = o.levels
        self._r = o.ratio
        self._calls = 0
        self.relevels = 0
        self.guard_relevels = 0
        self.guard_splits = 0
        self._nb_dev = None
        self._len_dev = None
        self.step_max_depth_m = None   # max depth over the last step, sub-steps included
        self.rho = None                # compensated-sum carry of h per cell; 0 at start
        self.history: list[dict[str, Any]] = []   # one entry per re-level (host values)
        bc = topology.boundary_code
        self._stage_edge = None
        self._stage_cells = None
        if getattr(topology, "has_stage_boundary", False):
            self._stage_edge = (bc == tb.BOUNDARY_DIRICHLET_STAGE) & (topology.edge_right_cell < 0)
            se = np.flatnonzero(_host(self._stage_edge))
            if se.size:
                # compact table: each stage-boundary cell with up to 3 stage edges (-1 = none)
                lc = _host(topology.edge_left_cell).astype(np.int64)[se]
                cells, inv = np.unique(lc, return_inverse=True)
                table = np.full((cells.size, 3), -1, np.int64)
                slot = np.zeros(cells.size, np.int64)
                for k, c in enumerate(inv):
                    table[c, slot[c]] = se[k]
                    slot[c] += 1
                self._stage_cells = (xp.array(cells.astype(np.int32)),
                                     [xp.array(np.maximum(table[:, j], 0).astype(np.int32)) for j in range(3)],
                                     [xp.array((table[:, j] >= 0).astype(np.float32)) for j in range(3)],
                                     xp.array(np.zeros(1, np.float32)))
        self._last_stage = None
        self.dt_cap_s: Any | None = None       # optional per-cell step cap (s) from coupled operators
        self._cap_floor: float | None = None
        self.dtf_min: float | None = None

    # ----------------------------------------------------------------------------- levels
    def _speed(self, state: Any) -> Any:
        """Wave speed |u| + sqrt(g h) per cell; a cell on a stage boundary also sees the ghost state
        of its stage edges (sqrt(g (stage - bed)) + |u|), the waves entering from the boundary."""
        xp = self.xp
        hs = xp.maximum(state.h_m, self._cfl_md)
        umag = xp.sqrt((state.hu_m2ps / hs) ** 2 + (state.hv_m2ps / hs) ** 2)
        sp = umag + xp.sqrt(self._cfl_g * hs)
        g = self._ghost_speed()
        if g is not None:
            cells, gc = g
            sp = _scatter_into(xp, sp, cells, xp.maximum(xp.take(sp, cells), xp.take(umag, cells) + gc))
        return sp

    def _ghost_speed(self) -> tuple[Any, Any] | None:
        """(stage-boundary cells, their largest ghost celerity sqrt(g (stage - bed)))."""
        stage = self._last_stage
        if stage is None or self._stage_cells is None:
            return None
        xp = self.xp
        cells, edges, valid, _ = self._stage_cells
        bed = xp.take(self.topology.bed_elevation_m, cells)
        gc = 0.0 * bed
        for e, v in zip(edges, valid, strict=True):
            st = xp.take(stage, e) if getattr(stage, "ndim", 0) > 0 and int(stage.shape[0]) > 1 else stage
            gc = xp.maximum(gc, v * xp.sqrt(self._cfl_g * xp.maximum(st - bed, self._cfl_md)))
        return cells, gc

    def _local_dt(self, state: Any) -> tuple[Any, Any, Any]:
        xp = self.xp
        speed = self._speed(state)
        own = self.cfl * self._length / xp.maximum(speed, 1.0e-12)
        own = xp.where(xp.isfinite(own), own, xp.inf)
        nb_speed = xp.maximum(xp.maximum(speed, xp.take(speed, self._nb[0])),
                              xp.maximum(xp.take(speed, self._nb[1]), xp.take(speed, self._nb[2])))
        nbr = self.cfl * self._length / xp.maximum(nb_speed, 1.0e-12)
        nbr = xp.where(xp.isfinite(nbr), nbr, xp.inf)
        cap = self.dt_cap_s
        if cap is not None:
            # coupled operators' own step limits (e.g. the bank exchange, ADR-0014 decision 8),
            # floored at the finest surface limit: they choose a cell's level, never the fine step
            floor = xp.min(own)
            self._cap_floor = _scalar(floor)
            cap = xp.maximum(cap, floor)
            own, nbr = xp.minimum(own, cap), xp.minimum(nbr, cap)
        return own, nbr, speed

    def _nbmax(self, a: Any) -> Any:
        xp = self.xp
        return xp.maximum(xp.maximum(a, xp.take(a, self._nb[0])), xp.maximum(xp.take(a, self._nb[1]),
                                                                              xp.take(a, self._nb[2])))

    def _assign(self, nbr: Any, dt_fine: float, hb: tuple[int, ...], margin: float) -> Any:
        """Coarsest admissible level per cell: level l needs dt_i^nbr >= margin * dt_fine * hb[l] / hb[-1]."""
        xp = self.xp
        k = len(hb)
        lvl = xp.full(nbr.shape, k - 1, dtype=xp.int32)
        for e in range(k - 2, -1, -1):
            ok = nbr >= margin * dt_fine * hb[e]
            lvl = xp.where(ok & (lvl == e + 1), e, lvl)
        return lvl

    def _front(self, lvl: Any, shallow: Any, speed: Any, dt_fine: float, hb: tuple[int, ...]) -> Any:
        """Wetting fronts. A front leaving water deeper than ``front_depth_m`` advances into shallow
        cells at most at the Ritter dry-bed front celerity |u| + 2 sqrt(g h) <= 2 x max(|u| + sqrt(g h)).
        Its earliest arrival time T_i at a shallow cell (path length through shallow cells, cell length
        per ring / celerity) must not fall inside the cell's own step: the cell's level is raised to the
        coarsest level l with margin x dt_l <= T_i. The relaxation runs for at most ``front_max_rings``
        rings; a cell it did not reach is given the lower bound T = rings x L_min / celerity."""
        xp = self.xp
        o = self.options
        L = self._length
        wet = ~shallow
        c = 2.0 * _scalar(xp.max(xp.where(wet, speed, 0.0 * speed)))
        if c <= 0.0 or len(hb) == 1:
            return lvl
        big = xp.full(L.shape, xp.inf, dtype=L.dtype)
        lmin = _scalar(xp.min(xp.where(shallow, L, big)))
        if not math.isfinite(lmin):
            return lvl
        horizon = c * o.slow_margin * dt_fine * hb[0]        # only arrivals within the coarsest step matter
        rings = int(min(o.front_max_rings, math.ceil(horizon / max(lmin, 1e-6)) + 1))
        dist = xp.where(wet, 0.0 * L, big)
        for _ in range(rings):
            near = xp.minimum(xp.minimum(xp.take(dist, self._nb[0]), xp.take(dist, self._nb[1])),
                              xp.take(dist, self._nb[2]))
            dist = xp.where(shallow, xp.minimum(dist, near + L), dist)
        dist = xp.minimum(dist, float(rings) * lmin)          # unreached: lower bound of the path length
        arrival = dist / c
        need = self._assign(arrival, dt_fine, hb, o.slow_margin)
        return xp.where(shallow, xp.maximum(lvl, need), lvl)

    def _cost(self, lvl: Any, hb: tuple[int, ...]) -> float:
        """Modelled cost per simulated second, in full-mesh stages per finest step (see ADR-0014)."""
        xp = self.xp
        order2 = self.topology.spatial_order == 2
        reps = 2 if order2 else 1
        k = len(hb)
        if k == 1:
            return reps * (1.0 + self.options.stage_overhead)
        stencil = self._nbmax(lvl) if order2 else lvl
        counts = _host(xp.stack([xp.mean((stencil == e).astype(xp.float32)) for e in range(k)]))
        work = sum(float(counts[e]) * reps * (hb[0] // hb[e]) for e in range(k))
        stages = reps * hb[0]
        return (work + self.options.stage_overhead * stages) / hb[0]

    def _choose(self, nbr: Any, dt_fine: float, shallow: Any, speed: Any) -> tuple[int, int, dict]:
        o = self.options
        costs: dict[str, float] = {}
        best = (math.inf, self._k, self._r)
        if o.auto_levels:
            candidates = [(k, o.ratio) for k in range(1, o.max_levels + 1)]
        else:
            candidates = [(2, r) for r in o.ratio_choices]
        for k, r in candidates:
            hb = o.table(k, r)
            lvl = self._assign(nbr, dt_fine, hb, o.slow_margin)
            if shallow is not None and k > 1:
                lvl = self._front(lvl, shallow, speed, dt_fine, hb)
            c = self._cost(lvl, hb)
            costs[f"{k}x{hb[0]}"] = c
            if c < best[0] - 1e-12:
                best = (c, k, r)
        return best[1], best[2], costs

    def _build_plan(self, lvl: Any, hb: tuple[int, ...]) -> LtsPlan:
        xp = self.xp
        topo = self.topology
        k = len(hb)
        order2 = topo.spatial_order == 2
        clev = lvl.astype(xp.int32)
        cm = self._nbmax(clev) if order2 else clev
        interior = topo.edge_right_cell >= 0
        elev = xp.maximum(xp.take(cm, self._left), xp.where(interior, xp.take(cm, self._safe_right), 0 * cm[0]))
        glev = xp.maximum(xp.maximum(xp.take(elev, self._ce[0]), xp.take(elev, self._ce[1])), xp.take(elev, self._ce[2]))
        cnt = _host(xp.stack([xp.sum((clev == e).astype(xp.int32)) for e in range(k)] +
                             [xp.sum((elev == e).astype(xp.int32)) for e in range(k)]))
        return LtsPlan(hb=hb, clev=clev.astype(xp.uint8), elev=elev.astype(xp.uint8), glev=glev.astype(xp.uint8),
                       n_cells=topo.cell_count, n_edges=topo.edge_count,
                       cells_per_level=tuple(int(x) for x in cnt[:k]), edges_per_level=tuple(int(x) for x in cnt[k:]))

    def relevel(self, state: Any) -> LtsPlan:
        """Assign levels from the current state (with hysteresis against the previous plan)."""
        xp = self.xp
        o = self.options
        own, nbr, speed = self._local_dt(state)
        dt_fine = _scalar(xp.min(own))
        shallow = None if o.front_depth_m is None else state.h_m < o.front_depth_m
        costs: dict = {}
        if (o.auto_levels or (o.auto_ratio and o.levels == 2)) and (self.plan is None or
                                                                     self.relevels % o.choose_every == 0):
            self._k, self._r, costs = self._choose(nbr, dt_fine, shallow, speed)
        hb = o.table(self._k, self._r)
        if len(hb) == 1 or hb[0] == 1:
            lvl = xp.zeros(nbr.shape, dtype=xp.int32)
            hb = (1,)
        else:
            prev = self.plan
            if prev is None or prev.hb != hb:
                lvl = self._assign(nbr, dt_fine, hb, o.slow_margin)
            else:
                # hysteresis: a cell refines when even the loose margin fails, and coarsens only as far
                # as the strict margin allows (levels: larger index = finer)
                loose = self._assign(nbr, dt_fine, hb, o.keep_margin)
                strict = self._assign(nbr, dt_fine, hb, o.fast_margin)
                fresh = self._assign(nbr, dt_fine, hb, o.slow_margin)
                old = prev.clev.astype(xp.int32)
                lvl = xp.where(old < loose, fresh, xp.where(old > strict, strict, old))
            if shallow is not None:
                lvl = self._front(lvl, shallow, speed, dt_fine, hb)
        self.plan = self._build_plan(lvl, hb)
        self._root = None
        self.relevels += 1
        p = self.plan
        self.history.append({"dt_fine_s": dt_fine, "hb": list(p.hb), "levels": p.levels,
                             "cells_per_level": list(p.cells_per_level), "fast_fraction": p.fast_fraction,
                             "work_per_macro": p.modelled_work(self.topology.spatial_order == 2),
                             **({"modelled_cost": costs} if costs else {})})
        return self.plan

    def _limit(self, state: Any) -> float:
        """Macro-step limit for the current plan: min over cells of dt_i x hb[0] / hb[level_i]
        (dt_i: own limit on the finest level, neighbour limit on the others)."""
        xp = self.xp
        plan = self.plan
        assert plan is not None
        fused = _fused_module(xp, state, self.topology)
        if fused is not None and hasattr(fused, "lts_limit_levels"):
            if self._nb_dev is None:
                self._nb_dev = xp.array(self._nb_host.reshape(-1))
                self._len_dev = self._length.astype(xp.float32)
            lim = fused.lts_limit_levels(state, self._len_dev, self._nb_dev, plan.clev, plan.hb, self.cfl, self._cfl_g,
                                         self._cfl_md)
            g = self._ghost_speed()
            if g is not None:              # stage-boundary cells: ghost celerity (few cells, array ops)
                cells, gc = g
                hs = xp.maximum(xp.take(state.h_m, cells), self._cfl_md)
                um = xp.sqrt((xp.take(state.hu_m2ps, cells) / hs) ** 2 + (xp.take(state.hv_m2ps, cells) / hs) ** 2)
                sc = xp.zeros(gc.shape, dtype=gc.dtype)
                lv = xp.take(plan.clev.astype(xp.int32), cells)
                for e in range(plan.levels):
                    sc = xp.where(lv == e, float(plan.hb[0]) / float(plan.hb[e]), sc)
                dtb = self.cfl * xp.take(self._length, cells) / xp.maximum(um + gc, 1e-12) * sc
                lim = xp.minimum(lim, xp.min(dtb))
            if self.dt_cap_s is not None:      # coupled step caps (as in _local_dt), floor from the last re-level
                cap = xp.maximum(self.dt_cap_s, self._cap_floor) if self._cap_floor is not None else self.dt_cap_s
                lvl = plan.clev.astype(xp.int32)
                scale = xp.zeros(cap.shape, dtype=cap.dtype)
                for e in range(plan.levels):
                    scale = xp.where(lvl == e, float(plan.hb[0]) / float(plan.hb[e]), scale)
                lim = xp.minimum(lim, xp.min(cap * scale))
            return float(_host(lim))
        own, nbr, _ = self._local_dt(state)
        k = plan.levels
        lv = plan.clev.astype(xp.int32)
        scale = xp.zeros(own.shape, dtype=own.dtype)
        for e in range(k):
            scale = xp.where(lv == e, float(plan.hb[0]) / float(plan.hb[e]), scale)
        dt = xp.where(lv == k - 1, own, nbr) * scale
        return _scalar(xp.min(dt))

    def stable_dt(self, state: Any) -> float:
        """Macro time step for ``state`` (host sync); re-levels every ``relevel_every`` calls,
        or sooner when a coarse level's limit binds."""
        due = self.plan is None or self._calls % self.options.relevel_every == 0
        self._calls += 1
        if due:
            self.relevel(state)
        dt = self._limit(state)
        plan = self.plan
        assert plan is not None
        if not due and plan.levels > 1:
            own, _, _ = self._local_dt(state)
            ideal = _scalar(self.xp.min(own)) * plan.hb[0]
            if dt < 0.95 * ideal:
                self.relevel(state)
                dt = self._limit(state)
        if not math.isfinite(dt):
            raise ValueError("No finite cells are available for timestep calculation.")
        return float(dt)

    def add_depth(self, h: Any, increment: Any) -> Any:
        """h + increment with the stepper's compensated carry (for coupled operators, e.g. the bank
        exchange); plain addition when ``compensated`` is off."""
        if not self.options.compensated:
            return h + increment
        if self.rho is None or int(self.rho.shape[0]) != int(h.shape[0]):
            self.rho = 0.0 * h
        out, self.rho = tb._compensated_depth_add(h, increment, self.rho, self.xp)
        return out

    # ----------------------------------------------------------------------------- domains
    def _domains(self) -> _Domain:
        plan = self.plan
        assert plan is not None
        if self._root is not None and self._root.plan is plan:
            return self._root
        xp = self.xp
        root = _Domain(self.topology, plan, self._sarea, self._act, self._manning, level=0,
                       gedges_host=np.arange(self.topology.edge_count), gcells_host=np.arange(self.topology.cell_count))
        self._root = root
        if not self.options.patch or plan.levels == 1:
            return root
        glev_h = _host(plan.glev).astype(np.int64)
        elev_h = _host(plan.elev).astype(np.int64)
        left_h = _host(self.topology.edge_left_cell).astype(np.int64)
        right_h = _host(self.topology.edge_right_cell).astype(np.int64)
        host = (glev_h, elev_h, left_h, right_h, self._ce_host, np.arange(glev_h.size))
        parent = root
        for lev in range(1, plan.levels):
            g, e, lh, rh, ce, gc = host
            if not (g >= lev).any():
                break
            if int((e >= lev).sum()) == 0:
                break
            sel = (g[lh] >= lev) | ((rh >= 0) & (g[np.where(rh >= 0, rh, lh)] >= lev))
            if int(sel.sum()) > self.options.patch_shrink * e.size:
                continue                                  # not worth a gather / scatter: stay in the parent
            dom = _sub_domain(xp, parent, lev, g, e, lh, rh, ce, gc)
            if dom is None:
                continue
            parent.child = dom
            parent = dom
            host = dom._host  # type: ignore[attr-defined]
        return root

    # ----------------------------------------------------------------------------- step
    def step(self, state: Any, forcing: Any, timestep_s: float, probe_edges: Any | None = None,
             exchange: Any | None = None, stage_span: tuple | None = None):
        """One macro step of ``timestep_s``.

        Guard (``LtsOptions.guard``, default on; one host sync): a driver usually holds its time
        step for several steps, but a cell close to its limit can wet or deepen within that time
        (a front entering coarse cells) and then exceed it. The step is checked against the
        current limits; when it is too long, the cells are re-levelled, and if it is still too
        long it is split into equal macro steps that respect the limit.
        """
        if timestep_s <= 0.0:
            raise ValueError("timestep_s must be positive.")
        self.dtf_min = None                   # finest sub-step actually used (after guard splits / re-levels)
        if forcing.boundary_stage_m is not None:
            self._last_stage = forcing.boundary_stage_m if stage_span is None else stage_span[1]
        if self.plan is None:
            self.relevel(state)
        if self.options.guard:
            lim = self._limit(state)
            # a step slightly too long is split (cheap); re-level only when the plan is far off
            if timestep_s > lim * self.options.guard_relevel_factor:
                self.relevel(state)
                lim = self._limit(state)
                self.guard_relevels += 1
            if timestep_s > lim * (1.0 + 1e-6):
                n = int(math.ceil(timestep_s / lim * (1.0 + 1e-6)))
                self.guard_splits += 1
                sub = timestep_s / n
                diags = []
                smax = None
                for _ in range(n):
                    span = None
                    if stage_span is not None:
                        a0, a1 = stage_span
                        k = len(diags)
                        span = (a0 + (a1 - a0) * (k / n), a0 + (a1 - a0) * ((k + 1) / n))
                    state, d = self._step_once(state, forcing, sub, probe_edges, exchange, span)
                    diags.append(d)
                    smax = self.step_max_depth_m if smax is None else self.xp.maximum(smax, self.step_max_depth_m)
                self.step_max_depth_m = smax
                return state, _sum_diagnostics(diags)
        return self._step_once(state, forcing, timestep_s, probe_edges, exchange, stage_span)

    def block_start_level(self, s: int, order2: bool) -> int:
        """Coarsest level whose step starts with stage s (len(hb) when none)."""
        plan = self.plan
        assert plan is not None
        for e, h in enumerate(plan.hb):
            if (s - 1) % ((2 if order2 else 1) * h) == 0:
                return e
        return plan.levels

    def _step_once(self, state: Any, forcing: Any, timestep_s: float, probe_edges: Any | None = None,
                   exchange: Any | None = None, stage_span: tuple | None = None):
        topo = self.topology
        if topo.has_stage_boundary and forcing.boundary_stage_m is None:
            raise ValueError("dirichlet_stage triangular boundary requires boundary_stage_m.")
        plan = self.plan
        assert plan is not None
        xp = self.xp
        self.g, self.md = forcing.gravity_mps2, forcing.min_depth_m
        fused = _fused_module(xp, state, topo)
        root = self._domains()
        order2 = topo.spatial_order == 2
        n_stages = plan.stages(order2)
        dtf = timestep_s / plan.hb[0]
        w_b = 0.5 if order2 else 1.0
        comp = self.options.compensated
        track = self.options.track_substep_max
        tot: dict[str, Any] = {"b_in": None, "b_out": None, "probe": None}
        if self.rho is None or int(self.rho.shape[0]) != int(state.h_m.shape[0]):
            self.rho = 0.0 * state.h_m
        z = 0.0 * state.h_m

        def add(key: str, v: Any) -> None:
            tot[key] = w_b * v if tot[key] is None else tot[key] + w_b * v

        pvs: list = []
        pzero = None if probe_edges is None else 0.0 * probe_edges.astype(xp.float32)

        reps = 2 if order2 else 1

        def stage_frac(s: int) -> list[float]:
            """Per level: middle of the level's own sub-step containing stage s, as a fraction of dt."""
            return [(((s - 1) // (reps * h)) + 0.5) * h / plan.hb[0] for h in plan.hb]

        def stage(d: _Domain, st: dict, s: int, finish: int, frc: Any, probe: Any, dst: Any = None) -> None:
            """One stage on domain d; ``finish`` > 0: zero-rate pass for levels d.level .. finish - 1."""
            rates = None
            if exchange is not None and not finish:
                lb = self.block_start_level(s, order2)
                if lb < plan.levels:      # coupled exchange at the start of each level's own step
                    exchange.apply(self, d, st, lb, dtf, ((s - 1) // reps) * dtf)
            if finish:
                if fused is not None:
                    ctx = fused.lts_context(d.topology, d.plan, d.manning)
                    rates = fused.lts_zero_rates(ctx, st["cur"])
                else:
                    zz = 0.0 * st["cur"].h_m
                    rates = (zz, zz, zz)
            elif fused is not None:
                ctx = fused.lts_context(d.topology, d.plan, d.manning)
                rates, bi, bo, pv = fused.lts_rates(ctx, st["cur"], st["hav"], d.topology, frc, dtf, s, probe,
                                                    dstage=dst, frac=None if dst is None else stage_frac(s))
            else:
                if dst is not None:          # stage at the middle of each edge level's own sub-step
                    from dataclasses import replace as _rp

                    fr = xp.array(np.asarray(stage_frac(s), np.float32))
                    lvl_e = d.plan.elev.astype(xp.int32)
                    frc = _rp(frc, boundary_stage_m=frc.boundary_stage_m + dst * xp.take(fr, lvl_e))
                out = tb._advance_triangular_swe(
                    st["cur"], d.topology, frc, dtf, xp, edge_weight=self._weights(d, s), avail_depth_m=st["hav"],
                    rates_only=True, **({} if probe is None else {"probe_edges": probe}))
                rates, bi, bo = out[:3], out[4], out[5]
                pv = None if probe is None else out[6]
            if not finish:
                add("b_in", bi)
                add("b_out", bo)
                if pv is not None:
                    pvs.append(pv if d.cells is None else _scatter_into(xp, pzero, d.probe(probe_edges)[1], pv))
            m = d.level
            if fused is not None:
                ctx = fused.lts_context(d.topology, d.plan, d.manning)
                st["cur"], st["ys"], st["acc"], st["hav"] = fused.lts_cell(
                    ctx, st["cur"], rates, st["ys"], st["acc"], s, m, finish, dtf, self.g, self.md, comp, order2)
            else:
                st["cur"], st["ys"], st["acc"], st["hav"] = self._cell_reference(
                    d, st["cur"], rates, st["ys"], st["acc"], s, m, finish, dtf)
            if track:
                lf = plan.finishing_level(s, order2)
                if lf < plan.levels:
                    lv = d.plan.clev
                    mask = (lv >= max(lf, m)) if not finish else (lv >= max(lf, m)) & (lv < finish)
                    st["max"] = xp.where(mask, xp.maximum(st["max"], st["cur"].h_m), st["max"])

        def run(d: _Domain, st: dict, s_a: int, s_b: int, frc: Any, probe: Any, dst: Any = None) -> None:
            """Stages s_a..s_b on domain d (all of them evaluate levels >= d.level only)."""
            s = s_a
            while s <= s_b:
                if plan.coarsest_active(s) <= d.level or d.child is None:
                    stage(d, st, s, 0, frc, probe, dst)
                    s += 1
                    continue
                child = d.child
                e = s
                while e + 1 <= s_b and plan.coarsest_active(e + 1) >= child.level:
                    e += 1
                if plan.coarsest_active(s) < child.level:
                    stage(d, st, s, 0, frc, probe, dst)
                    s += 1
                    continue
                c = child.cells

                def g(a, c=c):
                    return xp.take(a, c)

                cst = {"cur": tb.TriangularSurfaceState(g(st["cur"].h_m), g(st["cur"].hu_m2ps), g(st["cur"].hv_m2ps)),
                       "ys": tuple(g(a) for a in st["ys"]), "acc": tuple(g(a) for a in st["acc"]),
                       "hav": g(st["hav"]), "max": g(st["max"])}
                cprobe = None
                if probe_edges is not None:
                    cp_ = child.probe(probe_edges)
                    cprobe = None if cp_ is None else cp_[0]
                cdst = dst
                if dst is not None and getattr(dst, "ndim", 0) > 0 and int(dst.shape[0]) > 1:
                    cdst = xp.take(dst, child.edges)
                run(child, cst, s, e, child.forcing(frc), cprobe, cdst)

                def put(a, v, c=c):
                    return _scatter_into(xp, a, c, v)

                st["cur"] = tb.TriangularSurfaceState(put(st["cur"].h_m, cst["cur"].h_m),
                                                      put(st["cur"].hu_m2ps, cst["cur"].hu_m2ps),
                                                      put(st["cur"].hv_m2ps, cst["cur"].hv_m2ps))
                st["ys"] = tuple(put(a, v) for a, v in zip(st["ys"], cst["ys"], strict=True))
                st["acc"] = tuple(put(a, v) for a, v in zip(st["acc"], cst["acc"], strict=True))
                st["hav"] = put(st["hav"], cst["hav"])
                st["max"] = put(st["max"], cst["max"])
                stage(d, st, e, child.level, frc, probe, dst)   # levels d.level .. child.level - 1: events at stage e
                s = e + 1

        st = {"cur": state, "ys": (state.h_m, state.hu_m2ps, state.hv_m2ps), "acc": (z, z, z, z, self.rho),
              "hav": state.h_m, "max": z}
        frc0, dst0 = forcing, None
        if stage_span is not None and forcing.boundary_stage_m is not None:
            from dataclasses import replace as _rp

            a0, a1 = stage_span
            frc0 = _rp(forcing, boundary_stage_m=a0)
            dst0 = a1 - a0
        self.dtf_min = dtf if self.dtf_min is None else min(self.dtf_min, dtf)
        if exchange is not None and hasattr(exchange, "begin"):
            exchange.begin(timestep_s, dtf)
        run(root, st, 1, n_stages, frc0, probe_edges, dst0)
        for v in pvs:
            add("probe", v)
        self.rho = st["acc"][4]
        out = self._finish(st["cur"], forcing, timestep_s, tot["b_in"], tot["b_out"], tot["probe"])
        self.step_max_depth_m = xp.maximum(st["max"], out[0].h_m) if track else out[0].h_m
        return out

    def _weights(self, d: _Domain, s: int) -> Any:
        """Reference path: per-edge weight of stage s (hb[e] where evaluated, else 0)."""
        key = (id(d), (s - 1) % d.plan.hb[0] if d.plan.hb[0] > 0 else 0)
        hit = d.plan.weights.get(key)
        if hit is not None:
            return hit
        xp = self.xp
        el = d.plan.elev.astype(xp.int32)
        w = xp.zeros(el.shape, dtype=xp.float32)
        for e, h in enumerate(d.plan.hb):
            if (s - 1) % h == 0:
                w = xp.where(el == e, float(h), w)
        d.plan.weights[key] = w
        return w

    def _friction(self, d: _Domain, hn: Any, qx: Any, qy: Any, dt: Any) -> tuple[Any, Any]:
        xp = self.xp
        hs = xp.maximum(hn, self.md)
        speed = xp.sqrt((qx / hs) ** 2 + (qy / hs) ** 2)
        damping = 1.0 + dt * self.g * d.manning ** 2 * speed / hs ** (4.0 / 3.0)
        wet = hn > self.md
        return xp.where(wet, qx / damping, 0.0), xp.where(wet, qy / damping, 0.0)

    def _cell_reference(self, d: _Domain, cur: Any, rates: Any, ys: Any, acc: Any, s: int, m: int, finish: int,
                        dtf: float):
        """Reference (array) cell update of one stage; same arithmetic as the fused kernels
        (``kernels.metal_surface._LTS_CELL_BODY``)."""
        xp = self.xp
        dh, dhu, dhv = rates
        sa = d.sarea
        h, hu, hv = cur.h_m, cur.hu_m2ps, cur.hv_m2ps
        act = d.act if d.act is not None else (h == h)
        comp = self.options.compensated
        order2 = self.topology.spatial_order == 2
        hbs = d.plan.hb
        lvl = d.plan.clev.astype(xp.int32)
        hbl = xp.zeros(h.shape, dtype=xp.int32)
        for e, hv_ in enumerate(hbs):
            hbl = xp.where(lvl == e, hv_, hbl)
        B = hbl * (2 if order2 else 1)
        p = ((s - 1) % B) + 1
        ah0, ahu0, ahv0, k0, rh = acc
        ysh, ysx, ysy = ys
        a0, a1, a2 = ah0 + dh, ahu0 + dhu, ahv0 + dhv
        owned = ((lvl >= m) & (lvl < finish)) if finish else (lvl >= m)
        pred = (2 * p == B) if order2 else (p < 0)
        fin = p == B
        event = owned & (pred | fin)
        dtl = dtf * hbl.astype(h.dtype)
        from_ys = pred | (not order2)
        bh, bx, by = xp.where(from_ys, ysh, h), xp.where(from_ys, ysx, hu), xp.where(from_ys, ysy, hv)
        he = bh + dtf * a0 / sa
        hn = xp.where(act, xp.maximum(he, 0.0), 0.0)
        qx = xp.where(act, bx + dtf * a1 / sa, 0.0)
        qy = xp.where(act, by + dtf * a2 / sa, 0.0)
        ux, uy = self._friction(d, hn, qx, qy, dtl)
        ho, huo, hvo = hn, ux, uy
        inc = (0.5 * dtf * (k0 + a0) / sa) if order2 else (dtf * a0 / sa)
        if order2:
            huo_f, hvo_f = 0.5 * (ysx + huo), 0.5 * (ysy + hvo)
        else:
            huo_f, hvo_f = huo, hvo
        corr = inc - rh
        upd = ysh + corr
        ro_k = (upd - ysh) - corr
        neg = upd < 0.0
        upd, ro_k = xp.where(neg, 0.0, upd), xp.where(neg, 0.0, ro_k)
        use_k = act & (he >= 0.0) if comp else (act & False)
        plain = 0.5 * (ysh + ho) if order2 else ho
        ho_f = xp.where(use_k, upd, plain)
        ro_f = xp.where(act, xp.where(use_k, ro_k, rh), 0.0)
        is_fin = event & fin
        is_pred = event & pred
        h_out = xp.where(is_fin, ho_f, xp.where(is_pred, ho, h))
        hu_out = xp.where(is_fin, huo_f, xp.where(is_pred, huo, hu))
        hv_out = xp.where(is_fin, hvo_f, xp.where(is_pred, hvo, hv))
        ko = xp.where(is_pred, a0, k0)
        ro = xp.where(is_fin, ro_f, rh)
        zero = 0.0 * h
        ah, ahu, ahv = xp.where(event, zero, a0), xp.where(event, zero, a1), xp.where(event, zero, a2)
        ys_out = (xp.where(is_fin, h_out, ysh), xp.where(is_fin, hu_out, ysx), xp.where(is_fin, hv_out, ysy))
        hav = xp.where(event, h_out, xp.maximum(h + dtf * a0 / sa, 0.0))
        return (tb.TriangularSurfaceState(h_m=h_out, hu_m2ps=hu_out, hv_m2ps=hv_out), ys_out, (ah, ahu, ahv, ko, ro),
                hav)

    def _finish(self, cur: Any, forcing: Any, dt: float, b_in: Any, b_out: Any, probe: Any):
        xp = self.xp
        topo = self.topology
        h, hu, hv = cur.h_m, cur.hu_m2ps, cur.hv_m2ps
        fused_sources = tb._fused_sources_module(xp, cur, topo)
        if self.options.compensated:
            h, hu, hv, rain, infil, evap, self.rho = tb._apply_sources(
                h=h, hu=hu, hv=hv, topology=topo, forcing=forcing, timestep_s=dt, xp=xp, depth_roundoff_m=self.rho)
            final = xp.sum(h * self._sarea)
        elif fused_sources is not None:
            h, hu, hv, rain, infil, evap, final = fused_sources.apply_sources(h, hu, hv, topo, forcing, dt,
                                                                              inplace=True)
        else:
            h, hu, hv, rain, infil, evap = tb._apply_sources(h=h, hu=hu, hv=hv, topology=topo, forcing=forcing,
                                                             timestep_s=dt, xp=xp)
            final = xp.sum(h * self._sarea)
        diag = tb.TriangularSurfaceDiagnostics(
            rainfall_input_m3=rain, infiltration_loss_m3=infil, evaporation_loss_m3=evap,
            boundary_net_flux_m3=b_in - b_out, boundary_inflow_m3=b_in, boundary_outflow_m3=b_out,
            final_surface_volume_m3=final, probe_edge_volume_m3=probe)
        return tb.TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv), diag
