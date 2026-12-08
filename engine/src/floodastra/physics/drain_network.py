"""Urban storm-drain network (pipes and open drains) coupled to the 2D surface.

A node-storage link-flow network (ADR-0010). Water is stored at nodes (manholes, junctions;
plan area ``node_storage_area_m2``); links carry flow between nodes and store nothing.
Each sub-step of length dt, in this order:

1. **Inlet exchange** between each inlet's surface cell and its node. With surface head
   H_s = z_b + h, node head H_n and dH = H_s - H_n:

   - capture (dH > 0): Q = min(C_o A_o sqrt(2 g dH),  C_w P h sqrt(2 g h))
     (orifice by head, weir by surface depth h);
   - backflow (dH < 0): Q = -C_o A_o sqrt(2 g |dH|) (orifice), water leaves the node.

   The volume |Q dt| is limited by the level-equalisation volume
   |dH| a_s a_n / (a_s + a_n) (a_s, a_n: the inlet's share of the cell storage area and of
   the node storage area), then by the donor's volume (cell water for capture, node water
   for backflow; requests sharing a donor are scaled together).
2. **Link flow**, local inertial momentum with semi-implicit friction and minor loss
   (``core.pipe_kernels.saint_venant_link_flow_update``):

       Q <- (Q + g A dt (H_1 - H_2) / L) / (1 + dt (g n^2 |Q| / (R^(4/3) A) + K |Q| / (2 L A)))

   H_i = max(node head, link end invert). A and R are evaluated at the mean of the two end
   depths: circular (code 1) with a Preissmann slot above the crown (pressurised flow),
   open rectangular (code 2) capped at the bank height, closed rectangular (code 3) with a
   slot. Flow out of a dry link end is set to zero, |Q| is optionally capped by
   ``link_capacity_m3ps``, and the transfers Q dt are limited by the donor node volume.
3. **Outfalls** are fixed-head nodes: head = max(tailwater, node invert); a missing (NaN)
   tailwater is a free outfall (head at the invert). Their storage is unbounded, so their
   transfers are not volume-limited. The net volume a link delivers to an outfall node is
   the outfall discharge (negative = inflow from the receiver). With a flap gate (default)
   flow from the outfall into the network is set to zero.
4. **Surcharge return**: node volume above the rim, node_storage_area x (rim - invert), is
   returned to the node's surface cell (``node_cell``; nodes with ``node_cell < 0`` keep it).

Every exchange is applied with equal and opposite volumes, so surface + node storage +
outfall volume is conserved to round-off. Plain ``xp`` operations (NumPy, CuPy, MLX); on
MLX and CuPy with float32 state the sub-steps run as fused kernels
(``kernels/drain_kernels.py``, ADR-0012) and ``_core`` is their reference twin
(``DrainNetworkSpec(fused_kernels=False)`` forces the reference).
The stable sub-step is set from the node-link gravity-wave frequency (Gershgorin bound,
full-bore link areas); it depends on geometry only and is computed once.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from floodastra.core.network_kernels import (
    limit_link_transfers_by_available_volume,
    limit_node_exchange_by_available_volume,
)
from floodastra.core.pipe_kernels import (
    circular_conduit_hydraulic_radius_m,
    preissmann_slot_area_m2,
    rectangular_closed_area_m2,
    rectangular_closed_hydraulic_radius_m,
    saint_venant_link_flow_update,
)

GRAVITY = 9.80665
CIRCULAR, OPEN_RECT, CLOSED_RECT = 1, 2, 3
_BIG_VOLUME = 1.0e20                  # finite in float32 after division by 1e-12

_SPEC_ARRAY_KEYS = (
    "node_invert_m", "node_rim_m", "node_storage_area_m2", "node_cell", "node_is_outfall",
    "link_from", "link_to", "link_length_m", "link_manning_n", "link_geometry_code",
    "link_diameter_m", "link_rect_width_m", "link_rect_height_m", "link_invert_m",
    "link_from_invert_m", "link_to_invert_m", "link_capacity_m3ps", "link_minor_loss",
)


@dataclass
class DrainNetworkSpec:
    """Drain network tables (host arrays). Node and link indices are 0-based.

    Nodes: ``node_invert_m``, ``node_rim_m`` (ground / rim; surcharge above it returns to
    ``node_cell``), ``node_storage_area_m2``, ``node_cell`` (surface cell, -1 = none) and
    ``node_is_outfall``.

    Links: ``link_from``, ``link_to``, ``link_length_m``, ``link_manning_n`` and
    ``link_geometry_code`` (1 circular pressurised, 2 open rectangular, 3 closed
    rectangular) with ``link_diameter_m`` (code 1) or ``link_rect_width_m`` and
    ``link_rect_height_m`` (codes 2, 3). End inverts: ``link_from_invert_m`` /
    ``link_to_invert_m``, else ``link_invert_m`` for both ends, else the node inverts.
    Optional ``link_capacity_m3ps`` (cap on |Q|) and ``link_minor_loss`` (K).

    Inlets: ``inlet_node`` (default: every non-outfall node) and ``inlet_cell`` (default:
    ``node_cell`` of the inlet node). Inlet parameters are scalars or one value per inlet.
    Inlets at outfall nodes or with a negative cell are dropped.

    Outfalls: ``outfall_head_m`` is a dict {node: head}, one value per outfall node (in
    node order) or one value per node; NaN or missing = free outfall. ``outfall_head_fn``
    (t_s -> one value per outfall node) overrides it in time. ``outfall_flap_gate``
    (bool or one per outfall node) blocks flow from the outfall into the network.

    Storage: ``link_storage_to_nodes`` adds half of each link's plan area (length x
    diameter or width) to both end nodes; ``min_node_storage_area_m2`` floors node areas.
    """

    node_invert_m: Any
    node_rim_m: Any
    node_storage_area_m2: Any
    node_cell: Any
    link_from: Any
    link_to: Any
    link_length_m: Any
    link_manning_n: Any
    link_geometry_code: Any
    node_is_outfall: Any = None
    link_diameter_m: Any = None
    link_rect_width_m: Any = None
    link_rect_height_m: Any = None
    link_invert_m: Any = None
    link_from_invert_m: Any = None
    link_to_invert_m: Any = None
    link_capacity_m3ps: Any = None
    link_minor_loss: Any = None
    inlet_node: Any = None
    inlet_cell: Any = None
    inlet_orifice_area_m2: Any = 0.15
    inlet_orifice_coefficient: Any = 0.62
    inlet_weir_perimeter_m: Any = None          # None: perimeter of a circle of the orifice area
    inlet_weir_coefficient: Any = 0.45
    outfall_head_m: Any = None
    outfall_head_fn: Callable[[float], Any] | None = None
    outfall_flap_gate: Any = True
    initial_node_depth_m: Any = 0.0
    link_storage_to_nodes: bool = False
    min_node_storage_area_m2: float = 0.0
    pressurized_wave_speed_mps: float = 30.0
    min_flow_depth_m: float = 1.0e-4
    cfl: float = 0.5
    max_substeps: int | None = None
    compile_mlx: bool = True                    # MLX: one mx.compile of the sub-step (reference path)
    fused_kernels: bool = True                  # MLX / CuPy float32: fused sub-step kernels (ADR-0012)

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, Any], inlet_mask: Any = None, **kwargs: Any) -> DrainNetworkSpec:
        """Build from a mapping with the field names (e.g. an ``np.load`` of an .npz).

        Unknown keys (ids, coordinates, families) are ignored. ``inlet_mask`` (one bool per
        node) selects the nodes that carry an inlet at their ``node_cell``.
        """
        names = set(getattr(arrays, "files", None) or arrays.keys())
        fields = {k: np.asarray(arrays[k]) for k in _SPEC_ARRAY_KEYS if k in names}
        if inlet_mask is not None:
            fields["inlet_node"] = np.flatnonzero(np.asarray(inlet_mask, dtype=bool))
        fields.update(kwargs)
        return cls(**fields)

    @property
    def node_count(self) -> int:
        return int(np.asarray(self.node_invert_m).shape[0])

    @property
    def link_count(self) -> int:
        return int(np.asarray(self.link_from).shape[0])


def _per(value: Any, n: int, name: str, dtype: Any = np.float64) -> np.ndarray:
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return np.full(n, arr, dtype=dtype)
    if arr.shape != (n,):
        raise ValueError(f"{name}: expected a scalar or {n} values, got shape {arr.shape}")
    return arr.copy()


@dataclass
class _HostNetwork:
    """Validated host arrays derived from a spec."""

    node_invert: np.ndarray
    node_rim: np.ndarray
    node_area: np.ndarray
    node_cell: np.ndarray
    is_outfall: np.ndarray
    outfall_nodes: np.ndarray
    outfall_head: np.ndarray
    flap_gate: np.ndarray
    link_from: np.ndarray
    link_to: np.ndarray
    length: np.ndarray
    manning: np.ndarray
    code: np.ndarray
    diameter: np.ndarray
    width: np.ndarray
    height: np.ndarray
    z_from: np.ndarray
    z_to: np.ndarray
    capacity: np.ndarray | None
    minor_loss: np.ndarray | None
    full_area: np.ndarray
    inlet_node: np.ndarray
    inlet_cell: np.ndarray
    inlet_area: np.ndarray
    inlet_cd: np.ndarray
    inlet_perimeter: np.ndarray
    inlet_cw: np.ndarray
    initial_volume: np.ndarray


def _prepare(spec: DrainNetworkSpec, n_cells: int) -> _HostNetwork:
    n, m = spec.node_count, spec.link_count
    inv = _per(spec.node_invert_m, n, "node_invert_m")
    rim = _per(spec.node_rim_m, n, "node_rim_m")
    if np.any(rim < inv):
        raise ValueError("node_rim_m must not be below node_invert_m")
    cell = _per(spec.node_cell, n, "node_cell", np.int64)
    if np.any(cell >= n_cells):
        raise ValueError("node_cell contains a cell index outside the surface mesh")
    is_out = (np.zeros(n, bool) if spec.node_is_outfall is None
              else _per(spec.node_is_outfall, n, "node_is_outfall", bool))
    lf = _per(spec.link_from, m, "link_from", np.int64)
    lt = _per(spec.link_to, m, "link_to", np.int64)
    if m and (lf.min() < 0 or lt.min() < 0 or lf.max() >= n or lt.max() >= n):
        raise ValueError("link_from / link_to contain an invalid node index")
    length = _per(spec.link_length_m, m, "link_length_m")
    if np.any(length <= 0.0):
        raise ValueError("link lengths must be positive")
    manning = _per(spec.link_manning_n, m, "link_manning_n")
    code = _per(spec.link_geometry_code, m, "link_geometry_code", np.int64)
    if not np.all(np.isin(code, (CIRCULAR, OPEN_RECT, CLOSED_RECT))):
        raise ValueError("link_geometry_code must be 1 (circular), 2 (open rectangular) or 3 (closed rectangular)")
    diameter = np.ones(m) if spec.link_diameter_m is None else _per(spec.link_diameter_m, m, "link_diameter_m")
    width = np.ones(m) if spec.link_rect_width_m is None else _per(spec.link_rect_width_m, m, "link_rect_width_m")
    height = np.ones(m) if spec.link_rect_height_m is None else _per(spec.link_rect_height_m, m, "link_rect_height_m")
    circ = code == CIRCULAR
    if spec.link_diameter_m is None and np.any(circ):
        raise ValueError("circular links need link_diameter_m")
    if (spec.link_rect_width_m is None or spec.link_rect_height_m is None) and np.any(~circ):
        raise ValueError("rectangular links need link_rect_width_m and link_rect_height_m")
    if np.any(np.where(circ, diameter, np.minimum(width, height)) <= 0.0):
        raise ValueError("link dimensions must be positive")
    common = None if spec.link_invert_m is None else _per(spec.link_invert_m, m, "link_invert_m")
    z_from = (_per(spec.link_from_invert_m, m, "link_from_invert_m") if spec.link_from_invert_m is not None
              else common if common is not None else inv[lf])
    z_to = (_per(spec.link_to_invert_m, m, "link_to_invert_m") if spec.link_to_invert_m is not None
            else common if common is not None else inv[lt])
    capacity = None if spec.link_capacity_m3ps is None else _per(spec.link_capacity_m3ps, m, "link_capacity_m3ps")
    minor = None if spec.link_minor_loss is None else _per(spec.link_minor_loss, m, "link_minor_loss")
    full_area = np.where(circ, 0.25 * math.pi * diameter ** 2, width * height)

    area = _per(spec.node_storage_area_m2, n, "node_storage_area_m2")
    if spec.link_storage_to_nodes and m:
        plan = 0.5 * length * np.where(circ, diameter, width)
        area = area + np.bincount(lf, plan, n) + np.bincount(lt, plan, n)
    area = np.maximum(area, spec.min_node_storage_area_m2)
    if np.any(area[~is_out] <= 0.0):
        raise ValueError("node storage areas must be positive (or set min_node_storage_area_m2)")
    area = np.where(is_out, 1.0, area)

    outfall_nodes = np.flatnonzero(is_out)
    k = outfall_nodes.size
    head = np.full(k, np.nan)
    if isinstance(spec.outfall_head_m, Mapping):
        pos = {int(node): i for i, node in enumerate(outfall_nodes)}
        for node, value in spec.outfall_head_m.items():
            if int(node) not in pos:
                raise ValueError(f"outfall_head_m: node {node} is not an outfall node")
            head[pos[int(node)]] = float(value)
    elif spec.outfall_head_m is not None:
        given = np.asarray(spec.outfall_head_m, dtype=np.float64)
        head = (np.full(k, float(given)) if given.ndim == 0 else given[outfall_nodes] if given.shape == (n,)
                else _per(given, k, "outfall_head_m"))
    flap = _per(spec.outfall_flap_gate, k, "outfall_flap_gate", bool)

    if spec.inlet_node is None:
        inlet_node = np.flatnonzero(~is_out)
    else:
        inlet_node = np.asarray(spec.inlet_node, dtype=np.int64).ravel()
    n_in_given = inlet_node.size
    inlet_cell = (cell[inlet_node] if spec.inlet_cell is None
                  else _per(spec.inlet_cell, n_in_given, "inlet_cell", np.int64))
    keep = (inlet_cell >= 0) & ~is_out[inlet_node]
    if np.any(inlet_cell >= n_cells):
        raise ValueError("inlet_cell contains a cell index outside the surface mesh")

    def inlet_param(value: Any, name: str) -> np.ndarray:
        return _per(value, n_in_given, name)[keep]

    inlet_area = inlet_param(spec.inlet_orifice_area_m2, "inlet_orifice_area_m2")
    perimeter = (np.sqrt(4.0 * math.pi * inlet_area) if spec.inlet_weir_perimeter_m is None
                 else inlet_param(spec.inlet_weir_perimeter_m, "inlet_weir_perimeter_m"))
    depth0 = _per(spec.initial_node_depth_m, n, "initial_node_depth_m")
    initial_volume = np.where(is_out, 0.0, area * np.clip(depth0, 0.0, None))
    return _HostNetwork(
        node_invert=inv, node_rim=rim, node_area=area, node_cell=cell, is_outfall=is_out,
        outfall_nodes=outfall_nodes, outfall_head=head, flap_gate=flap,
        link_from=lf, link_to=lt, length=length, manning=manning, code=code, diameter=diameter,
        width=width, height=height, z_from=z_from, z_to=z_to, capacity=capacity, minor_loss=minor,
        full_area=full_area, inlet_node=inlet_node[keep], inlet_cell=inlet_cell[keep],
        inlet_area=inlet_area, inlet_cd=inlet_param(spec.inlet_orifice_coefficient, "inlet_orifice_coefficient"),
        inlet_perimeter=perimeter, inlet_cw=inlet_param(spec.inlet_weir_coefficient, "inlet_weir_coefficient"),
        initial_volume=initial_volume)


class DrainNetwork:
    """Runtime drain network on one backend; holds the node / link state.

    State: ``node_volume_m3`` (outfall nodes hold 0) and ``link_flow_m3ps``. Cumulative
    per-element outputs: ``node_overflow_m3`` (surcharge returned at each node's rim) and
    ``outfall_volume_m3`` (one per outfall node, in node order).
    """

    def __init__(self, spec: DrainNetworkSpec, surface_storage_area_m2: Any, bed_elevation_m: Any, xp: Any):
        self.spec, self.xp = spec, xp
        self._as = surface_storage_area_m2
        self._bed = bed_elevation_m
        self.dtype = surface_storage_area_m2.dtype
        self.n_cells = int(surface_storage_area_m2.shape[0])
        host = _prepare(spec, self.n_cells)
        self.host = host
        self.n_nodes, self.n_links = spec.node_count, spec.link_count
        self.n_inlets = int(host.inlet_node.size)
        self._is_numpy = xp is np

        def f(a: np.ndarray) -> Any:
            return xp.array(np.asarray(a, dtype=np.float32 if self.dtype != np.float64 else np.float64))

        def i(a: np.ndarray) -> Any:
            return xp.array(np.asarray(a, dtype=np.int64 if self._is_numpy else np.int32))

        n = self.n_nodes
        self._inv, self._rim, self._area = f(host.node_invert), f(host.node_rim), f(host.node_area)
        self._capacity = f(host.node_area * (host.node_rim - host.node_invert))
        self._is_out = xp.array(host.is_outfall)
        self._not_out = xp.array(~host.is_outfall)
        self._out_nodes = i(host.outfall_nodes)
        self._has_outfalls = host.outfall_nodes.size > 0
        ret_valid = (host.node_cell >= 0) & ~host.is_outfall
        self._ret_valid = xp.array(ret_valid)
        # cells touched by the network (inlet cells and surcharge cells), updated by index
        touched = np.unique(np.concatenate([host.inlet_cell, host.node_cell[ret_valid]]))
        self.n_touched = int(touched.size)
        self._cells = i(touched)
        self._ip = i(np.searchsorted(touched, host.inlet_cell))
        rp = np.zeros(n, np.int64)
        rp[ret_valid] = np.searchsorted(touched, host.node_cell[ret_valid])
        self._rp = i(rp)
        self._as_t = xp.take(surface_storage_area_m2, self._cells)
        self._bed_in = xp.take(bed_elevation_m, self._ic_host_to_dev(host.inlet_cell))
        self._avail_pad = f(np.where(host.is_outfall, _BIG_VOLUME, 0.0))
        # links
        self._lf, self._lt = i(host.link_from), i(host.link_to)
        self._len, self._n = f(host.length), f(host.manning)
        self._zf, self._zt = f(host.z_from), f(host.z_to)
        self._code = i(host.code)
        self._circ = xp.array(host.code == CIRCULAR)
        self._open = xp.array(host.code == OPEN_RECT)
        self._diam, self._w, self._ht = f(host.diameter), f(host.width), f(host.height)
        self._qcap = None if host.capacity is None else f(host.capacity)
        self._minor = f(np.zeros(self.n_links) if host.minor_loss is None else host.minor_loss)
        to_out = host.is_outfall[host.link_to] if self.n_links else np.zeros(0, bool)
        from_out = host.is_outfall[host.link_from] if self.n_links else np.zeros(0, bool)
        gate = np.zeros(n, bool)
        gate[host.outfall_nodes] = host.flap_gate
        self._block_neg = xp.array(to_out & gate[host.link_to])      # no flow outfall -> network
        self._block_pos = xp.array(from_out & gate[host.link_from])
        # inlets
        self._in = i(host.inlet_node)
        self._cd_ao = f(host.inlet_cd * host.inlet_area)
        self._cw_p = f(host.inlet_cw * host.inlet_perimeter)
        per_node = np.bincount(host.inlet_node, minlength=n).astype(np.float64)
        self._an_share = f(host.node_area[host.inlet_node] / np.maximum(per_node[host.inlet_node], 1.0))
        per_cell = np.bincount(host.inlet_cell, minlength=self.n_cells).astype(np.float64)
        self._a_share = f(_to_host(xp.take(surface_storage_area_m2, self._ic_host_to_dev(host.inlet_cell)))
                          / np.maximum(per_cell[host.inlet_cell], 1.0))
        # outfall heads (fixed part)
        self._out_head_host = host.outfall_head
        self._set_outfall_head(host.outfall_head)
        # state and cumulative outputs
        self.node_volume_m3 = f(host.initial_volume)
        self.link_flow_m3ps = xp.zeros((self.n_links,), dtype=self._len.dtype)
        self.node_overflow_m3 = xp.zeros((n,), dtype=self._len.dtype)
        self.outfall_volume_m3 = xp.zeros((host.outfall_nodes.size,), dtype=self._len.dtype)
        self.initial_storage_m3 = float(host.initial_volume.sum())
        self._dt_stable: float | None = None
        self._compiled = xp.__name__ == "mlx.core" and spec.compile_mlx
        self._core_fn = xp.compile(self._core) if self._compiled else self._core
        self._fused = None
        from floodastra.kernels import drain_kernels

        if (spec.fused_kernels and drain_kernels.enabled(xp) and self.n_inlets and self.n_links and self.n_touched
                and self.dtype == xp.float32 and self._bed_in.dtype == xp.float32):
            self._fused = drain_kernels.FusedDrainStepper(self)

    @property
    def fused(self) -> bool:
        """True when the sub-steps run as fused kernels (ADR-0012)."""
        return self._fused is not None

    # ------------------------------------------------------------------ helpers
    def _ic_host_to_dev(self, idx: np.ndarray) -> Any:
        return self.xp.array(np.asarray(idx, dtype=np.int64 if self._is_numpy else np.int32))

    def _scale_cells(self, x: Any, scale_t: Any) -> Any:
        """x with the touched cells multiplied by ``scale_t``."""
        if self.xp.__name__ == "mlx.core":
            return x.at[self._cells].multiply(scale_t)
        out = x.copy()
        out[self._cells] = out[self._cells] * scale_t
        return out

    def _update_cells(self, x: Any, new_t: Any, old_t: Any) -> Any:
        """x with the touched cells replaced by ``new_t`` (other cells unchanged bit for bit)."""
        xp = self.xp
        if xp.__name__ == "mlx.core":
            return x.at[self._cells].add(new_t - old_t)     # exact where new == old
        out = x.copy()
        out[self._cells] = new_t
        return out

    def _scatter(self, idx: Any, values: Any, size: int) -> Any:
        xp = self.xp
        if self._is_numpy:
            return np.bincount(idx, weights=values, minlength=size).astype(values.dtype, copy=False)
        out = xp.zeros((size,), dtype=values.dtype)
        if xp.__name__ == "cupy":
            xp.add.at(out, idx, values)
            return out
        return out.at[idx].add(values)

    def _set_outfall_head(self, head: Any) -> None:
        host = self.host
        head = np.asarray(head, dtype=np.float64)
        inv_out = host.node_invert[host.outfall_nodes]
        eff = np.where(np.isfinite(head), np.maximum(head, inv_out), inv_out)
        full = host.node_invert.copy()
        full[host.outfall_nodes] = eff
        self._fixed_head = self.xp.array(full.astype(np.float32 if self.dtype != np.float64 else np.float64))

    def node_head(self, volume: Any = None, fixed_head: Any = None) -> Any:
        """Node heads (m); outfall nodes carry their fixed head."""
        xp = self.xp
        volume = self.node_volume_m3 if volume is None else volume
        free = self._inv + xp.maximum(volume, 0.0) / self._area
        if not self._has_outfalls:
            return free
        return xp.where(self._is_out, self._fixed_head if fixed_head is None else fixed_head, free)

    def storage_m3(self) -> Any:
        """Total water stored at nodes (device scalar)."""
        return self.xp.sum(self.node_volume_m3)

    def _link_geometry(self, d: Any) -> tuple[Any, Any]:
        xp = self.xp
        wave = self.spec.pressurized_wave_speed_mps
        a_circ = preissmann_slot_area_m2(d, self._diam, pressurized_wave_speed_mps=wave)
        r_circ = circular_conduit_hydraulic_radius_m(d, self._diam)
        d_open = xp.minimum(d, self._ht)
        a_open = self._w * d_open
        r_open = a_open / xp.maximum(self._w + 2.0 * d_open, 1.0e-12)
        a_closed = rectangular_closed_area_m2(d, self._w, self._ht, wave)
        r_closed = rectangular_closed_hydraulic_radius_m(d, self._w, self._ht)
        area = xp.where(self._circ, a_circ, xp.where(self._open, a_open, a_closed))
        radius = xp.where(self._circ, r_circ, xp.where(self._open, r_open, r_closed))
        return area, radius

    def stable_dt(self) -> float:
        """Stable sub-step (s): cfl x 2 / omega_max; host only, from fixed geometry.

        omega_max^2 <= max over nodes of 2 g sum_links(A_full / L) / A_node: the Gershgorin
        bound of the node-link gravity oscillation, which is the explicit part of the update
        (links hold no storage, so this is the only wave in the model). Full-bore link areas
        make it independent of the state. Friction is implicit and advection is not
        modelled, so neither enters the limit.
        """
        host = self.host
        if self.n_links == 0:
            return math.inf
        k = host.full_area / host.length
        k_node = np.bincount(host.link_from, k, self.n_nodes) + np.bincount(host.link_to, k, self.n_nodes)
        omega2 = np.where(host.is_outfall, 0.0, 2.0 * GRAVITY * k_node / host.node_area)
        return self.spec.cfl * 2.0 / math.sqrt(max(float(omega2.max()), 1.0e-30))

    def substeps(self, dt: float) -> int:
        """Sub-steps for a coupler step of ``dt`` (the stable sub-step is computed once)."""
        if self._dt_stable is None:
            self._dt_stable = self.stable_dt()
        n = 1 if not math.isfinite(self._dt_stable) else max(1, math.ceil(dt / self._dt_stable))
        return n if self.spec.max_substeps is None else min(n, int(self.spec.max_substeps))

    # ------------------------------------------------------------------ step
    def step(self, h: Any, hu: Any, hv: Any, t: float, dt: float) -> tuple[Any, Any, Any, dict[str, Any]]:
        """One sub-step of length ``dt``. Returns h, hu, hv and device-scalar volumes
        ``capture_m3`` (surface -> drains), ``return_m3`` (drains -> surface: inlet
        backflow + rim surcharge) and ``outfall_m3`` (net out at outfalls)."""
        if self._use_fused(h):
            return self.advance(h, hu, hv, t, dt, 1)
        if self.spec.outfall_head_fn is not None:
            self._set_outfall_head(_to_host(self.spec.outfall_head_fn(t)))
        dt_arg = self.xp.array(dt, dtype=self._len.dtype) if self._compiled else dt
        (h, hu, hv, self.node_volume_m3, self.link_flow_m3ps, self.node_overflow_m3, self.outfall_volume_m3,
         capture, ret, outfall) = self._core_fn(
            h, hu, hv, self.node_volume_m3, self.link_flow_m3ps, self.node_overflow_m3, self.outfall_volume_m3,
            self._fixed_head, dt_arg)
        return h, hu, hv, {"capture_m3": capture, "return_m3": ret, "outfall_m3": outfall}

    def _use_fused(self, h: Any) -> bool:
        return self._fused is not None and getattr(h, "dtype", None) == self.xp.float32

    def advance(self, h: Any, hu: Any, hv: Any, t: float, dt: float, n_sub: int
                ) -> tuple[Any, Any, Any, dict[str, Any]]:
        """``n_sub`` sub-steps of length ``dt`` from time ``t``; volumes are summed over them.

        With the fused kernels the surface is carried on the touched cells and written back
        once. Otherwise this is ``n_sub`` calls of ``step``.
        """
        if not self._use_fused(h):
            total: dict[str, Any] = {}
            for k in range(n_sub):
                h, hu, hv, dv = self.step(h, hu, hv, t + k * dt, dt)
                total = dv if not total else {key: total[key] + dv[key] for key in total}
            return h, hu, hv, total
        fn = self.spec.outfall_head_fn
        head_fn = None if fn is None else (lambda tt: self._set_outfall_head(_to_host(fn(tt))))
        return self._fused.advance(h, hu, hv, t, dt, n_sub, head_fn)

    def _core(self, h: Any, hu: Any, hv: Any, vol_n: Any, link_q: Any, overflow: Any, out_vol: Any,
              fixed_head: Any, dt: Any) -> tuple[Any, ...]:
        """Pure sub-step (no attribute writes), so MLX can compile it."""
        xp = self.xp
        g2 = 2.0 * GRAVITY
        zero = xp.sum(vol_n) * 0.0
        capture, ret = zero, zero

        # 1. inlet exchange (volumes only; applied to the surface with the surcharge below)
        n_t = self.n_touched
        h_t = xp.take(h, self._cells) if n_t else None
        dv_t = None
        if self.n_inlets:
            head = self.node_head(vol_n, fixed_head)
            h_c = xp.take(h_t, self._ip)
            dh = self._bed_in + h_c - xp.take(head, self._in)
            q_or = self._cd_ao * xp.sqrt(g2 * xp.abs(dh))
            hw = xp.maximum(h_c, 0.0)
            q_weir = self._cw_p * hw * xp.sqrt(g2 * hw)
            q = xp.where(dh > 0.0, xp.minimum(q_or, q_weir), -q_or)
            cap = xp.abs(dh) * self._a_share * self._an_share / (self._a_share + self._an_share)
            v = xp.clip(q * dt, -cap, cap)
            want_in = xp.maximum(v, 0.0)
            by_cell = self._scatter(self._ip, want_in, n_t)
            avail_c = hw * xp.take(self._as_t, self._ip)
            got_in = want_in * xp.minimum(1.0, avail_c / xp.maximum(xp.take(by_cell, self._ip), 1.0e-30))
            got_out = limit_node_exchange_by_available_volume(xp.maximum(-v, 0.0), self._in, vol_n)
            v = got_in - got_out
            dv_t = self._scatter(self._ip, v, n_t)
            vol_n = vol_n + self._scatter(self._in, v, self.n_nodes)
            capture = xp.sum(got_in)
            ret = xp.sum(got_out)

        # 2. links and 3. outfalls
        outfall = zero
        if self.n_links:
            head = self.node_head(vol_n, fixed_head)
            hf, ht = xp.take(head, self._lf), xp.take(head, self._lt)
            df, dto = xp.maximum(hf - self._zf, 0.0), xp.maximum(ht - self._zt, 0.0)
            d = 0.5 * (df + dto)
            area, radius = self._link_geometry(d)
            q = saint_venant_link_flow_update(
                link_q, xp.maximum(hf, self._zf), xp.maximum(ht, self._zt), self._len,
                area, radius, self._n, dt, gravity_mps2=GRAVITY, minor_loss_coefficient=self._minor,
                flow_capacity_m3ps=self._qcap)
            dry = (d <= self.spec.min_flow_depth_m) | ((q > 0.0) & (df <= 0.0)) | ((q < 0.0) & (dto <= 0.0))
            dry = dry | ((q < 0.0) & self._block_neg) | ((q > 0.0) & self._block_pos)
            q = xp.where(dry, 0.0, q)
            avail = xp.maximum(vol_n, 0.0) + self._avail_pad if self._has_outfalls else xp.maximum(vol_n, 0.0)
            transfer = limit_link_transfers_by_available_volume(q * dt, self._lf, self._lt, avail)
            if self._is_numpy:                       # the limiter's sign array is float64 on NumPy
                transfer = transfer.astype(self._len.dtype, copy=False)
            idx = xp.concatenate([self._lf, self._lt])
            delta = self._scatter(idx, xp.concatenate([-transfer, transfer]), self.n_nodes)
            vol_n = vol_n + delta
            if self._has_outfalls:
                out_by = xp.take(delta, self._out_nodes)
                out_vol = out_vol + out_by
                outfall = xp.sum(out_by)
                vol_n = xp.where(self._is_out, 0.0, vol_n)
            vol_n = xp.maximum(vol_n, 0.0)
            link_q = transfer / dt

        # 4. surcharge above the rim returns to the node's cell
        excess = xp.where(self._ret_valid, xp.maximum(vol_n - self._capacity, 0.0), 0.0)
        vol_n = vol_n - excess
        overflow = overflow + excess
        if n_t:
            h1 = h_t if dv_t is None else xp.maximum(h_t - dv_t / self._as_t, 0.0)
            h2 = h1 + self._scatter(self._rp, excess, n_t) / self._as_t
            if dv_t is not None:                     # capture keeps the velocity (hu, hv scaled)
                scale = xp.where(h1 < h_t, h1 / xp.maximum(h_t, 1.0e-30), 1.0)
                hu, hv = self._scale_cells(hu, scale), self._scale_cells(hv, scale)
            h = self._update_cells(h, h2, h_t)
        return h, hu, hv, vol_n, link_q, overflow, out_vol, capture, ret + xp.sum(excess), outfall

    def device_arrays(self) -> tuple[Any, ...]:
        return (self.node_volume_m3, self.link_flow_m3ps, self.node_overflow_m3, self.outfall_volume_m3)


def _to_host(x: Any) -> np.ndarray:
    if hasattr(x, "get"):
        return np.asarray(x.get(), dtype=np.float64)
    return np.asarray(x, dtype=np.float64)
