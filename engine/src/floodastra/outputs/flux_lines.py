"""Control sections: volume across 2D flux lines and 1D-2D exchange by group (output only).

A flux line is a set of mesh edges with a sign per edge. The sign is +1 where the edge
normal (left cell -> right cell) points from the line's "from" side to its "to" side and
-1 otherwise. Each step the line accumulates

    net   = sum_e sign_e * V_e
    gross_pos = sum_e max(sign_e * V_e, 0)      (from -> to)
    gross_neg = sum_e max(-sign_e * V_e, 0)     (to -> from)

where V_e is the volume the surface step moved across edge e
(``TriangularSurfaceDiagnostics.probe_edge_volume_m3``): the donor-limited transfer that
the cells received, Heun-averaged for order 2. ``net = gross_pos - gross_neg``. Gross
volumes are summed per edge and per step, so flow that crosses back and forth is counted
in both.

An exchange group is a set of bank-coupling pairs (indices into ``BankCoupling`` arrays).
It accumulates the pair volumes of ``CoupledChannelSurface.exchange_volumes`` (positive =
1D -> 2D): net, gross_pos (1D -> 2D) and gross_neg (2D -> 1D), per pair and per step.
Groups may overlap; over a partition of all pairs the nets sum to ledger
``exchange_1d_to_2d_m3``.

Nothing here feeds back into the simulated state. The device keeps running sums per probed
edge and per coupling pair (compensated summation; float32 on MLX, float64 on NumPy and
CuPy). Lines and groups are formed from them on the host when results are read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

KEYS = ("net_m3", "gross_pos_m3", "gross_neg_m3")


@dataclass(frozen=True)
class FluxLine:
    """A named control section on the 2D mesh: edge ids and a sign (+1 / -1) per edge."""

    name: str
    edges: np.ndarray
    sign: np.ndarray

    def __post_init__(self) -> None:
        edges = np.asarray(self.edges, dtype=np.int64).ravel()
        sign = np.asarray(self.sign, dtype=np.float64).ravel()
        if edges.shape != sign.shape:
            raise ValueError("edges and sign must have the same length.")
        if not np.all(np.isin(sign, (-1.0, 1.0))):
            raise ValueError("sign values must be +1 or -1.")
        if np.unique(edges).size != edges.size:
            raise ValueError(f"flux line {self.name!r} lists an edge more than once.")
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "sign", sign)

    @classmethod
    def from_edges(cls, name: str, topology: Any, edges: Sequence[int], sign: Sequence[float] | float = 1.0):
        """Edges given directly; ``sign`` +1 means positive along the stored edge normal."""
        edges = np.asarray(edges, dtype=np.int64).ravel()
        n_e = int(np.asarray(topology.edge_left_cell).shape[0])
        if edges.size and (edges.min() < 0 or edges.max() >= n_e):
            raise ValueError("edge ids outside the topology.")
        return cls(name, edges, np.broadcast_to(np.asarray(sign, dtype=np.float64), edges.shape).copy())

    @classmethod
    def from_cells(cls, name: str, topology: Any, from_cells: Any, to_cells: Any | None = None):
        """All interior edges between a "from" cell set and a "to" cell set (default: every
        other cell), positive from -> to. ``from_cells``/``to_cells`` are index arrays or
        boolean masks over cells. With the default, the line is the whole interior boundary of
        the "from" set, so ``net`` is the net 2D outflow of that set to the rest of the mesh."""
        left = np.asarray(topology.edge_left_cell, dtype=np.int64)
        right = np.asarray(topology.edge_right_cell, dtype=np.int64)
        n_c = int(np.asarray(topology.cell_area_m2).shape[0])
        src = _cell_mask(from_cells, n_c)
        dst = ~src if to_cells is None else _cell_mask(to_cells, n_c)
        if np.any(src & dst):
            raise ValueError("from_cells and to_cells overlap.")
        interior = right >= 0
        r = np.where(interior, right, 0)
        forward = interior & src[left] & dst[r]
        backward = interior & dst[left] & src[r]
        edges = np.flatnonzero(forward | backward)
        return cls(name, edges, np.where(forward[edges], 1.0, -1.0))

    @classmethod
    def from_polyline(cls, name: str, topology: Any, cell_centroids_xy: Any, polyline_xy: Any):
        """Interior edges whose centroid-to-centroid segment crosses the polyline.

        Positive = flow from the left of the polyline to its right, walking from its first
        vertex to its last. An edge whose dual segment crosses the polyline an even number of
        times (net zero) is dropped. For the edges to form a complete cut, the polyline
        should run from domain boundary to domain boundary (or be closed)."""
        left = np.asarray(topology.edge_left_cell, dtype=np.int64)
        right = np.asarray(topology.edge_right_cell, dtype=np.int64)
        c = np.asarray(cell_centroids_xy, dtype=np.float64)
        poly = np.asarray(polyline_xy, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 2:
            raise ValueError("polyline_xy must have shape (n >= 2, 2).")
        interior = np.flatnonzero(right >= 0)
        p = c[left[interior]]
        d = c[right[interior]] - p
        crossings = np.zeros(interior.size)
        n_seg = poly.shape[0] - 1
        for k in range(n_seg):
            a, s = poly[k], poly[k + 1] - poly[k]
            denom = d[:, 0] * s[1] - d[:, 1] * s[0]          # cross(d, s)
            ap = a - p
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (ap[:, 0] * s[1] - ap[:, 1] * s[0]) / denom   # along the dual segment
                t = (ap[:, 0] * d[:, 1] - ap[:, 1] * d[:, 0]) / denom   # along the polyline
            t_hi = t <= 1.0 if k == n_seg - 1 else t < 1.0       # half-open: shared vertices once
            hit = (denom != 0.0) & (u >= 0.0) & (u <= 1.0) & (t >= 0.0) & t_hi
            # dual direction d crosses s from the polyline's left to its right when cross(s, d) < 0
            crossings += np.where(hit, np.where(denom > 0.0, 1.0, -1.0), 0.0)
        keep = crossings != 0.0
        return cls(name, interior[keep], np.sign(crossings[keep]))


def _cell_mask(cells: Any, n_c: int) -> np.ndarray:
    cells = np.asarray(cells)
    if cells.dtype == bool:
        if cells.shape != (n_c,):
            raise ValueError("cell masks must have one value per cell.")
        return cells.copy()
    mask = np.zeros(n_c, dtype=bool)
    mask[cells.astype(np.int64).ravel()] = True
    return mask


def cell_centroids(nodes_xy: Any, triangles: Any) -> np.ndarray:
    """Triangle centroids (host), for ``FluxLine.from_polyline``."""
    return np.asarray(nodes_xy, dtype=np.float64)[np.asarray(triangles, dtype=np.int64)].mean(axis=1)


def exchange_groups_from_nodes(coupling: Any, node_groups: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Map named sets of 1D node ids (e.g. one set per reach) to bank-coupling pair indices."""
    node = np.asarray(coupling.node, dtype=np.int64)
    return {name: np.flatnonzero(np.isin(node, np.asarray(nodes, dtype=np.int64)))
            for name, nodes in node_groups.items()}


@dataclass(frozen=True)
class ControlSections:
    """Output-only accounting passed to ``CoupledChannelSurface(control_sections=...)``.

    ``lines``: 2D flux lines. ``exchange_groups``: {name: bank-coupling pair indices}.
    ``snapshot_interval_s``: if set, the cumulative totals are copied to the host each time
    the clock passes a multiple of it (one device sync per snapshot).
    """

    lines: Sequence[FluxLine] = ()
    exchange_groups: Mapping[str, Any] = field(default_factory=dict)
    snapshot_interval_s: float | None = None

    def __post_init__(self) -> None:
        names = [line.name for line in self.lines]
        if len(set(names)) != len(names):
            raise ValueError("flux line names must be unique.")
        if self.snapshot_interval_s is not None and not self.snapshot_interval_s > 0.0:
            raise ValueError("snapshot_interval_s must be positive.")


def _kahan_step(total: Any, carry: Any, value: Any) -> tuple[Any, Any]:
    y = value - carry
    t = total + y
    return t, (t - total) - y


def _accumulate(xp: Any, n_t, n_c, p_t, p_c, m_t, m_c, v):
    """Compensated running sums of v, max(v, 0) and max(-v, 0), element by element."""
    v = v.astype(n_t.dtype)
    n_t, n_c = _kahan_step(n_t, n_c, v)
    p_t, p_c = _kahan_step(p_t, p_c, xp.maximum(v, 0.0))
    m_t, m_c = _kahan_step(m_t, m_c, xp.maximum(-v, 0.0))
    return n_t, n_c, p_t, p_c, m_t, m_c


class _EntrySums:
    """Per-entry (edge or coupling pair) running sums: net, positive part, negative part.

    Kept per entry, so a step costs one fused element-wise update; the reduction to lines
    or groups happens on the host when results are read."""

    def __init__(self, xp: Any, n: int) -> None:
        self.xp = xp
        dtype = xp.float32 if xp.__name__ == "mlx.core" else xp.float64
        self.arrays = tuple(xp.zeros((n,), dtype=dtype) for _ in range(6))
        if xp.__name__ == "mlx.core":
            import mlx.core as mx

            self._update = mx.compile(lambda *a: _accumulate(mx, *a))
        else:
            self._update = lambda *a: _accumulate(xp, *a)

    def add(self, value: Any) -> None:
        self.arrays = self._update(*self.arrays, value)

    def host(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(net, pos, neg) per entry, float64 on the host (total + carry correction)."""
        a = [_to_host(x) for x in self.arrays]
        return a[0] - a[1], a[2] - a[3], a[4] - a[5]


def _to_host(x: Any) -> np.ndarray:
    return np.asarray(x.get() if hasattr(x, "get") else x, dtype=np.float64)


class ControlSectionAccounting:
    """Device-side accumulator for ``ControlSections`` (any surface driver).

    Use ``probe_edges`` as ``step_triangular_surface(..., probe_edges=acc.probe_edges)`` and
    pass ``diag.probe_edge_volume_m3`` to ``add_line_volumes``; pass per-pair exchange
    volumes to ``add_exchange_volumes``.
    """

    def __init__(self, sections: ControlSections, xp: Any, n_edges: int, n_pairs: int = 0) -> None:
        self.sections, self.xp = sections, xp
        self.line_names = [line.name for line in sections.lines]
        self.group_names = list(sections.exchange_groups)
        self.probe_edges = None
        if sections.lines:
            edges = np.concatenate([line.edges for line in sections.lines])
            if edges.size == 0:
                raise ValueError("flux lines have no edges.")
            if edges.min() < 0 or edges.max() >= n_edges:
                raise ValueError("flux line edge ids outside the topology.")
            self._line_of = np.concatenate([np.full(line.edges.size, i) for i, line in enumerate(sections.lines)])
            self._sign = np.concatenate([line.sign for line in sections.lines])
            self.probe_edges = xp.array(edges.astype(np.int32))
            self._edge_sums = _EntrySums(xp, edges.size)
        self._groups: list[np.ndarray] = []
        if self.group_names:
            for name in self.group_names:
                idx = np.asarray(sections.exchange_groups[name], dtype=np.int64).ravel()
                if idx.size and (idx.min() < 0 or idx.max() >= n_pairs):
                    raise ValueError(f"exchange group {name!r}: pair index outside the coupling.")
                if np.unique(idx).size != idx.size:
                    raise ValueError(f"exchange group {name!r} repeats a pair.")
                self._groups.append(idx)
            self._pair_sums = _EntrySums(xp, n_pairs)
        self.snapshots_t_s: list[float] = []
        self._snap_lines: list[np.ndarray] = []
        self._snap_groups: list[np.ndarray] = []
        self._next_snapshot = sections.snapshot_interval_s

    def add_line_volumes(self, probe_edge_volume_m3: Any) -> None:
        if self.probe_edges is not None:
            self._edge_sums.add(probe_edge_volume_m3)

    def add_exchange_volumes(self, pair_volume_m3: Any) -> None:
        if self._groups:
            self._pair_sums.add(pair_volume_m3)

    def device_arrays(self) -> tuple[Any, ...]:
        """Accumulator arrays (for evaluating lazy MLX graphs with the state)."""
        out: tuple[Any, ...] = ()
        if self.probe_edges is not None:
            out += self._edge_sums.arrays
        if self._groups:
            out += self._pair_sums.arrays
        return out

    @staticmethod
    def _as_dict(names: list[str], flat: np.ndarray) -> dict[str, dict[str, float]]:
        return {name: {k: float(flat[i, j]) for j, k in enumerate(KEYS)} for i, name in enumerate(names)}

    def _host_lines(self) -> np.ndarray:
        """(n_lines, 3): net, gross_pos (from -> to), gross_neg (to -> from)."""
        out = np.zeros((len(self.line_names), 3))
        if self.probe_edges is None:
            return out
        net, pos, neg = self._edge_sums.host()
        forward = self._sign > 0.0
        np.add.at(out[:, 0], self._line_of, self._sign * net)
        np.add.at(out[:, 1], self._line_of, np.where(forward, pos, neg))
        np.add.at(out[:, 2], self._line_of, np.where(forward, neg, pos))
        return out

    def _host_groups(self) -> np.ndarray:
        """(n_groups, 3): net, gross_pos (1D -> 2D), gross_neg (2D -> 1D)."""
        out = np.zeros((len(self.group_names), 3))
        if not self._groups:
            return out
        sums = self._pair_sums.host()
        for g, idx in enumerate(self._groups):
            out[g] = [float(np.sum(a[idx])) for a in sums]
        return out

    def line_volumes(self) -> dict[str, dict[str, float]]:
        """{line: {"net_m3", "gross_pos_m3", "gross_neg_m3"}} since the start (host sync)."""
        return self._as_dict(self.line_names, self._host_lines())

    def exchange_group_volumes(self) -> dict[str, dict[str, float]]:
        """{group: {"net_m3", "gross_pos_m3", "gross_neg_m3"}}, positive = 1D -> 2D (host sync)."""
        return self._as_dict(self.group_names, self._host_groups())

    def snapshot(self, t_s: float) -> None:
        """Store the current cumulative totals at time ``t_s`` (host sync)."""
        self.snapshots_t_s.append(float(t_s))
        self._snap_lines.append(self._host_lines())
        self._snap_groups.append(self._host_groups())

    def maybe_snapshot(self, t_end_s: float) -> None:
        """Snapshot at the end of a step that reached the next multiple of the interval.
        The time stamp is the step end ``t_end_s`` (the step is not split)."""
        if self._next_snapshot is None or t_end_s < self._next_snapshot * (1.0 - 1e-12):
            return
        self.snapshot(t_end_s)
        interval = self.sections.snapshot_interval_s
        while self._next_snapshot <= t_end_s * (1.0 + 1e-12):
            self._next_snapshot += interval

    def series(self) -> dict[str, Any]:
        """Snapshots as host arrays: {"t_s": (n,), "lines": {name: {key: (n,)}},
        "exchange_groups": {name: {key: (n,)}}} (cumulative volumes, m3)."""
        def table(names, rows):
            arr = np.array(rows, dtype=np.float64).reshape(len(rows), len(names), 3)
            return {name: {k: arr[:, i, j].copy() for j, k in enumerate(KEYS)} for i, name in enumerate(names)}

        return {"t_s": np.array(self.snapshots_t_s), "lines": table(self.line_names, self._snap_lines),
                "exchange_groups": table(self.group_names, self._snap_groups)}
