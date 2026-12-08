"""Volumetric sources: inflow hydrographs on boundary edges and point sources.

Sources enter the surface as a per-cell plan depth rate (m/s), combined with rainfall,
so they use the solver's existing source path (porosity-aware, mass-accounted). The
volume added per step is reported exactly by the builder for the mass ledger.

Inflow momentum is not injected (source-term inflow); this is adequate where inflow
cells are large relative to the river width, and is the documented v1 behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from floodastra.core.triangular_backend import TriangularSurfaceForcing, TriangularSurfaceTopology
from floodastra.forcing.boundaries import StageBoundary, stage_edge_array
from floodastra.forcing.timeseries import TimeSeries


@dataclass(frozen=True)
class InflowBoundary:
    """Discharge Q(t) (m3/s) entering through boundary edges, split by edge length."""

    edge_ids: np.ndarray
    discharge: TimeSeries
    name: str = "inflow"


@dataclass(frozen=True)
class PointSource:
    """Discharge Q(t) (m3/s) at a point, e.g. an STP outfall; negative not allowed (v1)."""

    xy: tuple[float, float]
    discharge: TimeSeries
    name: str = "point_source"


@dataclass
class SurfaceForcingBuilder:
    """Builds the per-step TriangularSurfaceForcing from rain, sources and stage boundaries."""

    topology_host: TriangularSurfaceTopology
    cell_centroids_xy: np.ndarray
    rainfall_mps: TimeSeries = field(default_factory=lambda: TimeSeries.constant(0.0))
    inflows: list[InflowBoundary] = field(default_factory=list)
    point_sources: list[PointSource] = field(default_factory=list)
    stage_boundaries: list[StageBoundary] = field(default_factory=list)
    # Optional per-cell multiplier on the rain rate (e.g. 1 on donor cells, 0 elsewhere); None = uniform rain.
    rainfall_cell_factor: np.ndarray | None = None
    gravity_mps2: float = 9.80665
    min_depth_m: float = 1.0e-5

    def __post_init__(self) -> None:
        topo = self.topology_host
        area = np.asarray(topo.cell_area_m2, dtype=np.float64)
        self._cells: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []  # fraction of the source's Q to each cell
        self._series: list[TimeSeries] = []
        left = np.asarray(topo.edge_left_cell)
        length = np.asarray(topo.edge_length_m, dtype=np.float64)
        for inflow in self.inflows:
            ids = np.asarray(inflow.edge_ids, dtype=np.int64)
            if ids.size == 0:
                raise ValueError(f"inflow {inflow.name!r} has no edges.")
            cells, inverse = np.unique(left[ids], return_inverse=True)
            w = np.bincount(inverse, weights=length[ids])
            self._cells.append(cells)
            self._weights.append(w / w.sum())
            self._series.append(inflow.discharge)
        cxy = np.asarray(self.cell_centroids_xy, dtype=np.float64)
        for source in self.point_sources:
            d2 = np.sum((cxy - np.asarray(source.xy)) ** 2, axis=1)
            self._cells.append(np.array([int(np.argmin(d2))]))
            self._weights.append(np.array([1.0]))
            self._series.append(source.discharge)
        if self._cells:
            all_cells = np.concatenate(self._cells)
            self._unique_cells, self._scatter = np.unique(all_cells, return_inverse=True)
            self._unique_area = area[self._unique_cells]
        self._n_cells = area.shape[0]
        self._n_edges = left.shape[0]
        if self.rainfall_cell_factor is not None:
            f = np.asarray(self.rainfall_cell_factor, dtype=np.float64)
            if f.shape != (self._n_cells,) or np.any(f < 0.0):
                raise ValueError("rainfall_cell_factor needs one non-negative value per cell.")
        self._area = area

    def rain_area_m2(self, storage_area_m2: Any) -> float:
        """Area that receives the rain series (the ledger's rain volume = rain depth x this area)."""
        a = np.asarray(storage_area_m2, dtype=np.float64)
        if self.rainfall_cell_factor is None:
            return float(a.sum())
        return float(np.dot(a, np.asarray(self.rainfall_cell_factor, dtype=np.float64)))

    def source_volume_m3(self, t0_s: float, t1_s: float) -> float:
        """Exact volume delivered by all sources over [t0, t1] (for the mass ledger)."""
        return float(sum(s.integral(t0_s, t1_s) for s in self._series))

    def _device(self, xp: Any) -> dict[str, Any]:
        """Device-resident index arrays (built once per backend)."""
        cache = getattr(self, "_dev_cache", None)
        if cache is not None and cache["xp"] is xp:
            return cache
        cache = {"xp": xp}
        if self._cells:
            cache["cells"] = xp.array(self._unique_cells.astype(np.int32))
            cache["inv_area"] = xp.array((1.0 / self._unique_area).astype(np.float32))
        if self.rainfall_cell_factor is not None:
            cache["rain_factor"] = xp.array(np.asarray(self.rainfall_cell_factor, dtype=np.float32))
        if self.stage_boundaries:
            idx = np.zeros(self._n_edges, dtype=np.int32)  # slot 0 = default level
            for k, b in enumerate(self.stage_boundaries, start=1):
                idx[np.asarray(b.edge_ids, dtype=np.int64)] = k
            cache["stage_idx"] = xp.array(idx)
        self._dev_cache = cache
        return cache

    def stage_at(self, t_s: float, xp: Any) -> Any:
        """Per-edge boundary stage at time ``t_s`` (None without stage boundaries)."""
        if not self.stage_boundaries:
            return None
        dev = self._device(xp)
        values = np.array([0.0] + [b.level.at(t_s) for b in self.stage_boundaries], dtype=np.float32)
        return xp.take(xp.array(values), dev["stage_idx"])

    def forcing(self, t_s: float, dt_s: float, xp: Any) -> TriangularSurfaceForcing:
        """Forcing for the step [t, t+dt]; sources use their step-mean discharge.

        Only small arrays (one value per source / per stage set) cross from host to
        device each step; full-size fields are assembled on the device.
        """

        from floodastra.core.network_kernels import scatter_add_1d

        dev = self._device(xp)
        rain = max(self.rainfall_mps.integral(t_s, t_s + dt_s) / dt_s, 0.0)
        rate: Any = rain if "rain_factor" not in dev else dev["rain_factor"] * rain
        if self._cells:
            q_cell = np.zeros(self._unique_cells.shape[0])
            parts = [max(series.integral(t_s, t_s + dt_s) / dt_s, 0.0) * w
                     for series, w in zip(self._series, self._weights, strict=True)]
            np.add.at(q_cell, self._scatter, np.concatenate(parts))
            q_dev = xp.array(q_cell.astype(np.float32)) * dev["inv_area"]
            rate = scatter_add_1d(dev["cells"], q_dev, self._n_cells) + rain
        stage = None
        if self.stage_boundaries:
            values = np.array([0.0] + [b.level.at(t_s + 0.5 * dt_s) for b in self.stage_boundaries],
                              dtype=np.float32)
            stage = xp.take(xp.array(values), dev["stage_idx"])
        return TriangularSurfaceForcing(
            rainfall_rate_mps=rate,
            boundary_stage_m=stage,
            gravity_mps2=self.gravity_mps2,
            min_depth_m=self.min_depth_m,
        )
