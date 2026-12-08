"""Boundary edge selection and time-varying stage (water-level) boundaries.

Typical use (tide on the downstream edge of a coastal domain)::

    geom = boundary_edge_geometry(nodes, triangles)
    sea_edges = select_edges_near_polyline(geom, coastline_xy, tolerance_m=5.0)
    topology = assign_boundary_code(topology, sea_edges, "dirichlet_stage")
    tide = StageBoundary(sea_edges, TimeSeries(t, level))
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from floodastra.core.triangular_backend import (
    BOUNDARY_DIRICHLET_STAGE,
    TriangularSurfaceTopology,
    _orient_triangles_ccw,
    boundary_mode_code,
)
from floodastra.forcing.timeseries import TimeSeries
from floodastra.mesh.edges import build_edges


@dataclass(frozen=True)
class BoundaryEdgeGeometry:
    """Boundary edges (topology edge ids) with their midpoints and lengths."""

    edge_ids: np.ndarray
    midpoints_xy: np.ndarray
    lengths_m: np.ndarray
    left_cell: np.ndarray


def boundary_edge_geometry(nodes_xy: np.ndarray, triangles: np.ndarray) -> BoundaryEdgeGeometry:
    """Geometry of boundary edges, numbered exactly as in build_triangular_surface_topology."""

    nodes = np.asarray(nodes_xy, dtype=np.float64)
    oriented, _ = _orient_triangles_ccw(nodes, np.asarray(triangles, dtype=np.int64))
    left, right, _, _, length, _, edge_nodes = build_edges(nodes, oriented)
    ids = np.flatnonzero(right < 0)
    mid = 0.5 * (nodes[edge_nodes[ids, 0]] + nodes[edge_nodes[ids, 1]])
    return BoundaryEdgeGeometry(ids, mid, length[ids].astype(np.float64), left[ids])


def select_edges_near_polyline(
    geometry: BoundaryEdgeGeometry, polyline_xy: np.ndarray, tolerance_m: float
) -> np.ndarray:
    """Boundary edge ids whose midpoints lie within tolerance of a polyline."""

    pts = geometry.midpoints_xy
    line = np.asarray(polyline_xy, dtype=np.float64)
    if line.ndim != 2 or line.shape[0] < 2:
        raise ValueError("polyline_xy must have at least two points.")
    best = np.full(pts.shape[0], np.inf)
    for p0, p1 in zip(line[:-1], line[1:], strict=True):
        seg = p1 - p0
        denom = max(float(seg @ seg), 1e-24)
        t = np.clip(((pts - p0) @ seg) / denom, 0.0, 1.0)
        proj = p0 + t[:, None] * seg
        best = np.minimum(best, np.hypot(*(pts - proj).T))
    return geometry.edge_ids[best <= tolerance_m]


def select_edges_in_polygon(geometry: BoundaryEdgeGeometry, polygon_xy: np.ndarray) -> np.ndarray:
    """Boundary edge ids whose midpoints are inside a polygon (even-odd rule)."""

    pts = geometry.midpoints_xy
    poly = np.asarray(polygon_xy, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(pts.shape[0], dtype=bool)
    xj, yj = poly[-1]
    for xi, yi in poly:
        crosses = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-300) + xi)
        inside ^= crosses
        xj, yj = xi, yi
    return geometry.edge_ids[inside]


def assign_boundary_code(
    topology: TriangularSurfaceTopology, edge_ids: np.ndarray, mode: str
) -> TriangularSurfaceTopology:
    """Return a host topology with the given boundary edges set to ``mode``."""

    ids = np.asarray(edge_ids, dtype=np.int64)
    right = np.asarray(topology.edge_right_cell)
    if ids.size and np.any(right[ids] >= 0):
        raise ValueError("assign_boundary_code: some edges are interior, not boundary edges.")
    code = np.array(topology.boundary_code, copy=True)
    code[ids] = boundary_mode_code(mode)
    has_stage = bool(np.any(code == BOUNDARY_DIRICHLET_STAGE))
    return replace(topology, boundary_code=code, has_stage_boundary=has_stage)


@dataclass(frozen=True)
class StageBoundary:
    """A set of boundary edges held at a time-varying water level (m, model datum)."""

    edge_ids: np.ndarray
    level: TimeSeries
    name: str = "stage"


def stage_edge_array(n_edges: int, boundaries: list[StageBoundary], t_s: float, xp: Any,
                     default: float = 0.0) -> Any:
    """Per-edge stage array for the solver at time t (one small host->device copy)."""

    values = np.full(n_edges, default, dtype=np.float32)
    for b in boundaries:
        values[np.asarray(b.edge_ids, dtype=np.int64)] = b.level.at(t_s)
    return xp.array(values)
