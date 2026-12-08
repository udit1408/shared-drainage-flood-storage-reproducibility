"""General flood accounting by user-supplied cell classes (ADR-0003: no project metrics here).

* ``EventMaxTracker``: running maximum depth (and time of maximum) on the device.
* ``class_summary``: inundated area and depth-volume per class for any depth field.
* ``compare_fields``: per-class differences between a scenario and a baseline field —
  net change (aggregate) and gross cell-wise increases (newly flooded area, positive
  depth-volume increase) — the building blocks for redistribution analyses.
* ``PolygonBudget``: storage time series inside cell groups (e.g. a receiving
  landscape), from which net inflow across the group boundary follows by budget.

Classes are integer codes per cell (0..n_classes-1); negative codes are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _host(x: Any) -> np.ndarray:
    if hasattr(x, "get"):
        return x.get()
    return np.asarray(x)


@dataclass
class EventMaxTracker:
    """Running maximum depth and its time, kept on the device."""

    xp: Any
    n_cells: int
    max_depth_m: Any = None
    time_of_max_s: Any = None

    def __post_init__(self) -> None:
        self.max_depth_m = self.xp.zeros((self.n_cells,), dtype=self.xp.float32)
        self.time_of_max_s = self.xp.zeros((self.n_cells,), dtype=self.xp.float32)

    def update(self, depth_m: Any, t_s: float) -> None:
        xp = self.xp
        higher = depth_m > self.max_depth_m
        self.max_depth_m = xp.where(higher, depth_m, self.max_depth_m)
        self.time_of_max_s = xp.where(higher, self.time_of_max_s * 0.0 + float(t_s), self.time_of_max_s)
        if xp.__name__ == "mlx.core":
            xp.eval(self.max_depth_m, self.time_of_max_s)


def class_summary(depth_m: Any, classes: np.ndarray, cell_area_m2: np.ndarray, n_classes: int,
                  threshold_m: float) -> dict[str, np.ndarray]:
    """Per-class inundated area (depth >= threshold) and depth-volume index (sum a*h)."""
    h = _host(depth_m).astype(np.float64)
    cls = np.asarray(classes)
    a = np.asarray(cell_area_m2, dtype=np.float64)
    ok = cls >= 0
    area = np.bincount(cls[ok], weights=(a * (h >= threshold_m))[ok], minlength=n_classes)
    volume = np.bincount(cls[ok], weights=(a * h)[ok], minlength=n_classes)
    return {"area_m2": area, "volume_m3": volume}


def compare_fields(scenario_depth_m: Any, baseline_depth_m: Any, classes: np.ndarray,
                   cell_area_m2: np.ndarray, n_classes: int, threshold_m: float) -> dict[str, np.ndarray]:
    """Per-class scenario-minus-baseline changes: net and gross (cell-wise) components."""
    hs = _host(scenario_depth_m).astype(np.float64)
    hb = _host(baseline_depth_m).astype(np.float64)
    cls = np.asarray(classes)
    a = np.asarray(cell_area_m2, dtype=np.float64)
    ok = cls >= 0
    s = class_summary(hs, cls, a, n_classes, threshold_m)
    b = class_summary(hb, cls, a, n_classes, threshold_m)
    newly_flooded = (hb < threshold_m) & (hs >= threshold_m)
    newly_dry = (hb >= threshold_m) & (hs < threshold_m)
    dh = hs - hb
    return {
        "net_area_change_m2": s["area_m2"] - b["area_m2"],
        "net_volume_change_m3": s["volume_m3"] - b["volume_m3"],
        "gross_newly_flooded_area_m2": np.bincount(cls[ok], weights=(a * newly_flooded)[ok], minlength=n_classes),
        "gross_newly_dry_area_m2": np.bincount(cls[ok], weights=(a * newly_dry)[ok], minlength=n_classes),
        "gross_volume_increase_m3": np.bincount(cls[ok], weights=(a * np.maximum(dh, 0.0))[ok], minlength=n_classes),
        "gross_volume_decrease_m3": np.bincount(cls[ok], weights=(a * np.maximum(-dh, 0.0))[ok], minlength=n_classes),
    }


@dataclass
class PolygonBudget:
    """Storage time series of cell groups (simultaneous volumes, unlike event maxima)."""

    xp: Any
    group_of_cell: np.ndarray          # int per cell, -1 = none
    storage_area_m2: Any               # backend array
    n_groups: int
    threshold_m: float = 0.0
    times_s: list[float] = field(default_factory=list)
    volumes_m3: list[np.ndarray] = field(default_factory=list)
    areas_m2: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        g = np.asarray(self.group_of_cell)
        self._ok = self.xp.array((g >= 0).astype(np.float32))
        self._idx = self.xp.array(np.where(g >= 0, g, 0).astype(np.int32))

    def record(self, depth_m: Any, t_s: float) -> None:
        from floodastra.core.network_kernels import scatter_add_1d

        xp = self.xp
        wet = (depth_m > self.threshold_m).astype(depth_m.dtype)
        vol = scatter_add_1d(self._idx, depth_m * wet * self.storage_area_m2 * self._ok, self.n_groups)
        area = scatter_add_1d(self._idx, wet * self.storage_area_m2 * self._ok, self.n_groups)
        self.times_s.append(float(t_s))
        self.volumes_m3.append(_host(vol).astype(np.float64))
        self.areas_m2.append(_host(area).astype(np.float64))

    def net_inflow_m3(self) -> np.ndarray:
        """Storage change between records per group (net inflow + local sources)."""
        v = np.array(self.volumes_m3)
        return np.diff(v, axis=0)
