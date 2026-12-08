"""Local-inertial flood routing kernels for fast inundation modes."""

from __future__ import annotations

from typing import Any

import numpy as np


def _xp_from_array(array: Any):
    module_name = type(array).__module__
    module_root = module_name.split(".", maxsplit=1)[0]
    if module_root == "cupy":
        import cupy as cp  # type: ignore[import-not-found]

        return cp
    if module_root in {"jax", "jaxlib"}:
        import jax.numpy as jnp  # type: ignore[import-not-found]

        return jnp
    if module_root == "mlx":
        import mlx.core as mx  # type: ignore[import-not-found]

        return mx
    return np


def local_inertial_discharge_update(
    discharge_old_m3ps: Any,
    flow_area_m2: Any,
    hydraulic_radius_m: Any,
    water_surface_slope: Any,
    manning_n: Any,
    timestep_s: float,
    gravity_mps2: float = 9.80665,
    min_flow_area_m2: float = 1.0e-8,
    min_hydraulic_radius_m: float = 1.0e-6,
    max_froude: float | None = None,
    flow_depth_m: Any | None = None,
) -> Any:
    """Update interface discharge using a LISFLOOD-FP-style local-inertial step.

    This neglects convective acceleration. It is intended for fast inundation
    modes, not shock-dominated full-SWE validation cases.

    Froude limiting
    ---------------
    Velocity here is Q/A, and ``area`` floors at ``min_flow_area_m2`` (1e-8 m2),
    so a cell holding a film of water can report an unbounded speed. On the
    Gurugram citywide run this produced a raw maximum of 3491.9 m/s - about ten
    times the speed of sound - and a 92.78 m water column whose own snapshots
    never exceeded 0.132 m: a transient sub-timestep blow-up recorded only in
    the running maxima.

    Passing ``max_froude`` together with ``flow_depth_m`` caps the interface
    velocity at ``max_froude * sqrt(g * h)``, the standard safeguard for
    local-inertial schemes. It is opt-in: with ``max_froude=None`` the update is
    bit-for-bit the previous behaviour.
    """

    xp = _xp_from_array(discharge_old_m3ps)
    area = xp.maximum(flow_area_m2, min_flow_area_m2)
    radius = xp.maximum(hydraulic_radius_m, min_hydraulic_radius_m)
    numerator = discharge_old_m3ps - gravity_mps2 * area * timestep_s * water_surface_slope
    denominator = 1.0 + (
        gravity_mps2
        * timestep_s
        * manning_n**2
        * xp.abs(discharge_old_m3ps)
        / (radius ** (4.0 / 3.0) * area)
    )
    discharge = numerator / denominator

    if max_froude is not None and flow_depth_m is not None:
        depth = xp.maximum(flow_depth_m, 0.0)
        # Critical discharge for this interface: v_max = Fr * sqrt(g*h).
        limit = float(max_froude) * xp.sqrt(gravity_mps2 * depth) * area
        discharge = xp.clip(discharge, -limit, limit)

    return discharge

