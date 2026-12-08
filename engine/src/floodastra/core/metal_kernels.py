"""Native Metal kernels for Apple-GPU flood solver hot paths."""

from __future__ import annotations

from typing import Any


_SOURCE_LOOP_KERNEL = None


def metal_source_loop_available() -> bool:
    """Return whether MLX custom Metal kernels are available."""

    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def metal_rain_infiltration_loop(
    h_m: Any,
    active_mask: Any,
    rainfall_rate_mps: float,
    infiltration_capacity_mps: float,
    timestep_s: float,
    step_count: int,
) -> tuple[Any, Any, Any]:
    """Advance rainfall/infiltration over many steps in one native Metal dispatch.

    Returns `(final_depth_m, rainfall_depth_m, infiltration_depth_m)`.
    Inputs must be MLX arrays on Apple Silicon. This kernel is intentionally
    per-cell independent, so looping inside one Metal dispatch is numerically
    valid without global barriers between timesteps.
    """

    if step_count < 0:
        raise ValueError("step_count must be non-negative.")
    import mlx.core as mx

    kernel = _source_loop_kernel()
    scalar_dtype = h_m.dtype
    rainfall = mx.array([float(rainfall_rate_mps)], dtype=scalar_dtype)
    infiltration = mx.array([float(infiltration_capacity_mps)], dtype=scalar_dtype)
    dt = mx.array([float(timestep_s)], dtype=scalar_dtype)
    steps = mx.array([int(step_count)], dtype=mx.uint32)
    outputs = kernel(
        inputs=[h_m, active_mask, rainfall, infiltration, dt, steps],
        template=[("T", scalar_dtype)],
        grid=(int(h_m.size), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[h_m.shape, h_m.shape, h_m.shape],
        output_dtypes=[h_m.dtype, h_m.dtype, h_m.dtype],
    )
    return outputs[0], outputs[1], outputs[2]


def _source_loop_kernel():
    global _SOURCE_LOOP_KERNEL
    if _SOURCE_LOOP_KERNEL is not None:
        return _SOURCE_LOOP_KERNEL

    from mlx.core import fast

    source = """
        uint elem = thread_position_in_grid.x;
        T depth = h_in[elem];
        T active = active_mask[elem];
        T rain_rate = metal::max(rainfall_rate[0], T(0.0));
        T infil_rate = metal::max(infiltration_capacity[0], T(0.0));
        T dt_local = dt[0];
        uint nsteps = step_count[0];
        T rain_total = T(0.0);
        T infil_total = T(0.0);
        for (uint step = 0; step < nsteps; ++step) {
            T rain_depth = rain_rate * dt_local * active;
            depth += rain_depth;
            T capacity_depth = infil_rate * dt_local * active;
            T infil_depth = metal::min(depth, capacity_depth);
            depth -= infil_depth;
            rain_total += rain_depth;
            infil_total += infil_depth;
        }
        h_out[elem] = metal::max(depth, T(0.0));
        rainfall_depth[elem] = rain_total;
        infiltration_depth[elem] = infil_total;
    """
    _SOURCE_LOOP_KERNEL = fast.metal_kernel(
        name="gpu_flood_source_loop",
        input_names=[
            "h_in",
            "active_mask",
            "rainfall_rate",
            "infiltration_capacity",
            "dt",
            "step_count",
        ],
        output_names=["h_out", "rainfall_depth", "infiltration_depth"],
        source=source,
    )
    return _SOURCE_LOOP_KERNEL
