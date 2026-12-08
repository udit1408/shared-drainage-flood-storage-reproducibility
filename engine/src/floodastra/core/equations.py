"""Backend-neutral shallow-water equation kernels."""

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


def hll_shallow_water_normal_flux(
    h_left: Any,
    hu_left: Any,
    hv_left: Any,
    h_right: Any,
    hu_right: Any,
    hv_right: Any,
    normal_x: Any,
    normal_y: Any,
    gravity_mps2: float = 9.80665,
    min_depth_m: float = 1.0e-5,
    shear_blend: Any = 1.0,
) -> tuple[Any, Any, Any]:
    """Compute HLL flux for the 2D shallow-water equations across an edge.

    The returned tuple is the normal flux for `[h, hu, hv]`. Inputs may be
    scalars, NumPy arrays, or CuPy arrays.
    """

    xp = _xp_from_array(h_left)
    if xp.__name__ == "cupy":
        from floodastra.kernels import cuda_hll

        if cuda_hll.enabled():
            return cuda_hll.hll_flux(
                h_left, hu_left, hv_left, h_right, hu_right, hv_right,
                normal_x, normal_y, gravity_mps2, min_depth_m, shear_blend,
            )
    h_l = xp.maximum(h_left, 0.0)
    h_r = xp.maximum(h_right, 0.0)
    wet_l = h_l > min_depth_m
    wet_r = h_r > min_depth_m

    u_l = xp.where(wet_l, hu_left / xp.maximum(h_l, min_depth_m), 0.0)
    v_l = xp.where(wet_l, hv_left / xp.maximum(h_l, min_depth_m), 0.0)
    u_r = xp.where(wet_r, hu_right / xp.maximum(h_r, min_depth_m), 0.0)
    v_r = xp.where(wet_r, hv_right / xp.maximum(h_r, min_depth_m), 0.0)

    un_l = u_l * normal_x + v_l * normal_y
    un_r = u_r * normal_x + v_r * normal_y
    c_l = xp.sqrt(gravity_mps2 * h_l)
    c_r = xp.sqrt(gravity_mps2 * h_r)

    pressure_l = 0.5 * gravity_mps2 * h_l * h_l
    pressure_r = 0.5 * gravity_mps2 * h_r * h_r

    flux_h_l = h_l * un_l
    flux_hu_l = hu_left * un_l + pressure_l * normal_x
    flux_hv_l = hv_left * un_l + pressure_l * normal_y
    flux_h_r = h_r * un_r
    flux_hu_r = hu_right * un_r + pressure_r * normal_x
    flux_hv_r = hv_right * un_r + pressure_r * normal_y

    speed_l = xp.minimum(un_l - c_l, un_r - c_r)
    speed_r = xp.maximum(un_l + c_l, un_r + c_r)
    denom = xp.where(xp.abs(speed_r - speed_l) > 1.0e-12, speed_r - speed_l, 1.0)

    hll_h = (speed_r * flux_h_l - speed_l * flux_h_r + speed_l * speed_r * (h_r - h_l)) / denom
    hll_hu = (speed_r * flux_hu_l - speed_l * flux_hu_r + speed_l * speed_r * (hu_right - hu_left)) / denom
    hll_hv = (speed_r * flux_hv_l - speed_l * flux_hv_r + speed_l * speed_r * (hv_right - hv_left)) / denom

    # HLLC (Toro 2001, SWE): mass and normal momentum as HLL; the tangential velocity is a
    # passive scalar carried by the contact wave S*, so the tangential momentum flux in the
    # star region is F_h * u_t(upwind of S*). Plain HLL smears it with -S_L S_R/(S_R-S_L) ~ c/2,
    # a lateral numerical viscosity ~ c dx that drains momentum from channels into floodplains.
    # At rest F_h = 0, so lake-at-rest balance is unchanged; 1D (u_t = 0) results are unchanged.
    star_den = h_r * (un_r - speed_r) - h_l * (un_l - speed_l)          # <= 0; 0 only if both dry
    safe_star_den = xp.where(xp.abs(star_den) > 1.0e-12, star_den, 1.0)
    speed_star = xp.where(
        xp.abs(star_den) > 1.0e-12,
        (speed_l * h_r * (un_r - speed_r) - speed_r * h_l * (un_l - speed_l)) / safe_star_den,
        0.0,
    )
    ut_l = -u_l * normal_y + v_l * normal_x
    ut_r = -u_r * normal_y + v_r * normal_x
    # replace only the tangential component (normal flux and pressure untouched); with no
    # tangential velocity on either side (lake at rest, 1D problems) the HLL flux is kept bit for bit
    d_t = hll_h * xp.where(speed_star >= 0.0, ut_l, ut_r) - (-hll_hu * normal_y + hll_hv * normal_x)
    d_t = xp.where((ut_l != 0.0) | (ut_r != 0.0), d_t, 0.0)
    d_t = d_t * shear_blend
    hllc_hu = hll_hu - d_t * normal_y
    hllc_hv = hll_hv + d_t * normal_x

    flux_h = xp.where(speed_l >= 0.0, flux_h_l, xp.where(speed_r <= 0.0, flux_h_r, hll_h))
    flux_hu = xp.where(speed_l >= 0.0, flux_hu_l, xp.where(speed_r <= 0.0, flux_hu_r, hllc_hu))
    flux_hv = xp.where(speed_l >= 0.0, flux_hv_l, xp.where(speed_r <= 0.0, flux_hv_r, hllc_hv))

    dry_edge = ~(wet_l | wet_r)
    return (
        xp.where(dry_edge, 0.0, flux_h),
        xp.where(dry_edge, 0.0, flux_hu),
        xp.where(dry_edge, 0.0, flux_hv),
    )


def hydrostatic_reconstruction_flux_pair(
    h_left: Any,
    hu_left: Any,
    hv_left: Any,
    bed_left: Any,
    h_right: Any,
    hu_right: Any,
    hv_right: Any,
    bed_right: Any,
    normal_x: Any,
    normal_y: Any,
    gravity_mps2: float = 9.80665,
    min_depth_m: float = 1.0e-5,
    barrier_crest_m: Any | None = None,
    shear_blend: Any = 1.0,
    bed_source_pressure: tuple[Any, Any] | None = None,
) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
    """Return well-balanced hydrostatic fluxes for left and right cells.

    The first tuple is the flux contribution used by the left cell on an edge
    whose normal points from left to right. The second tuple is the matching
    contribution used by the right cell. This follows the hydrostatic
    reconstruction idea of preserving a lake at rest over variable bed.
    """

    xp = _xp_from_array(h_left)
    h_l = xp.maximum(h_left, 0.0)
    h_r = xp.maximum(h_right, 0.0)
    eta_l = h_l + bed_left
    eta_r = h_r + bed_right
    bed_star = xp.maximum(bed_left, bed_right)
    if barrier_crest_m is not None:
        bed_star = xp.maximum(bed_star, barrier_crest_m)
    h_l_star = xp.maximum(eta_l - bed_star, 0.0)
    h_r_star = xp.maximum(eta_r - bed_star, 0.0)

    wet_l = h_l > min_depth_m
    wet_r = h_r > min_depth_m
    u_l = xp.where(wet_l, hu_left / xp.maximum(h_l, min_depth_m), 0.0)
    v_l = xp.where(wet_l, hv_left / xp.maximum(h_l, min_depth_m), 0.0)
    u_r = xp.where(wet_r, hu_right / xp.maximum(h_r, min_depth_m), 0.0)
    v_r = xp.where(wet_r, hv_right / xp.maximum(h_r, min_depth_m), 0.0)

    hu_l_star = u_l * h_l_star
    hv_l_star = v_l * h_l_star
    hu_r_star = u_r * h_r_star
    hv_r_star = v_r * h_r_star

    flux_h, flux_hu, flux_hv = hll_shallow_water_normal_flux(
        h_l_star,
        hu_l_star,
        hv_l_star,
        h_r_star,
        hu_r_star,
        hv_r_star,
        normal_x=normal_x,
        normal_y=normal_y,
        gravity_mps2=gravity_mps2,
        min_depth_m=min_depth_m,
        shear_blend=shear_blend,
    )

    pressure_correction_l = 0.5 * gravity_mps2 * (h_l * h_l - h_l_star * h_l_star)
    pressure_correction_r = 0.5 * gravity_mps2 * (h_r * h_r - h_r_star * h_r_star)
    left_flux = (
        flux_h,
        flux_hu + pressure_correction_l * normal_x,
        flux_hv + pressure_correction_l * normal_y,
    )
    right_flux = (
        flux_h,
        flux_hu + pressure_correction_r * normal_x,
        flux_hv + pressure_correction_r * normal_y,
    )
    if bed_source_pressure is not None:
        # Reconstructed-bed path: combine face pressure and the centred bed
        # source algebraically before adding either to the flux. Subtracting
        # and restoring the same star pressure avoids cancellation between
        # separately rounded face-pressure and bed-force increments at rest.
        pressure_l, pressure_r = bed_source_pressure
        star_pressure_l = 0.5 * gravity_mps2 * h_l_star * h_l_star
        star_pressure_r = 0.5 * gravity_mps2 * h_r_star * h_r_star
        left_flux = (flux_h,
            (flux_hu - star_pressure_l * normal_x) + pressure_l * normal_x,
            (flux_hv - star_pressure_l * normal_y) + pressure_l * normal_y)
        right_flux = (flux_h,
            (flux_hu - star_pressure_r * normal_x) + pressure_r * normal_x,
            (flux_hv - star_pressure_r * normal_y) + pressure_r * normal_y)
    return left_flux, right_flux


def stable_timestep_s(
    cell_length_m: Any,
    h: Any,
    hu: Any,
    hv: Any,
    cfl: float = 0.45,
    gravity_mps2: float = 9.80665,
    min_depth_m: float = 1.0e-5,
) -> float:
    """Return a global explicit timestep from the shallow-water CFL condition."""

    xp = _xp_from_array(h)
    h_safe = xp.maximum(h, min_depth_m)
    speed = xp.sqrt((hu / h_safe) ** 2 + (hv / h_safe) ** 2) + xp.sqrt(gravity_mps2 * h_safe)
    local_dt = cfl * cell_length_m / xp.maximum(speed, 1.0e-12)
    finite_dt = xp.where(xp.isfinite(local_dt), local_dt, xp.inf)
    dt = xp.min(finite_dt)
    if hasattr(dt, "get"):
        dt = dt.get()
    if hasattr(dt, "item"):
        dt = dt.item()
    if not np.isfinite(dt):
        raise ValueError("No finite cells are available for timestep calculation.")
    return float(dt)
