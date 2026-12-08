"""Cell-wise infiltration with finite soil storage (Horton, cumulative-infiltration form).

A separate operator applied once per 2D step, after rainfall and sources, as a sink on
the surface depth. It uses plain ``xp`` array operations only (NumPy, CuPy, MLX).
Default behaviour is off: drivers call it only when ``InfiltrationParams`` are given.

Model, per cell (parameters may be scalars or one value per cell)::

    f_0  initial infiltration capacity               [m/s]
    f_c  final (saturated) capacity, 0 <= f_c <= f_0 [m/s]
    k    Horton decay constant                       [1/s]
    S_max soil storage capacity                      [m]
    F    cumulative infiltration (state)             [m], F(0) = initial_storage_fraction * S_max

Under continuous ponding Horton's capacity and its integral are

    f(t)    = f_c + (f_0 - f_c) exp(-k t)
    Fcap(t) = f_c t + D (1 - exp(-k t)),          D = (f_0 - f_c) / k.

Cumulative-infiltration form (modified Horton): the capacity is a function of F, not of
clock time. The equivalent ponding time t_p is defined by Fcap(t_p) = F, and the capacity
is f(t_p). The infiltration that a cell could take over a step of length dt is the exact
ponded increment

    P = Fcap(t_p + dt) - Fcap(t_p) = f_c dt + D exp(-k t_p) (1 - exp(-k dt)),

evaluated in this form (with expm1) so that float32 does not lose the increment. The loss
per step is

    I = min(h, P, max(S_max - F, 0)),     h <- h - I,     F <- F + I.

Because the capacity depends only on F, the result does not depend on the time step while
the cell stays ponded (t_p advances by dt and I = P exactly), and it handles intermittent
ponding: when I < P (limited by h or by storage), t_p moves by the Newton step I / f(t_p)
towards the root of Fcap(t_p) = F_new. Fcap is concave, so each Newton step from the
current t_p stays at or below the root; at the start of every step one further Newton
correction t_p <- t_p + (F - Fcap(t_p)) / f(t_p) is applied, so t_p converges to the
inverse of F (one Newton iteration per step, two exponentials per cell per step).

Areas: rates, F and S_max refer to the cell storage area A_s (cell area x porosity; the
cell area when no porosity is set), so the step volume is sum(I * A_s) and the surface
volume sum(h * A_s) falls by exactly that amount up to round-off. Cells with S_max = 0
(water, lined channels, paved surfaces) lose nothing. Momentum is scaled by h_new / h_old
so velocities are unchanged, and set to zero where the cell becomes dry; cells with no
loss in a step keep h, hu and hv bit for bit.

The current paired-transfer variant measures the representable surface debit
first and credits that debit to soil and the flux ledger. A signed pending
request carries sub-ULP demand between wet steps; it is not physical water and
is cleared on drying or full soil. The former arithmetic remains available as
``conservative_transfer=False`` for frozen-run comparisons. No extra pervious
fraction conversion is made here: all parameters already use storage-area units.

On MLX and CuPy with float32 state the step runs as one fused kernel
(``kernels/infiltration_kernels.py``, ADR-0012); the array code below is its reference twin
and the NumPy path. ``SoilInfiltration(..., fused=False)`` forces the reference.

This module is separate from ``floodastra.core.infiltration`` (stateless capacity helpers
used by the legacy ``TriangularSurfaceForcing.infiltration_capacity_mps`` path, which has
no storage limit).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

_TINY_RATE = 1.0e-30


@dataclass(frozen=True)
class InfiltrationParams:
    """Per-cell Horton parameters with finite soil storage (host scalars or arrays).

    Units: rates in m/s (mm/h divided by 3.6e6), ``decay_per_s`` in 1/s (1/h divided by
    3600), ``s_max_m`` in m. ``initial_storage_fraction`` in [0, 1] is the fraction of
    S_max already filled at t = 0; it also lowers the initial capacity through F.
    """

    f_0_mps: Any
    f_c_mps: Any
    decay_per_s: Any
    s_max_m: Any
    initial_storage_fraction: Any = 0.0

    def __post_init__(self) -> None:
        f0, fc, k = (np.asarray(v, dtype=np.float64)
                     for v in (self.f_0_mps, self.f_c_mps, self.decay_per_s))
        s_max = np.asarray(self.s_max_m, dtype=np.float64)
        frac = np.asarray(self.initial_storage_fraction, dtype=np.float64)
        if np.any(fc < 0.0) or np.any(f0 < fc):
            raise ValueError("infiltration rates need 0 <= f_c_mps <= f_0_mps.")
        if np.any(k < 0.0) or np.any((f0 > fc) & (k <= 0.0)):
            raise ValueError("decay_per_s must be > 0 where f_0_mps > f_c_mps.")
        if np.any(s_max < 0.0):
            raise ValueError("s_max_m must be >= 0.")
        if np.any(frac < 0.0) or np.any(frac > 1.0):
            raise ValueError("initial_storage_fraction must be in [0, 1].")

    @classmethod
    def from_classes(cls, class_of_cell: np.ndarray,
                     table: Mapping[int, tuple[float, float, float, float]],
                     initial_storage_fraction: Any = 0.0) -> InfiltrationParams:
        """Per-cell parameters from integer land-cover codes.

        ``table[code] = (f_0_mps, f_c_mps, decay_per_s, s_max_m)``. Cells whose code is
        not in the table get zero parameters (no infiltration).
        """
        codes = np.asarray(class_of_cell)
        values = np.zeros((4, codes.shape[0]), dtype=np.float64)
        for code, row in table.items():
            values[:, codes == code] = np.asarray(row, dtype=np.float64)[:, None]
        return cls(values[0], values[1], values[2], values[3], initial_storage_fraction)


def horton_cumulative_m(t_s: Any, f_0_mps: Any, f_c_mps: Any, decay_per_s: Any) -> Any:
    """Fcap(t) = f_c t + (f_0 - f_c) (1 - exp(-k t)) / k (NumPy, host; k > 0 or f_0 = f_c)."""
    t = np.asarray(t_s, dtype=np.float64)
    f0, fc, k = (np.asarray(v, dtype=np.float64) for v in (f_0_mps, f_c_mps, decay_per_s))
    d = np.where(f0 > fc, (f0 - fc) / np.where(k > 0.0, k, 1.0), 0.0)
    return fc * t + d * -np.expm1(-k * t)


def equivalent_time_s(cumulative_m: Any, f_0_mps: Any, f_c_mps: Any, decay_per_s: Any,
                      iterations: int = 60) -> np.ndarray:
    """Inverse of Fcap on the host (float64 Newton from a lower bound; 0 where f_0 = 0).

    Fcap is concave and increasing, so Newton iterates from a lower bound increase
    monotonically to the root. Where f_c = 0, F must stay below the asymptote D.
    """
    f = np.asarray(cumulative_m, dtype=np.float64)
    f0, fc, k = (np.broadcast_to(np.asarray(v, dtype=np.float64), f.shape)
                 for v in (f_0_mps, f_c_mps, decay_per_s))
    d = np.where(f0 > fc, (f0 - fc) / np.where(k > 0.0, k, 1.0), 0.0)
    if np.any((fc <= 0.0) & (f0 > 0.0) & (f >= d)):
        raise ValueError("initial storage at or above the Horton asymptote (f_c = 0).")
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(f0 > 0.0, f / np.where(f0 > 0.0, f0, 1.0), 0.0)
        t = np.maximum(t, np.where(fc > 0.0, (f - d) / np.where(fc > 0.0, fc, 1.0), 0.0))
    for _ in range(iterations):
        rate = fc + (f0 - fc) * np.exp(-k * t)
        t = t + np.where(rate > 0.0, (f - horton_cumulative_m(t, f0, fc, k))
                         / np.maximum(rate, _TINY_RATE), 0.0)
    return t


def _to_device(value: Any, xp: Any, dtype: Any, n: int) -> Any:
    """Scalars stay Python floats (weakly typed: float32 state stays float32)."""
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        return float(a)
    return xp.array(np.broadcast_to(a, (n,))).astype(dtype)


@dataclass
class SoilInfiltration:
    """Infiltration operator and its per-cell state on one backend.

    State per cell: ``cumulative_m`` (F, m), ``equivalent_time_s`` (t_p, s) and
    ``roundoff_m`` (compensated-summation carry of F, so float32 F does not drift over
    many small increments).
    """

    params: InfiltrationParams
    storage_area_m2: Any       # backend array (cell area x porosity)
    xp: Any
    fused: bool | None = None  # None: fused kernel on MLX / CuPy float32 (ADR-0012); False: reference
    conservative_transfer: bool = True  # paired representable transfer; False = frozen legacy arithmetic

    def __post_init__(self) -> None:
        xp, p = self.xp, self.params
        n = int(self.storage_area_m2.shape[0])
        dtype = self.storage_area_m2.dtype
        f0, fc, k, s_max, frac = (np.asarray(v, dtype=np.float64) for v in (
            p.f_0_mps, p.f_c_mps, p.decay_per_s, p.s_max_m, p.initial_storage_fraction))
        d = np.where(f0 > fc, (f0 - fc) / np.where(k > 0.0, k, 1.0), 0.0)
        f_init = np.broadcast_to(frac * s_max, (n,))
        t_init = equivalent_time_s(f_init, f0, fc, k)
        self._fc = _to_device(fc, xp, dtype, n)
        self._dfc = _to_device(f0 - fc, xp, dtype, n)
        self._k = _to_device(k, xp, dtype, n)
        self._d = _to_device(d, xp, dtype, n)
        self._s_max = _to_device(s_max, xp, dtype, n)
        self.cumulative_m = xp.array(f_init).astype(dtype)
        self.equivalent_time_s = xp.array(t_init).astype(dtype)
        self.roundoff_m = self.cumulative_m * 0.0
        self.pending_m = self.cumulative_m * 0.0
        self._fused = self._setup_fused(n, dtype, f0, fc, k, d, s_max)

    def _setup_fused(self, n: int, dtype: Any, f0: np.ndarray, fc: np.ndarray, k: np.ndarray,
                     d: np.ndarray, s_max: np.ndarray) -> bool:
        """Parameter layout for the fused kernel: one row, a class table or per-cell arrays."""
        from floodastra.kernels import infiltration_kernels as ik

        xp = self.xp
        if self.fused is False or n == 0 or not ik.enabled(xp) or dtype != xp.float32:
            return False
        cols64 = [np.broadcast_to(v, (n,)) for v in (fc, f0 - fc, k, d, s_max)]
        if all(np.ndim(v) == 0 for v in (fc, f0, k, s_max)):
            rows64, inverse = np.stack([np.asarray(c[:1]) for c in cols64], axis=1), None
        else:
            stacked = np.ascontiguousarray(np.stack(cols64, axis=1))
            rows64, inverse = np.unique(stacked, axis=0, return_inverse=True)
        dummy = xp.zeros((1,), dtype=xp.float32)
        self._dummy = dummy
        if rows64.shape[0] <= 256:
            self._mode = 0 if inverse is None else 1
            self._rows64 = rows64
            self._code = dummy if inverse is None else xp.array(np.asarray(inverse, np.uint8).ravel())
            self._per_cell = (dummy,) * 5
        else:
            self._mode, self._rows64, self._code = 2, None, dummy
            self._per_cell = tuple(xp.array(np.asarray(c, np.float32)) for c in cols64)
        self._table_dt: float | None = None
        self._table = dummy
        return True

    def _row_table(self, dt: float) -> Any:
        """Per-row parameters and the float64 terms f_c dt and 1 - exp(-k dt) for this dt."""
        if self._rows64 is None:
            return self._dummy
        if self._table_dt != dt:
            r = self._rows64
            table = np.concatenate([r, (r[:, 0] * dt)[:, None], (-np.expm1(-r[:, 2] * dt))[:, None]], axis=1)
            self._table = self.xp.array(table.astype(np.float32).ravel())
            self._table_dt = dt
        return self._table

    def state_arrays(self) -> tuple[Any, ...]:
        base = (self.cumulative_m, self.equivalent_time_s, self.roundoff_m)
        return (*base, self.pending_m) if self.conservative_transfer else base

    def unrealised_demand_m3(self) -> Any:
        """Signed diagnostic only; pending capacity is never a water-balance term."""
        value = self.pending_m * self.storage_area_m2
        if self.xp.__name__ in ('numpy', 'cupy'):
            return self.xp.sum(value, dtype=self.xp.float64)
        return self.xp.sum(value)

    def apply(self, h: Any, hu: Any, hv: Any, dt: float,
              min_depth_m: float = 1.0e-5) -> tuple[Any, Any, Any, Any]:
        """Remove one step of infiltration; returns (h, hu, hv, infiltrated volume m3)."""
        dt = float(dt)
        if self._fused and all(getattr(a, "dtype", None) == self.xp.float32 for a in (h, hu, hv)):
            from floodastra.kernels import infiltration_kernels as ik

            result = ik.apply(
                self.xp, self._mode, self._code, self._row_table(dt), self._per_cell, h, hu, hv,
                self.cumulative_m, self.equivalent_time_s, self.roundoff_m, self.storage_area_m2, dt,
                float(min_depth_m), self.pending_m if self.conservative_transfer else None)
            h, hu, hv, self.cumulative_m, self.equivalent_time_s, self.roundoff_m = result[:6]
            if self.conservative_transfer:
                self.pending_m = result[6]
            vol = result[-1]
            return h, hu, hv, vol
        return self._apply_reference(h, hu, hv, dt, min_depth_m)

    def _apply_reference(self, h: Any, hu: Any, hv: Any, dt: float,
                         min_depth_m: float = 1.0e-5) -> tuple[Any, Any, Any, Any]:
        """Array-code step (NumPy path and reference twin of the fused kernel)."""
        xp = self.xp
        dt = float(dt)                       # NumPy float64 scalars would promote float32 state
        fc, dfc, k, d = self._fc, self._dfc, self._k, self._d
        f_cum, t_p = self.cumulative_m, self.equivalent_time_s
        # One Newton correction of t_p towards Fcap(t_p) = F (lag from earlier unponded steps).
        r = xp.exp(-k * t_p)
        rate = xp.maximum(fc + dfc * r, _TINY_RATE)
        t_p = xp.maximum(t_p + (f_cum - (fc * t_p + d * (1.0 - r))) / rate, 0.0)
        # Exact ponded increment over the step.
        r = xp.exp(-k * t_p)
        decay_dt = -math.expm1(-k * dt) if isinstance(k, float) else -xp.expm1(-k * dt)
        potential = fc * dt + d * r * decay_dt
        room = xp.maximum(self._s_max - f_cum, 0.0)
        loss = xp.minimum(xp.minimum(xp.maximum(h, 0.0), potential), room)
        if self.conservative_transfer:
            # Pending is untransferred demand, never already-credited soil water.
            # Reclip it to current availability after advection/drainage/wetting.
            eligible = xp.minimum(xp.minimum(potential + self.pending_m, xp.maximum(h, 0.0)), room)
            target = xp.maximum(eligible, 0.0)
            h_new = xp.maximum(h - target, 0.0)
            loss = h - h_new
            # Nearest rounding may debit slightly more than remaining soil room.
            # One adjacent depth toward h is sufficient: for room<h/2 the depth
            # difference is exact (Sterbenz); otherwise h-room itself is exact.
            if xp.__name__ == 'mlx.core' and not getattr(xp, '__floodastra_cupy_shim__', False):
                upper = xp.view(xp.view(h_new, xp.uint32) + xp.array(1, dtype=xp.uint32), xp.float32)
            else:
                upper = xp.nextafter(h_new, h)
            h_new = xp.where(loss > room, xp.minimum(upper, h), h_new)
            loss = h - h_new
            # Keep negative (prepaid) rounding demand until subsequent wet steps
            # repay it. Clipping that negative part would nearly double tiny sinks.
            self.pending_m = xp.where((h_new > min_depth_m) & (room > 0.0), eligible - loss, 0.0)
        ponded = ((h >= potential) & (room >= potential)) if self.conservative_transfer else loss >= potential
        rate = xp.maximum(fc + dfc * r, _TINY_RATE)
        self.equivalent_time_s = xp.where(ponded, t_p + dt, t_p + loss / rate)
        corrected = loss - self.roundoff_m
        f_new = f_cum + corrected
        self.roundoff_m = (f_new - f_cum) - corrected
        self.cumulative_m = f_new
        if not self.conservative_transfer:
            h_new = xp.maximum(h - loss, 0.0)
        # Cells without loss keep h, hu, hv bit for bit (no division by h).
        scale = xp.where(h_new > min_depth_m, h_new / xp.maximum(h, min_depth_m), 0.0)
        changed = loss > 0.0
        hu = xp.where(changed, hu * scale, hu)
        hv = xp.where(changed, hv * scale, hv)
        volume = loss * self.storage_area_m2
        if self.conservative_transfer and xp.__name__ in ('numpy', 'cupy'):
            return h_new, hu, hv, xp.sum(volume, dtype=xp.float64)
        return h_new, hu, hv, xp.sum(volume)
