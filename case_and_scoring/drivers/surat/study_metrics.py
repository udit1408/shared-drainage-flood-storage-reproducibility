"""Output-only person-time and factorial diagnostics; no solver feedback."""
from __future__ import annotations

import numpy as np


class ExposureIntegrator:
    """Fixed-population person-time, linearly interpolating depth within each step.

    This is potential exposure, not observed human presence or welfare.
    Per-cell accumulators preserve distribution and permit later fixed partitions.
    """
    def __init__(self, xp, people, depth0, t0_s, thresholds=(.05, .15, .30)):
        weights = np.asarray(people, dtype=float)
        th = np.asarray(thresholds, dtype=float)
        if (weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any()
                or th.ndim != 1 or not len(th) or not np.isfinite(th).all() or (th <= 0).any()
                or len(np.unique(th)) != len(th) or len(weights) != len(depth0)):
            raise ValueError("finite nonnegative cell populations and unique positive thresholds required")
        self.xp, self.thresholds = xp, th
        self.weights = xp.asarray(weights, dtype=xp.float32)
        self.previous = xp.array(depth0)
        self.t0, self.t = float(t0_s), float(t0_s)
        dtype = xp.float64 if xp.__name__ in {"numpy", "cupy"} else xp.float32
        self.person_seconds = [xp.zeros(weights.shape, dtype=dtype) for _ in th]

    def update(self, depth, t_s):
        if t_s <= self.t or not np.isfinite(t_s):
            raise ValueError("exposure clock must increase")
        xp, dt = self.xp, t_s - self.t
        delta = depth - self.previous
        safe = xp.where(delta != 0, delta, xp.ones_like(delta))
        for k, threshold in enumerate(self.thresholds):
            threshold = float(threshold)  # backend scalar, not a NumPy-dispatch operand
            old, new = self.previous > threshold, depth > threshold
            crossing = (threshold - self.previous) / safe
            fraction = xp.where(new, 1 - crossing, crossing)
            fraction = xp.where(old == new, old.astype(xp.float32), xp.clip(fraction, 0, 1))
            self.person_seconds[k] = self.person_seconds[k] + self.weights * fraction * dt
        self.previous = xp.array(depth)
        self.t = float(t_s)

    def device_arrays(self):
        return (self.previous, *self.person_seconds)

    def cell_person_hours(self):
        host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
        return np.stack([host(a).astype(np.float64) / 3600 for a in self.person_seconds])

    def summary(self, classes=None):
        values = self.cell_person_hours()
        result = {"thresholds_m": self.thresholds.tolist(), "person_hours": values.sum(axis=1).tolist(),
                  "t0_s": self.t0, "t_end_s": self.t,
                  "rule": "fixed population; linear depth interpolation per solver step; potential exposure, not welfare"}
        if classes is not None:
            labels = np.asarray(classes, dtype=int)
            result["person_hours_by_class"] = [np.bincount(labels, weights=row).tolist() for row in values]
        return result


def interaction(e0, ea, eb, eab):
    """Adverse non-additivity on the declared outcome scale, not added harm."""
    return np.asarray(eab) - np.asarray(ea) - np.asarray(eb) + np.asarray(e0)


def threshold_reference(h0, ha, hb):
    """Diagnostic additive-depth field; may be negative, never silently clipped."""
    return np.asarray(ha) + np.asarray(hb) - np.asarray(h0)


def factorial_snapshot_metrics(times_s, depths, people, thresholds=(.05, .15, .30)):
    """Compute all E and the threshold reference at ONE common snapshot cadence.

    Do not subtract a snapshot-based null from solver-step integrated exposure.
    Inputs map the exact four keys 0/A/B/AB to aligned (time, cell) arrays.
    """
    t = np.asarray(times_s, float)
    if set(depths) != {"0", "A", "B", "AB"} or t.ndim != 1 or len(t) < 2 or (np.diff(t) <= 0).any():
        raise ValueError("four aligned depth histories and increasing times required")
    arrays = {k: np.asarray(v) for k, v in depths.items()}
    shape = (len(t), len(people))
    if any(a.shape != shape or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("depth histories must be finite and aligned (time, cell)")
    arrays["additive_depth_reference"] = threshold_reference(arrays["0"], arrays["A"], arrays["B"])
    totals = {}
    for name, values in arrays.items():
        e = ExposureIntegrator(np, people, values[0], t[0], thresholds)
        for ti, hi in zip(t[1:], values[1:]):
            e.update(hi, ti)
        totals[name] = np.asarray(e.summary()["person_hours"])
    observed = interaction(totals["0"], totals["A"], totals["B"], totals["AB"])
    null = interaction(totals["0"], totals["A"], totals["B"], totals["additive_depth_reference"])
    return {"thresholds_m": list(thresholds), "snapshot_times_s": t.tolist(),
            "person_hours": {k: v.tolist() for k, v in totals.items()},
            "interaction": observed.tolist(), "threshold_reference_interaction": null.tolist(),
            "interaction_minus_threshold_reference": (observed - null).tolist(),
            "actual_AB_minus_baseline": (totals["AB"] - totals["0"]).tolist(),
            "rule": "all terms use identical snapshot cadence and linear depth interpolation; no clipping of additive depths"}
