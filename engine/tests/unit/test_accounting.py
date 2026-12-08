"""General class accounting: hand-computable values."""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.outputs.accounting import EventMaxTracker, PolygonBudget, class_summary, compare_fields


def test_class_summary_and_comparison_hand_values() -> None:
    classes = np.array([0, 0, 1, 1, 2, -1])
    area = np.array([10.0, 10.0, 20.0, 20.0, 5.0, 100.0])
    base = np.array([0.0, 0.2, 0.5, 0.01, 1.0, 9.0])
    scen = np.array([0.3, 0.1, 0.4, 0.2, 0.0, 9.0])
    s = class_summary(base, classes, area, 3, threshold_m=0.05)
    assert np.allclose(s["area_m2"], [10.0, 20.0, 5.0])
    assert np.allclose(s["volume_m3"], [2.0, 10.2, 5.0])
    c = compare_fields(scen, base, classes, area, 3, threshold_m=0.05)
    assert np.allclose(c["net_area_change_m2"], [10.0, 20.0, -5.0])
    assert np.allclose(c["net_volume_change_m3"], [2.0, -10.2 + 12.0, -5.0])
    assert np.allclose(c["gross_newly_flooded_area_m2"], [10.0, 20.0, 0.0])
    assert np.allclose(c["gross_newly_dry_area_m2"], [0.0, 0.0, 5.0])
    assert np.allclose(c["gross_volume_increase_m3"], [3.0, 3.8, 0.0])
    assert np.allclose(c["gross_volume_decrease_m3"], [1.0, 2.0, 5.0])
    # net = increase - decrease, per class
    assert np.allclose(c["net_volume_change_m3"], c["gross_volume_increase_m3"] - c["gross_volume_decrease_m3"])


def test_event_max_and_polygon_budget_numpy() -> None:
    tracker = EventMaxTracker(np, 3)
    tracker.update(np.array([0.1, 0.5, 0.0], np.float32), 10.0)
    tracker.update(np.array([0.3, 0.2, 0.0], np.float32), 20.0)
    assert np.allclose(tracker.max_depth_m, [0.3, 0.5, 0.0])
    assert np.allclose(tracker.time_of_max_s, [20.0, 10.0, 0.0])
    budget = PolygonBudget(np, np.array([0, 0, 1]), np.array([2.0, 2.0, 4.0], np.float32), 2)
    budget.record(np.array([1.0, 0.0, 0.5], np.float32), 0.0)
    budget.record(np.array([1.0, 1.0, 0.25], np.float32), 60.0)
    assert np.allclose(budget.volumes_m3[0], [2.0, 2.0])
    assert np.allclose(budget.net_inflow_m3(), [[2.0, -1.0]])
    assert pytest.approx(budget.times_s) == [0.0, 60.0]
