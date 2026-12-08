"""Coupled run loop (``floodastra.cases.coupled_runner``)."""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.cases import RunOutputs, RunSchedule, run_coupled
from floodastra.physics import network1d as n1

from test_lts import BACKENDS, _coupled, _host  # noqa: E402


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("lts", [1, 3])
def test_runner_closes_the_mass_balance_and_honours_breaks(name: str, lts: int) -> None:
    system, surface, net, _ = _coupled(name, lts)
    xp = system.xp
    seen = []

    def inflow(t):
        seen.append(t)
        q = np.zeros(11, np.float32)
        q[0] = 0.5 if t < 100.0 else 2.0
        return xp.array(q)

    res = run_coupled(system, surface, net, RunSchedule(0.0, 240.0, breaks=(100.0,), node_inflow_fn=inflow,
                                                       output_interval_s=60.0),
                      RunOutputs(link_groups={"outlet": [9]}, timeline_node_levels=True))
    assert res.t_s == pytest.approx(240.0)
    assert any(abs(t - 100.0) < 1e-9 for t in seen)            # a step lands on the break
    assert len(seen) == 2
    assert res.timeline["t"] == pytest.approx([60.0, 120.0, 180.0, 240.0])
    assert abs(res.mass["residual_over_throughput"]) < 2e-5
    assert res.ledger["network_inflow_m3"] == pytest.approx(0.5 * 100.0 + 2.0 * 140.0, rel=1e-6)
    h = _host(res.surface.h_m, name)
    assert np.all(_host(res.maxima["depth_m"], name) >= h - 1e-7)
    lv = _host(n1.level_from_volume(system.network, res.net.volume_m3), name)
    assert np.all(_host(res.maxima["node_level_m"], name) >= lv - 1e-6)
    assert res.maxima["q_outlet_m3ps"] >= max(res.timeline["q_outlet"]) - 1e-6
    assert len(res.timeline["node_level"]) == 4


def test_runner_matches_a_hand_written_loop() -> None:
    system, surface, net, _ = _coupled("numpy", 1)
    res = run_coupled(system, surface, net, RunSchedule(0.0, 120.0, max_dt_s=2.0, output_interval_s=1e9))
    system2, s2, n2, _ = _coupled("numpy", 1)
    t, k, dt = 0.0, 0, 2.0
    mh = s2.h_m
    while t < 120.0 - 1e-6:
        if k % 10 == 0:
            dt = min(system2.stable_dt(s2) * 0.9, 2.0)
        step = min(dt, 120.0 - t)
        s2, n2 = system2.step(s2, n2, t, step)
        mh = np.maximum(mh, s2.h_m)
        t += step
        k += 1
    assert res.steps == k
    np.testing.assert_array_equal(res.surface.h_m, s2.h_m)
    np.testing.assert_array_equal(res.maxima["depth_m"], mh)
