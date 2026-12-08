"""Coupled 1D-2D run loop (``CoupledChannelSurface``) with maxima, a timeline and a mass ledger.

The loop the case drivers (Surat ``run_case``, Navsari ``speed/run_variant.py``) each carried, in
the engine so that a case is configuration only:

- time step: ``dt_safety x system.stable_dt`` (the LTS macro step with ``lts_levels``), refreshed
  every ``dt_refresh_steps`` steps, capped by ``max_dt_s``; steps land exactly on the schedule's
  ``breaks`` (forcing changes) and on the output times;
- piecewise-constant 1D node inflows (``node_inflow_fn(t)``, re-evaluated at each break);
- maxima on the device, updated every step: 2D depth (with the LTS sub-step maxima,
  ``lts.step_max_depth_m``), 1D node level, |link discharge| and the summed discharge of named link
  groups (e.g. outlets);
- a timeline every ``output_interval_s``: time, dt, steps, wall time, group discharges, node levels
  (optional);
- the mass balance in float64 on the host: (surface + network volume change) against rain on the
  surface and on the nodes, the 2D boundary and 1D fixed-level inflows, infiltration and the storm
  drain terms; ``residual_over_throughput`` uses the gross volumes moved.

Validation: ``tests/analytic/test_coupled_runner.py`` (ledger closure, maxima against a hand loop,
breaks honoured, LTS sub-step maxima). The loop is the drivers' loop; results equal a hand-written
loop with the same dt policy.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from floodastra.physics import network1d as n1


def _host(a: Any) -> np.ndarray:
    return np.asarray(a.get() if hasattr(a, "get") else a)


@dataclass
class RunSchedule:
    t0_s: float
    t_end_s: float
    max_dt_s: float = 2.0
    dt_safety: float = 0.9
    dt_refresh_steps: int = 10
    breaks: tuple[float, ...] = ()                    # times the steps must land on (forcing changes)
    node_inflow_fn: Callable[[float], Any] | None = None   # t -> backend array (m3/s per node) or None
    output_interval_s: float = 60.0


@dataclass
class RunOutputs:
    link_groups: dict[str, Any] = field(default_factory=dict)   # name -> link indices (summed discharge)
    timeline_node_levels: bool = False


@dataclass
class RunResult:
    surface: Any
    net: Any
    t_s: float
    steps: int
    wall_s: float
    maxima: dict[str, Any]
    timeline: dict[str, list]
    ledger: dict[str, float]
    mass: dict[str, float]
    dt_s: dict[str, float]


def _volumes(system: Any, surface: Any, net: Any) -> tuple[float, float]:
    area = _host(system.surface_storage_area_m2).astype(np.float64)
    s = float(_host(surface.h_m).astype(np.float64) @ area)
    v = float(_host(net.volume_m3).astype(np.float64).sum())
    return s, v


def run_coupled(system: Any, surface: Any, net: Any, schedule: RunSchedule, outputs: RunOutputs | None = None,
                on_output: Callable[[float, dict], None] | None = None) -> RunResult:
    """Advance ``system`` from ``schedule.t0_s`` to ``schedule.t_end_s``; see the module docstring."""
    xp = system.xp
    out = outputs or RunOutputs()
    sch = schedule
    groups = {k: xp.array(np.asarray(v, np.int32)) for k, v in out.link_groups.items()}
    s0, v0 = _volumes(system, surface, net)
    led0 = dict(system.ledger)
    drain0 = led0.get("drain_storage_m3", 0.0)
    max_h = surface.h_m
    max_level = n1.level_from_volume(system.network, net.volume_m3)
    max_q = xp.abs(net.q_m3ps)
    max_g = {k: xp.sum(xp.take(net.q_m3ps, i)) for k, i in groups.items()}
    breaks = sorted(b for b in sch.breaks if sch.t0_s < b < sch.t_end_s)
    timeline: dict[str, list] = {"t": [], "dt": [], "steps": [], "wall": [], **{f"q_{k}": [] for k in groups}}
    if out.timeline_node_levels:
        timeline["node_level"] = []
    t, steps, dt = sch.t0_s, 0, sch.max_dt_s
    next_out = sch.t0_s + sch.output_interval_s
    inflow_t = None
    dts: list[float] = []
    lts = getattr(system, "lts", None)
    w0 = time.time()
    while t < sch.t_end_s - 1e-6:
        if steps % sch.dt_refresh_steps == 0:
            dt = min(system.stable_dt(surface) * sch.dt_safety, sch.max_dt_s)
        nxt = min([b for b in breaks if b > t + 1e-9] + [next_out, sch.t_end_s])
        step = min(dt, nxt - t)
        if sch.node_inflow_fn is not None:
            seg = max([b for b in breaks if b <= t + 1e-9] + [sch.t0_s])
            if seg != inflow_t:
                system.node_inflow_m3ps = sch.node_inflow_fn(t)
                system.__dict__.pop("_inflow_total", None)
                inflow_t = seg
        surface, net = system.step(surface, net, t, step)
        t += step
        steps += 1
        dts.append(step)
        max_h = xp.maximum(max_h, surface.h_m)
        if lts is not None and getattr(lts, "step_max_depth_m", None) is not None:
            max_h = xp.maximum(max_h, lts.step_max_depth_m)
        level = n1.level_from_volume(system.network, net.volume_m3)
        max_level = xp.maximum(max_level, level)
        max_q = xp.maximum(max_q, xp.abs(net.q_m3ps))
        gq = {k: xp.sum(xp.take(net.q_m3ps, i)) for k, i in groups.items()}
        max_g = {k: xp.maximum(max_g[k], gq[k]) for k in groups}
        if xp.__name__ == "mlx.core":
            xp.eval(max_h, max_level, max_q, *max_g.values())
        if t >= next_out - 1e-6 or t >= sch.t_end_s - 1e-6:
            timeline["t"].append(t)
            timeline["dt"].append(dt)
            timeline["steps"].append(steps)
            timeline["wall"].append(time.time() - w0)
            for k in groups:
                timeline[f"q_{k}"].append(float(_host(gq[k])))
            if out.timeline_node_levels:
                timeline["node_level"].append(_host(level).astype(np.float32))
            if on_output is not None:
                on_output(t, {k: timeline[k][-1] for k in timeline if k != "node_level"})
            if t >= next_out - 1e-6:
                next_out += sch.output_interval_s
    wall = time.time() - w0
    s1, v1 = _volumes(system, surface, net)
    led = dict(system.ledger)
    d = {k: led.get(k, 0.0) - led0.get(k, 0.0) for k in led if isinstance(led.get(k), (int, float))}
    rain = d.get("sources_m3", 0.0) + d.get("network_inflow_m3", 0.0)
    inputs = (rain + d.get("surface_boundary_net_m3", 0.0) + d.get("network_boundary_in_m3", 0.0)
              - d.get("infiltration_m3", 0.0) - d.get("drain_outfall_m3", 0.0))
    drain_storage = led.get("drain_storage_m3", 0.0) - drain0
    residual = (s1 + v1 + drain_storage) - (s0 + v0) - inputs
    throughput = (abs(rain) + abs(d.get("surface_boundary_net_m3", 0.0)) + abs(d.get("network_boundary_in_m3", 0.0))
                  + abs(d.get("infiltration_m3", 0.0)) + abs(d.get("exchange_1d_to_2d_m3", 0.0))
                  + abs(d.get("drain_outfall_m3", 0.0)))
    dts_a = np.asarray(dts) if dts else np.zeros(1)
    return RunResult(
        surface=surface, net=net, t_s=t, steps=steps, wall_s=wall,
        maxima={"depth_m": max_h, "node_level_m": max_level, "abs_link_q_m3ps": max_q,
                **{f"q_{k}_m3ps": float(_host(v)) for k, v in max_g.items()}},
        timeline=timeline, ledger=led,
        mass={"surface_initial_m3": s0, "network_initial_m3": v0, "surface_final_m3": s1, "network_final_m3": v1,
              "inputs_m3": inputs, "residual_m3": residual,
              "residual_over_throughput": residual / throughput if throughput > 0 else math.nan},
        dt_s={"mean": float(dts_a.mean()), "min": float(dts_a.min()), "max": float(dts_a.max()),
              "median": float(np.median(dts_a))})
