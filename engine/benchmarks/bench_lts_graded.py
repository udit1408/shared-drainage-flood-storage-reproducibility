"""Benchmark: two-level local time stepping (ADR-0014) on a synthetic graded mesh.

The mesh imitates a graded full-watershed mesh: cell size 5 m along a drain corridor, growing to
100 m away from it (20x range), about 0.6-0.9 M triangles. A flood wave from a breach of the
corridor plus rain on the slope; order 2, CFL 0.65, driver dt = 0.9 x stable dt refreshed every
10 steps (the Surat / Navsari driver pattern).

    python benchmarks/bench_lts_graded.py --backend mlx [--target-cells 800000] [--sim-s 600]

Runs the global step and LTS (ratio 2 and auto) for the same simulated time and reports wall time
per simulated second, macro steps, LTS level statistics, and the max-depth and final-depth
differences against the global run. One JSON object on stdout.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    build_triangular_surface_topology,
    stable_triangular_timestep_s,
    step_triangular_surface,
    triangular_topology_to_backend,
)
from floodastra.stepping.lts import LocalTimeStepper, LtsOptions


def graded_axis(length: float, fine: float, coarse: float, centre: float, growth: float = 1.08) -> np.ndarray:
    """Node coordinates on [0, length]: spacing `fine` at `centre`, growing geometrically to `coarse`."""
    def side(extent: float) -> np.ndarray:
        out, x, dx = [0.0], 0.0, fine
        while x < extent:
            x += dx
            out.append(x)
            dx = min(dx * growth, coarse)
        return np.array(out)

    left = centre - side(centre)[::-1]
    right = centre + side(length - centre)[1:]
    xs = np.concatenate([left, right])
    return np.clip(xs, 0.0, length)


def build(target_cells: int):
    for length in np.linspace(8000.0, 80000.0, 73):
        xs = graded_axis(length, 5.0, 100.0, 0.5 * length)
        ys = graded_axis(length, 5.0, 100.0, 0.5 * length)
        ys = np.unique(ys)
        xs = np.unique(xs)
        if 2 * (xs.size - 1) * (ys.size - 1) >= target_cells:
            break
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    cen = nodes[tris].mean(axis=1)
    mid = 0.5 * length
    dist = np.hypot(cen[:, 0] - mid, cen[:, 1] - mid)
    bed = 0.001 * dist + 0.5 * np.exp(-((cen[:, 1] - mid) / 300.0) ** 2) * np.sin(cen[:, 0] / 700.0)
    corridor = (np.abs(cen[:, 0] - mid) < 60.0) | (np.abs(cen[:, 1] - mid) < 60.0)
    bed = np.where(corridor, bed - 2.0, bed).astype(np.float32)
    h0 = np.where(corridor & (dist < 0.3 * length), 2.5, 0.0).astype(np.float32)
    host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.035,
                                             boundary_mode="outflow")
    return replace(host, spatial_order=2), h0, length


def sync(name: str, *arrays) -> None:
    if name == "mlx":
        import mlx.core as mx

        mx.eval(*arrays)
    elif name == "cupy":
        import cupy as cp

        cp.cuda.Device().synchronize()


def host(x, name: str) -> np.ndarray:
    return np.asarray(x.get() if hasattr(x, "get") else x)


def run(name: str, topo, h0, sim_s: float, lts: LtsOptions | None, cfl: float):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    n = h0.shape[0]
    state = TriangularSurfaceState(xp.array(h0), xp.zeros((n,), dtype=xp.float32), xp.zeros((n,), dtype=xp.float32))
    forcing = TriangularSurfaceForcing(rainfall_rate_mps=50.0 / 3.6e6)
    stepper = None if lts is None else LocalTimeStepper(topo, lts, cfl=cfl)
    hmax = state.h_m
    t, k, dt = 0.0, 0, 0.0
    sync(name, state.h_m)
    t0 = time.time()
    while t < sim_s - 1e-9:
        if k % 10 == 0:
            dt = 0.9 * (stable_triangular_timestep_s(topo, state, cfl=cfl) if stepper is None
                        else stepper.stable_dt(state))
        step = min(dt, sim_s - t)
        if stepper is None:
            state, _ = step_triangular_surface(state, topo, forcing, step)
        else:
            state, _ = stepper.step(state, forcing, step)
        hmax = xp.maximum(hmax, state.h_m if stepper is None else stepper.step_max_depth_m)
        sync(name, hmax)
        t += step
        k += 1
    wall = time.time() - t0
    info = {"steps": k, "wall_s": round(wall, 2), "wall_per_sim_s": wall / sim_s, "ms_per_step": 1e3 * wall / k}
    if stepper is not None:
        info["lts"] = stepper.history[-1]
        info["relevels"] = stepper.relevels
        info["guard_relevels"], info["guard_splits"] = stepper.guard_relevels, stepper.guard_splits
    return info, host(state.h_m, name), host(hmax, name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="mlx")
    p.add_argument("--target-cells", type=int, default=800000)
    p.add_argument("--sim-s", type=float, default=600.0)
    p.add_argument("--cfl", type=float, default=0.65)
    a = p.parse_args()
    host_topo, h0, length = build(a.target_cells)
    backend = get_array_backend(BackendConfig(name=a.backend))
    topo = triangular_topology_to_backend(host_topo, backend)
    L = np.asarray(host_topo.characteristic_length_m)
    out = {"backend": a.backend, "cells": int(h0.size), "domain_m": length, "sim_s": a.sim_s, "cfl": a.cfl,
           "char_length_m": {"min": float(L.min()), "median": float(np.median(L)), "max": float(L.max())}}
    ref, h_ref, m_ref = run(a.backend, topo, h0, a.sim_s, None, a.cfl)
    out["global"] = ref
    for label, opts in (("lts_ratio2", LtsOptions(ratio=2)), ("lts_auto", LtsOptions(auto_ratio=True))):
        info, h, m = run(a.backend, topo, h0, a.sim_s, opts, a.cfl)
        wet = (m_ref > 0.05) | (m > 0.05)
        both = (m_ref > 0.05) & (m > 0.05)
        info["speedup"] = ref["wall_per_sim_s"] / info["wall_per_sim_s"]
        info["max_depth_diff_m"] = {"max": float(np.abs(m - m_ref).max()),
                                    "rmse": float(np.sqrt(np.mean((m - m_ref) ** 2))),
                                    "csi_0.05m": float(both.sum() / max(wet.sum(), 1))}
        info["final_depth_max_diff_m"] = float(np.abs(h - h_ref).max())
        out[label] = info
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
