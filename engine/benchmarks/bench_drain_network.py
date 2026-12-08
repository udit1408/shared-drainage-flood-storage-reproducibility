"""Benchmark: storm-drain network step (inlet exchange, links, outfalls, surcharge return).

Measures the drain operator alone on a surface of --cells cells, per sub-step, and the
stable sub-step it selects. Two networks:

- synthetic (default): a tree of --links links (ternary, outfall at the root), circular
  0.6 m pipes of 30 m, one inlet per non-outfall node at a random cell;
- --case-npz PATH: arrays with the DrainNetworkSpec field names (e.g. the Gurugram
  storm/trunk network), inlets at every non-outfall node, cells taken from node_cell.

With --substeps N each timed iteration is one surface step of N sub-steps, run the way the
coupled driver runs them (``DrainNetwork.advance`` when the engine has it, else N calls of
``step``), with one host sync per surface step.

Usage: python benchmarks/bench_drain_network.py --backend numpy|mlx|cupy [--links 30000]
       [--cells 1000000] [--steps 50] [--case-npz PATH] [--link-storage] [--min-node-area 0]
       [--substeps N]
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.physics.drain_network import DrainNetwork, DrainNetworkSpec


def _sync(name: str, *xs) -> None:
    if name == "mlx":
        import mlx.core as mx

        mx.eval(*xs)
    elif name == "cupy":
        import cupy as cp

        cp.cuda.Device().synchronize()


def synthetic_spec(n_links: int, n_cells: int, rng: np.random.Generator,
                   bed: np.ndarray | None = None) -> tuple[DrainNetworkSpec, np.ndarray]:
    n = n_links + 1
    parent = np.maximum((np.arange(n) - 1) // 3, 0)
    depth = np.zeros(n, np.int64)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    bed = rng.uniform(10.0, 12.0, n_cells) if bed is None else np.asarray(bed, dtype=np.float64)
    cells = rng.choice(n_cells, n, replace=False)
    inv = bed[cells] - 2.0 - 0.05 * (depth.max() - depth)              # 2 m cover, falling to the root
    rim = bed[cells]
    spec = DrainNetworkSpec(
        node_invert_m=inv, node_rim_m=np.maximum(rim, inv + 0.5), node_storage_area_m2=np.full(n, 1.5),
        node_cell=cells, node_is_outfall=np.arange(n) == 0,
        link_from=np.arange(1, n), link_to=parent[1:], link_length_m=np.full(n_links, 30.0),
        link_manning_n=np.full(n_links, 0.014), link_geometry_code=np.ones(n_links, np.int64),
        link_diameter_m=np.full(n_links, 0.6), link_storage_to_nodes=True, initial_node_depth_m=0.2)
    return spec, bed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--links", type=int, default=30000)
    ap.add_argument("--cells", type=int, default=1_000_000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--case-npz", default=None)
    ap.add_argument("--link-storage", action="store_true")
    ap.add_argument("--min-node-area", type=float, default=0.0)
    ap.add_argument("--surface-dt", type=float, default=1.0, help="2D step used to report sub-steps")
    ap.add_argument("--substeps", type=int, default=0, help="time surface steps of N sub-steps (driver path)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    xp = get_array_backend(BackendConfig(name=args.backend)).xp
    if args.case_npz:
        arrays = np.load(args.case_npz, allow_pickle=False)
        n_cells = max(args.cells, int(arrays["node_cell"].max()) + 1)
        spec = DrainNetworkSpec.from_arrays(arrays, link_storage_to_nodes=args.link_storage,
                                            min_node_storage_area_m2=args.min_node_area)
        bed = np.full(n_cells, 0.0)
        bed[arrays["node_cell"]] = arrays["node_rim_m"]
    else:
        n_cells = args.cells
        spec, bed = synthetic_spec(args.links, n_cells, rng)
    area = xp.array(np.full(n_cells, 50.0, np.float32))
    drain = DrainNetwork(spec, area, xp.array(bed.astype(np.float32)), xp)
    h = xp.array(rng.uniform(0.0, 0.1, n_cells).astype(np.float32))
    hu = xp.zeros((n_cells,), dtype=xp.float32)
    hv = xp.zeros((n_cells,), dtype=xp.float32)
    t0 = time.perf_counter()
    dt_stable = drain.stable_dt()
    t_stable = time.perf_counter() - t0
    sub = min(dt_stable, args.surface_dt)
    for _ in range(3):                                                  # warm-up
        h, hu, hv, dv = drain.step(h, hu, hv, 0.0, sub)
    _sync(args.backend, h, *drain.device_arrays())
    if args.substeps > 0:
        def surface_step(h, hu, hv):
            if hasattr(drain, "advance"):
                return drain.advance(h, hu, hv, 0.0, sub, args.substeps)
            for _ in range(args.substeps):
                h, hu, hv, dv = drain.step(h, hu, hv, 0.0, sub)
            return h, hu, hv, dv

        h, hu, hv, dv = surface_step(h, hu, hv)
        _sync(args.backend, h, hu, hv, *drain.device_arrays(), *dv.values())
        t0 = time.perf_counter()
        for _ in range(args.steps):
            h, hu, hv, dv = surface_step(h, hu, hv)
            _sync(args.backend, h, hu, hv, *drain.device_arrays(), *dv.values())
        per_surface = (time.perf_counter() - t0) / args.steps
        per = per_surface / args.substeps
    else:
        t0 = time.perf_counter()
        for _ in range(args.steps):
            h, hu, hv, dv = drain.step(h, hu, hv, 0.0, sub)
            _sync(args.backend, h, hu, hv, *drain.device_arrays(), *dv.values())
        per = (time.perf_counter() - t0) / args.steps
    out = {
        "backend": args.backend, "host": platform.node(), "cells": n_cells, "nodes": drain.n_nodes,
        "links": drain.n_links, "inlets": drain.n_inlets, "network": args.case_npz or "synthetic",
        "stable_dt_s": dt_stable, "substeps_per_surface_step": int(np.ceil(args.surface_dt / dt_stable)),
        "surface_dt_s": args.surface_dt, "ms_per_substep": 1e3 * per,
        "ms_per_surface_step": 1e3 * per * int(np.ceil(args.surface_dt / dt_stable)),
        "ms_stable_dt_refresh": 1e3 * t_stable,
        "timed_substeps_per_iteration": args.substeps or 1,
        "fused": bool(getattr(drain, "fused", False)),
    }
    if args.substeps > 0:
        out["ms_per_timed_surface_step"] = 1e3 * per_surface
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
