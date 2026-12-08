"""Benchmark: memory-bandwidth probe and triangular surface step throughput.

Usage:
    python benchmarks/bench_surface_step.py --backend mlx|cupy|numpy [--sizes 100000 1000000]
        [--flux-lines N]   # N control sections (each a full-height cut), accumulated every step

Reports, per backend:
  * probe_gbps: achieved bandwidth of a float32 triad a = b + s*c (STREAM-like)
  * for each mesh size: ms per step, million cell-updates per second (Mcups),
    and an estimate of bytes moved per cell-update (rough) to relate to the probe.
Output is one JSON object on stdout, for tracking in benchmarks/results/.
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    build_triangular_surface_topology,
    step_triangular_surface,
    triangular_topology_to_backend,
)


def _sync(backend_name: str, *arrays) -> None:
    if backend_name == "mlx":
        import mlx.core as mx

        mx.eval(*arrays)
    elif backend_name == "cupy":
        import cupy as cp

        cp.cuda.Device().synchronize()


def bandwidth_probe(backend_name: str, n: int = 50_000_000, repeats: int = 20) -> float:
    xp = get_array_backend(BackendConfig(name=backend_name)).xp
    b = xp.ones((n,), dtype=xp.float32)
    c = xp.ones((n,), dtype=xp.float32)
    a = b + 0.5 * c
    _sync(backend_name, a)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        a = b + 0.5 * c
        _sync(backend_name, a)
        best = min(best, time.perf_counter() - t0)
    return 3 * 4 * n / best / 1e9  # read b, c; write a


def grid_mesh(n_triangles: int, dx: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    side = max(2, int(np.sqrt(n_triangles / 2)))
    nx = ny = side
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return nodes, tris


def bench_step(backend_name: str, n_triangles: int, steps: int, wet_fraction: float,
               reorder: bool = False, mesh_path: str | None = None, order: int = 1,
               infiltration: bool = False, flux_lines: int = 0) -> dict:
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    if mesh_path:
        from floodastra.io.mike_mesh import read_mike_mesh

        mesh = read_mike_mesh(mesh_path)
        nodes, tris = mesh.nodes_xy, mesh.triangles
    else:
        nodes, tris = grid_mesh(n_triangles)
    if reorder:
        from floodastra.mesh.reorder import morton_cell_order

        tris = tris[morton_cell_order(nodes, tris)]
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = 0.001 * cx
    h0 = np.where(cx < cx.max() * wet_fraction, 0.5, 0.0).astype(np.float32)
    t_build = time.perf_counter()
    from dataclasses import replace

    topology = triangular_topology_to_backend(
        replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.03),
                spatial_order=order), backend
    )
    build_s = time.perf_counter() - t_build
    state = TriangularSurfaceState(
        h_m=xp.asarray(h0),
        hu_m2ps=xp.zeros(h0.shape, dtype=xp.float32),
        hv_m2ps=xp.zeros(h0.shape, dtype=xp.float32),
    )
    forcing = TriangularSurfaceForcing()
    soil = None
    if infiltration:  # per-cell parameters (two land-cover classes), as a case would set them
        from floodastra.physics.soil_infiltration import InfiltrationParams, SoilInfiltration

        cover = (np.arange(h0.shape[0]) % 3 == 0).astype(np.int64)
        params = InfiltrationParams.from_classes(cover, {0: (1.7e-5, 1.7e-6, 1.1e-3, 0.03),
                                                         1: (1.7e-5, 1.7e-6, 1.1e-3, 0.0)})
        soil = SoilInfiltration(params, topology.cell_area_m2, xp)

    acc = None
    line_edges = 0
    if flux_lines > 0:  # N vertical cuts across the mesh, as a case would define them from cell sets
        from floodastra.outputs.flux_lines import ControlSectionAccounting, ControlSections, FluxLine

        host_topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed)
        cuts = np.linspace(cx.min(), cx.max(), flux_lines + 2)[1:-1]
        lines = [FluxLine.from_cells(f"x{k}", host_topo, cx < x) for k, x in enumerate(cuts)]
        line_edges = int(sum(line.edges.size for line in lines))
        acc = ControlSectionAccounting(ControlSections(lines=lines), xp, int(host_topo.edge_length_m.shape[0]))

    def advance(state):
        if acc is not None:
            state, diag = step_triangular_surface(state, topology, forcing, timestep_s=0.05,
                                                  probe_edges=acc.probe_edges)
            acc.add_line_volumes(diag.probe_edge_volume_m3)
        else:
            state, _ = step_triangular_surface(state, topology, forcing, timestep_s=0.05)
        if soil is not None:
            h, hu, hv, _ = soil.apply(state.h_m, state.hu_m2ps, state.hv_m2ps, 0.05)
            state = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
        return state

    extra = (lambda: acc.device_arrays()) if acc is not None else (lambda: ())
    for _ in range(5):  # warm-up (compilation, allocation)
        state = advance(state)
    _sync(backend_name, state.h_m, *extra())
    t0 = time.perf_counter()
    for _ in range(steps):
        state = advance(state)
    _sync(backend_name, state.h_m, *extra())
    elapsed = time.perf_counter() - t0
    n = int(tris.shape[0])
    return {
        "triangles": n,
        "steps": steps,
        "wet_fraction_initial": wet_fraction,
        "reordered": reorder,
        "order": order,
        "infiltration": infiltration,
        "flux_lines": flux_lines,
        "flux_line_edges": line_edges,
        "topology_build_s": round(build_s, 3),
        "ms_per_step": round(1e3 * elapsed / steps, 3),
        "mcups": round(n * steps / elapsed / 1e6, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=["numpy", "mlx", "cupy"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[100_000, 1_000_000, 4_000_000])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--wet-fraction", type=float, default=0.3)
    parser.add_argument("--reorder", action="store_true", help="Morton-order cells first")
    parser.add_argument("--order", type=int, default=1, choices=[1, 2])
    parser.add_argument("--mike-mesh", default=None, help="benchmark on a MIKE .mesh file instead")
    parser.add_argument("--infiltration", action="store_true",
                        help="apply the soil-infiltration operator after each step")
    parser.add_argument("--flux-lines", type=int, default=0,
                        help="accumulate N control sections (full-height cuts) every step")
    args = parser.parse_args()
    result = {
        "backend": args.backend,
        "host": platform.node(),
        "machine": platform.machine(),
        "probe_gbps": round(bandwidth_probe(args.backend), 1),
        "runs": [bench_step(args.backend, n, args.steps, args.wet_fraction, args.reorder, args.mike_mesh, args.order,
                            args.infiltration, args.flux_lines) for n in args.sizes],
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
