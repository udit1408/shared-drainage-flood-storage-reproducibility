"""Benchmark: full coupled step (2D surface + 1D network + bank coupling + forcing).

Synthetic domain: grid mesh of N triangles; a 1D creek chain running along y = -10 m
(outside the mesh) coupled to the bottom row of cells; a tide stage on the west edge,
a river inflow into the creek and point sources on the floodplain.

With --drain-links N a synthetic storm-drain tree of N links (inlet at every node, see
bench_drain_network.py) is coupled as well (ADR-0010). With --drain-npz PATH a case network
(DrainNetworkSpec field names, e.g. the Gurugram storm/trunk network) is coupled instead:
its node cells are used as given (they must exist in the synthetic mesh) and its node and
link levels are shifted so that each rim sits at the bed of its cell; the sub-step count
follows from the network geometry (ADR-0010).

Usage: python benchmarks/bench_coupled.py --backend mlx|cupy|numpy [--triangles 1000000] [--steps 200]
       [--drain-links 30000 | --drain-npz PATH]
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
    TriangularSurfaceState,
    build_triangular_surface_topology,
    triangular_topology_to_backend,
)
from floodastra.coupling.channel_surface import CoupledChannelSurface, couple_nodes_to_cells
from floodastra.forcing import (
    PointSource,
    StageBoundary,
    SurfaceForcingBuilder,
    TimeSeries,
    assign_boundary_code,
    boundary_edge_geometry,
    select_edges_near_polyline,
)
from floodastra.physics import network1d as n1


def _sync(name: str, x) -> None:
    if name == "mlx":
        import mlx.core as mx

        mx.eval(x)
    elif name == "cupy":
        import cupy as cp

        cp.cuda.Device().synchronize()


def case_drain_spec(path: str, bed: np.ndarray):
    """Case network on the synthetic mesh, levels shifted so that rim = bed of the node cell."""
    from floodastra.physics.drain_network import DrainNetworkSpec

    arrays = dict(np.load(path, allow_pickle=False))
    cell = arrays["node_cell"]
    if cell.max() >= bed.size:
        raise SystemExit(f"--drain-npz: node_cell up to {cell.max()} needs at least that many triangles")
    shift = np.where(cell >= 0, bed[np.maximum(cell, 0)] - arrays["node_rim_m"], 0.0)
    arrays["node_invert_m"] = arrays["node_invert_m"] + shift
    arrays["node_rim_m"] = arrays["node_rim_m"] + shift
    link_shift = 0.5 * (shift[arrays["link_from"]] + shift[arrays["link_to"]])
    for key in ("link_invert_m", "link_from_invert_m", "link_to_invert_m"):
        if key in arrays:
            arrays[key] = arrays[key] + link_shift
    return DrainNetworkSpec.from_arrays(arrays)


def build(name: str, n_triangles: int, n_nodes_1d: int, drain_links: int = 0, drain_npz: str | None = None):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    side = int(np.sqrt(n_triangles / 2))
    nx, ny, dx = side, side, 10.0
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    n_cells = tris.shape[0]
    centroids = nodes[tris].mean(axis=1)
    bed = 2.0 + 0.0005 * centroids[:, 0]
    topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.05,
                                                  boundary_mode="closed")
    geom = boundary_edge_geometry(nodes, tris)
    west = select_edges_near_polyline(geom, np.array([[0.0, 0.0], [0.0, ny * dx]]), tolerance_m=0.5)
    topo_host = assign_boundary_code(topo_host, west, "dirichlet_stage")
    tide = StageBoundary(west, TimeSeries(np.array([0.0, 22000.0, 44700.0]), np.array([2.5, 4.0, 2.5])))
    rng = np.random.default_rng(1)
    sources = [PointSource(tuple(rng.uniform(0, nx * dx, 2)), TimeSeries.constant(1.0)) for _ in range(8)]
    forcing = SurfaceForcingBuilder(topo_host, centroids, rainfall_mps=TimeSeries.constant(20e-3 / 3600),
                                    point_sources=sources, stage_boundaries=[tide])
    spacing = nx * dx / (n_nodes_1d - 1)
    sections = [n1.SectionTable.trapezoid(15.0, 2.0, invert_m=-0.0005 * i * spacing, height_m=4.0)
                for i in range(n_nodes_1d)]
    net_host = n1.chain_network(sections, spacing_m=spacing, manning_n=0.03)
    node_xy = np.column_stack([np.arange(n_nodes_1d) * spacing, np.full(n_nodes_1d, -10.0)])
    coupling = couple_nodes_to_cells(node_xy, np.full(n_nodes_1d, spacing), centroids,
                                     np.full(n_nodes_1d, 3.2), radius_m=max(17.0, 0.6 * spacing))
    topo = triangular_topology_to_backend(topo_host, backend)
    arr = n1.to_arrays(net_host, xp)
    inflow = np.zeros(n_nodes_1d, np.float32)
    inflow[-1] = 25.0
    drain = None
    if drain_links:
        from bench_drain_network import synthetic_spec

        drain, _ = synthetic_spec(drain_links, n_cells, np.random.default_rng(2), bed=bed)
    elif drain_npz:
        drain = case_drain_spec(drain_npz, bed)
    system = CoupledChannelSurface(topo, topo.cell_area_m2, forcing, arr, coupling, xp,
                                   node_inflow_m3ps=xp.array(inflow), drain_network=drain)
    surface = TriangularSurfaceState(h_m=xp.zeros((n_cells,), dtype=xp.float32),
                                     hu_m2ps=xp.zeros((n_cells,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n_cells,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.full((n_nodes_1d,), 3.0, dtype=xp.float32)),
                          xp.zeros((n_nodes_1d - 1,), dtype=xp.float32))
    return system, surface, net, n_cells


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=["numpy", "mlx", "cupy"])
    parser.add_argument("--triangles", type=int, default=1_000_000)
    parser.add_argument("--nodes-1d", type=int, default=400)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--drain-links", type=int, default=0)
    parser.add_argument("--drain-npz", default=None, help="couple a case drain network instead")
    args = parser.parse_args()
    system, surface, net, n_cells = build(args.backend, args.triangles, args.nodes_1d, args.drain_links,
                                         args.drain_npz)
    t = 0.0
    for _ in range(5):
        surface, net = system.step(surface, net, t, args.dt)
        t += args.dt
    _sync(args.backend, surface.h_m)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        surface, net = system.step(surface, net, t, args.dt)
        t += args.dt
    _sync(args.backend, surface.h_m)
    elapsed = time.perf_counter() - t0
    print(json.dumps({"backend": args.backend, "host": platform.node(), "triangles": n_cells,
                      "nodes_1d": args.nodes_1d, "pairs": int(system.coupling.node.size),
                      "drain_links": args.drain_links if system.drain is None else system.drain.n_links,
                      "drain_network": args.drain_npz or ("synthetic" if args.drain_links else None),
                      "drain_substeps": 0 if system.drain is None else system.drain.substeps(args.dt),
                      "ms_per_coupled_step": round(1e3 * elapsed / args.steps, 3),
                      "mcups_2d": round(n_cells * args.steps / elapsed / 1e6, 1)}, indent=1))


if __name__ == "__main__":
    main()
