"""Sensor weights native vs reference, bitwise, at evolved states (steps 1 and 100) of the full-step fixtures."""
import os, json, sys
from dataclasses import replace
import numpy as np, mlx.core as mx
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.shock_sensor import cell_shear_weights, cell_neighbors
from floodastra.core.triangular_backend import (build_triangular_surface_topology, triangular_topology_to_backend,
    TriangularSurfaceState, TriangularSurfaceForcing, step_triangular_surface)
from floodastra.kernels import metal_shock
out = {'cases': 0, 'bitwise': 0, 'max_ulp': 0, 'pack_bitwise': 0}
for nx in (8, 20):
    x = np.r_[0, np.cumsum(np.geomspace(1., 6., nx))]; xx, yy = np.meshgrid(x, np.arange(7)*2.)
    xy = np.c_[xx.ravel(), yy.ravel()]; ids = np.arange(len(xy)).reshape(7, nx+1)
    a, b, c, d = [v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    tri = np.r_[np.c_[a, b, d], np.c_[a, d, c]]; n = len(tri)
    for mode in ('cell_edges', 'edge_grad'):
        for seed in range(8):
            rng = np.random.default_rng(seed); active = (rng.random(n) > .08).astype(np.float32)
            host = build_triangular_surface_topology(xy, tri, bed_elevation_m=rng.uniform(0, .5, n).astype(np.float32),
                active_mask=active, manning_n=.03, storage_porosity=rng.uniform(.2, 1., n).astype(np.float32),
                derive_edge_open_fraction_from_storage=True)
            host = replace(host, spatial_order=2)
            if mode == 'edge_grad': host = replace(host, cell_edges=None)
            topo = triangular_topology_to_backend(host, get_array_backend(BackendConfig(name='mlx')))
            h = (rng.uniform(0, 2, n)*active).astype(np.float32); h[::11] = 0
            st = TriangularSurfaceState(*(mx.array(v) for v in (h, h*rng.normal(0, 2, n).astype(np.float32), h*rng.normal(0, 2, n).astype(np.float32))))
            os.environ['FLOODASTRA_METAL_SHOCK'] = '0'
            for step in range(100):
                st, _ = step_triangular_surface(st, topo, TriangularSurfaceForcing(), .001)
                mx.eval(st.h_m, st.hu_m2ps, st.hv_m2ps)
                if step + 1 in (1, 100):
                    os.environ['FLOODASTRA_METAL_SHOCK'] = '0'; ref = np.asarray(cell_shear_weights(st, topo, 1e-5, mx))
                    nat = np.asarray(metal_shock.weights(st, topo, cell_neighbors(topo, mx), 1e-5, 9.80665))
                    g8 = mx.array(np.random.default_rng(step).normal(size=8*n).astype(np.float32))
                    packed = np.asarray(metal_shock.into_grad(st, topo, g8, 1e-5, 9.80665)).reshape(n, 9)
                    concat = np.concatenate([np.asarray(g8).reshape(n, 8), ref[:, None]], axis=1)
                    u = np.abs(nat.view(np.int32).astype(np.int64) - ref.view(np.int32).astype(np.int64))
                    out['cases'] += 1; out['bitwise'] += int(u.max() == 0); out['max_ulp'] = max(out['max_ulp'], int(u.max()))
                    out['pack_bitwise'] += int(np.array_equal(packed.view(np.int32), concat.view(np.int32)))
                    out.setdefault('weights_below_1', []).append(int((ref < 1).sum()))
print(json.dumps({k: v for k, v in out.items() if k != 'weights_below_1'} | {'min_cells_with_weight_below_1': min(out['weights_below_1']), 'max_cells_with_weight_below_1': max(out['weights_below_1'])}))
