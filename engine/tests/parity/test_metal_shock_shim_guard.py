"""CPU-only: an mlx.core stand-in flagged __floodastra_cupy_shim__ must never reach metal_shock."""
import types

import numpy as np

from floodastra.core.shock_sensor import cell_shear_weights
from floodastra.core.triangular_backend import TriangularSurfaceState, build_triangular_surface_topology


def _shim():
    mod = types.ModuleType("mlx.core")
    mod.__floodastra_cupy_shim__ = True
    mod.__getattr__ = lambda name: getattr(np, name)
    return mod


def test_shim_named_mlx_core_uses_array_reference(monkeypatch):
    import floodastra.kernels.metal_shock as ms
    monkeypatch.setattr(ms, "weights", lambda *a, **k: (_ for _ in ()).throw(AssertionError("native path taken")))
    x, y = np.meshgrid(np.arange(5) * 5., np.arange(4) * 5.)
    nodes = np.column_stack([x.ravel(), y.ravel()])
    ids = np.arange(len(nodes)).reshape(4, 5)
    a, b, c, d = [v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    rng = np.random.default_rng(1)
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=rng.uniform(0, 1, len(tris)).astype(np.float32))
    h = rng.uniform(0, 2, len(tris)).astype(np.float32)
    st = TriangularSurfaceState(h, h * 0.5, h * 0.2)
    got = cell_shear_weights(st, topo, 1e-5, _shim())
    ref = cell_shear_weights(st, topo, 1e-5, np)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
