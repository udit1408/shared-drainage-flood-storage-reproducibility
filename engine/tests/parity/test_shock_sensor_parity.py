"""Pressure-sensor and explicitly blended flux parity on native GPU backends."""
from dataclasses import replace
import numpy as np
import pytest
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.shock_sensor import cell_shear_weights
from floodastra.core.triangular_backend import (
    build_triangular_surface_topology, triangular_topology_to_backend, TriangularSurfaceState,
)
from floodastra.core.equations import hll_shallow_water_normal_flux

BACKENDS = []
try:
    import cupy
    BACKENDS.append('cupy')
except ImportError:
    pass
try:
    import mlx.core as mx
    if not getattr(mx, '__floodastra_cupy_shim__', False):
        BACKENDS.append('mlx')
except ImportError:
    pass


def fixture():
    x, y = np.meshgrid(np.arange(17)*5., np.arange(9)*5.)
    nodes = np.column_stack([x.ravel(), y.ravel()])
    ids = np.arange(len(nodes)).reshape(9, 17)
    a, b, c, d = [v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    rng = np.random.default_rng(18)
    bed = rng.uniform(0, 2, len(tris)).astype(np.float32)
    active = (rng.random(len(tris)) > .05).astype(np.float32)
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, active_mask=active)
    h = rng.uniform(0, 10, len(tris)).astype(np.float32)
    h[::9] = 0.
    return topo, h, h*rng.normal(0, 3, len(h)).astype(np.float32), h*rng.normal(0, 3, len(h)).astype(np.float32)


@pytest.mark.parametrize('backend_name', BACKENDS or [pytest.param('none', marks=pytest.mark.skip(reason='no GPU backend'))])
@pytest.mark.parametrize('with_cell_edges', [False, True])
def test_pressure_sensor_matches_numpy(backend_name, with_cell_edges):
    topo, h, hu, hv = fixture()
    if not with_cell_edges:
        topo = replace(topo, cell_edges=None)
    backend = get_array_backend(BackendConfig(name=backend_name)); xp = backend.xp
    gpu_topo = triangular_topology_to_backend(topo, backend)
    state = TriangularSurfaceState(h, hu, hv)
    expected = cell_shear_weights(state, topo, 1e-5, np)
    gpu_state = TriangularSurfaceState(*(xp.array(v) for v in (h, hu, hv)))
    actual = cell_shear_weights(gpu_state, gpu_topo, 1e-5, xp)
    actual = actual.get() if backend_name == 'cupy' else np.asarray(actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif('cupy' not in BACKENDS, reason='CuPy unavailable')
def test_cupy_sensor_mixed_precision_uses_reference_fallback(monkeypatch):
    from floodastra.kernels import cuda_shock
    import cupy as cp
    topo,h,hu,hv=fixture();hv=hv.astype(np.float64)
    expected=cell_shear_weights(TriangularSurfaceState(h,hu,hv),topo,1e-5,np)
    gpu_topo=triangular_topology_to_backend(topo,get_array_backend(BackendConfig(name='cupy')))
    state=TriangularSurfaceState(cp.array(h),cp.array(hu),cp.array(hv))
    def reject(*args,**kwargs):
        raise AssertionError('mixed dtypes must not enter the homogeneous native kernel')
    monkeypatch.setattr(cuda_shock,'weights',reject)
    actual=cell_shear_weights(state,gpu_topo,1e-5,cp)
    np.testing.assert_allclose(actual.get(),expected,rtol=1e-5,atol=1e-6)


@pytest.mark.skipif('cupy' not in BACKENDS, reason='CuPy unavailable')
def test_weighted_native_cuda_flux_matches_reference(monkeypatch):
    import cupy as cp
    rng = np.random.default_rng(180)
    n = 5000
    h = rng.uniform(0, 5, (2, n)).astype(np.float32)
    h[0, ::11] = 0.; h[1, ::13] = 0.
    velocities = rng.normal(0, 3, (4, n)).astype(np.float32)
    angle = rng.uniform(-np.pi, np.pi, n)
    args = [cp.array(x) for x in (h[0], h[0]*velocities[0], h[0]*velocities[1],
            h[1], h[1]*velocities[2], h[1]*velocities[3],
            np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32))]
    weight = cp.array(rng.uniform(0, 1, n).astype(np.float32))
    monkeypatch.setenv('FLOODASTRA_CUDA_FUSED', '1')
    native = hll_shallow_water_normal_flux(*args, shear_blend=weight)
    monkeypatch.setenv('FLOODASTRA_CUDA_FUSED', '0')
    reference = hll_shallow_water_normal_flux(*args, shear_blend=weight)
    for a, b in zip(native, reference):
        np.testing.assert_allclose(a.get(), b.get(), rtol=1e-5, atol=2e-5)


@pytest.mark.skipif('cupy' not in BACKENDS, reason='CuPy unavailable')
@pytest.mark.parametrize('with_cell_edges', [False, True])
def test_fused_surface_sensor_slot_is_bitwise_cuda_shock(with_cell_edges, monkeypatch):
    """R1.8.1: cuda_surface writes the sensor into gradient slot 8 with raw kernels; same bits as cuda_shock."""
    monkeypatch.setenv('FLOODASTRA_CUDA_FUSED', '1')
    import cupy as cp
    from types import SimpleNamespace
    from floodastra.core.shock_sensor import cell_neighbors
    from floodastra.kernels import cuda_shock, cuda_surface
    topo, h, hu, hv = fixture()
    if not with_cell_edges:
        topo = replace(topo, cell_edges=None)
    gpu_topo = triangular_topology_to_backend(topo, get_array_backend(BackendConfig(name='cupy')))
    state = TriangularSurfaceState(cp.array(h), cp.array(hu), cp.array(hv))
    n = len(h)
    expected = cuda_shock.weights(state, gpu_topo, cell_neighbors(gpu_topo, cp), 1e-5, 9.80665)
    grad = cp.full((9 * n,), cp.nan, cp.float32)
    derived = SimpleNamespace(shock_nb=None, shock_nb_src=None, shock_w1=None)
    forcing = SimpleNamespace(min_depth_m=1e-5, gravity_mps2=9.80665)
    cuda_surface._shear_into_grad(cuda_surface._module(), derived, state, gpu_topo, forcing, grad, n)
    actual = grad.reshape(n, 9)[:, 8]
    assert bool(cp.all(actual.view(cp.int32) == expected.astype(cp.float32).view(cp.int32)))
    assert bool(cp.isnan(grad.reshape(n, 9)[:, :8]).all())  # slots 0-7 untouched
