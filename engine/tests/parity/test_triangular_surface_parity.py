"""Cross-backend parity for the triangular 2D surface step (ADR-0002).

Runs the same dam-break-style case on every available GPU backend (MLX on macOS,
CuPy on the DGX) and compares against the NumPy reference backend.
"""

from __future__ import annotations

import numpy as np
import pytest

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

pytestmark = pytest.mark.parity

GPU_BACKENDS = []
try:
    import mlx.core

    if not getattr(mlx.core, "__floodastra_cupy_shim__", False):
        GPU_BACKENDS.append("mlx")
except ImportError:
    pass
try:
    import cupy  # noqa: F401

    GPU_BACKENDS.append("cupy")
except ImportError:
    pass


def _grid_mesh(nx: int, ny: int, dx: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Structured right-triangle mesh of nx by ny squares (2 triangles each)."""
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    triangles = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    return nodes, triangles.astype(np.int64)


def _case(nx: int = 60, ny: int = 40):
    nodes, triangles = _grid_mesh(nx, ny)
    centroid_x = nodes[triangles].mean(axis=1)[:, 0]
    bed = 0.001 * centroid_x  # gentle slope
    h0 = np.where(centroid_x < nx * 10.0 * 0.3, 1.0, 0.0)  # dam break onto dry bed
    return nodes, triangles, bed, h0


def _run(backend_name: str, steps: int = 200) -> tuple[np.ndarray, float]:
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    nodes, triangles, bed, h0 = _case()
    topology = triangular_topology_to_backend(
        build_triangular_surface_topology(nodes, triangles, bed_elevation_m=bed, manning_n=0.03),
        backend,
    )
    state = TriangularSurfaceState(
        h_m=xp.asarray(h0.astype(np.float32)),
        hu_m2ps=xp.zeros(h0.shape, dtype=xp.float32),
        hv_m2ps=xp.zeros(h0.shape, dtype=xp.float32),
    )
    dt = 0.05  # fixed step: well below the CFL limit for this case, identical on all backends
    for _ in range(steps):
        state, diagnostics = step_triangular_surface(
            state, topology, TriangularSurfaceForcing(), timestep_s=dt
        )
    h = _to_numpy(state.h_m, backend_name)
    volume = float(np.asarray(_to_numpy(diagnostics.final_surface_volume_m3, backend_name)))
    return h.astype(np.float64), volume


def _to_numpy(array, backend_name: str) -> np.ndarray:
    if backend_name == "cupy":
        import cupy

        return cupy.asnumpy(array)
    return np.asarray(array)


def test_fixed_step_is_stable_for_case() -> None:
    backend = get_array_backend(BackendConfig(name="numpy"))
    nodes, triangles, bed, h0 = _case()
    topology = build_triangular_surface_topology(nodes, triangles, bed_elevation_m=bed, manning_n=0.03)
    state = TriangularSurfaceState(
        h_m=h0.astype(np.float32),
        hu_m2ps=np.zeros(h0.shape, np.float32),
        hv_m2ps=np.zeros(h0.shape, np.float32),
    )
    assert stable_triangular_timestep_s(topology, state) > 0.05
    assert backend.name == "numpy"


@pytest.mark.parametrize("gpu_backend", GPU_BACKENDS or [pytest.param("none", marks=pytest.mark.skip("no GPU backend"))])
def test_gpu_backend_matches_numpy_reference(gpu_backend: str) -> None:
    h_ref, vol_ref = _run("numpy")
    h_gpu, vol_gpu = _run(gpu_backend)
    assert np.isfinite(h_gpu).all()
    assert np.max(np.abs(h_gpu - h_ref)) <= 2.0e-3  # ADR-0002: max depth difference <= 2 mm
    assert np.sqrt(np.mean((h_gpu - h_ref) ** 2)) <= 1.0e-4
    assert np.array_equal(h_gpu >= 0.05, h_ref >= 0.05)  # identical wet classification
    assert abs(vol_gpu - vol_ref) / vol_ref <= 1.0e-5  # volume agreement


@pytest.mark.skipif("cupy" not in GPU_BACKENDS, reason="CuPy not available")
def test_fused_cuda_hll_matches_reference_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    import cupy as cp

    from floodastra.core.equations import hll_shallow_water_normal_flux

    rng = np.random.default_rng(0)
    n = 200_000
    h_l = rng.uniform(0, 2, n) * (rng.random(n) > 0.3)
    h_r = rng.uniform(0, 2, n) * (rng.random(n) > 0.3)
    hu_l, hv_l, hu_r, hv_r = (rng.normal(0, 1, n) for _ in range(4))
    theta = rng.uniform(0, 2 * np.pi, n)
    args = [cp.asarray(a.astype(np.float32)) for a in (h_l, hu_l, hv_l, h_r, hu_r, hv_r, np.cos(theta), np.sin(theta))]
    fused = hll_shallow_water_normal_flux(*args)
    monkeypatch.setenv("FLOODASTRA_CUDA_FUSED", "0")
    reference = hll_shallow_water_normal_flux(*args)
    for a, b in zip(fused, reference, strict=True):
        # float32: FMA contraction in the fused kernel changes rounding at ~1e-6 relative
        assert np.allclose(cp.asnumpy(a), cp.asnumpy(b), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend_name", ["numpy", *GPU_BACKENDS])
def test_surface_step_preserves_float32_state(backend_name: str) -> None:
    """Float32 state must stay float32 (performance and cross-backend parity)."""
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    nodes, triangles, bed, h0 = _case(20, 10)
    topology = triangular_topology_to_backend(
        build_triangular_surface_topology(nodes, triangles, bed_elevation_m=bed, manning_n=0.03), backend
    )
    state = TriangularSurfaceState(
        h_m=xp.asarray(h0.astype(np.float32)),
        hu_m2ps=xp.zeros(h0.shape, dtype=xp.float32),
        hv_m2ps=xp.zeros(h0.shape, dtype=xp.float32),
    )
    forcing = TriangularSurfaceForcing(rainfall_rate_mps=1.0e-5, infiltration_capacity_mps=1.0e-6)
    state, _ = step_triangular_surface(state, topology, forcing, timestep_s=0.05)
    for array in (state.h_m, state.hu_m2ps, state.hv_m2ps):
        assert array.dtype == xp.float32
