"""Shared pytest configuration.

``--mlx-via-cupy`` re-runs the legacy MLX-only GPU tests on CUDA by providing a
small ``mlx.core`` stand-in backed by CuPy and mapping ``BackendConfig(name="mlx")``
to the CuPy backend. The legacy test files stay byte-identical to their source
(see provenance/). Metal-kernel tests are Apple-only and are skipped in this mode.
"""

from __future__ import annotations

import sys
import types

import pytest


MLX_COMPILE_ONLY = {"test_compensated_depth_retains_sub_ulp_rainfall"}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--mlx-via-cupy",
        action="store_true",
        default=False,
        help="run legacy MLX-only GPU tests on CUDA through a CuPy-backed mlx.core stand-in",
    )


def _install_mlx_via_cupy() -> None:
    import cupy as cp

    core = types.ModuleType("mlx.core")
    core.array = lambda data, dtype=None: cp.asarray(data, dtype=dtype)  # type: ignore[attr-defined]
    core.zeros = cp.zeros  # type: ignore[attr-defined]
    core.float32 = cp.float32  # type: ignore[attr-defined]
    core.float64 = cp.float64  # type: ignore[attr-defined]
    core.int32 = cp.int32  # type: ignore[attr-defined]
    core.int64 = cp.int64  # type: ignore[attr-defined]
    core.eval = lambda *arrays: cp.cuda.Device().synchronize()  # type: ignore[attr-defined]
    core.__floodastra_cupy_shim__ = True  # type: ignore[attr-defined]
    core.__getattr__ = lambda name: getattr(cp, name)  # type: ignore[attr-defined]  # where, maximum, ...
    package = types.ModuleType("mlx")
    package.core = core  # type: ignore[attr-defined]
    sys.modules["mlx"] = package
    sys.modules["mlx.core"] = core

    import floodastra.core.backends as backends
    from floodastra.core.config import BackendConfig

    original = backends.get_array_backend

    def get_array_backend(config: BackendConfig | None = None):  # type: ignore[no-untyped-def]
        if config is not None and config.name == "mlx":
            config = BackendConfig(name="cupy")
        return original(config)

    backends.get_array_backend = get_array_backend
    for module in list(sys.modules.values()):  # rebind names imported before this patch
        name = getattr(module, "__name__", "")
        if name.startswith("floodastra") and getattr(module, "get_array_backend", None) is original:
            module.get_array_backend = get_array_backend  # type: ignore[attr-defined]

    # Legacy assertions call np.asarray on device arrays; CuPy forbids implicit
    # device-to-host conversion, so make it explicit in this test-only mode.
    import numpy as np

    numpy_asarray, numpy_array = np.asarray, np.array

    def _host(obj):  # type: ignore[no-untyped-def]
        return obj.get() if isinstance(obj, cp.ndarray) else obj

    np.asarray = lambda obj, *a, **k: numpy_asarray(_host(obj), *a, **k)
    np.array = lambda obj, *a, **k: numpy_array(_host(obj), *a, **k)


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--mlx-via-cupy"):
        _install_mlx_via_cupy()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    via_cupy = config.getoption("--mlx-via-cupy")
    for item in items:
        path = str(item.fspath)
        if "tests/legacy/" in path:
            item.add_marker(pytest.mark.legacy)
        if via_cupy and "test_gpu_flood_metal_kernels" in path:
            item.add_marker(pytest.mark.skip(reason="Apple Metal kernels: not applicable on CUDA"))
        if via_cupy and item.originalname in MLX_COMPILE_ONLY and "mlx" in item.name:
            item.add_marker(pytest.mark.skip(reason="tests mx.compile specifically: not applicable on CUDA"))
