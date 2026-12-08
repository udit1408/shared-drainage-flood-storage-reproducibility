"""Array backend selection for GPU flood kernels."""

from __future__ import annotations

from dataclasses import dataclass
import platform
from types import ModuleType

import numpy as np

from floodastra.core.config import BackendConfig


@dataclass(frozen=True)
class ArrayBackend:
    """Resolved array backend used by numerical kernels."""

    name: str
    xp: ModuleType
    is_gpu: bool


def get_array_backend(config: BackendConfig | None = None) -> ArrayBackend:
    """Resolve a NumPy-compatible array backend.

    GPU backends are optional. The CPU fallback is intentional so equations and
    mass checks can run in CI and on machines without an accelerator.
    """

    resolved_config = config or BackendConfig()
    if resolved_config.name == "numpy":
        return ArrayBackend(name="numpy", xp=np, is_gpu=False)

    if resolved_config.name in {"auto", "mlx"} and _is_apple_silicon():
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
        except Exception as exc:
            if resolved_config.name == "mlx":
                raise RuntimeError("MLX backend was requested but MLX is not available.") from exc
        else:
            return ArrayBackend(name="mlx", xp=mx, is_gpu=True)

    if resolved_config.name in {"auto", "jax_metal"} and _is_apple_silicon():
        try:
            import jax  # type: ignore[import-not-found]
            import jax.numpy as jnp  # type: ignore[import-not-found]
        except Exception as exc:
            if resolved_config.name == "jax_metal":
                raise RuntimeError("JAX-Metal backend was requested but JAX is not available.") from exc
        else:
            gpu_devices = [device for device in jax.devices() if str(device.platform).lower() in {"gpu", "metal"}]
            if gpu_devices or resolved_config.name == "auto":
                return ArrayBackend(name="jax_metal", xp=jnp, is_gpu=bool(gpu_devices))
            raise RuntimeError("JAX is available, but no Metal GPU device was detected.")

    if resolved_config.name in {"auto", "cupy"}:
        try:
            import cupy as cp  # type: ignore[import-not-found]
        except Exception as exc:
            if resolved_config.name == "cupy":
                raise RuntimeError("CuPy backend was requested but CuPy is not available.") from exc
            return ArrayBackend(name="numpy", xp=np, is_gpu=False)
        return ArrayBackend(name="cupy", xp=cp, is_gpu=True)

    raise ValueError(f"Unsupported array backend: {resolved_config.name}")


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() in {"arm64", "aarch64"}
