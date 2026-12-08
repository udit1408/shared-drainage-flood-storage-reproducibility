"""Tests for backend-neutral drainage network continuity kernels."""

import numpy as np
import pytest

from floodastra.core import (
    limit_link_transfers_by_available_volume,
    limit_node_exchange_by_available_volume,
    node_delta_from_cell_exchange,
    node_delta_from_link_transfers,
    scatter_add_1d,
)


def test_scatter_add_1d_accumulates_repeated_indices() -> None:
    """Scatter-add should sum repeated node contributions."""

    out = scatter_add_1d(
        indices=np.asarray([0, 2, 2, 4]),
        values=np.asarray([1.0, 2.0, 3.0, 4.0]),
        size=5,
    )

    assert np.allclose(out, [1.0, 0.0, 5.0, 0.0, 4.0])


def test_link_transfer_limiting_prevents_same_donor_overdraw() -> None:
    """Concurrent outgoing links from one node should be scaled to available storage."""

    requested = np.asarray([0.8, 0.7], dtype=float)
    limited = limit_link_transfers_by_available_volume(
        requested,
        from_node_index=np.asarray([0, 0], dtype=int),
        to_node_index=np.asarray([1, 2], dtype=int),
        node_volume_m3=np.asarray([1.0, 0.0, 0.0], dtype=float),
    )

    assert np.isclose(limited.sum(), 1.0)
    assert np.allclose(limited, requested * (1.0 / 1.5))


def test_link_transfer_limiting_handles_reverse_flow() -> None:
    """Negative transfer should withdraw from the to-node instead."""

    limited = limit_link_transfers_by_available_volume(
        requested_transfer_m3=np.asarray([-2.0], dtype=float),
        from_node_index=np.asarray([0], dtype=int),
        to_node_index=np.asarray([1], dtype=int),
        node_volume_m3=np.asarray([0.0, 0.5], dtype=float),
    )

    assert np.allclose(limited, [-0.5])


def test_node_delta_from_link_transfers_conserves_network_volume() -> None:
    """Internal link transfers should sum to zero across all nodes."""

    transfer = np.asarray([1.0, -0.25], dtype=float)
    delta = node_delta_from_link_transfers(
        transfer,
        from_node_index=np.asarray([0, 1], dtype=int),
        to_node_index=np.asarray([1, 2], dtype=int),
        node_count=3,
    )

    assert np.isclose(delta.sum(), 0.0)
    assert np.allclose(delta, [-1.0, 1.25, -0.25])


def test_node_exchange_limiting_scales_same_node_requests() -> None:
    """Multiple withdrawals from one node should be scaled to available volume."""

    limited = limit_node_exchange_by_available_volume(
        requested_exchange_m3=np.asarray([0.8, 0.7, 0.2], dtype=float),
        node_index=np.asarray([0, 0, 1], dtype=int),
        node_volume_m3=np.asarray([1.0, 1.0], dtype=float),
    )

    assert np.isclose(limited[:2].sum(), 1.0)
    assert np.isclose(limited[2], 0.2)


def test_node_delta_from_cell_exchange_ignores_negative_node_ids() -> None:
    """Cells with node id -1 should not affect node continuity."""

    delta = node_delta_from_cell_exchange(
        exchange_m3=np.asarray([0.5, 2.0, -0.25], dtype=float),
        node_index=np.asarray([0, -1, 0], dtype=int),
        node_count=2,
    )

    assert np.allclose(delta, [0.25, 0.0])


def test_network_kernels_execute_on_mlx_when_available() -> None:
    """Segmented node kernels should execute with MLX arrays on Apple Silicon."""

    mx = pytest.importorskip("mlx.core")
    limited = limit_link_transfers_by_available_volume(
        requested_transfer_m3=mx.array([0.8, 0.7], dtype=mx.float32),
        from_node_index=mx.array([0, 0], dtype=mx.int32),
        to_node_index=mx.array([1, 2], dtype=mx.int32),
        node_volume_m3=mx.array([1.0, 0.0, 0.0], dtype=mx.float32),
    )
    delta = node_delta_from_link_transfers(
        limited,
        from_node_index=mx.array([0, 0], dtype=mx.int32),
        to_node_index=mx.array([1, 2], dtype=mx.int32),
        node_count=3,
    )
    mx.eval(limited, delta)

    assert np.isclose(float(np.asarray(limited).sum()), 1.0, rtol=1.0e-5)
    assert np.isclose(float(np.asarray(delta).sum()), 0.0, atol=1.0e-6)

