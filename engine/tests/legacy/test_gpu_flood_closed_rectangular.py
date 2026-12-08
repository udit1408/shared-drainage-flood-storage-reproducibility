from dataclasses import replace

import numpy as np
import pytest

from floodastra.core import triangular_backend as tb
from floodastra.core.pipe_kernels import rectangular_closed_area_m2, rectangular_closed_hydraulic_radius_m


def test_closed_rectangle_dry_partial_full_and_pressurized():
    depth = np.array([-1., 0., .5, 1.5, 2.5])
    np.testing.assert_allclose(rectangular_closed_area_m2(depth, 2., 1.5),
                               [0., 0., 1., 3., 3. + 9.80665 * 3. / 900.])
    np.testing.assert_allclose(rectangular_closed_hydraulic_radius_m(depth, 2., 1.5),
                               [0., 0., 1. / 3., 3. / 7., 3. / 7.])


def test_mixed_link_geometry_preserves_legacy_and_open_cases():
    nodes = tb.TriangularNodeCouplingTopology(np.array([], int), np.array([], int),
        np.array([0, 0]), np.zeros(2), np.ones(2), np.ones(2))
    links = tb.TriangularPipeNetworkTopology(np.zeros(3, int), np.ones(3, int),
        np.full(3, 10.), np.full(3, 3.), np.full(3, 3. / 7.), np.full(3, .025),
        link_geometry_code=np.array([0, 2, 3]), link_rect_width_m=np.full(3, 2.),
        link_rect_height_m=np.full(3, 1.5))
    heads = np.array([.5, .5])
    np.testing.assert_allclose(tb._triangular_dynamic_link_area_m2(links, nodes, heads, np), [3., 1., 1.])
    np.testing.assert_allclose(tb._triangular_dynamic_link_hydraulic_radius_m(links, nodes, heads, np),
                               [3. / 7., 1. / 3., 1. / 3.])
    dry = tb._triangular_dynamic_link_area_m2(links, nodes, np.zeros(2), np)
    assert dry[2] == 0.


def test_nonlinear_node_head_override_controls_exchange():
    surface = tb.build_triangular_surface_topology(np.array([[0., 0.], [1., 0.], [0., 1.]]),
        np.array([[0, 1, 2]]), np.zeros(1), boundary_mode="closed")
    nodes = tb.TriangularNodeCouplingTopology(np.array([0]), np.array([0]), np.array([0]),
        np.array([-1.]), np.array([1.]), np.array([2.]), inlet_orifice_area_m2=np.array([.01]))
    # The legacy linear storage suggests capture; the supplied physical head reverses it.
    args = (np.array([.1]), surface, nodes, np.array([.1]), .01, .01, .62, 1., .45, 9.80665, "orifice", np)
    legacy = tb._exchange_triangular_surface_pipe_nodes(*args)
    nonlinear = tb._exchange_triangular_surface_pipe_nodes(*args, node_head_m=np.array([.2]))
    assert legacy[0][0] < .1 < nonlinear[0][0]
    assert nonlinear[0][0] * .5 + nonlinear[1][0] == pytest.approx(.15)


def test_open_strip_geometry_continues_above_bank_without_changing_legacy():
    nodes = tb.TriangularNodeCouplingTopology(np.array([], int), np.array([], int),
        np.array([0, 0]), np.zeros(2), np.ones(2), np.ones(2))
    links = tb.TriangularPipeNetworkTopology(np.zeros(2, int), np.ones(2, int),
        np.full(2, 10.), np.full(2, 3.), np.full(2, 3. / 7.), np.full(2, .025),
        link_geometry_code=np.array([2, 4]), link_rect_width_m=np.full(2, 2.),
        link_rect_height_m=np.full(2, 1.5))
    heads = np.full(2, 2.)
    np.testing.assert_allclose(tb._triangular_dynamic_link_area_m2(links, nodes, heads, np), [3., 4.])
    np.testing.assert_allclose(tb._triangular_dynamic_link_hydraulic_radius_m(links, nodes, heads, np),
                               [3. / 5., 4. / 6.])


def test_closed_rectangle_numpy_mlx_parity():
    mx = pytest.importorskip("mlx.core")
    depth = np.array([0., .2, 1.49, 1.5, 2.])
    for function in [rectangular_closed_area_m2, rectangular_closed_hydraulic_radius_m]:
        expected = function(depth, 2., 1.5)
        actual = function(mx.array(depth.astype("float32")), 2., 1.5)
        mx.eval(actual)
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("backend", ["numpy", "mlx"])
def test_compensated_depth_retains_sub_ulp_rainfall(backend):
    xp = np if backend == "numpy" else pytest.importorskip("mlx.core")
    depth, error = xp.array([1.], dtype=xp.float32), xp.array([0.], dtype=xp.float32)
    increment = xp.array([1e-8], dtype=xp.float32)
    step = lambda h, e: tb._compensated_depth_add(h, increment, e, xp)
    if backend == "mlx":
        step = xp.compile(step)
    for _ in range(10000):
        depth, error = step(depth, error)
        if backend == "mlx":
            xp.eval(depth, error)
    assert float(np.asarray(depth)[0]) == pytest.approx(1.0001, abs=1e-7)


def test_compensated_native_sources_preserve_porosity_rain_volume():
    surface = tb.build_triangular_surface_topology(np.array([[0., 0.], [1., 0.], [0., 1.]]),
        np.array([[0, 1, 2]]), np.zeros(1), boundary_mode="closed", storage_porosity=np.array([.5]))
    h = np.array([1.], dtype=np.float32)
    hu = hv = error = np.zeros_like(h)
    forcing = tb.TriangularSurfaceForcing(rainfall_rate_mps=np.float32(1e-8))
    rain = 0.
    for _ in range(10000):
        h, hu, hv, added, _, _, error = tb._apply_sources(h, hu, hv, surface, forcing, 1., np, error)
        rain += float(added)
    assert float(h[0]) == pytest.approx(1.0002, abs=1e-7)
    assert float((h[0] - 1.) * .25) == pytest.approx(rain, abs=3e-8)
