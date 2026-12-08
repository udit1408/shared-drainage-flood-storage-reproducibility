"""Hydrostatic shock control: balance, locality, topology fallback and conservation."""
from dataclasses import replace
import numpy as np
import pytest
from floodastra.core.shock_sensor import cell_neighbors, cell_shear_weights
from floodastra.core.triangular_backend import build_triangular_surface_topology, TriangularSurfaceState
from floodastra.core.equations import hll_shallow_water_normal_flux


def fixture(nx=16, ny=6, bed=None):
    xx, yy = np.meshgrid(np.arange(nx+1), np.arange(ny+1))
    nodes = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    ids = np.arange(nodes.shape[0]).reshape(ny+1, nx+1)
    a, b, c, d = (x.ravel() for x in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    n = len(tris)
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(n) if bed is None else bed)
    return topo, nodes[tris].mean(1)


def state(h):
    return TriangularSurfaceState(h, h*0, h*0)


@pytest.mark.parametrize('floodplain_depth', [.1, .3, 2.])
def test_level_surface_over_bank_and_dry_island_keeps_full_shear_wave(floodplain_depth):
    topo, cent = fixture()
    bed = np.where(cent[:, 1] < 3, 0., 2.-floodplain_depth)
    bed[(cent[:, 0] > 7) & (cent[:, 0] < 9)] = 3.
    topo = replace(topo, bed_elevation_m=bed)
    h = np.maximum(2.-bed, 0.)
    np.testing.assert_allclose(cell_shear_weights(state(h), topo, 1e-5, np), 1., atol=1e-14)


def test_strong_jump_is_local_and_fallback_topology_agrees():
    topo, cent = fixture()
    h = np.where(cent[:, 0] < 8, 10., .5)
    moving = TriangularSurfaceState(h, np.where(cent[:, 0] < 8, 15.*h, 0.), h*0)
    weight = cell_shear_weights(moving, topo, 1e-5, np)
    assert np.min(weight) == pytest.approx(.05**6)
    assert np.all(weight[(cent[:, 0] < 3) | (cent[:, 0] > 13)] == 1.)
    assert np.all((weight >= 0) & (weight <= 1))
    fallback = replace(topo, cell_edges=None)
    np.testing.assert_array_equal(cell_shear_weights(moving, fallback, 1e-5, np), weight)


def test_inactive_cell_does_not_trigger_neighbor_shock_control():
    topo, _ = fixture()
    active = np.ones(topo.cell_count)
    active[50] = 0.
    h = np.ones(topo.cell_count)
    h[50] = 100.
    topo = replace(topo, active_mask=active)
    np.testing.assert_array_equal(cell_shear_weights(state(h), topo, 1e-5, np), np.ones_like(h))


def test_empty_cells_have_finite_unit_weight():
    topo, _ = fixture()
    h = np.zeros(topo.cell_count)
    np.testing.assert_array_equal(cell_shear_weights(state(h), topo, 1e-5, np), np.ones_like(h))


@pytest.mark.parametrize('weight', [0., .2, 1.])
def test_shared_blend_preserves_edge_conservation_mass_and_pressure(weight):
    rng = np.random.default_rng(18)
    n = 2000
    h = rng.uniform(.01, 10, (2, n))
    hu = rng.normal(0, 5, (2, n)); hv = rng.normal(0, 5, (2, n))
    angle = rng.uniform(-np.pi, np.pi, n)
    nx, ny = np.cos(angle), np.sin(angle)
    a = hll_shallow_water_normal_flux(h[0], hu[0], hv[0], h[1], hu[1], hv[1], nx, ny, shear_blend=weight)
    b = hll_shallow_water_normal_flux(h[1], hu[1], hv[1], h[0], hu[0], hv[0], -nx, -ny, shear_blend=weight)
    full = hll_shallow_water_normal_flux(h[0], hu[0], hv[0], h[1], hu[1], hv[1], nx, ny)
    for fa, fb in zip(a, b):
        np.testing.assert_allclose(fa, -fb, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(a[0], full[0])
    np.testing.assert_allclose(a[1]*nx+a[2]*ny, full[1]*nx+full[2]*ny, rtol=1e-12, atol=1e-12)


def test_neighbor_slots_are_three_per_triangle_and_boundaries_use_self():
    topo, _ = fixture()
    neighbors = cell_neighbors(topo, np)
    assert neighbors.shape == (topo.cell_count, 3)
    assert np.min(neighbors) >= 0 and np.max(neighbors) < topo.cell_count


def test_initial_resting_depth_jump_does_not_damp_shear_prematurely():
    topo, cent = fixture()
    h = np.where(cent[:, 0] < 8, 10., .5)
    np.testing.assert_array_equal(cell_shear_weights(state(h), topo, 1e-5, np), np.ones_like(h))


def test_sensor_is_rotation_invariant_in_the_bed_frame():
    topo, cent = fixture()
    h = np.where(cent[:, 0] < 8, 10., .5)
    u = np.where(cent[:, 0] < 8, 8.8, 0.)
    v = u*.2
    a = cell_shear_weights(TriangularSurfaceState(h, h*u, h*v), topo, 1e-5, np)
    angle = .7; c, s = np.cos(angle), np.sin(angle)
    ur, vr = c*u-s*v, s*u+c*v
    b = cell_shear_weights(TriangularSurfaceState(h, h*ur, h*vr), topo, 1e-5, np)
    np.testing.assert_allclose(a, b, atol=1e-14, rtol=1e-12)


def test_slow_subcritical_flow_preserves_more_shear_than_a_supercritical_bore():
    topo, cent = fixture()
    h = np.where(cent[:, 0] < 8, 10., .5)
    slow = TriangularSurfaceState(h, h*.1, h*0)
    fast = TriangularSurfaceState(h, h*15., h*0)
    slow_weight = cell_shear_weights(slow, topo, 1e-5, np)
    fast_weight = cell_shear_weights(fast, topo, 1e-5, np)
    assert np.min(slow_weight) > .99
    assert np.min(fast_weight) < 1e-6


def test_metal_edge_kernels_stay_within_the_31_buffer_limit():
    import ast
    import inspect
    from floodastra.kernels import metal_surface
    checked = []
    for factory in (metal_surface._kernels, metal_surface._kernels_lts):
        tree = ast.parse(inspect.getsource(factory))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            values = {k.arg: k.value for k in node.keywords}
            name = values.get('name')
            if isinstance(name, ast.Constant) and name.value in ('floodastra_surface_a', 'floodastra_surface_a_lts'):
                buffers = len(values['input_names'].elts)+len(values['output_names'].elts)
                assert buffers <= 31, (name.value, buffers)
                checked.append(name.value)
    assert len(checked) == 2
