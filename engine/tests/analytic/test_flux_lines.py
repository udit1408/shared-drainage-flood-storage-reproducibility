"""Control sections: flux-line volumes and 1D-2D exchange groups (output only, all backends)."""

from __future__ import annotations

from dataclasses import replace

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
from floodastra.coupling.channel_surface import CoupledChannelSurface, couple_nodes_to_cells
from floodastra.forcing import SurfaceForcingBuilder
from floodastra.outputs.flux_lines import (
    ControlSectionAccounting,
    ControlSections,
    FluxLine,
    cell_centroids,
    exchange_groups_from_nodes,
)
from floodastra.physics import network1d as n1

pytestmark = pytest.mark.analytic

BACKENDS = ["numpy"]
try:
    import mlx.core as _mx

    if not getattr(_mx, "__floodastra_cupy_shim__", False):
        BACKENDS.append("mlx")
except ImportError:
    pass
try:
    import cupy  # noqa: F401

    BACKENDS.append("cupy")
except ImportError:
    pass

CREST, BED_2D = 2.2, 2.0
LINE_X = 115.0      # passes through cell interiors (not along grid lines) on the 10 m grid


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _grid(nx: int, ny: int, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return nodes, tris


def _box(name: str, order: int, bed: np.ndarray | None = None, nx: int = 24, ny: int = 6):
    backend = get_array_backend(BackendConfig(name=name))
    nodes, tris = _grid(nx, ny)
    cent = cell_centroids(nodes, tris)
    bed = np.zeros(tris.shape[0]) if bed is None else bed(cent)
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.02,
                                                     boundary_mode="closed"), spatial_order=order)
    return backend.xp, host, triangular_topology_to_backend(host, backend), cent


def _state(xp, h0):
    z = np.zeros_like(h0, dtype=np.float32)
    return TriangularSurfaceState(h_m=xp.array(h0.astype(np.float32)), hu_m2ps=xp.array(z), hv_m2ps=xp.array(z))


def test_polyline_and_from_cells_give_the_same_line() -> None:
    _, host, _, cent = _box("numpy", 1)
    by_cells = FluxLine.from_cells("x", host, cent[:, 0] < LINE_X)
    # walking north along x = LINE_X: west is on the left, so positive = west -> east
    by_poly = FluxLine.from_polyline("x", host, cent, [(LINE_X, -5.0), (LINE_X, 30.0), (LINE_X, 65.0)])
    order_c, order_p = np.argsort(by_cells.edges), np.argsort(by_poly.edges)
    np.testing.assert_array_equal(by_cells.edges[order_c], by_poly.edges[order_p])
    np.testing.assert_array_equal(by_cells.sign[order_c], by_poly.sign[order_p])
    assert by_cells.edges.size > 0
    reverse = FluxLine.from_polyline("x", host, cent, [(LINE_X, 65.0), (LINE_X, -5.0)])
    np.testing.assert_array_equal(np.sort(reverse.edges), np.sort(by_cells.edges))
    assert np.all(reverse.sign[np.argsort(reverse.edges)] == -by_cells.sign[order_c])
    # a polyline doubling back inside one cell pair crosses twice: no edges
    assert FluxLine.from_polyline("z", host, cent, [(LINE_X, 25.0), (LINE_X, 25.5), (LINE_X - 0.1, 25.0)]).edges.size == 0
    # explicit "to" set: only edges between the two sets
    from_cells = np.flatnonzero(cent[:, 0] < LINE_X)
    to_cells = np.flatnonzero((cent[:, 0] > LINE_X) & (cent[:, 1] < 30.0))
    part = FluxLine.from_cells("part", host, from_cells, to_cells)
    assert 0 < part.edges.size < by_cells.edges.size
    with pytest.raises(ValueError):
        FluxLine.from_cells("bad", host, from_cells, from_cells[:3])
    with pytest.raises(ValueError):
        ControlSections(lines=[by_cells, by_poly])                       # duplicate names


def _run_box(name: str, order: int, h0: np.ndarray, sections: ControlSections, t_end: float, bed=None):
    xp, host, topo, cent = _box(name, order, bed)
    state = _state(xp, h0(cent))
    acc = ControlSectionAccounting(sections, xp, host.edge_length_m.shape[0])
    forcing = TriangularSurfaceForcing()
    t = 0.0
    while t < t_end - 1e-9:
        dt = min(stable_triangular_timestep_s(topo, state, cfl=0.45), 2.0, t_end - t)
        state, diag = step_triangular_surface(state, topo, forcing, timestep_s=dt, probe_edges=acc.probe_edges)
        acc.add_line_volumes(diag.probe_edge_volume_m3)
        t += dt
    return host, cent, state, acc


INITIAL = {
    "dam_break": lambda c: np.where(c[:, 0] < 60.0, 1.0, 0.0),
    "dam_break_wet": lambda c: np.where(c[:, 0] < 60.0, 1.0, 0.2),
    "tilted": lambda c: 0.6 + 0.004 * (120.0 - c[:, 0]),            # level tilted down to the east; sloshes
}


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("case", list(INITIAL))
def test_closed_box_line_volume_equals_downstream_volume_change(name: str, order: int, case: str) -> None:
    _, host, _, cent = _box("numpy", order)
    line = FluxLine.from_cells("mid", host, cent[:, 0] < LINE_X)
    host, cent, state, acc = _run_box(name, order, INITIAL[case], ControlSections(lines=[line]), 120.0)
    area = np.asarray(host.cell_area_m2, dtype=np.float64)
    down = cent[:, 0] > LINE_X
    h0 = INITIAL[case](cent).astype(np.float32).astype(np.float64)
    h1 = _host(state.h_m, name).astype(np.float64)
    dv_down = float(np.sum((h1 - h0)[down] * area[down]))
    dv_up = float(np.sum((h1 - h0)[~down] * area[~down]))
    vol = acc.line_volumes()["mid"]
    total = float(np.sum(h0 * area))
    assert abs(dv_down) > 1e-3 * total                                 # the line carried water
    # exact to float32 round-off of the cell updates
    assert vol["net_m3"] == pytest.approx(dv_down, rel=1e-6, abs=1e-7 * total)
    assert -vol["net_m3"] == pytest.approx(dv_up, rel=1e-6, abs=1e-7 * total)
    assert vol["gross_pos_m3"] - vol["gross_neg_m3"] == pytest.approx(vol["net_m3"], rel=1e-6, abs=1e-9 * total)
    assert vol["gross_pos_m3"] >= 0.0 and vol["gross_neg_m3"] >= 0.0
    if case == "tilted":
        assert vol["gross_neg_m3"] > 0.0                               # flow went both ways


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
def test_line_volume_is_exact_with_porosity_and_open_fractions(name: str, order: int) -> None:
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = _grid(24, 6)
    cent = cell_centroids(nodes, tris)
    porosity = np.random.default_rng(5).uniform(0.4, 1.0, tris.shape[0])
    host = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=np.zeros(tris.shape[0]), manning_n=0.02, storage_porosity=porosity,
        derive_edge_open_fraction_from_storage=True), spatial_order=order)
    topo = triangular_topology_to_backend(host, backend)
    line = FluxLine.from_polyline("mid", host, cent, [(LINE_X, -1.0), (LINE_X, 61.0)])
    acc = ControlSectionAccounting(ControlSections(lines=[line]), xp, host.edge_length_m.shape[0])
    h0 = INITIAL["dam_break"](cent).astype(np.float32)
    state = _state(xp, h0)
    t = 0.0
    while t < 120.0 - 1e-9:
        dt = min(stable_triangular_timestep_s(topo, state, cfl=0.45), 2.0, 120.0 - t)
        state, diag = step_triangular_surface(state, topo, TriangularSurfaceForcing(), timestep_s=dt,
                                              probe_edges=acc.probe_edges)
        acc.add_line_volumes(diag.probe_edge_volume_m3)
        t += dt
    storage = np.asarray(host.cell_area_m2, dtype=np.float64) * np.asarray(host.storage_porosity, dtype=np.float64)
    down = cent[:, 0] > LINE_X
    dv = float(np.sum(((_host(state.h_m, name).astype(np.float64) - h0) * storage)[down]))
    assert dv > 10.0
    assert acc.line_volumes()["mid"]["net_m3"] == pytest.approx(dv, rel=1e-6)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
def test_line_without_flow_is_zero(name: str, order: int) -> None:
    bumpy = lambda c: 0.3 * np.sin(c[:, 0] / 17.0) * np.cos(c[:, 1] / 11.0)   # noqa: E731
    _, host, _, cent = _box("numpy", order, bumpy)
    lines = [FluxLine.from_cells("mid", host, cent[:, 0] < LINE_X),
             FluxLine.from_polyline("diag", host, cent, [(0.0, 0.0), (240.0, 60.0)])]
    zero = {"net_m3": 0.0, "gross_pos_m3": 0.0, "gross_neg_m3": 0.0}
    # still pool on a flat bed: exactly zero
    _, _, _, acc = _run_box(name, order, lambda c: np.full(c.shape[0], 0.7), ControlSections(lines=lines), 60.0)
    assert all(vol == zero for vol in acc.line_volumes().values())
    # lake at rest over a bumpy bed: float32 rounding of h + z drives motions of |hu| ~ 1e-6,
    # and the line reports them; they stay at round-off level of the stored volume
    level = lambda c: 1.0 - bumpy(c)                                   # noqa: E731
    _, _, _, acc = _run_box(name, order, level, ControlSections(lines=lines), 60.0, bed=bumpy)
    total = float(np.sum(level(cent) * np.asarray(host.cell_area_m2, dtype=np.float64)))
    for vol in acc.line_volumes().values():
        assert vol["gross_pos_m3"] + vol["gross_neg_m3"] < 1e-6 * total
    # dam break: a line in the still-dry far end sees nothing
    far = FluxLine.from_cells("far", host, cent[:, 0] < 225.0)
    _, _, _, acc = _run_box(name, order, INITIAL["dam_break"], ControlSections(lines=[far]), 10.0)
    assert acc.line_volumes()["far"] == zero


def _coupled(name: str, sections: ControlSections | None, order: int = 1):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = _grid(20, 10)
    n_cells = tris.shape[0]
    cent = cell_centroids(nodes, tris)
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=BED_2D + 0.002 * cent[:, 0],
                                                     manning_n=0.04, boundary_mode="closed"), spatial_order=order)
    sections_tbl = [n1.SectionTable.trapezoid(8.0, 1.5, invert_m=0.0, height_m=3.0) for _ in range(11)]
    net_host = n1.chain_network(sections_tbl, spacing_m=20.0, manning_n=0.03)
    node_xy = np.column_stack([np.arange(11) * 20.0, np.full(11, -10.0)])
    coupling = couple_nodes_to_cells(node_xy, np.full(11, 20.0), cent, np.full(11, CREST), radius_m=17.0)
    topo = triangular_topology_to_backend(host, backend)
    arr = n1.to_arrays(net_host, xp)
    if callable(sections):
        sections = sections(host, cent, coupling)
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(host, cent), network=arr, coupling=coupling, xp=xp,
        control_sections=sections)
    h0 = np.where(cent[:, 0] < 60.0, 0.6, 0.0).astype(np.float32)
    surface = _state(xp, h0)
    levels = np.linspace(3.0, 2.4, 11).astype(np.float32)               # overtops the bank upstream
    net = n1.NetworkState(n1.volume_from_level(arr, xp.array(levels)), xp.zeros((10,), dtype=xp.float32))
    return system, surface, net, host, cent


def _sections(host, cent, coupling):
    return ControlSections(
        lines=[FluxLine.from_cells("x100", host, cent[:, 0] < 105.0),
               FluxLine.from_polyline("y50", host, cent, [(-1.0, 55.0), (201.0, 55.0)])],
        exchange_groups=exchange_groups_from_nodes(coupling, {"upper": range(0, 5), "lower": range(5, 11)}),
        snapshot_interval_s=60.0)


def _run(system, surface, net, t_end):
    t = 0.0
    while t < t_end - 1e-9:
        dt = min(system.stable_dt(surface), 5.0, t_end - t)
        surface, net = system.step(surface, net, t, dt)
        t += dt
    return surface, net


@pytest.mark.parametrize("order", [1, 2])
def test_control_sections_off_and_on_leave_the_coupled_run_bit_identical(order: int) -> None:
    """NumPy is deterministic, so the full state is compared bit for bit. The GPU flux
    kernels use atomics (run-to-run round-off); they are covered by the next test."""
    off = _coupled("numpy", None, order)
    s_off, n_off = _run(off[0], *off[1:3], 300.0)
    on = _coupled("numpy", _sections, order)
    s_on, n_on = _run(on[0], *on[1:3], 300.0)
    assert off[0].control_accounting is None and off[0].flux_line_volumes == {}
    for a, b in ((s_off.h_m, s_on.h_m), (s_off.hu_m2ps, s_on.hu_m2ps), (s_off.hv_m2ps, s_on.hv_m2ps),
                 (n_off.volume_m3, n_on.volume_m3), (n_off.q_m3ps, n_on.q_m3ps)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert off[0].ledger == on[0].ledger
    assert on[0].flux_line_volumes["x100"]["net_m3"] > 0.0


@pytest.mark.parametrize("name", [b for b in BACKENDS if b != "numpy"])
@pytest.mark.parametrize("order", [1, 2])
def test_probe_does_not_change_the_gpu_step(name: str, order: int) -> None:
    """One step from the same state with and without probing. The probe only reads buffers
    the kernels already wrote, and the kernel sources are unchanged. The atomic scatter in
    edge pass B is not bit-reproducible run to run, so the states are compared at float32
    round-off (as the soil-infiltration tests do for the GPU backends)."""
    xp, host, topo, cent = _box(name, order)
    state = _state(xp, INITIAL["dam_break_wet"](cent))
    line = FluxLine.from_cells("mid", host, cent[:, 0] < 65.0)
    acc = ControlSectionAccounting(ControlSections(lines=[line]), xp, host.edge_length_m.shape[0])
    forcing = TriangularSurfaceForcing()
    a, _ = step_triangular_surface(state, topo, forcing, timestep_s=0.5)
    b, diag = step_triangular_surface(state, topo, forcing, timestep_s=0.5, probe_edges=acc.probe_edges)
    for x, y in ((a.h_m, b.h_m), (a.hu_m2ps, b.hu_m2ps), (a.hv_m2ps, b.hv_m2ps)):
        np.testing.assert_allclose(_host(y, name), _host(x, name), rtol=1e-6, atol=1e-7)
        assert y.dtype == x.dtype
    assert diag.probe_edge_volume_m3.shape == (line.edges.size,)
    # the probed transfer is what the cells received: west cells lost it, east cells gained it
    area = np.asarray(host.cell_area_m2, dtype=np.float64)
    h0 = INITIAL["dam_break_wet"](cent).astype(np.float32).astype(np.float64)
    gain = float(np.sum(((_host(b.h_m, name) - h0) * area)[cent[:, 0] > 65.0]))
    probe = float(np.sum(_host(diag.probe_edge_volume_m3, name).astype(np.float64) * line.sign))
    assert probe == pytest.approx(gain, rel=1e-5)


@pytest.mark.parametrize("name", BACKENDS)
def test_exchange_groups_sum_to_the_ledger_and_snapshots_are_cumulative(name: str) -> None:
    system, surface, net, host, cent = _coupled(name, _sections)
    surface, net = _run(system, surface, net, 300.0)
    groups = system.exchange_group_volumes
    total = system.ledger["exchange_1d_to_2d_m3"]
    assert set(groups) == {"upper", "lower"}
    assert groups["upper"]["gross_pos_m3"] > 0.0                         # the channel overtopped
    assert sum(g["net_m3"] for g in groups.values()) == pytest.approx(total, rel=1e-5)
    for g in groups.values():
        assert g["gross_pos_m3"] - g["gross_neg_m3"] == pytest.approx(g["net_m3"], rel=1e-6, abs=1e-6)
    series = system.control_section_series()
    np.testing.assert_allclose(series["t_s"], [60.0, 120.0, 180.0, 240.0, 300.0], atol=5.0)
    assert np.all(np.diff(series["exchange_groups"]["upper"]["gross_pos_m3"]) >= 0.0)
    assert series["lines"]["x100"]["net_m3"][-1] == pytest.approx(system.flux_line_volumes["x100"]["net_m3"],
                                                                rel=1e-6)
    system.snapshot_control_sections(300.0)
    assert len(system.control_section_series()["t_s"]) == 6


def test_validation() -> None:
    _, host, _, cent = _box("numpy", 1)
    with pytest.raises(ValueError):
        FluxLine("a", [1, 1], [1, 1])
    with pytest.raises(ValueError):
        FluxLine("a", [1, 2], [1, 0])
    with pytest.raises(ValueError):
        FluxLine.from_edges("a", host, [10 ** 7])
    with pytest.raises(ValueError):
        ControlSectionAccounting(ControlSections(exchange_groups={"a": [0, 1, 1]}), np, 10, n_pairs=4)
    with pytest.raises(ValueError):
        ControlSections(snapshot_interval_s=0.0)
