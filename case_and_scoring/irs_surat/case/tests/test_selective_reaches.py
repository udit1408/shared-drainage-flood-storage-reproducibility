"""Input regressions on supplied Surat data, not field validation."""
import numpy as np
import pytest
import surat_case as sc


FIELDS = ("invert_m", "dz_m", "area_m2", "width_m", "radius_m", "conveyance")
ALL = set(sc.TOPO_BASE) - {"Tapi"}


def assert_network_equal(a, b):
    for field in ("node_invert_m", "node_plan_length_m", "link_up", "link_dn",
                  "link_length_m", "link_manning_n"):
        np.testing.assert_array_equal(getattr(a[0], field), getattr(b[0], field))
    for group in ("node_tables", "link_tables"):
        aa, bb = getattr(a[0], group), getattr(b[0], group)
        assert len(aa) == len(bb)
        for x, y in zip(aa, bb):
            for field in FIELDS:
                np.testing.assert_array_equal(getattr(x, field), getattr(y, field))
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2:] == b[2:]


@pytest.mark.parametrize("roughness", ["global", "mike", "section"])
@pytest.mark.parametrize("geometry", ["interpolate", "series"])
def test_exact_legacy_endpoints(monkeypatch, roughness, geometry):
    monkeypatch.setattr(sc, "ROUGHNESS_RULE", roughness)
    monkeypatch.setattr(sc, "LINK_GEOMETRY", geometry)
    for selected, legacy in [(set(), "B"), (ALL, "S2")]:
        assert_network_equal(sc.build_network("S3", packaged_reaches=selected), sc.build_network(legacy))


def test_crest_endpoints_and_disjoint_union(monkeypatch):
    monkeypatch.setattr(sc, "CREST_SOURCE", "highest")
    base, all_ = sc.crest_profiles("B"), sc.crest_profiles("S2")
    for selected, reference in [(set(), base), (ALL, all_)]:
        actual = sc.crest_profiles("S3", packaged_reaches=selected)
        assert actual.keys() == reference.keys()
        for key in reference:
            for a, b in zip(actual[key], reference[key]):
                np.testing.assert_array_equal(a, b)
    # Illustrative disjoint fixture only; does not choose the paper's A/B pair.
    union = sc.crest_profiles("S3", packaged_reaches={"Creek2", "Creek5"})
    for key, value in union.items():
        reference = (all_ if key[0] in {"Creek2", "Creek5"} else base)[key]
        for a, b in zip(value, reference):
            np.testing.assert_array_equal(a, b)


def test_union_link_geometry_and_junction_provenance(monkeypatch):
    monkeypatch.setattr(sc, "ROUGHNESS_RULE", "mike")
    arms, audits = {}, {}
    for arm, selected in [("0", set()), ("A", {"Creek2"}), ("B", {"Creek5"}),
                          ("AB", {"Creek2", "Creek5"})]:
        audit = {}
        arms[arm] = sc.build_network("S3", packaged_reaches=selected, audit=audit)
        audits[arm] = audit
    for k, (reach, _) in enumerate(arms["0"][3]):
        source = arms["A"] if reach == "Creek2" else arms["B"] if reach == "Creek5" else arms["0"]
        assert arms["AB"][0].link_manning_n[k] == source[0].link_manning_n[k]
        for field in FIELDS:
            np.testing.assert_array_equal(getattr(arms["AB"][0].link_tables[k], field),
                                          getattr(source[0].link_tables[k], field))
    assert any(j["mixed"] for j in audits["AB"]["junctions"])
    for arm, audit in audits.items():
        assert arms[arm][2:] == arms["0"][2:]
        for junction in audit["junctions"]:
            minimum = min(v["section_invert_m"] for v in junction["candidates"])
            assert junction["winner"]["section_invert_m"] == minimum
            assert arms[arm][0].node_tables[junction["node"]].invert_m == minimum


def test_invalid_protected_reaches():
    for selected in [{"Tapi"}, {"typo"}]:
        with pytest.raises(ValueError, match="protected"):
            sc.build_network("S3", packaged_reaches=selected)


def test_selective_profile_exports_fail_closed(monkeypatch):
    monkeypatch.setattr(sc, "CREST_SOURCE", "profile")
    with pytest.raises(ValueError, match="protected Tapi"):
        sc.crest_profiles("S3", packaged_reaches={"Creek2"})


def test_common_initial_vectors_and_real_bank_link_mapping():
    from floodastra.io.mike_lateral_links import read_lateral_links
    links = read_lateral_links(sc.S2DIR / "LateralLinkConnections.txt")
    keys = list(zip(links.branch, links.chainage))
    cells = np.arange(len(keys)) % 2
    bed = np.array([0., .25])  # tiny common surface; real bank keys and lengths
    lengths = links.seg_length_m * links.weight
    records = {}
    for label, selected in [('0', set()), ('A', {'Creek2'}), ('B', {'Creek5'}),
                            ('AB', {'Creek2', 'Creek5'}), ('all', ALL)]:
        network = sc.build_network('S3', packaged_reaches=selected)
        profiles = sc.crest_profiles('S3', packaged_reaches=selected)
        crest = []
        for k, (reach, ch) in enumerate(keys):
            profile = profiles.get((reach, links.side[k]))
            crest.append(max(float(np.interp(ch, *profile)) if profile is not None else bed[cells[k]], bed[cells[k]]))
        coupling = sc.finish_coupling((keys, cells, np.array(crest), lengths), network[2], np.arange(2), bed)
        records[label] = (sc.initial_levels('S2', network[2], network[4], len(network[0].node_tables)),
                          sc.initial_discharge('S2', network[3]), coupling)
    for level, q, coupling in records.values():
        np.testing.assert_array_equal(level, records['0'][0])
        np.testing.assert_array_equal(q, records['0'][1])
        for name in ('node', 'cell', 'length_m'):
            np.testing.assert_array_equal(getattr(coupling, name), getattr(records['0'][2], name))
    for i, (reach, _) in enumerate(keys):
        source = 'A' if reach == 'Creek2' else 'B' if reach == 'Creek5' else '0'
        assert records['AB'][2].crest_m[i] == records[source][2].crest_m[i]


def test_actual_network_short_mass_and_speed(monkeypatch):
    import time
    from floodastra.physics import network1d as n1
    monkeypatch.setattr(sc, "ROUGHNESS_RULE", "mike")
    common = sc.build_network("B")
    level = np.array([t.invert_m + 1 for t in common[0].node_tables], np.float32)
    timings = []
    for selected in [set(), {"Creek2"}, {"Creek5"}, {"Creek2", "Creek5"}]:
        net = sc.build_network("S3", packaged_reaches=selected)[0]
        arr = n1.to_arrays(net, np)
        state = n1.NetworkState(n1.volume_from_level(arr, level), np.zeros(arr.n_links, np.float32))
        initial = state.volume_m3.astype(float).sum()
        for _ in range(5):
            state, _ = n1.step(arr, state, .001)
        start = time.perf_counter()
        for _ in range(100):
            state, _ = n1.step(arr, state, .001)
        timings.append((time.perf_counter()-start)*10)
        assert np.isfinite(state.volume_m3).all() and np.isfinite(state.q_m3ps).all()
        assert (state.volume_m3 >= 0).all()
        assert abs(state.volume_m3.astype(float).sum()-initial) <= initial*1e-6
        if len(timings) > 1:
            assert timings[-1] <= timings[0]*2, f"selective network slowdown: {timings} ms/step"


def test_partial_packages_tiny_coupled_mass_and_legacy_dtype(monkeypatch):
    from floodastra.core.backends import get_array_backend
    from floodastra.core.config import BackendConfig
    from floodastra.core.triangular_backend import (TriangularSurfaceState, build_triangular_surface_topology,
                                                   triangular_topology_to_backend)
    from floodastra.coupling.channel_surface import BankCoupling, CoupledChannelSurface
    from floodastra.forcing import SurfaceForcingBuilder
    from floodastra.physics import network1d as n1
    monkeypatch.setattr(sc, "ROUGHNESS_RULE", "mike")
    baseline = sc.build_network('B')
    levels = np.array([t.invert_m + 1 for t in baseline[0].node_tables], np.float32)
    target_key = min((k for k in baseline[2] if k[0] == 'Creek5'), key=lambda k: abs(k[1]-4000))
    target_node = baseline[2][target_key]
    xy = np.array([[0., 0.], [10, 0], [0, 10], [10, 10]])
    triangles = np.array([[0, 1, 2], [1, 3, 2]])
    base_profile = sc.crest_profiles('B')[('Creek5', 'left')]
    ground = float(np.interp(target_key[1], *base_profile))-.5
    topo = build_triangular_surface_topology(xy, triangles, bed_elevation_m=np.full(2, ground),
                                             manning_n=.03, boundary_mode='closed')
    topo = triangular_topology_to_backend(topo, get_array_backend(BackendConfig(name='numpy')))
    reference_dtypes = None
    for selected in [set(), {'Creek2'}, {'Creek5'}, {'Creek2', 'Creek5'}]:
        network = sc.build_network('S3', packaged_reaches=selected)[0]
        arr = n1.to_arrays(network, np)
        profile = sc.crest_profiles('S3', packaged_reaches=selected)[('Creek5', 'left')]
        crest = max(ground, float(np.interp(target_key[1], *profile)))
        coupling = BankCoupling(np.array([target_node]), np.array([0]), np.array([crest]),
                                np.array([10.]), coefficient=1.838*sc.WEIR_C_TO_COEF)
        system = CoupledChannelSurface(surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
            surface_forcing=SurfaceForcingBuilder(topo, xy[triangles].mean(axis=1)),
            network=arr, coupling=coupling, xp=np, exchange_scheme='implicit')
        surface = TriangularSurfaceState(np.ones(2, np.float32), np.zeros(2, np.float32), np.zeros(2, np.float32))
        net = n1.NetworkState(n1.volume_from_level(arr, levels), np.zeros(arr.n_links, np.float32))
        total = lambda: np.dot(surface.h_m.astype(float), topo.cell_area_m2) + net.volume_m3.astype(float).sum()
        initial = total()
        for step in range(10):
            surface, net = system.step(surface, net, step*.001, .001)
        assert abs(total()-initial) <= initial*1e-5
        arrays = (surface.h_m, surface.hu_m2ps, surface.hv_m2ps, net.volume_m3, net.q_m3ps)
        # The generic NumPy coupler promotes some reference arithmetic to float64.
        # Preserve its baseline dtype contract. The actual Metal gate separately
        # requires every production state to remain float32.
        dtypes = tuple(a.dtype for a in arrays)
        if reference_dtypes is None:
            reference_dtypes = dtypes
        assert dtypes == reference_dtypes
        assert all(np.isfinite(a).all() for a in arrays)
        assert (surface.h_m >= 0).all() and (net.volume_m3 >= 0).all()
