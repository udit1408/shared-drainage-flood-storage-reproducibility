"""Arm P lowers only the selected MCG pond and park cells, by the declared depths; other arms leave the bed unchanged."""
from types import SimpleNamespace

import numpy as np

import gurugram_case as gc
import run_case as rc


def _case():
    n = gc.static_layers()["bed"].shape[0]
    rng = np.random.default_rng(0)
    orig = np.sort(rng.choice(n, 200_000, replace=False))
    sel = [c for k in ("ponds", "parks") for c in rc.ARM_P_SELECTION[k]["orig_cells"]]
    orig = np.unique(np.concatenate([orig, sel]))
    topo = SimpleNamespace(bed_elevation_m=rng.normal(220, 5, orig.size).astype(np.float32))
    return SimpleNamespace(topology_host=topo, cell_orig=orig, cell_area=np.ones(orig.size), changes={})


def _replace(obj, **kw):
    return SimpleNamespace(**{**vars(obj), **kw})


def test_P_touches_only_selected_cells():
    rc.replace = _replace
    case = _case()
    bed0 = np.asarray(case.topology_host.bed_elevation_m).copy()
    rc.apply_storage_arm(case, SimpleNamespace(design_arm="P"))
    d = bed0 - np.asarray(case.topology_host.bed_elevation_m)
    expect = np.zeros_like(d)
    for k in ("ponds", "parks"):
        s = rc.ARM_P_SELECTION[k]
        expect[np.isin(case.cell_orig, s["orig_cells"])] = s["lower_m"]
    np.testing.assert_allclose(d, expect, atol=1e-4)
    assert (d != 0).sum() == sum(len(rc.ARM_P_SELECTION[k]["orig_cells"]) for k in ("ponds", "parks"))


def test_P_cells_are_s3_receivers():
    st = gc.static_layers()
    po = st["park_of"]
    for c in rc.ARM_P_SELECTION["parks"]["orig_cells"]:
        assert po[c] >= 0 and st["park_area"][po[c]] >= gc.PARK_MIN_AREA_M2 and not st["building"][c]
        assert st["pond_of"][c] < 0 and st["wet_id"][c] == 0
    for c in rc.ARM_P_SELECTION["ponds"]["orig_cells"]:
        assert st["pond_of"][c] >= 0 and not st["building"][c]


def test_other_arms_leave_bed():
    rc.replace = _replace
    for arm in ("0", "A", "W", "AB"):
        case = _case()
        bed0 = np.asarray(case.topology_host.bed_elevation_m).copy()
        rc.apply_storage_arm(case, SimpleNamespace(design_arm=arm))
        np.testing.assert_array_equal(case.topology_host.bed_elevation_m, bed0)
        assert case.changes == {}


if __name__ == "__main__":
    test_P_touches_only_selected_cells(); test_P_cells_are_s3_receivers(); test_other_arms_leave_bed()
    print("storage-arm tests PASS")
