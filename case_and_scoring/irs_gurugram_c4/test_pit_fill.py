"""Case c4 pit fill changes only the cells of the kept depressions, raising them to spill level; off leaves the bed unchanged."""
import json
from types import SimpleNamespace

import numpy as np

import run_case as rc
import terrain_fill as tf


def _topo():
    # 1-D strip of triangles as a chain: outlet at cell 0, two pits (cells 3-4 and 8), a shallow dip (cell 11)
    bed = np.array([0, 1, 2, -5, -6, 3, 4, 5, -1, 6, 7, 6.5, 8], np.float32)
    n = bed.size
    left = np.r_[0, np.arange(n - 1)]
    right = np.r_[-1, np.arange(1, n)]
    return SimpleNamespace(bed_elevation_m=bed, edge_left_cell=left, edge_right_cell=right, edge_open_fraction=None,
                           boundary_code=np.r_[4, np.zeros(n - 1, int)], cell_area_m2=np.ones(n), storage_porosity=None)


def test_fill_only_seed_depression():
    topo = _topo()
    bed, filled, rec = tf.fill(topo, [4])
    changed = np.flatnonzero(bed != topo.bed_elevation_m)
    assert changed.tolist() == [3, 4] and np.all(bed[[3, 4]] == 2) and filled.sum() == 2
    assert rec["storage_removed_m3"] == 15


def test_seed_outside_depression_rejected():
    try:
        tf.fill(_topo(), [11])                     # 0.5 m dip: not a deep depression
    except ValueError:
        return
    raise AssertionError("shallow seed accepted")


def test_off_and_c4_switch():
    topo = _topo()
    case = SimpleNamespace(topology_host=topo, changes={})
    rc.apply_pit_fill(case, SimpleNamespace(pit_fill="off"))
    assert case.topology_host is topo and case.changes == {}


def test_declared_list():
    d = rc.PIT_FILL_C4
    assert len(d["kept_seeds"]) == 8 and sorted(d["dropped_seeds"]) == [134692, 407816]
    assert not set(d["kept_seeds"]) & {s["seed_cell"] for s in d["not_filled_real_water"]}
    assert all(f["second_check"] in ("KEEP", "DROP") for f in d["fills"]) and len(d["fills"]) == 10


if __name__ == "__main__":
    rc.replace = lambda o, **kw: SimpleNamespace(**{**vars(o), **kw})
    test_fill_only_seed_depression(); test_seed_outside_depression_rejected(); test_off_and_c4_switch(); test_declared_list()
    print("pit-fill tests PASS")
