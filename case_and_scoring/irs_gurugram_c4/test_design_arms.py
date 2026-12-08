"""Design arms touch only the selected drain links, and arm 0 leaves the network unchanged."""
from types import SimpleNamespace

import numpy as np

import gurugram_case as gc
import run_case as rc


def _arrays():
    return dict(np.load(gc.DER / "drains/storm_trunk_network.npz"))


def _changed(arm):
    base, arr = _arrays(), _arrays()
    rc.apply_design_arm(arr, SimpleNamespace(changes={}), SimpleNamespace(design_arm=arm))
    diff = set()
    for key in base:
        if base[key].shape == arr[key].shape and not np.array_equal(base[key], arr[key]):
            diff |= set(np.flatnonzero(base[key] != arr[key]).tolist()) if key.startswith("link_") else {key}
    return base, arr, diff


def test_arm_0_unchanged():
    assert _changed("0")[2] == set()


def test_arms_touch_only_selected_links():
    sel_a = set(rc.ARM_SELECTION["A_local_fix"]["links"])
    sel_w = set(rc.ARM_SELECTION["W_receiver_fix"]["links"])
    for arm, expect in (("A", sel_a), ("W", sel_w), ("AB", sel_a | sel_w)):
        base, arr, diff = _changed(arm)
        assert diff == expect, arm
        k = np.asarray(sorted(expect))
        np.testing.assert_allclose(arr["link_rect_width_m"][k], 2 * base["link_rect_width_m"][k])
        np.testing.assert_allclose(arr["link_capacity_m3ps"][k], 2 * base["link_capacity_m3ps"][k])
        for key in ("link_rect_height_m", "link_invert_m", "link_manning_n", "link_length_m", "node_invert_m"):
            np.testing.assert_array_equal(arr[key], base[key])


def test_selection_is_on_the_receiver_leg():
    sel = rc.ARM_SELECTION
    assert sel["receiver_leg"]["terminal_node"] in rc.DRAIN_OUTFALL_HEADS
    assert sel["A_local_fix"]["count"] > 0 and sel["W_receiver_fix"]["count"] > 0
    assert not set(sel["A_local_fix"]["links"]) & set(sel["W_receiver_fix"]["links"])


if __name__ == "__main__":
    test_arm_0_unchanged(); test_arms_touch_only_selected_links(); test_selection_is_on_the_receiver_leg()
    print("design-arm tests PASS")
