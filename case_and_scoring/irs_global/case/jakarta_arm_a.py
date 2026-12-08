"""Arm A for Jakarta X-JKT (7 Nov 2026): retention storage added in Waduk Melati -> derived/jakarta_pluit/static_XJKT-A.npz.

    PYTHONPATH=case python case/jakarta_arm_a.py

Rule (stylised, fixed before any run): the World Bank JUFMP/JEDI project added 80,500 m3 of retention storage (ICR4907,
IRI #2, achieved, 2019) in four basins: Waduk Melati, Sunter Utara, Sunter Selatan and Sunter Timur III. Only Waduk
Melati drains to Pluit; the split between the four is not given. Arm A places the whole 80,500 m3 in Waduk Melati:
its bed (OSM polygon cells, class 1) is lowered uniformly by V / area. Labelled stylised: the documented volume, put in
the one JUFMP basin inside the Pluit system. Terrain-only rule; nothing else changes.
Also writes the arm-A local area (Melati cells plus a LOCAL_RING_M ring inside the domain), the sub-area on which A is
scored (as X-HOU scored A on its upstream areas), as arm_A.json / arm_A_local.npy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, load_city  # noqa: E402

V_M3 = 80500.0
MELATI_LL = (106.8182, -6.1979)
LOCAL_RING_M = 500.0


def main():
    from pyproj import Transformer
    from scipy import ndimage
    c = load_city("jakarta_pluit")
    out = derived(c)
    st = dict(np.load(out / "static.npz"))
    g = json.loads(str(st["grid"]))
    x, y = Transformer.from_crs(4326, g["crs"], always_xy=True).transform(*MELATI_LL)
    r, cc = int((g["y1"] - y) // g["cell"]), int((x - g["x0"]) // g["cell"])
    lab, _ = ndimage.label(st["pond"] == 2)
    win = lab[r - 5:r + 6, cc - 5:cc + 6]
    ids = np.unique(win[win > 0])
    if ids.size != 1:
        raise SystemExit(f"Waduk Melati not uniquely found: {ids}")
    mel = lab == ids[0]
    area = float(mel.sum() * g["cell"] ** 2)
    dz = V_M3 / area
    zb = st["z_bed"].copy()
    zb[mel] -= dz
    st["z_bed"], st["z_filled"] = zb, np.where(mel, st["z_filled"] - dz, st["z_filled"])
    np.savez_compressed(out / "static_XJKT-A.npz", **st)
    ring = ndimage.binary_dilation(mel, iterations=int(round(LOCAL_RING_M / g["cell"]))) & st["domain"]
    np.save(out / "arm_A_local.npy", ring)
    info = {"rule": __doc__.split("\n\n")[2].replace("\n", " "), "melati_cells": int(mel.sum()), "melati_ha": area / 1e4,
            "lowered_m": dz, "added_m3": V_M3, "local_area_km2": float(ring.sum() * g["cell"] ** 2 / 1e6),
            "local_people": float(st["people"][ring].sum()), "local_ring_m": LOCAL_RING_M}
    (out / "arm_A.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
