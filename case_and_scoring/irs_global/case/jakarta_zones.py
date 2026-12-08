"""Output-only zone and level-group files for Jakarta X-JKT (7 Nov 2026), for run_city.py --zone-lines / --level-groups.

    PYTHONPATH=case python case/jakarta_zones.py

Zone sets (one id per mesh triangle, -1 = none; case/mesh.py order, pixel k -> triangles 2k, 2k+1):
- zone_kelurahan / zone_kecamatan: official village (admin 4) and sub-district (admin 3) boundaries of DKI Jakarta,
  HDX COD-AB Indonesia v01 (valid 1 Apr 2020, CC BY-IGO; inputs/jakarta/admin_boundaries_2026-11, added 7 Nov 2026 after
  Udit approved the download). A cell takes the polygon containing its centre (UTM 48S); id = index in the sorted list
  of pcodes present (names in zones_xjkt.json). RW (below kelurahan) has no open boundary file, so kelurahan is the
  finest neighbourhood level.
- zone_grid1km: 1 km x 1 km squares of the UTM 48S grid (id = row * 100 + column of the square, from the grid origin).
- zone_armA: 0 = Waduk Melati (arm-A storage), 1 = the 500 m ring around it (arm-A local area), 2 = rest of the domain.
Level groups (mean water level per group, series.npz): Waduk Pluit (pump intake), Waduk Melati, all other water / drain
cells.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, load_city  # noqa: E402


def admin_zones(g, rr, cc):
    """Kelurahan / kecamatan id per domain cell (centre-in-polygon), with the pcode -> name lists."""
    import shapefile
    from pyproj import Transformer
    from rasterio import features
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import transform as sh_transform
    root = Path(__file__).resolve().parents[1]
    r = shapefile.Reader(str(root / "inputs/jakarta/admin_boundaries_2026-11/idn_admin4.shp"))
    tr = Transformer.from_crs(4326, g["crs"], always_xy=True).transform
    recs = [(sr.record.as_dict(), sr.shape) for sr in r.iterShapeRecords() if sr.record["adm1_pcode"] == "ID31"]
    at = from_origin(g["x0"], g["y1"], g["cell"], g["cell"])
    shp = (g["ny"], g["nx"])
    def burn(key, name):
        codes = sorted({d[key] for d, _ in recs})
        idx = {c: i for i, c in enumerate(codes)}
        ras = features.rasterize(((sh_transform(tr, shape(s.__geo_interface__)), idx[d[key]]) for d, s in recs),
                                 out_shape=shp, transform=at, fill=-1, dtype="int32")
        ids = ras[rr, cc]
        names = {}
        for d, _ in recs:
            names[idx[d[key]]] = f"{d[key]} {d[name]}"
        present = sorted(set(ids[ids >= 0].tolist()))
        return ids, {str(i): names[i] for i in present}
    kel, kn = burn("adm4_pcode", "adm4_name")
    kec, cn = burn("adm3_pcode", "adm3_name")
    return kel, kec, kn, cn


def main():
    from scipy import ndimage
    c = load_city("jakarta_pluit")
    out = derived(c)
    st = np.load(out / "static.npz")
    g = json.loads(str(st["grid"]))
    dom = st["domain"]
    rr, cc = np.nonzero(dom)
    k_cell = int(round(1000.0 / g["cell"]))
    grid1 = (rr // k_cell) * 100 + (cc // k_cell)
    ring = np.load(out / "arm_A_local.npy")
    lab, _ = ndimage.label(st["pond"] == 2)
    mel_id = json.loads((out / "arm_A.json").read_text())
    # Waduk Melati = the pond component of arm_A_local's centre (re-derived as in jakarta_arm_a.py)
    from jakarta_arm_a import MELATI_LL
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, g["crs"], always_xy=True).transform(*MELATI_LL)
    r, q = int((g["y1"] - y) // g["cell"]), int((x - g["x0"]) // g["cell"])
    ids = np.unique(lab[r - 5:r + 6, q - 5:q + 6])
    mel = lab == ids[ids > 0][0]
    if int(mel.sum()) != mel_id["melati_cells"]:
        raise SystemExit("Waduk Melati cells differ from arm_A.json")
    arm = np.where(mel, 0, np.where(ring, 1, 2))[rr, cc]
    rep = lambda a: np.repeat(np.asarray(a, np.int64), 2)       # noqa: E731
    kel, kec, kel_names, kec_names = admin_zones(g, rr, cc)
    np.savez(out / "zone_lines_xjkt.npz", zone_kelurahan=rep(kel), zone_kecamatan=rep(kec), zone_grid1km=rep(grid1),
             zone_armA=rep(arm))
    pond = st["pond"][rr, cc]
    water = st["cls"][rr, cc] == 1
    grp = np.where(pond == 1, 0, np.where(mel[rr, cc], 1, np.where(water, 2, -1)))
    np.savez(out / "level_groups_xjkt.npz", group=rep(grp), names=np.array(["Waduk Pluit", "Waduk Melati", "other water/drains"]))
    zinfo = {"rules": __doc__.split("\n\n")[2], "grid1km_zones": int(np.unique(grid1).size),
             "kelurahan": kel_names, "kecamatan": kec_names, "cells_outside_admin": int((kel < 0).sum() * 2),
             "armA_cells": {str(k): int((arm == k).sum() * 2) for k in (0, 1, 2)},
             "level_groups_cells": {n: int((grp == k).sum() * 2) for k, n in enumerate(["Waduk Pluit", "Waduk Melati", "other"])},
             "triangles": int(2 * rr.size)}
    (out / "zones_xjkt.json").write_text(json.dumps(zinfo, indent=1))
    print(json.dumps(zinfo, indent=1))


if __name__ == "__main__":
    main()
