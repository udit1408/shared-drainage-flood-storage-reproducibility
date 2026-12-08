"""Where do FloodAstra+ and MIKE+ scenario differences (S - B) disagree? Volume change of maximum
depth (m3) by land class and by nearest 1D reach, and a direct B-vs-B / S-vs-S volume check.

    python irs_spatial.py --tag _v9 [--scenario S3]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import irs_on_mesh as im
import surat_case as sc
from floodastra.io.mike_mesh import read_mike_mesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_v9")
    ap.add_argument("--release", default="", help="R1.0 -> runs surat_<scenario>_R1.0")
    ap.add_argument("--scenario", default="S3")
    a = ap.parse_args()
    classes, area = im.element_classes_and_area()
    b = np.full(area.shape, np.nan)
    idx = np.load(im.TMP / "B_shp_idx.npy"); val = np.load(im.TMP / "B_shp_val.npy")
    b[idx[idx >= 0]] = val[idx >= 0]
    mike = {"B": np.nan_to_num(b)}
    mike[a.scenario] = np.load(sc.EXP / f"results2d/basecase_HYD_2026r_200m2_RT_{a.scenario}_TSBaseDefault_2D_Flood_statistics.npz")["Maximum_water_depth"]
    ours = {}
    for s in ("B", a.scenario):
        run = sc.LAB / "irs_surat/derived/floodastra_runs" / (f"surat_{s}_{a.release}" if a.release else f"{s}_mlx{a.tag}")
        ours[s] = np.load(run / "max_depth.npz")["max_depth"][np.load(run / "element_map.npy")]
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    net, xy, hp, _, _ = sc.build_network(a.scenario)
    reach_of = {}
    for (r, c), i in hp.items():
        reach_of.setdefault(i, r)
    cent = mesh.cell_centroids_xy
    nearest = np.empty(len(cent), dtype=np.int64)
    for k in range(0, len(cent), 20000):   # nearest 1D node, chunked (no scipy)
        d2 = ((cent[k:k + 20000, None, :] - xy[None, :, :]) ** 2).sum(-1)
        nearest[k:k + 20000] = d2.argmin(1)
    reach = np.array([reach_of.get(int(i), "?") for i in nearest])
    dom = classes >= 0
    group = {0: "wetland (accommodator)", 2: "built-up (donor)", 3: "non-designated", 4: "non-designated", 5: "non-designated",
             1: "water bodies"}
    cls = np.array([group.get(int(c), "outside") for c in classes])
    w = lambda d: d * area / 1e6  # noqa: E731  (M m3 per element)
    df = pd.DataFrame({"reach": reach, "class": cls, "dom": dom,
                       "mike_dV": w(mike[a.scenario] - mike["B"]), "ours_dV": w(ours[a.scenario] - ours["B"]),
                       "B_diff": w(ours["B"] - mike["B"]), "S_diff": w(ours[a.scenario] - mike[a.scenario])})
    d = df[df.dom]
    print(f"Scenario {a.scenario} - B, maximum-depth volume change (M m3) by class:")
    print(d.groupby("class")[["mike_dV", "ours_dV", "B_diff", "S_diff"]].sum().round(3).to_string())
    print("\nBy nearest reach, non-designated + built-up only:")
    sub = d[d["class"].isin(["non-designated", "built-up (donor)"])]
    print(sub.groupby(["reach", "class"])[["mike_dV", "ours_dV", "B_diff", "S_diff"]].sum().round(3).to_string())


if __name__ == "__main__":
    main()
