"""Map of a city's classes and the S2 / S3 change in maximum depth vs B (one storm size), plus the IRS curve.

    ~/.venvs/floodastra-plus/bin/python case/irs_map.py dhaka [--scale 1] [--basis event]
-> derived/share/<city>_irs_map_<release>_x<scale>.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, REPO, derived, load_city  # noqa: E402


def to_grid(vals, pix, shape, agg="mean"):
    out = np.full(shape[0] * shape[1], np.nan)
    s = np.bincount(pix, weights=vals, minlength=out.size)
    n = np.bincount(pix, minlength=out.size)
    ok = n > 0
    out[ok] = s[ok] / n[ok]
    return out.reshape(shape)


def _run_dir(d, name):
    """Run folder, or the same run made on GPU host A (_liberty, formerly _dgx) or GPU host B (_opulence)."""
    p = d / "runs" / name
    for host in ("", "_liberty", "_dgx", "_opulence", "_arc", "_mac"):   # GPU host A (formerly _dgx), GPU host B, GPU host C, Mac runner
        if (d / "runs" / (name + host)).exists():
            return d / "runs" / (name + host)
    return p


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    from matplotlib.patches import Patch

    ap = argparse.ArgumentParser()
    ap.add_argument("city")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--release", default="R1.5")
    ap.add_argument("--basis", default="event", choices=["max", "event"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--static-tag", default="", help="variant static layers static<tag>.npz (DEM sensitivity)")
    ap.add_argument("--btag", default="")
    a = ap.parse_args()
    c = load_city(a.city)
    d = derived(c)
    st = np.load(d / f"static{a.static_tag}.npz")
    g = json.loads(str(st["grid"]))
    shape = (g["ny"], g["nx"])
    ext = [g["x0"] / 1e3, (g["x0"] + g["nx"] * g["cell"]) / 1e3, (g["y1"] - g["ny"] * g["cell"]) / 1e3, g["y1"] / 1e3]
    run = lambda s: _run_dir(d, f"{c['name']}_{s}_{a.release}_x{a.scale:.1f}{a.btag if s == 'B' else a.tag}")   # noqa: E731

    def depth(s):
        m = np.load(run(s) / "max_depth.npz")["max_depth"].astype(float)
        if a.basis == "event":
            m = np.maximum(m - np.load(run(s) / "final_depth.npz")["h0"], 0.0)
        return m
    pix = np.load(run("B") / "cells.npz")["pixel"]
    hb = depth("B")
    irs = json.loads((d / f"irs_{c['name']}_{a.release}{a.tag}.json").read_text())
    e = irs["sizes"][f"x{a.scale:.1f}"]
    scens = [s for s in ("S2", "S3", "S4") if s in e["scenarios"]]
    n = len(scens)
    fig, ax = plt.subplots(1, n + 2, figsize=(5.6 * (n + 1) + 5, 7.5), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1] * (n + 1) + [0.9]})
    cols = ["#2ca25f", "#6baed6", "#d95f0e", "#fee391", "#a1d99b", "#d9d9d9"]
    cls = np.where(st["domain"], st["cls"], -1).astype(float)
    cls[cls < 0] = np.nan
    ax[0].imshow(cls, extent=ext, cmap=ListedColormap(cols), vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax[0].imshow(np.where(st["bwater"], 1, np.nan), extent=ext, cmap=ListedColormap(["#1f4e9c"]), interpolation="nearest")
    ax[0].imshow(np.where(st["urban_channel"] & st["domain"], 1, np.nan), extent=ext, cmap=ListedColormap(["#e7298a"]),
                 interpolation="nearest")
    hs = [Patch(color=cols[i], label=CLASS_NAMES[i]) for i in range(6)]
    hs += [Patch(color="#1f4e9c", label="boundary river (stage)"), Patch(color="#e7298a", label="S2 wall reaches")]
    ax[0].legend(handles=hs, loc="lower left", fontsize=7)
    ax[0].set_title(f"{c['name'].title()}: receptor classes (30 m, global data)")
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5)
    for k, s in enumerate(scens, 1):
        dh = to_grid(depth(s) - hb, pix, shape)
        im = ax[k].imshow(dh, extent=ext, cmap="RdBu_r", norm=norm, interpolation="nearest")
        v = e["scenarios"][s][a.basis]
        ax[k].set_title(f"{s} - B, max depth ({a.basis} basis), x{a.scale:.1f} ({e['depth_mm']:.0f} mm)\n"
                        f"net non-designated relief {v['net_nondesignated_relief_volume_mm3']:+.2f} M m3; "
                        f"donor relief {v['donor_relief_volume_mm3']:+.2f}")
    fig.colorbar(im, ax=ax[1:n + 1], shrink=0.7, label="change in maximum depth (m); red = deeper")
    for a_ in ax[:n + 1]:
        a_.set_xlabel("UTM E (km)")
        a_.set_ylabel("UTM N (km)")
    # IRS curve
    xs, y2, y3, y2m, y3m, T = [], [], [], [], [], []
    for k, ee in sorted(irs["sizes"].items(), key=lambda kv: float(kv[0][1:])):
        if "S2" in ee["scenarios"] and "S3" in ee["scenarios"]:
            xs.append(float(k[1:]))
            y2.append(ee["scenarios"]["S2"]["event"]["net_nondesignated_relief_volume_mm3"])
            y3.append(ee["scenarios"]["S3"]["event"]["net_nondesignated_relief_volume_mm3"])
            y2m.append(ee["scenarios"]["S2"]["max"]["net_nondesignated_relief_volume_mm3"])
            y3m.append(ee["scenarios"]["S3"]["max"]["net_nondesignated_relief_volume_mm3"])
            T.append(ee["return_period_yr"])
    ax[-1].axhline(0, color="k", lw=0.8)
    ax[-1].plot(xs, y2, "o-", color="#d95f0e", label="S2 wall (event basis)")
    ax[-1].plot(xs, y3, "o-", color="#2ca25f", label="S3 wall + receiver (event basis)")
    ax[-1].plot(xs, y2m, "o--", color="#d95f0e", alpha=0.5, label="S2 (max basis)")
    ax[-1].plot(xs, y3m, "o--", color="#2ca25f", alpha=0.5, label="S3 (max basis)")
    if c["name"] != "surat":
        ax[-1].plot([1.0], [-2.2], "x", color="#d95f0e", ms=9, label="Surat S2 x1.0 (R1.2)")
        ax[-1].plot([1.0], [1.11], "x", color="#2ca25f", ms=9, label="Surat S3 x1.0 (R1.2)")
    ax[-1].set_xlabel("storm size (x local 100-yr 1-day rain)")
    ax[-1].set_ylabel("net non-designated relief (M m3); + helped, - burdened")
    ax[-1].set_title("IRS vs storm size")
    for x, t, y in zip(xs, T, y3):
        if t:
            ax[-1].annotate(f"{t:.0f} yr" if t < 1e4 else ">1e4 yr", (x, y), textcoords="offset points", xytext=(4, 6), fontsize=7)
    ax[-1].legend(fontsize=7)
    out = REPO / "derived" / "share" / f"{c['name']}_irs_map_{a.release}_x{a.scale:.1f}{a.tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
