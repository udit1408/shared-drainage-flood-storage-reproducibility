"""Supplementary benchmark package: FloodAstra+ release vs MIKE+ (tables + figures).

    python si_benchmark.py --release R1.0

Writes derived/si/<release>/: depth_agreement.csv, volume_balance.csv, creek_levels.csv,
irs_benchmark.csv, parity.csv, maps_<scenario>.png and SI_benchmark_<release>.md.
All numbers are read from the release run folders and the MIKE+ outputs; nothing is typed in.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import irs_on_mesh as im  # noqa: E402
import surat_case as sc  # noqa: E402
from floodastra.io.mike_mesh import read_mike_mesh  # noqa: E402

RUNS = sc.LAB / "irs_surat/derived/floodastra_runs"
SETUP = sc.LAB / "nas_intake/data/model_setup/simulation_setup"
VB = {"B": SETUP / "baseline_2025_200m2/baseline_2025_200m2/creek_model_redesign_basecase_HYD_2026r_200m2_RT_m21fmVolumeBalance.html",
      "S2": SETUP / "trapezoidal_scenario_200m2/creek_model_redesign_basecase_HYD_2026r_200m2_RT_S2_TS_m21fmVolumeBalance.html",
      "S3": SETUP / "trapezoidal_scenario_200m2/creek_model_redesign_basecase_HYD_2026r_200m2_RT_S3_TS_m21fmVolumeBalance.html"}
# palette (dataviz reference instance): sequential blue; diverging blue <-> gray <-> red
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b82e2e"])
INK, MUTED, SURFACE = "#1f1f1e", "#6b6b68", "#fcfcfb"


def mike_volume_balance(path: Path) -> dict:
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", path.read_text(errors="ignore"))))
    out = {}
    for key, lab in (("rain", "D: Total volume from precipitation/evaporation"), ("boundary", "E: Total volume from boundaries"),
                     ("creek_net", "C: Total volume from source"), ("final", "B: Final volume in model area")):
        m = re.search(re.escape(lab) + r"\s+(-?[\d.]+)", t)
        out[key] = float(m.group(1)) / 1e6 if m else np.nan
    return out


def stats(o: np.ndarray, m: np.ndarray, area: np.ndarray, dom: np.ndarray) -> dict:
    wo, wm = (o >= 0.05) & dom, (m >= 0.05) & dom
    h, mi, fa = area[wo & wm].sum(), area[~wo & wm].sum(), area[wo & ~wm].sum()
    both = wo & wm
    w = area[both] / area[both].sum()
    d = o[both] - m[both]
    return {"CSI": h / (h + mi + fa), "hit_rate": h / (h + mi), "false_alarm_ratio": fa / (h + fa),
            "bias_m": float(np.sum(w * d)), "MAE_m": float(np.sum(w * np.abs(d))), "RMSE_m": float(np.sqrt(np.sum(w * d * d))),
            "flooded_area_km2_floodastra": wo.astype(float) @ area / 1e6, "flooded_area_km2_mikeplus": wm.astype(float) @ area / 1e6,
            "volume_Mm3_floodastra": float(area[dom] @ o[dom] / 1e6), "volume_Mm3_mikeplus": float(area[dom] @ m[dom] / 1e6)}


def grid_mean(xy: np.ndarray, v: np.ndarray, cell: float = 60.0):
    x0, y0 = xy.min(0)
    ix = ((xy[:, 0] - x0) // cell).astype(int)
    iy = ((xy[:, 1] - y0) // cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    s = np.zeros((ny, nx)); n = np.zeros((ny, nx))
    np.add.at(s, (iy, ix), v); np.add.at(n, (iy, ix), 1)
    with np.errstate(invalid="ignore"):
        g = s / n
    g[n == 0] = np.nan
    return g, (x0, x0 + nx * cell, y0, y0 + ny * cell)


def maps(name: str, o: np.ndarray, m: np.ndarray, xy: np.ndarray, dom: np.ndarray, out: Path) -> None:
    sel = dom
    go, ext = grid_mean(xy[sel], np.where(o[sel] >= 0.05, o[sel], np.nan))
    gm, _ = grid_mean(xy[sel], np.where(m[sel] >= 0.05, m[sel], np.nan))
    gd, _ = grid_mean(xy[sel], (o - m)[sel])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), facecolor=SURFACE, constrained_layout=True)
    vmax = 2.5
    for ax, g, title in ((axes[0], gm, "MIKE+ maximum depth"), (axes[1], go, "FloodAstra+ maximum depth")):
        im_ = ax.imshow(g, origin="lower", extent=ext, cmap=SEQ, vmin=0.05, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{name}: {title}", color=INK, fontsize=11, loc="left")
    cb = fig.colorbar(im_, ax=axes[:2], shrink=0.75, pad=0.01)
    cb.set_label("maximum depth (m), cells >= 0.05 m", color=MUTED)
    imd = axes[2].imshow(gd, origin="lower", extent=ext, cmap=DIV, vmin=-0.5, vmax=0.5, interpolation="nearest")
    axes[2].set_title(f"{name}: FloodAstra+ minus MIKE+", color=INK, fontsize=11, loc="left")
    cbd = fig.colorbar(imd, ax=axes[2], shrink=0.75, pad=0.01)
    cbd.set_label("depth difference (m)", color=MUTED)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor(SURFACE)
        for sp in ax.spines.values():
            sp.set_color("#d9d8d4")
    fig.savefig(out / f"maps_{name}.png", dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="R1.0")
    a = ap.parse_args()
    out = sc.LAB / f"irs_surat/derived/si/{a.release}"
    out.mkdir(parents=True, exist_ok=True)
    classes, area = im.element_classes_and_area()
    dom = classes >= 0
    b = np.full(area.shape, np.nan)
    idx = np.load(im.TMP / "B_shp_idx.npy"); val = np.load(im.TMP / "B_shp_val.npy")
    b[idx[idx >= 0]] = val[idx >= 0]
    mike = {"B": np.nan_to_num(b)}
    for s in ("S2", "S3"):
        mike[s] = np.load(sc.EXP / f"results2d/basecase_HYD_2026r_200m2_RT_{s}_TSBaseDefault_2D_Flood_statistics.npz")["Maximum_water_depth"]
    ours, summ = {}, {}
    for s in ("B", "S2", "S3"):
        run = RUNS / f"surat_{s}_{a.release}"
        ours[s] = np.load(run / "max_depth.npz")["max_depth"][np.load(run / "element_map.npy")]
        summ[s] = json.loads((run / "summary.json").read_text())
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    xy = mesh.cell_centroids_xy

    # 1. maximum-depth agreement (SMC analysis domain)
    rows = [dict(scenario=s, **stats(ours[s], mike[s], area, dom)) for s in ("B", "S2", "S3")]
    dep = pd.DataFrame(rows).round(3)
    dep.to_csv(out / "depth_agreement.csv", index=False)
    for s in ("B", "S2", "S3"):
        maps(s, ours[s], mike[s], xy, dom, out)

    # 2. volume balance (whole model area, event totals)
    vb = []
    for s in ("B", "S2", "S3"):
        mk = mike_volume_balance(VB[s]); lg = summ[s]["ledger_m3"]
        vb.append(dict(scenario=s, rain_Mm3_mikeplus=mk["rain"], rain_Mm3_floodastra=lg["sources_m3"] / 1e6,
                       sea_boundary_net_Mm3_mikeplus=mk["boundary"], sea_boundary_net_Mm3_floodastra=lg["surface_boundary_net_m3"] / 1e6,
                       creek_to_floodplain_net_Mm3_mikeplus=mk["creek_net"], creek_to_floodplain_net_Mm3_floodastra=lg["exchange_1d_to_2d_m3"] / 1e6))
    pd.DataFrame(vb).round(2).to_csv(out / "volume_balance.csv", index=False)

    # 3. creek levels (end of event)
    lv = []
    for s in ("S2", "S3"):
        c = json.loads((RUNS / f"surat_{s}_{a.release}" / "comparison.json").read_text())["level_1d_end"]
        lv.append(dict(scenario=s, all_reaches=c["mae_m"], bias=c["bias_m"], **c["by_reach_mae_m"]))
    pd.DataFrame(lv).round(3).to_csv(out / "creek_levels.csv", index=False)

    # 4. IRS benchmark
    mi = json.loads((sc.LAB / "irs_surat/derived/irs_mikeplus_true_area.json").read_text())["irs"]
    fi = json.loads((sc.LAB / f"irs_surat/derived/irs_surat_{a.release}.json").read_text())["irs"]
    irs = pd.DataFrame([dict(scenario=s, index=k, floodastra=fi[s][k], mikeplus=mi[s][k],
                             same_sign=bool(np.sign(fi[s][k]) == np.sign(mi[s][k])))
                        for s in ("S2", "S3") for k in fi[s]]).round(3)
    irs.to_csv(out / "irs_benchmark.csv", index=False)

    # 5. Mac vs DGX parity (when the platform copies exist)
    par = []
    for s in ("S2", "S3"):
        mac, dgx = RUNS / f"surat_{s}_{a.release}", RUNS / f"surat_{s}_{a.release}_dgx"
        if (dgx / "max_depth.npz").exists():
            da = np.load(mac / "max_depth.npz")["max_depth"].astype(float); db = np.load(dgx / "max_depth.npz")["max_depth"].astype(float)
            par.append(dict(scenario=s, max_abs_diff_mm=1e3 * np.abs(da - db).max(), rmse_mm=1e3 * np.sqrt(np.mean((da - db) ** 2))))
    pd.DataFrame(par).round(3).to_csv(out / "parity.csv", index=False)

    # 6. flood-report validation (both observed events; severity class within the saved radius)
    obs = sc.LAB / "irs_surat/derived/observations"
    fr = []
    for event, f in (("June 2025", f"flood_report_validation_2025_surat_B_{a.release}_jun2025_dgx.csv"),
                     ("July 2026", f"flood_report_validation_2026_surat_B_{a.release}.csv")):
        if not (obs / f).exists():
            continue
        v = pd.read_csv(obs / f)
        for cls, g in [("all", v)] + list(v.groupby("obs_class")):
            fr.append(dict(event=event, severity=cls, reports=len(g), floodastra=int(g["floodastra"].sum()),
                           mikeplus=int(g["mikeplus_map_this_script"].sum())))
    frv = pd.DataFrame(fr)
    frv.to_csv(out / "flood_report_validation.csv", index=False)

    # 7. IRS sensitivity to solver settings (CFL 0.65, first order, Branch coefficient x0.5)
    unc = pd.DataFrame(json.loads((sc.LAB / f"irs_surat/derived/irs_surat_{a.release}_uncertainty.json").read_text()))
    unc = unc[["scenario", "index", a.release, f"{a.release}_cfl065", f"{a.release}_order1", f"{a.release}_branch05",
               "spread_pct", "mikeplus"]].round(3)
    unc.to_csv(out / "irs_sensitivity.csv", index=False)

    # 8. creek and river gauges, September 2025 (observed tide, rain and Ukai release)
    sen_f = RUNS / f"surat_B_{a.release}_sep2025" / "sensor_validation.csv"
    sen = pd.read_csv(sen_f)[["sensor", "n", "bias_m", "rmse_m", "obs_rise", "model_rise", "peak_time_obs", "peak_time_model"]] \
        if sen_f.exists() else pd.DataFrame()
    sen.to_csv(out / "sensor_check_sep2025.csv", index=False)

    eng = summ["S3"]["engine"]; case = summ["S3"]["case_code"]
    md = [f"# Supplementary benchmark: FloodAstra+ {a.release} vs MIKE+ (Surat, July 2026 event)", "",
          f"Engine commit {eng['commit']}, case commit {case['commit']}. Generated by `case/si_benchmark.py`.", "",
          "## Maximum-depth agreement (SMC analysis domain, threshold 0.05 m)", "", dep.to_markdown(index=False), "",
          "## Event volume balance (million m3)", "", pd.DataFrame(vb).round(2).to_markdown(index=False), "",
          "## Creek levels at the end of the event, MAE (m)", "", pd.DataFrame(lv).round(3).to_markdown(index=False), "",
          "## IRS indices (benchmark; FloodAstra+ is the primary model)", "", irs.to_markdown(index=False), "",
          "## Mac (Metal) vs DGX (CUDA) reproducibility", "", pd.DataFrame(par).round(3).to_markdown(index=False), "",
          "## Flood-report validation (severity class within the saved radius)", "", frv.to_markdown(index=False), "",
          "## IRS sensitivity to solver settings", "", unc.to_markdown(index=False), "",
          "## Gauges, September 2025", "", sen.to_markdown(index=False), "",
          "Maps: `maps_B.png`, `maps_S2.png`, `maps_S3.png`."]
    (out / f"SI_benchmark_{a.release}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
