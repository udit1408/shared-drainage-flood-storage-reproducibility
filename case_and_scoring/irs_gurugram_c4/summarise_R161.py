"""Old (R1.5) vs new (R1.6.1) validation summary -> derived/validation_R1.6.1_summary.md.

Reads the same score files the current numbers came from:
  R1.5   derived/validation_scores_burnv2b.json, validation_crowdsource_A7{,_part2}{.json,_reports.csv}
  R1.6.1 derived/validation_scores_burnv2b_R1.6.1.json, validation_crowdsource_A7{,_part2}_R1.6.1{.json,_reports.csv}
and the IRS files irs_gurugram_R1.4_133mm12h_G1.json / irs_gurugram_R1.6.1_133mm12h_G1.json.
Run with the flood_model venv (pandas, scipy). Missing inputs are reported as 'n/a', never guessed.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "derived"
RUNS = D / "floodastra_runs"
STORMS = ["G2025_0709", "G2026_0707", "G2026_0824"]


def jl(p):
    p = D / p
    return json.loads(p.read_text()) if p.exists() else None


def f2(v, nd=2):
    return "n/a" if v is None or v != v else f"{v:.{nd}f}"


def ci(v, c, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f} [{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def crowd(suffix):
    """Wet-report counts from the per-report CSVs (parts 1 + 2): flooded = model depth50 >= 0.15 m."""
    wet = hit = 0
    for part in ("", "_part2"):
        p = D / f"validation_crowdsource_A7{part}_reports{suffix}.csv"
        if not p.exists():
            return None
        for r in csv.DictReader(p.open()):
            if float(r["depth_cm"]) > 0 and r["model_depth50_m"] not in ("", "nan"):
                wet += 1
                hit += float(r["model_depth50_m"]) >= 0.15
    return wet, hit


def get(label, suffix):
    v = jl(f"validation_scores_{label}.json")
    c1, c2 = jl(f"validation_crowdsource_A7{suffix}.json"), jl(f"validation_crowdsource_A7_part2{suffix}.json")
    out = {"ok": v is not None}
    if v is None:
        return out
    pr = v["per_run"]
    ref = pr.get("G2025_0709", {}).get("sets", {})
    if ref:
        m, pm = ref["mcg152"]["explore"], ref["pumps_primary"]["explore"]
        out["mcg"] = (round(m["hit_rate_50m_ge_0.15"] * m["n"]), m["n"], m["median_depth50_m"],
                      (m["auc_depth50_vs_builtup"], m["auc_depth50_vs_builtup_ci95"]),
                      (m["auc_depth50_vs_road"], m["auc_depth50_vs_road_ci95"]))
        out["pumps"] = (round(pm["hit_rate_50m_ge_0.15"] * pm["n"]), pm["n"],
                        (pm["auc_depth50_vs_builtup"], pm["auc_depth50_vs_builtup_ci95"]))
        out["wet"] = pr["G2025_0709"]["wet_fraction_ge_0.15m"]
    p = v["pooled"]
    out["news"] = p.get("news_v4_prereg")
    out["news_auc"] = p.get("news_v4_auc_depth50_vs_builtup")
    out["news_storms"] = {s: (pr[s]["sets"]["news_v4"]["prereg"]["hits"], pr[s]["sets"]["news_v4"]["prereg"]["n"],
                              pr[s]["sets"]["news_v4"]["explore"].get("hit_rate_50m_ge_0.15"))
                          for s in STORMS if "sets" in pr.get(s, {})}
    nh = sum(round(x[2] * x[1]) for x in out["news_storms"].values() if x[2] is not None)
    nn = sum(x[1] for x in out["news_storms"].values())
    out["news50"] = (nh, nn)
    out["crowd"] = crowd(suffix)
    if c2:
        out["crowd_pool"] = c2.get("EXPLORATORY_pooled_part1_part2_main")
        out["crowd_p2"] = c2.get("part2_main_valid_gps50")
    if c1:
        out["crowd_p1"] = c1.get("main_valid_gps50")
    return out




def diag(folder):
    p = RUNS / folder / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    led = d.get("ledger_m3", {})
    return d["wall_s"], led.get("system_residual_m3", led.get("surface_volume_m3")), d["engine"].get("tag") or d["engine"]["commit"], \
        d.get("completed")


def main():
    old, new = get("burnv2b", ""), get("burnv2b_R1.6.1", "_R1.6.1")
    L = ["# Gurugram validation: FloodAstra+ R1.5 vs R1.6.1 (commit 4374220)", "",
         "Same terrain (burn v2b), same G1 drains and options, same scoring scripts (`case/score_validation.py`, "
         "`case/score_crowdsource.py`); only the engine changes (R1.6.1 fixes the pressure-gradient defect, "
         "`edge_open_fraction` at spatial order 2). Rows marked n/a had no run or score file at the time of writing.", "",
         "## 1. Validation", "", "| Metric | R1.5 (old) | R1.6.1 (new) |", "|---|---|---|"]

    def row(name, fn):
        a = fn(old) if old.get("ok") else "n/a"
        b = fn(new) if new.get("ok") else "n/a"
        L.append(f"| {name} | {a} | {b} |")

    def safe(g):
        def h(x):
            try:
                return g(x)
            except (KeyError, TypeError, IndexError):
                return "n/a"
        return h

    row("MCG 152 hotspots flooded (depth50 >= 0.15 m)", safe(lambda x: f"{x['mcg'][0]} / {x['mcg'][1]}"))
    row("MCG median depth50 (m)", safe(lambda x: f2(x["mcg"][2])))
    row("MCG AUC vs built-up (95 % CI)", safe(lambda x: ci(*x["mcg"][3])))
    row("MCG AUC vs road (95 % CI)", safe(lambda x: ci(*x["mcg"][4])))
    row("News v4, three storms, hits within report radius (55/56 rule)", safe(lambda x: f"{x['news']['hits']} / {x['news']['n']}"))
    for s in STORMS:
        row(f"- {s}", safe(lambda x, s=s: f"{x['news_storms'][s][0]} / {x['news_storms'][s][1]}"))
    row("News v4 hits within 50 m (pooled)", safe(lambda x: f"{x['news50'][0]} / {x['news50'][1]} ({100*x['news50'][0]/x['news50'][1]:.0f} %)"))
    row("News v4 pooled AUC vs built-up (95 % CI)", safe(lambda x: ci(x["news_auc"]["auc"], x["news_auc"]["ci95"])))
    row("Pump stations flooded", safe(lambda x: f"{x['pumps'][0]} / {x['pumps'][1]}"))
    row("Pump AUC vs built-up (95 % CI)", safe(lambda x: ci(*x["pumps"][2])))
    row("Crowdsourced wet reports flooded (24/26 rule)", safe(lambda x: f"{x['crowd'][1]} / {x['crowd'][0]}"))
    row("Crowd depth: median signed error, pooled (m)", safe(lambda x: f2(x["crowd_pool"]["severity_median_signed_error_m"], 3)))
    row("Crowd depth: within +-1 class, pooled", safe(lambda x: f"{100*x['crowd_pool']['severity_class_agreement_pm1']:.0f} %"))
    row("Crowd detection AUC vs built-up, pooled", safe(lambda x: f2(x["crowd_pool"]["detection_auc_vs_builtup"])))
    row("Crowd part 1 (0707, 0824) detection AUC vs built-up / road, A7 pass", safe(
        lambda x: f"{f2(x['crowd_p1']['detection_auc_vs_builtup'])} / {f2(x['crowd_p1']['detection_auc_vs_road'])}, {x['crowd_p1']['passes_A7']}"))
    row("Built-up area wet >= 0.15 m, Jul 2025", safe(lambda x: f"{100*x['wet']['builtup']:.1f} %"))
    row("Domain area wet >= 0.15 m, Jul 2025", safe(lambda x: f"{100*x['wet']['domain']:.1f} %"))

    L += ["", "Hit rule: model depth >= 0.15 m within the report radius (news: 50/200/500 m by precision; MCG, pumps, crowd: 50 m). "
          "The AUC columns use depth50 against random built-up / road points, as in the current tables.", "",
          "## 2. Runs (R1.5 vs R1.6.1)", "", "| Run | R1.5 wall (s) | R1.5 engine | R1.6.1 wall (s) | R1.6.1 engine | R1.6.1 completed |", "|---|---|---|---|---|---|"]
    for ev in ("133mm12h", "G2026_0707", "G2026_0728", "G2026_0806", "G2026_0807", "G2026_0824"):
        a, b = diag(f"gurugram_B_R1.5_{ev}_G1-burnv2b"), diag(f"gurugram_B_R1.6.1_{ev}_G1-burnv2b")
        L.append(f"| B {ev} | {a[0] if a else 'n/a'} | {a[2] if a else 'n/a'} | {b[0] if b else 'not run'} | {b[2] if b else ''} | {b[3] if b else ''} |")
    for s in ("S2", "S3"):
        b = diag(f"gurugram_{s}_R1.6.1_133mm12h_G1-burnv2b")
        a = diag(f"gurugram_{s}_R1.4_133mm12h_G1")
        L.append(f"| {s} 133mm12h (old: R1.4, v73 terrain) | {a[0] if a else 'n/a'} | {a[2] if a else 'n/a'} | {b[0] if b else 'not run'} | {b[2] if b else ''} | {b[3] if b else ''} |")

    L += ["", "## 3. IRS, Gurugram 133 mm / 12 h, G1 (threshold 0.05 m)", "",
          "Old = `irs_gurugram_R1.4_133mm12h_G1.json` (R1.4, original v73 terrain, no burn). New = `irs_gurugram_R1.6.1_133mm12h_G1.json` "
          "(R1.6.1, burn v2b terrain, B/S2/S3 at the same options). The two differ in engine AND terrain, so this is not an engine-only comparison.", ""]
    io, inew = jl("irs_gurugram_R1.4_133mm12h_G1.json"), jl("irs_gurugram_R1.6.1_133mm12h_G1.json")
    keys = ["donor_relief_area_km2", "donor_relief_volume_mm3", "accommodation_area_km2", "accommodation_volume_mm3",
            "net_nondesignated_relief_area_km2", "net_nondesignated_relief_volume_mm3", "gross_unintended_area_km2",
            "gross_unintended_volume_mm3", "road_relief_area_km2", "road_relief_volume_mm3",
            "accommodation_all_receivers_area_km2", "accommodation_all_receivers_volume_mm3"]
    L += ["| Index | S2 old | S2 new | S3 old | S3 new |", "|---|---|---|---|---|"]
    for k in keys:
        cells = []
        for s in ("S2", "S3"):
            for j in (io, inew):
                try:
                    cells.append(f"{j['irs'][s][k]:.4f}")
                except (KeyError, TypeError):
                    cells.append("n/a")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    (D / "validation_R1.6.1_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
