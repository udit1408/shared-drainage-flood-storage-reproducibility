"""Markdown tables from derived/validation_scores_<label>.json (case/score_validation.py).

    python case/validation_tables.py burnv2b [burnv2 ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("G2025_0709", "Jul 2025 (133 mm/12 h)"), ("G2026_0707", "Jul 2026"), ("G2026_0824", "Aug 2026"),
        ("G2026_0824_sens_G2026_0824r", "Aug 2026, report-shaped (sens.)")]


def f(v, ci=None):
    if v is None or v != v:
        return "-"
    s = f"{v:.2f}"
    return s + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci and ci[0] == ci[0] else "")


def main(labels):
    for lab in labels:
        r = json.loads((ROOT / f"derived/validation_scores_{lab}.json").read_text())
        print(f"\n### {lab}\n")
        print("| Storm (run) | Set | n used (excluded) | depth50 AUC vs built-up | vs road | lattice50 vs built-up | precision-radius vs built-up | area-matched depth50 |")
        print("|---|---|---|---|---|---|---|---|")
        for key, nm in RUNS:
            pr = r["per_run"].get(key, {})
            if "sets" not in pr:
                continue
            for s, sn in (("news_v4", "news v4"), ("news_v3", "news v3"), ("news_v1", "news v1"), ("mcg152", "MCG 152"),
                          ("pumps_primary", "pumps (35 sites)"), ("pumps_merge100m", "pumps, 100 m merge"),
                          ("pumps_plus_nhai_dwarka", "pumps + NHAI Dwarka")):
                e, c = pr["sets"][s]["explore"], pr["sets"][s]["counts"]
                if s.startswith("news"):
                    exc = f"file {c['n_file']}: flagged {c['n_flagged_excluded']}, no coords {c['n_no_coords_unflagged']}, merged {c['n_merged_100m']}, outside {c['n_outside_domain']}"
                elif s == "mcg152":
                    exc = f"outside {c['n_outside_domain']}"
                else:
                    exc = f"outside {c['n_outside_domain']}" + (f", merged {c.get('n_merged_100m')}" if "n_merged_100m" in c else "")
                print(f"| {nm} | {sn} | {e.get('n', 0)} ({exc}) | {f(e.get('auc_depth50_vs_builtup'), e.get('auc_depth50_vs_builtup_ci95'))} | "
                      f"{f(e.get('auc_depth50_vs_road'), e.get('auc_depth50_vs_road_ci95'))} | {f(e.get('auc_lattice50_vs_builtup'))} | "
                      f"{f(e.get('auc_precision_radius_vs_builtup'))} | {f(e.get('auc_area_matched_depth50'))} |")
        print("\nPooled news (n-weighted within-storm AUC, 3 primary storms):\n")
        print("| Geocodes | n | depth50 vs built-up | vs road | lattice50 vs built-up | precision-radius vs built-up |")
        print("|---|---|---|---|---|---|")
        for g in ("v4", "v3", "v1"):
            p = r["pooled"]
            a, b = p.get(f"news_{g}_auc_depth50_vs_builtup", {}), p.get(f"news_{g}_auc_depth50_vs_road", {})
            c, d = p.get(f"news_{g}_auc_lattice50_vs_builtup", {}), p.get(f"news_{g}_auc_precision_radius_vs_builtup", {})
            print(f"| {g} | {a.get('n', '-')} {a.get('per_storm_n', '')} | {f(a.get('auc'), a.get('ci95'))} | {f(b.get('auc'), b.get('ci95'))} | "
                  f"{f(c.get('auc'), c.get('ci95'))} | {f(d.get('auc'), d.get('ci95'))} |")
        print("\nPre-registered hit test (r by precision, >= 0.15 m):\n")
        print("| Storm | Geocodes | n | H | B median / p95 | B_road median / p95 | pass |")
        print("|---|---|---|---|---|---|---|")
        for key, nm in RUNS:
            pr = r["per_run"].get(key, {})
            if "sets" not in pr:
                continue
            for g in ("v1", "v4"):
                q = pr["sets"][f"news_{g}"]["prereg"]
                print(f"| {nm} | {g} | {q['n']} | {f(q['H'])} | {f(q['B_median'])} / {f(q['B_p95'])} | {f(q['Broad_median'])} / {f(q['Broad_p95'])} | {q['pass_all']} |")
        for g in ("v1", "v4"):
            q = r["pooled"].get(f"news_{g}_prereg")
            if q:
                print(f"| pooled | {g} | {q['n']} | {f(q['H'])} | {f(q['B_median'])} / {f(q['B_p95'])} | {f(q['Broad_median'])} / {f(q['Broad_p95'])} | {q['pass_all']} |")
        print("\nSeverity (rows with depth_class; exact / tolerant; random built-up exact / tolerant):\n")
        for key, nm in RUNS:
            pr = r["per_run"].get(key, {})
            if "sets" not in pr:
                continue
            for g in ("v4", "v1"):
                sv = pr["sets"][f"news_{g}"]["severity"]
                if sv["n"]:
                    rows = "; ".join(f"{x['location']}: {x['report_class']} vs model {x['model_max_within_r_m']:.2f} m ({x['model_class']})" for x in sv["rows"])
                    print(f"- {nm}, {g}: n {sv['n']}, exact {sv['exact']}, tolerant {sv['tolerant']} (random {f(sv['random_builtup_exact_mean'])} / {f(sv['random_builtup_tolerant_mean'])}). {rows}")
        print("\nDecision A4:", json.dumps(r.get("decision_A4")))


if __name__ == "__main__":
    main(sys.argv[1:])
