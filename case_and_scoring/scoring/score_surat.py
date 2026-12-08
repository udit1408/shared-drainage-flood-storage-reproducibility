"""H1-H3 for Surat IRS design (0, A, AB in research_execution_20261103_irs_design; W reuses
research_execution_20261102 arm 0, physics-identical build). Person-hours from each run's
exposure.json (solver-step integration). Threshold index 1 = 0.15 m; 0.05/0.30 as sensitivity."""
import json, numpy as np
B = "$PROJECT/bridge/"
D, O = B + "research_execution_20261103_irs_design/", B + "research_execution_20261102/"
P = {("adverse", "0"): D + "runs/0", ("adverse", "A"): D + "runs/A", ("adverse", "AB"): D + "runs/AB",
     ("adverse", "W"): O + "runs/0", ("benign", "0"): D + "benign/runs/0", ("benign", "A"): D + "benign/runs/A",
     ("benign", "AB"): D + "benign/runs/AB", ("benign", "W"): O + "benign_original/runs/0"}
E_ = {k: json.load(open(v + "/exposure.json")) for k, v in P.items()}
tot = {k: np.array(v["person_hours"]) for k, v in E_.items()}
ward = {k: np.array(v["person_hours_by_ward"]) for k, v in E_.items()}
prot = [int(w) for w in json.load(open(B + "H4_X_seal_20261105/surat_A_footprint.json"))["wards_cellcount"]]
out = {"thresholds_m": [0.05, 0.15, 0.30], "totals": {f"{c}_{a}": tot[(c, a)].tolist() for c, a in P}}
for c in ("adverse", "benign"):
    t = lambda a: tot[(c, a)]
    out[f"{c}_A_minus_0"] = (t("A") - t("0")).tolist()
    out[f"{c}_W_minus_0"] = (t("W") - t("0")).tolist()
    out[f"{c}_AB_minus_0"] = (t("AB") - t("0")).tolist()
    out[f"{c}_I"] = (t("AB") - t("A") - t("W") + t("0")).tolist()
    dw = ward[(c, "A")][1] - ward[(c, "0")][1]
    pm = np.zeros(len(dw), bool); pm[prot] = True
    out[f"{c}_H2_A_minus_0_015"] = {"protected_wards": dw[pm].sum(), "other_wards": dw[~pm & (np.arange(len(dw)) > 0)].sum(),
        "outside_wards": dw[0], "wards_worse": int((dw[1:] > 1e-6).sum()), "wards_better": int((dw[1:] < -1e-6).sum()),
        "largest_increase": {str(i): dw[i] for i in np.argsort(-dw)[:5] if dw[i] > 0},
        "largest_decrease": {str(i): dw[i] for i in np.argsort(dw)[:5] if dw[i] < 0}}
    pr = lambda a: ward[(c, a)][1][prot].sum()
    out[f"{c}_protected_A_minus_0_015"] = pr("A") - pr("0")
da, db = np.array(out["adverse_A_minus_0"]), np.array(out["benign_A_minus_0"])
out["H1_L"] = (1 - da / db).tolist()
out["H1_L_protected_015"] = 1 - out["adverse_protected_A_minus_0_015"] / out["benign_protected_A_minus_0_015"]
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("surat_H1_H3.json", "w"), indent=1, default=float)
