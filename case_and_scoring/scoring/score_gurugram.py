"""H1-H3 for Gurugram IRS design (arms 0, A, W, AB, P x benign/adverse; GPU host A). Person-hours
from the 15-min depth snapshots (dry start), the same ExposureIntegrator rule as Surat, applied
identically to all arms. People and wards: derived/analysis_geometry_gur.npz (gur_geometry.py)."""
import json, sys, numpy as np
from study_metrics import ExposureIntegrator
B = "$PROJECT/projects/claude_gurugram_design_c4_20261103/"
g = np.load(B + "derived/analysis_geometry_gur.npz"); ward, people = g["ward"], g["people"]
PROT = [34, 35, 27]; NW = int(ward.max()) + 1
res = {}
for c in ("adverse", "benign"):
    for a in ("0", "A", "W", "AB", "P"):
        z = np.load(B + f"runs/gurugram_B_R1.9_IRS_{c}_{a}_FULL_liberty/snapshot_depth.npz")
        e = ExposureIntegrator(np, people, np.zeros_like(people), 0.0)
        for s in sorted(z.files):
            e.update(np.asarray(z[s], float), int(s[1:]) * 900.0)
        cph = e.cell_person_hours()
        res[(c, a)] = (cph.sum(axis=1), np.array([np.bincount(ward, weights=cph[i], minlength=NW) for i in range(3)]))
out = {"thresholds_m": [0.05, 0.15, 0.30], "totals": {f"{c}_{a}": v[0].tolist() for (c, a), v in res.items()}}
for c in ("adverse", "benign"):
    t = lambda a: res[(c, a)][0]; w = lambda a: res[(c, a)][1][1]
    for a in ("A", "W", "AB", "P"):
        out[f"{c}_{a}_minus_0"] = (t(a) - t("0")).tolist()
    out[f"{c}_I"] = (t("AB") - t("A") - t("W") + t("0")).tolist()
    dw = w("A") - w("0"); pm = np.zeros(NW, bool); pm[PROT] = True
    out[f"{c}_H2_A_minus_0_015"] = {"protected_wards": dw[pm].sum(), "other_wards": dw[~pm & (np.arange(NW) > 0)].sum(),
        "outside_wards": dw[0], "per_ward": {str(i): dw[i] for i in range(1, NW) if abs(dw[i]) > 1e-6}}
    out[f"{c}_protected_A_minus_0_015"] = dw[pm].sum()
    out[f"{c}_protected_P_minus_0_015"] = (w("P") - w("0"))[pm].sum()
for a in ("A", "P"):
    da, db = np.array(out[f"adverse_{a}_minus_0"]), np.array(out[f"benign_{a}_minus_0"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out[f"H1_L_{a}"] = (1 - da / db).tolist()
    out[f"H1_L_{a}_protected_015"] = (1 - out[f"adverse_protected_{a}_minus_0_015"] / out[f"benign_protected_{a}_minus_0_015"]
                                      if out[f"benign_protected_{a}_minus_0_015"] else None)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if "H2" not in k}, indent=1, default=float))
for c in ("adverse", "benign"):
    h = out[f"{c}_H2_A_minus_0_015"]; print(c, "H2", {k: h[k] for k in ("protected_wards", "other_wards", "outside_wards")},
        sorted(h["per_ward"].items(), key=lambda kv: kv[1])[:4], sorted(h["per_ward"].items(), key=lambda kv: -kv[1])[:4])
