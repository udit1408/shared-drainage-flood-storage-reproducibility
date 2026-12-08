"""X-JKT13 scoring (8 Nov 2026, Claude e523d2f3): R2-R6 of DECLARATION_AND_PREDICTIONS_SEALED_20261107.md (sha 4dcdaec3, lock A27).
R1, R7 and H4 X were scored at the arm-0 pair (H4_X_seal_jakarta_20261107/jkt13_X.py, X = 0, binding PASS).
E = person-hours at >= 0.15 m from the 72 hourly snapshots x cells.npz people (A18-style fixed population).
Sub-areas (declaration of X-JKT s8): domain; arm-A local area (arm_A_local.npy); low polder = ground (z_dtm) below MHW +0.46 m,
Waduk Pluit excluded. Declared 7.78 km2 / 115,794 people on the v1 build; on this v2 mesh this rule gives 7.00 km2 / 115,112
people (closest of the candidate rules; the bed-based rule, 8.07 km2 / 132,064, is reported as a sensitivity).
Unclear = |effect| <= noise band |0R - 0| in the same condition and sub-area.  Run from irs_global/derived/jakarta_pluit/."""
import json, hashlib, numpy as np
R = "runs/jakarta_pluit_B_R1.9_ev20130116_XJKT13-{}-full_{}/"
RUNS = {("0", "on"): "gpu-host-b", ("0", "out"): "gpu-host-a", ("A", "on"): "gpu-host-a", ("A", "out"): "gpu-host-b",
        ("W", "on"): "gpu-host-a", ("W", "out"): "gpu-host-b", ("AB", "on"): "gpu-host-a", ("AB", "out"): "gpu-host-b",
        ("0R", "on"): "gpu-host-a", ("0R", "out"): "gpu-host-b", ("0", "out-nobreach"): "gpu-host-a"}
path = lambda a, c: R.format(f"{a}-{c}", RUNS[(a, c)])
c = np.load(path("0", "on") + "cells.npz"); pix, ppl, area = c["pixel"], c["people"].astype(float), c["cell_area"].astype(float)
st = np.load("static.npz"); pond = (st["pond"] == 1).ravel()[pix]
SUB = {"domain": np.ones(pix.size, bool), "local": np.load("arm_A_local.npy").ravel()[pix].astype(bool),
       "low_polder": (st["z_dtm"].astype(float).ravel()[pix] < 0.46) & ~pond,
       "low_polder_bed": (c["bed"].astype(float) < 0.46) & ~pond}
SUB["rest"] = ~(SUB["local"] | SUB["low_polder"])
M = {}
for (a, cnd) in RUNS:
    p = path(a, cnd); s = json.load(open(p + "summary.json")); assert s["completed"], p
    assert np.array_equal(np.load(p + "cells.npz")["pixel"], pix), p
    z = np.load(p + "snapshot_depth.npz"); assert len(z.files) == 72, (p, len(z.files))
    E = {k: 0.0 for k in SUB}
    for key in z.files:
        w = ppl * (z[key].astype(float) >= 0.15)
        for k, m in SUB.items(): E[k] += float(w[m].sum())
    L = s["ledger_m3"]
    M[f"{a}_{cnd}"] = {"E": E, "pumped_m3": L["pumped_out_m3"], "point_source_m3": L.get("point_source_m3", 0.0),
                       "mass_residual_m3": L["mass_residual_m3"], "rel_inputs": L["mass_residual_rel_to_inputs"],
                       "wall_min": round(s["wall_s"] / 60), "max_depth_sha256": hashlib.sha256(open(p + "max_depth.npz", "rb").read()).hexdigest()}
e = lambda a, cnd, k="domain": M[f"{a}_{cnd}"]["E"][k]
noise = {cnd: {k: abs(e("0R", cnd, k) - e("0", cnd, k)) for k in SUB} for cnd in ("on", "out")}
d = lambda a, cnd, k: e(a, cnd, k) - e("0", cnd, k)
I = {cnd: {k: e("AB", cnd, k) - e("A", cnd, k) - e("W", cnd, k) + e("0", cnd, k) for k in SUB} for cnd in ("on", "out")}
def verdict(right, effect, nz): return "unclear" if abs(effect) <= nz else ("right" if right else "wrong")
P = {}
dE = e("0", "out") - e("0", "on")
P["R2"] = {"rel_increase": dE / e("0", "on"), "low_polder_share_of_increase": (e("0", "out", "low_polder") - e("0", "on", "low_polder")) / dE,
           "low_polder_bed_share": (e("0", "out", "low_polder_bed") - e("0", "on", "low_polder_bed")) / dE}
P["R2"]["part1_gt5pct"] = P["R2"]["rel_increase"] > 0.05
P["R2"]["part2_mostly_low_polder"] = P["R2"]["low_polder_share_of_increase"] > 0.5
P["R2"]["verdict"] = "right" if P["R2"]["part1_gt5pct"] and P["R2"]["part2_mostly_low_polder"] else "wrong"
Lh1 = 1 - d("A", "out", "local") / d("A", "on", "local") if d("A", "on", "local") else None
P["R3"] = {"A_minus_0_local_on": d("A", "on", "local"), "A_minus_0_local_out": d("A", "out", "local"), "L": Lh1,
           "noise_local": noise, "verdict_benefit_on": verdict(d("A", "on", "local") < 0, d("A", "on", "local"), noise["on"]["local"]),
           "verdict_L": "unclear" if Lh1 is None or abs(d("A", "on", "local")) <= noise["on"]["local"] else ("right" if Lh1 > 0 else "wrong")}
P["R4"] = {"W_minus_0_on": d("W", "on", "domain"), "W_minus_0_out": d("W", "out", "domain"),
           "verdict": verdict(abs(d("W", "on", "domain")) > abs(d("W", "out", "domain")),
                              abs(d("W", "on", "domain")) - abs(d("W", "out", "domain")), max(noise["on"]["domain"], noise["out"]["domain"]))}
P["R5"] = {cnd: {"I_rel": I[cnd]["domain"] / e("0", cnd), "right": abs(I[cnd]["domain"]) < 0.005 * e("0", cnd)} for cnd in ("on", "out")}
P["R5"]["verdict"] = "right" if all(P["R5"][c]["right"] for c in ("on", "out")) else "wrong"
br = e("0", "out") - e("0", "out-nobreach")
P["R6"] = {"breach_effect": br, "rel": br / e("0", "out-nobreach"), "verdict": verdict(br > 0, br, noise["out"]["domain"])}
out = {"rule": __doc__.splitlines()[0], "sub_area_km2_people": {k: [float(area[m].sum() / 1e6), float(ppl[m].sum())] for k, m in SUB.items()},
       "runs": M, "noise": noise, "I": I,
       "effects": {f"{a}_minus_0_{cnd}": {k: d(a, cnd, k) for k in SUB} for a in ("A", "W", "AB") for cnd in ("on", "out")},
       "predictions": P}
json.dump(out, open("$PROJECT/bridge/research_execution_20261107_xjkt13/scoring/xjkt13_scores.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1, default=float))
for k, v in M.items(): print(k, round(v["E"]["domain"]), round(v["E"]["low_polder"]), round(v["E"]["local"]), "pumped", round(v["pumped_m3"]), "res", round(v["mass_residual_m3"], 3), v["wall_min"], "min")
