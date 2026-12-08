import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, surat_case as sc
hrs = [3, 6, 9, 12]
df = pd.read_csv(sc.EXP / "network_S3/results_timeseries.csv.gz", index_col=0)
def chv(c):
    s = c.split(":")[2]; return float(s.rsplit(".", 1)[0] if s.count(".") > 1 else s)
idx = {}
for c in [c for c in df.columns if c.count(":") == 2]:
    kind, reach = c.split(":")[0], c.split(":")[1]
    idx.setdefault((kind, reach), []).append((chv(c), c))
def val(kind, reach, ch, hr):
    lst = idx[(kind, reach)]; c = min(lst, key=lambda t: abs(t[0] - ch))[1]; return float(df[c].iloc[hr])
variants = [("section", {}), ("section", {"Creek2": "21_smc_carto", "Creek4": "42_smc_carto"}),
            ("section", {"Creek2": "21_smc_carto", "Creek4": "42_smc_carto", "Creek1": "20062_smc_carto", "Creek5": "51_smc_carto", "Creek11": "202611_smc_carto"})]
base_ts = dict(sc.TOPO_TS)
for rule, override in variants:
    sc.ROUGHNESS_RULE = rule
    sc.TOPO_TS.clear(); sc.TOPO_TS.update({**base_ts, **override}); rule = f"{rule} {override}"
    net, xy, hp, link_meta, _ = sc.build_network("S3")
    out = {}
    for k, (reach, mid) in enumerate(link_meta):
        hpts = sorted(c for (r, c), i in hp.items() if r == reach)
        up = max([h for h in hpts if h < mid], default=None); dn = min([h for h in hpts if h > mid], default=None)
        if up is None or dn is None: continue
        for hr in hrs:
            hu, hd, q = val("WaterLevel", reach, up, hr), val("WaterLevel", reach, dn, hr), val("Discharge", reach, mid, hr)
            S = (hu - hd) / (dn - up)
            if S * np.sign(q) <= 2e-5 or abs(q) < 1: continue
            kk = float(net.link_tables[k].at(np.array([max(hu, hd)]), "conveyance")[0])
            out.setdefault(reach, []).append(kk / (abs(q) / np.sqrt(abs(S))))
    print(rule, {r: round(float(np.median(v)), 2) for r, v in sorted(out.items())})
