"""1D network alone, forced with MIKE+'s own lateral-link flows: isolates the 1D solver from the 2D.

    python forced_1d.py S3 [--hours 6] [--advection 0|1] [--backend numpy]

Node inflow = -(Left + Right LatLinkOutflow) at each h-point (MIKE+ "outflow" leaves the river),
linear in time between MIKE+'s hourly outputs, plus the case's point inflows, fixed levels and
weirs. Reports hourly level bias/MAE per reach against MIKE+.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

import surat_case as sc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scenario", choices=["B", "S2", "S3"])
    p.add_argument("--hours", type=int, default=6)
    p.add_argument("--advection", type=int, default=0)
    p.add_argument("--hotstart-q", type=int, default=1)
    p.add_argument("--backend", default="numpy")
    p.add_argument("--froude", type=float, default=0.0, help="critical-flow cap (0 = off)")
    p.add_argument("--links", default="interpolate", choices=["interpolate", "series"])
    p.add_argument("--face", default="max", choices=["max", "upwind"])
    p.add_argument("--roughness", default="global", help="global | section | section:Reach1,Reach2")
    p.add_argument("--profile", default="", help="reach: print final-hour level profile vs MIKE+")
    a = p.parse_args()
    n1.ADVECTION = bool(a.advection)
    sc.ROUGHNESS_RULE = a.roughness
    n1.FACE_LEVEL_MODE = a.face
    sc.LINK_GEOMETRY = a.links
    n1.FROUDE_LIMIT = a.froude or None
    case = sc.build(a.scenario)
    net, _, hp, link_meta, _ = sc.build_network(a.scenario)
    run = "S2" if a.scenario in ("S2", "B") else "S3"
    df = pd.read_csv(sc.EXP / f"network_{run}/results_timeseries.csv.gz", index_col=0)

    lat = np.zeros((len(df), len(case.net_level0)))
    for c in df.columns:
        if "LatLinkOutflow" in c:
            _, reach, ch = c.split(":")
            if ch.count(".") > 1:          # pandas suffix on duplicated column names (junction h-points)
                ch = ch.rsplit(".", 1)[0]
            i = hp.get((reach, round(float(ch), 3)))
            if i is not None:
                lat[:, i] -= df[c].to_numpy(float)

    xp = get_array_backend(BackendConfig(name=a.backend)).xp
    arr = n1.to_arrays(case.network, xp)
    fixed = xp.array(case.fixed_nodes.astype(np.int32))
    structs = st.to_arrays(case.structures, xp)
    q0 = case.net_q0 if a.hotstart_q else np.zeros(len(case.network.link_tables))
    state = n1.NetworkState(n1.volume_from_level(arr, xp.array(case.net_level0.astype(np.float32))),
                            xp.array(q0.astype(np.float32)))
    base_inflow = case.node_inflow.astype(np.float64)

    def host(x):
        return np.asarray(x.get() if hasattr(x, "get") else x)

    rows = []
    t, t_end, next_out, t0 = 0.0, a.hours * 3600.0, 3600.0, time.time()
    dt = n1.stable_timestep_s(arr, state, cfl=0.7)
    k = 0
    while t < t_end - 1e-6:
        if k % 25 == 0:
            dt = 0.9 * n1.stable_timestep_s(arr, state, cfl=0.7)
        step = min(dt, next_out - t)
        tm = t + 0.5 * step
        i0 = min(int(tm // 3600), len(df) - 2)
        w = tm / 3600.0 - i0
        inflow = base_inflow + (1 - w) * lat[i0] + w * lat[i0 + 1]
        levels = xp.array(np.array([f.at(t + step) for f in case.fixed_fns], np.float32))
        state, _ = n1.step(arr, state, step, node_inflow_m3ps=xp.array(inflow.astype(np.float32)),
                           fixed_level_nodes=fixed, fixed_level_m=levels, structures=structs)
        t += step
        k += 1
        if t >= next_out - 1e-6:
            hr = int(round(t / 3600))
            lv = host(n1.level_from_volume(arr, state.volume_m3))
            by: dict[str, list] = {}
            for (reach, ch), i in hp.items():
                col = next((c for c in (f"WaterLevel:{reach}:{ch:g}", f"WaterLevel:{reach}:{ch}") if c in df.columns), None)
                if col is not None:
                    by.setdefault(reach, []).append(float(lv[i]) - float(df[col].iloc[hr]))
            for reach, d in sorted(by.items()):
                d = np.array(d)
                rows.append(dict(hour=hr, reach=reach, bias_m=d.mean(), mae_m=np.abs(d).mean()))
            next_out += 3600.0
    if a.profile:
        lv = host(n1.level_from_volume(arr, state.volume_m3))
        hr = int(round(t / 3600))
        prof = []
        for (reach, ch), i in sorted(hp.items(), key=lambda kv: kv[0][1]):
            if reach != a.profile:
                continue
            col = next((c for c in (f"WaterLevel:{reach}:{ch:g}", f"WaterLevel:{reach}:{ch}") if c in df.columns), None)
            if col is not None:
                prof.append((ch, float(lv[i]), float(df[col].iloc[hr]), case.network.node_tables[i].invert_m))
        q = host(state.q_m3ps)
        qmike = {}
        for c in df.columns:
            if c.startswith(f"Discharge:{a.profile}:"):
                ch_ = c.split(":")[2]
                ch_ = ch_.rsplit(".", 1)[0] if ch_.count(".") > 1 else ch_
                qmike[float(ch_)] = float(df[c].iloc[hr])
        lq = [(m[1], float(q[k])) for k, m in enumerate(link_meta) if m[0] == a.profile]
        print(f"{a.profile} discharge hour {hr}: chainage  ours  mike")
        for ch_, qq in lq[:: max(1, len(lq) // 15)]:
            near = min(qmike, key=lambda c: abs(c - ch_)) if qmike else None
            print(f"  {ch_:9.0f} {qq:8.2f} {qmike.get(near, float('nan')):8.2f}")
        print(f"{a.profile} hour {hr}: chainage  ours  mike  diff  invert")
        for ch, o, m, inv in prof[:: max(1, len(prof) // 30)]:
            print(f"  {ch:9.0f} {o:7.2f} {m:7.2f} {o - m:+6.2f} {inv:7.2f}")
    out = pd.DataFrame(rows)
    print(f"froude={a.froude} links={a.links} face={a.face} roughness={a.roughness} advection={a.advection} hotstart_q={a.hotstart_q} steps={k} wall={time.time() - t0:.0f}s")
    print(out.pivot(index="reach", columns="hour", values="mae_m").round(3).to_string())
    last = out[out.hour == out.hour.max()]
    print("final-hour MAE mean over reaches:", round(float(last.mae_m.mean()), 3))


if __name__ == "__main__":
    main()
