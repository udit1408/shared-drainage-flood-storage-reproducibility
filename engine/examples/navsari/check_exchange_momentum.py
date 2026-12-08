"""Read-only: Navsari saved collapse state (build_zeroBC/diag_dt_collapse_state.npz), coupled steps with
exchange_momentum = legacy (R1.5) and scale (ADR-0017). Reports the limiting cell, global dt and mass."""
import sys, json, time, numpy as np
from pathlib import Path
CASE = Path("$HOME/Documents/flood_Agent_parallel/Navsari/module_02/revisions/dual_outlet_20261014/claude_design/floodastra_plus/case")
sys.path.insert(0, str(CASE))
import _engine  # noqa
from case_config import load_config
import run_case as rc
import floodastra
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import TriangularSurfaceState
from floodastra.coupling.channel_surface import CoupledChannelSurface
from floodastra.physics import network1d as n1
print("engine", floodastra.__file__)
cfg = load_config(CASE / "navsari_BUD_BTr2_D015_zeroBC.json")
xp = get_array_backend(BackendConfig(name="mlx")).xp
aux = rc.build_system(cfg, xp)
z = np.load(cfg.path("build", "dir") / "diag_dt_collapse_state.npz"); t0 = float(z["t"])
cell = 849298; nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
lts = sys.argv[2] if len(sys.argv) > 2 else "1"
modes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["legacy", "scale"]
f32 = lambda a: xp.array(np.asarray(a).astype(np.float32))
A_s = aux["area"] * aux["porosity"]
out = {}
for mode in modes:
    s = TriangularSurfaceState(f32(z["h"]), f32(z["hu"]), f32(z["hv"])); net = n1.NetworkState(f32(z["node_volume"]), f32(z["q"]))
    # Horton excess not saved in this state: infiltration off here (identical for both modes)
    system = CoupledChannelSurface(**aux["system_kw"], exchange_momentum=mode, network_fused=(lts != "1"), lts_levels=(lts if lts == "auto" else int(lts)))
    v0 = float(np.array(s.h_m).astype(np.float64) @ A_s) + float(np.array(net.volume_m3).astype(np.float64).sum())
    t, k, rows = t0, 0, []
    rain_area = aux["rain_area"]; blocks = aux["blocks"]; cur = None
    tw = time.time()
    while k < nsteps:
        if k % 10 == 0:
            dt = min(system.stable_dt(s) * 0.9, 2.0)
        rate = next((r_ for s_, e_, r_ in blocks if s_ - 1e-9 <= t < e_ - 1e-9), 0.0)
        if rate != cur:
            system.node_inflow_m3ps = xp.array((rate * rain_area).astype(np.float32)); system.__dict__.pop("_inflow_total", None); cur = rate
        s, net = system.step(s, net, t, dt); t += dt; k += 1
        if k % 100 == 0 or k == nsteps:
            h = float(np.array(s.h_m)[cell]); u = float(np.hypot(np.array(s.hu_m2ps)[cell], np.array(s.hv_m2ps)[cell])) / max(h, 1e-5)
            rows.append(dict(lts=None if system.lts is None else system.lts.plan.cells_per_level, step=k, t_min=round(t / 60, 3), h=round(h, 3), u=round(u, 2), dt_global=round(system.stable_dt(s) * 0.9, 5)))
    lg = system.ledger; fl = system.flux_line_volumes; tide = fl.get("tide_boundary_out", {})
    v1 = float(np.array(s.h_m).astype(np.float64) @ A_s) + float(np.array(net.volume_m3).astype(np.float64).sum())
    inputs = lg["sources_m3"] + lg["network_inflow_m3"] + lg["surface_boundary_net_m3"] + lg["network_boundary_in_m3"]
    thr = lg["sources_m3"] + lg["network_inflow_m3"] + tide.get("gross_pos_m3", 0) + tide.get("gross_neg_m3", 0) + abs(lg["network_boundary_in_m3"])
    out[mode] = dict(rows=rows, wall_s=round(time.time() - tw, 1), sim_s=round(t - t0, 2), residual_m3=(v1 - v0) - inputs,
                     residual_over_throughput=((v1 - v0) - inputs) / thr)
    print(mode, json.dumps(out[mode], indent=0), flush=True)
print(json.dumps(out))
