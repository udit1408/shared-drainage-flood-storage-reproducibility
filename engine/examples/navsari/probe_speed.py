"""Read-only probe of the Navsari FloodAstra+ case with the R1.6 branch (imports the case's own
build_system / map_state; writes nothing into the case folder)."""
import argparse, json, os, sys, time, math
from pathlib import Path
CASE = Path("$HOME/Documents/flood_Agent_parallel/Navsari/module_02/revisions/dual_outlet_20261014/claude_design/floodastra_plus/case")
sys.path.insert(0, str(CASE))
import numpy as np
import _engine  # noqa  (FLOODASTRA_SRC -> branch)
import run_case as rc
from case_config import load_config
import floodastra
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.coupling.channel_surface import CoupledChannelSurface
from floodastra.physics import network1d as n1
p = argparse.ArgumentParser()
p.add_argument("--config", default=str(CASE / "navsari_BUD_BTr2_D015_zeroBC.json"))
p.add_argument("--start", default="reference_end")
p.add_argument("--steps", type=int, default=200)
p.add_argument("--lts", type=int, default=1)
p.add_argument("--ratio", default="2")
p.add_argument("--fused1d", type=int, default=1)
p.add_argument("--cfl", type=float, default=None)
p.add_argument("--profile", type=int, default=0)
p.add_argument("--out", default="")
p.add_argument("--build-dir", default="")
a = p.parse_args()
print("engine", floodastra.__file__, flush=True)
cfg = load_config(a.config)
if a.build_dir:
    cfg.data["build"]["dir"] = a.build_dir
xp = get_array_backend(BackendConfig(name="mlx")).xp
aux = rc.build_system(cfg, xp)
start = cfg.path('initial_state', 'seed_npz') if a.start == 'seed' else cfg.path('reference', 'run_dir') / 'checkpoint.npz'
surface, net, t0, E_tri = rc.map_state(start, aux, xp)
if a.build_dir and int(net.volume_m3.shape[0]) != aux['arr'].n_nodes:     # merged network: map the warm state
    import pandas as pd
    old = np.load(CASE.parent / "build" / "network.npz", allow_pickle=True); new = np.load(Path(a.build_dir) / "network.npz", allow_pickle=True)
    ml = pd.read_csv(Path(a.build_dir) / "merge_log.csv")
    old_ids = old['node_ids']; new_ids = new['node_ids']
    pos = {k: i for i, k in enumerate(new_ids.tolist())}
    kept_of = {int(r.removed_node): int(r.kept_node) for r in ml.itertuples()}
    v_old = np.array(net.volume_m3, np.float64); v_new = np.zeros(len(new_ids))
    for i, nid in enumerate(old_ids.tolist()):
        tgt = nid
        while tgt not in pos: tgt = kept_of[tgt]
        v_new[pos[tgt]] += v_old[i]
    lpos = {k: i for i, k in enumerate(old['link_ids'].tolist())}
    q_old = np.array(net.q_m3ps)
    q_new = np.array([q_old[lpos[k]] if k in lpos else 0.0 for k in new['link_ids'].tolist()], np.float32)
    net = n1.NetworkState(xp.array(v_new.astype(np.float32)), xp.array(q_new))
    print("mapped warm state onto merged network", len(old_ids), "->", len(new_ids), flush=True)
kw = dict(aux['system_kw'])
if a.cfl: kw['cfl_2d'] = a.cfl
system = CoupledChannelSurface(**kw, **aux['infiltration_kw'](E_tri), lts_levels=a.lts,
                               lts_ratio=a.ratio if a.ratio == "auto" else int(a.ratio), network_fused=bool(a.fused1d))
A_s = aux['area'] * aux['porosity']
def totals(s, nt):
    return float(np.array(s.h_m).astype(np.float64) @ A_s) + float(np.array(nt.volume_m3).astype(np.float64).sum())
v0 = totals(surface, net)
prof = {}
if a.profile:
    import floodastra.coupling.channel_surface as cs
    def timed(name, fn):
        def w(*args, **kw):
            xp.eval(*[x for x in args if hasattr(x, "shape")][:1]) if args and hasattr(args[0], "shape") else None
            t1 = time.time(); out = fn(*args, **kw)
            leaves = []
            def walk(o):
                if hasattr(o, "shape"): leaves.append(o)
                elif isinstance(o, (tuple, list)): [walk(x) for x in o]
                elif hasattr(o, "__dict__") and not callable(o): [walk(x) for x in vars(o).values()]
            walk(out); xp.eval(*leaves) if leaves else None
            prof[name] = prof.get(name, 0.0) + time.time() - t1
            return out
        return w
    if system.lts is not None:
        system.lts.step = timed("surface", system.lts.step)
    cs.step_triangular_surface = timed("surface", cs.step_triangular_surface)
    cs.n1.advance = timed("network1d", cs.n1.advance)
    system.exchange_volumes = timed("exchange", system.exchange_volumes)
    if system.soil_infiltration is not None:
        system.soil_infiltration.apply = timed("infiltration", system.soil_infiltration.apply)
refresh = int(cfg.get('numerics', 'dt_refresh_steps')); max_dt = float(cfg.get('numerics', 'max_dt_s'))
t, steps, dt = t0, 0, max_dt
rain_area = aux['rain_area']; blocks = aux['blocks']; cur_rate = None
times = []; nsub = []
xp.eval(surface.h_m)
tw = time.time()
while steps < a.steps:
    if steps % refresh == 0:
        dt = min(system.stable_dt(surface) * 0.9, max_dt)
    rate = next((r_ for s_, e_, r_ in blocks if s_ - 1e-9 <= t < e_ - 1e-9), 0.0)
    if rate != cur_rate:
        system.node_inflow_m3ps = xp.array((rate * rain_area).astype(np.float32)); system.__dict__.pop('_inflow_total', None); cur_rate = rate
    t1 = time.time()
    surface, net = system.step(surface, net, t, dt)
    xp.eval(surface.h_m)
    times.append(time.time() - t1)
    t += dt; steps += 1
wall = time.time() - tw
lg = system.ledger
v1 = totals(surface, net)
inputs = lg['sources_m3'] + lg['network_inflow_m3'] + lg['surface_boundary_net_m3'] + lg['network_boundary_in_m3'] - lg.get('infiltration_m3', 0.0)
fl = system.flux_line_volumes
tide = fl.get('tide_boundary_out', {})
through = lg['sources_m3'] + lg['network_inflow_m3'] + tide.get('gross_pos_m3', 0.0) + tide.get('gross_neg_m3', 0.0) + lg.get('infiltration_m3', 0.0) + abs(lg['network_boundary_in_m3'])
res = dict(throughput_m3=through, residual_over_throughput=((v1 - v0) - inputs) / max(through, 1e-9), steps=steps, sim_s=t - t0, wall_s=wall, ms_per_step=1e3 * wall / steps, ms_median=1e3 * float(np.median(times)),
           mean_dt=(t - t0) / steps, wall_per_sim_s=wall / (t - t0), residual_m3=(v1 - v0) - inputs,
           n_sub_1d=int(math.ceil(dt / (0.9 * system._dt1))) if system._dt1 else None, dt1=system._dt1,
           profile_s=prof, lts=None if system.lts is None else system.lts.history[-1], opts=vars(a))
print(json.dumps(res, indent=1, default=float), flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
