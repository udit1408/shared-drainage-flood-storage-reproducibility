"""Independent original-vs-native sensor integration gate; no city outcomes used."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import numpy as np
import mlx.core as mx
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (build_triangular_surface_topology,
    triangular_topology_to_backend, TriangularSurfaceState, TriangularSurfaceForcing, step_triangular_surface)
from floodastra.stepping.lts import LocalTimeStepper, LtsOptions
from floodastra.kernels import metal_shock

native_calls = [0]
def count_native(function):
    def wrapped(*args, **kwargs):
        native_calls[0] += 1
        return function(*args, **kwargs)
    return wrapped
metal_shock.weights = count_native(metal_shock.weights)
metal_shock.into_grad = count_native(metal_shock.into_grad)

p = argparse.ArgumentParser()
p.add_argument('--quick', action='store_true')
p.add_argument('--out', required=True)
a = p.parse_args()
plan = {'meshes_nx': [8, 20], 'seeds': list(range(2 if a.quick else 8)),
        'modes': ['cell_edges'] if a.quick else ['cell_edges', 'edge_grad', 'lts'],
        'steps': 100, 'checkpoints': [1, 100], 'repetitions': ['reference0', 'reference1', 'native'],
        'sensor_expected': 'peer native sensor parity: bitwise target; <=2ULP development ceiling',
        'state_ceiling': {'rtol': 1e-5, 'atol': 2e-6},
        'interchangeable': 'native maximum absolute difference <= original repeat envelope per mesh/mode/checkpoint/field, pooled over declared seeds',
        'mass_relative_initial_tolerance': 1e-5}
result = {'status': 'IN_PROGRESS', 'plan': plan, 'records': []}
target = Path(a.out)
target.write_text(json.dumps(result, indent=2)+'\n')
started = time.perf_counter()
for nx in plan['meshes_nx']:
    x = np.r_[0, np.cumsum(np.geomspace(1., 6., nx))]
    xx, yy = np.meshgrid(x, np.arange(7)*2.)
    xy = np.c_[xx.ravel(), yy.ravel()]
    ids = np.arange(len(xy)).reshape(7, nx+1)
    aa, bb, cc, dd = [v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    triangles = np.r_[np.c_[aa, bb, dd], np.c_[aa, dd, cc]]
    n = len(triangles)
    for mode in plan['modes']:
        for seed in plan['seeds']:
            rng = np.random.default_rng(seed)
            active = (rng.random(n) > .08).astype(np.float32)
            host = build_triangular_surface_topology(xy, triangles,
                bed_elevation_m=rng.uniform(0, .5, n).astype(np.float32), active_mask=active,
                manning_n=.03, storage_porosity=rng.uniform(.2, 1., n).astype(np.float32),
                derive_edge_open_fraction_from_storage=True)
            host = replace(host, spatial_order=2)
            if mode == 'edge_grad': host = replace(host, cell_edges=None)
            topo = triangular_topology_to_backend(host, get_array_backend(BackendConfig(name='mlx')))
            h = (rng.uniform(0, 2, n)*active).astype(np.float32)
            h[::11] = 0
            hu = (h*rng.normal(0, 2, n)).astype(np.float32)
            hv = (h*rng.normal(0, 2, n)).astype(np.float32)
            storage = np.asarray(host.cell_area_m2)*np.asarray(host.storage_porosity)
            initial = float(np.dot(h.astype(float), storage))
            histories = []
            for flag in ['0', '0', '0', '0', '0', '1']:
                os.environ['FLOODASTRA_METAL_SHOCK'] = flag
                calls_before = native_calls[0]
                state = TriangularSurfaceState(*(mx.array(v) for v in (h, hu, hv)))
                stepper = LocalTimeStepper(topo, LtsOptions(levels=2, ratio=4)) if mode == 'lts' else None
                history = {}
                for step in range(100):
                    if stepper is None:
                        state, _ = step_triangular_surface(state, topo, TriangularSurfaceForcing(), .001)
                    else:
                        state, _ = stepper.step(state, TriangularSurfaceForcing(), .001)
                    mx.eval(state.h_m, state.hu_m2ps, state.hv_m2ps)
                    if step+1 in plan['checkpoints']:
                        history[step+1] = tuple(np.asarray(v) for v in (state.h_m, state.hu_m2ps, state.hv_m2ps))
                histories.append(history)
                used_native = native_calls[0]-calls_before
                assert (used_native == 0 if flag == '0' else used_native > 0), (flag, used_native)
            for step in plan['checkpoints']:
                refs = [history[step] for history in histories[:5]]; native = histories[5][step]; reference = refs[0]; repeat = None
                for fi, (field, ref, got) in enumerate(zip(['h', 'hu', 'hv'], reference, native)):
                    rep = refs[1][fi]
                    finite = bool(np.isfinite(got).all())
                    repeat_abs = max(float(np.max(np.abs(refs[k][fi].astype(float)-refs[m][fi]))) for k in range(5) for m in range(k+1, 5))
                    native_abs = min(float(np.max(np.abs(got.astype(float)-refs[k][fi]))) for k in range(5))
                    ceiling = bool(np.allclose(got, ref, rtol=1e-5, atol=2e-6))
                    record = {'nx': nx, 'mode': mode, 'seed': seed, 'step': step, 'field': field,
                        'repeat_max_abs': repeat_abs, 'native_max_abs': native_abs,
                        'native_bitwise': bool(np.array_equal(got.view(np.uint32), ref.view(np.uint32))),
                        'finite': finite, 'within_state_ceiling': ceiling}
                    result['records'].append(record)
                    assert finite and ceiling, record
                mass = float(np.dot(native[0].astype(float), storage))
                assert abs(mass-initial) <= initial*1e-5, (nx, mode, seed, step, mass-initial, initial)
                assert (native[0] >= 0).all()
            print(f'CHECKED nx={nx} mode={mode} seed={seed}', flush=True)
            target.write_text(json.dumps(result, indent=2)+'\n')
groups = {}
for r in result['records']:
    key = str((r['nx'], r['mode'], r['step'], r['field']))
    g = groups.setdefault(key, {'repeat_max_abs': 0., 'native_max_abs': 0.})
    for k in g: g[k] = max(g[k], r[k])
result['groups'] = groups
result['all_bitwise'] = all(r['native_bitwise'] for r in result['records'])
result['inside_repeat_envelope'] = all(g['native_max_abs'] <= g['repeat_max_abs'] for g in groups.values())
result['status'] = 'PASS' if result['inside_repeat_envelope'] else 'DEVELOPMENT_ONLY_REPEATABILITY_REVIEW'
result['wall_s'] = time.perf_counter()-started
target.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('records', 'groups')}))
