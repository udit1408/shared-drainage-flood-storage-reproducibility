"""Gurugram experiment run on GPU host A on case c4: one arm under one receiver condition (plan v1 8.2; lock amendments A2, A3).

Usage: irs_worker.py <benign|adverse> <0|A|W|AB|P>. 300-step test first, then the full 10 h event only if it passes.
Never overwrites an output. Owner: Claude lab_research session e523d2f3 (Udit, 3 Nov 2026: "finalize the plan").
"""
from pathlib import Path
import json, os, runpy, socket, sys, time
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R / 'case'))
cond, arm = sys.argv[1], sys.argv[2]
stage = {'benign': 'free', 'adverse': 'bankfull'}[cond]
policy = R / f'irs_{cond}_{arm}_policy.json'
status = R / f'irs_{cond}_{arm}_status.json'
rec = dict(condition=cond, arm=arm, receiver_stage=stage, host=socket.gethostname(), pid=os.getpid(),
           case='gurugram-R1.9-c4 arms', case_commit='2d44bac575f8d772201650b305a87b2331eace90',
           engine_commit='5edbc09832ea3f8450e62b8d80f1cc55ad84a4c4 (FloodAstra+ R1.9 source)')
def save(**kw):
    rec.update(kw, updated_unix=time.time()); t = status.with_suffix('.tmp')
    t.write_text(json.dumps(rec, indent=2) + '\n'); t.replace(status)
base = ['B', '--paper-policy', str(policy), '--event', '107mm3h', '--hours', '10', '--backend', 'cupy', '--drains', 'stage1',
        '--flux-lines', '1', '--burn', 'v2b', '--underpass-depth', '5.5', '--culverts', 'open_box', '--road-lower', '0',
        '--underpass-kerb', '.3', '--underpass-inlets', '1', '--pocket-fix', '1', '--snapshot-h', '.25',
        '--first-order-step-m', '2.0', '--pit-fill', 'c4', '--design-arm', arm, '--receiver-stage', stage,
        '--release', 'R1.9', '--host', 'gpu-host-a', '--out', str(R / 'runs')]
def run(tag, extra):
    out = R / 'runs' / ('gurugram_B_R1.9' + tag + '_liberty')  # run_case names design-storm outputs without the event
    if tag.endswith('_GATE') and (out / 'summary.json').exists():
        save(gate_reused=str(out)); return json.loads((out / 'summary.json').read_text())  # completed 300-step gate
    assert not out.exists(), 'Never overwrite output'
    save(state='GATE' if extra else 'RUNNING_FULL', output=str(out))
    sys.argv = [str(R / 'case/run_case.py'), *base, '--tag', tag, *extra]
    runpy.run_path(str(R / 'case/run_case.py'), run_name='__main__')
    return json.loads((out / 'summary.json').read_text())
try:
    s = run(f'_IRS_{cond}_{arm}_GATE', ['--max-steps', '300'])
    # Budget declared before the runs: GPU host A c3 gate 7.8 ms/step (G2026_0824), x1.25 + 0.5 ms
    assert s['steps'] == 300 and s['ms_per_step'] <= 1.25 * 7.8 + 0.5, ('Gate failure or unexplained slowdown', s['steps'], s['ms_per_step'])
    soil = s['ledger_m3']['soil_balance']
    assert abs(soil['soil_balance_residual_m3']) / max(soil['initial_retained_m3'], 1) < 1e-6, 'Soil gate HOLD'
    ch = s['changes']
    assert ch.get('receiver_stage', {}).get('stage') == stage, ch.get('receiver_stage')
    assert (arm == '0') == ('design_arm' not in ch), ch.get('design_arm')
    switched = ch['first_order_steps']['edges_switched_to_first_order']
    # c4 on this build (declared before the runs): 8 fills, 390 cells, 1,307,056 m3 removed, 21,593 step edges switched
    assert ch['pit_fill']['filled_cells'] == 390 and ch['pit_fill']['storage_removed_m3'] == 1307056, ch.get('pit_fill')
    if arm == 'P':   # 171 park cells in the domain; bed steps change on at most their edges
        assert abs(switched - 21593) <= 3 * 171 and ch['design_arm']['parks']['cells'] == 171, (switched, ch['design_arm'])
    else:
        assert switched == 21593, ch.get('first_order_steps')
    save(gate_pass=True, gate_ms_per_step=s['ms_per_step'])
    base.extend(['--wall-budget-s', '14400'])
    s = run(f'_IRS_{cond}_{arm}_FULL', [])
    save(state='COMPLETE' if s['completed'] else 'PARTIAL', completed=s['completed'], summary_status=s['status'],
         ms_per_step=s['ms_per_step'], mean_dt_s=s['mean_dt_s'], steps=s['steps'], wall_s=s['wall_s'])
except BaseException as exc:
    save(state='HOLD', error=repr(exc)); raise
