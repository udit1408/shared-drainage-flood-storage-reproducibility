"""Matched R1.8.1 vs candidate, run ONLY through with_mac_test_slot.py."""
from pathlib import Path
import argparse
import json
import os
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--candidate', required=True, help='candidate engine repository root')
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(__file__).resolve().parent
out = Path(a.out)
out.mkdir(parents=True, exist_ok=False)
assert Path('$HOME/GPU_SLOTS/0.lock').exists(), 'requires a registered controller allocation'
candidate = Path(a.candidate)
results = []
for label, repo in [('reference', Path('$HOME/Documents/FloodAstraPlus-perf-r181')),
                    ('candidate', candidate)]:
    release = 'R1.8.1' if label == 'reference' else 'R1.8.1-mlx-candidate'
    tag = '_PERF-matched500-'+label
    args = ['$HOME/.venvs/floodastra-plus/bin/python', str(root/'gurugram/case/run_case.py'),
        'B', '--event', 'G2026_0707', '--drains', 'stage1', '--flux-lines', '1', '--release', release,
        '--burn', 'v2b', '--underpass-depth', '5.5', '--culverts', 'open_box', '--road-lower', '0',
        '--underpass-kerb', '.3', '--underpass-inlets', '1', '--pocket-fix', '1', '--snapshot-h', '.25',
        '--out', str(out/'runs'), '--max-steps', '500', '--tag', tag]
    log = out/(label+'.log')
    with log.open('w') as stream:
        proc = subprocess.run(args, env=dict(os.environ, FLOODASTRA_SRC=str(repo/'src'), PYTHONPATH=str(repo/'src')),
                              stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    assert proc.returncode == 0, f'{label} failed; see {log}'
    run = out/'runs'/f'gurugram_B_{release}_G2026_0707{tag}'
    summary = json.loads((run/'summary.json').read_text())
    progress = [json.loads(line.split('NIGHT_PROGRESS ', 1)[1]) for line in log.read_text().splitlines()
                if line.startswith('NIGHT_PROGRESS ')]
    warmed = 1000*(progress[-1]['wall_s']-progress[0]['wall_s'])/(progress[-1]['steps']-progress[0]['steps'])
    results.append({'label': label, 'engine': summary['engine'], 'ms_per_step': summary['ms_per_step'],
                    'warm_ms_per_step': warmed, 'steps': summary['steps'], 'mean_dt_s': summary['mean_dt_s'],
                    'mass_residual_rel': summary['ledger_m3']['mass_residual_rel'], 'progress': progress})
ratio = results[1]['warm_ms_per_step']/results[0]['warm_ms_per_step']
report = {'status': 'PASS_SPEEDUP' if ratio < 1 else 'NO_SPEEDUP', 'candidate_to_reference_ratio': ratio,
          'speedup': 1/ratio, 'scope': '500-step same dry-prefix setup, first100excluded from warm time; full wet performance separate',
          'runs': results}
(out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report))
