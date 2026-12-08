"""One scheduler allocation: paired short gates, then only passing assigned arms.
IRS design copy of the v2 controller (Claude, 3 Nov 2026): state rule compares the instrumented run with the MEAN of the
5 reference runs (limit = 2 x the largest reference deviation from that mean + 8 float32 eps). See GATE_RULE_V2.md."""
from pathlib import Path
import argparse,sys,os,json,subprocess,time,hashlib,signal
import numpy as np
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['mlx','cupy'],required=True);p.add_argument('--arms',nargs='+',required=True);p.add_argument('--mac-lock',action='store_true');a=p.parse_args()
assert all(x in ['0','A','W','AB'] for x in a.arms)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
status=R/f'controller_v2_{a.backend}_{"_".join(a.arms)}.json';record=dict(pid=os.getpid(),host=os.uname().nodename,backend=a.backend,arms=a.arms,state='STARTING');child=None;stamp=None
def save(**kw):record.update(kw,updated_unix=time.time());dump(status,record)
slot=Path('$HOME/GPU_SLOTS/0.lock');exclusive=slot.parent/'EXCLUSIVE.lock'
# Shared machine scheduler is a system service; all project files stay in the research root.
def run(arm,mode,on,tag=''):
 global child
 existing=R/('diagnostics' if mode=='gate' else 'runs')/(f'{arm}_{a.backend}_{on}'+tag if mode=='gate' else arm)
 if mode=='gate' and (existing/'summary.json').exists():
  prior=json.loads((existing/'summary.json').read_text());assert prior['policy_sha256']==sha(R/f'policy_{arm}.json') and prior['steps']==300
  return existing,prior
 command=[sys.executable,'-u',str(R/'run_surat.py'),arm,'--backend',a.backend,'--mode',mode,'--instruments',str(on),'--tag',tag]
 with (R/f'{arm}_{a.backend}_{mode}_{on}{tag}.log').open('a') as log:
  child=subprocess.Popen(command,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  save(state='GPU_GATE' if mode=='gate' else 'RUNNING',arm=arm,worker_pid=child.pid,command=command)
  paused=False;start=time.monotonic()
  while child.poll() is None:
   if a.mac_lock and exclusive.exists():
    if mode=='gate':os.killpg(child.pid,signal.SIGTERM);raise RuntimeError('Exclusive window: gate interrupted; preserve output')
    if not paused:os.killpg(child.pid,signal.SIGSTOP);paused=True;save(state='PAUSED_EXCLUSIVE')
   elif paused:os.killpg(child.pid,signal.SIGCONT);paused=False;save(state='RUNNING')
   if mode=='gate' and time.monotonic()-start>240:os.killpg(child.pid,signal.SIGTERM);raise RuntimeError('Gate timeout')
   time.sleep(1 if mode=='gate' else 10)
  if child.returncode:raise RuntimeError(f'{mode} {arm} worker exit{child.returncode}; inspect log')
 out=R/('diagnostics' if mode=='gate' else 'runs')/(f'{arm}_{a.backend}_{on}'+tag if mode=='gate' else arm)
 return out,json.loads((out/'summary.json').read_text())
try:
 if a.mac_lock:
  deadline=time.monotonic()+8*3600;save(state='WAITING_MAC_SLOT')
  while list(slot.parent.glob('*.lock')):
   if time.monotonic()>deadline:raise RuntimeError('Mac GPU slot wait timeout')
   time.sleep(10)
  stamp=f'Claude lab_research | Surat IRS design {R.name} {" ".join(a.arms)} | {time.time()} | {os.getpid()} | exclusive\n'
  with slot.open('x') as f:f.write(stamp)
 for arm in a.arms:
  assert not (R/'runs'/arm).exists(),'Refuse duplicate full arm'
  off,b=run(arm,'gate',0,'_reference1');repeat,br=run(arm,'gate',0,'_reference2');extra=[run(arm,'gate',0,f'_reference{k}')[0] for k in [3,4,5]];on,c=run(arm,'gate',1,'_instrumented')
  assert b['steps']==br['steps']==c['steps']==300
  assert b['policy_sha256']==br['policy_sha256']==c['policy_sha256']
  baseline=b['warm_ms_per_step'];candidate=c['warm_ms_per_step']
  # This feature-specific budget is declared before inspecting the results.
  assert candidate<=1.25*baseline+.5,('Instrumentation slowdown',baseline,candidate)
  floor=0.;difference=0.
  for key in ['h','hu','hv','network_volume','network_q']:
   stack=[]
   for d in [off,repeat,*extra]:
    with np.load(d/'latest_state.npz') as f:stack.append(f[key].astype(float))
   with np.load(on/'latest_state.npz') as f:z=f[key].astype(float)
   S=np.stack(stack);mean=S.mean(0)
   floor_k=float(np.max(np.abs(S-mean)));dev=np.abs(z-mean);diff_k=float(dev.max())
   scale_k=max(abs(float(mean.flat[int(np.argmax(dev))])),1.)
   assert diff_k<=2*floor_k+8*np.finfo(np.float32).eps*scale_k,('Output-on changes state beyond the reference-mean envelope',key,floor_k,diff_k)
   floor=max(floor,floor_k);difference=max(difference,diff_k)
  assert c['ledger_m3']['sources_m3']>0 and c['ledger_m3']['infiltration_m3']>0
  for s in [b,br,c]:
   assert abs(s['mass']['relative_to_initial_storage'])<1e-6,('Short gate mass closure',s['mass'])
  gate=dict(decision='PASS',arm=arm,backend=a.backend,steps=300,ms_per_step=candidate,reference_ms_per_step=baseline,ratio=candidate/baseline,policy_sha256=c['policy_sha256'],repeat_floor_max_mixed_units=floor,on_off_max_mixed_units=difference,reference_repeats=5,state_rule='v2: max|instrumented - mean(5 references)| <= 2 x max_k|reference_k - mean| + 8 float32 eps at the worst cell scale; GATE_RULE_V2.md; original HOLD for B preserved',mass_rule='Short-gate absolute residual <1e-6 initial storage; final-event residual reported independently',source_summary=str(on/'summary.json'),project_scope='Predeclared supplied channel packages; unchanged common S3 terrain',instrumentation='Exact 2D/1D-bank directional probes plus10s exposure; internal1D Q sampled only')
  gp=R/'gates'/f'{arm}.json';dump(gp,gate)
  launch=dict(decision='GO',arm=arm,policy_sha256=c['policy_sha256'],gate_sha256=sha(gp),slowdown_ms_per_step=max(2*candidate+5,30),authorization='Udit 2026-11-03: yes to the Surat IRS design (arms 0/A/W/AB at high and low tide); gate rule v2',analysis_scope='Surat IRS design: see DESIGN_DECLARATION.md')
  dump(R/'launch_manifests'/f'{arm}.json',launch)
  _,s=run(arm,'full',1);assert s['completed'];save(state='COMPLETE_ARM',arm=arm,summary=str(R/'runs'/arm/'summary.json'))
 save(state='COMPLETE_ASSIGNED_ARMS')
except BaseException as exc:save(state='HOLD',reason=repr(exc));raise
finally:
 if child is not None and child.poll() is None:
  try:os.killpg(child.pid,signal.SIGCONT);os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
  except Exception:pass
 if a.mac_lock and stamp and slot.exists() and slot.read_text()==stamp:slot.unlink()
