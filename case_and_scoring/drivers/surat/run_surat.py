"""Pinned four-arm IRS design runner (arms 0=B, A=S2 creeks, W=S3 wetlands only, AB=S3). Existing physics, output-only instruments."""
from pathlib import Path
from dataclasses import replace
import argparse, json, gzip, pickle, hashlib, os, sys, time, signal
import numpy as np
R=Path(__file__).resolve().parent
E=Path(os.environ['FLOODASTRA_SRC']);C=Path(os.environ['FLOODASTRA_CASE_SRC']);sys.path[:0]=[str(E),str(C)]
from floodastra.paper_adapter import prepare_paper_case,source_tree_digest,soil_builder_digest
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import triangular_topology_to_backend,TriangularSurfaceState
from floodastra.physics import network1d as n1,structures as st
from floodastra.physics.soil_storage import SoilStorageOptions
from floodastra.coupling.channel_surface import CoupledChannelSurface
from floodastra.outputs.flux_lines import FluxLine,ControlSections
from floodastra.outputs.accounting import EventMaxTracker
from study_metrics import ExposureIntegrator
import floodastra.core.triangular_backend as tb
from runtime_layout import prepare
p=argparse.ArgumentParser();p.add_argument('arm',choices=['0','A','W','AB']);p.add_argument('--backend',choices=['mlx','cupy'],required=True);p.add_argument('--mode',choices=['gate','full'],required=True);p.add_argument('--instruments',type=int,choices=[0,1],default=1);p.add_argument('--tag',default='');a=p.parse_args()
gate=a.mode=='gate';assert gate or a.instruments==1
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def scalar(v):
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,np.ndarray):return v.tolist()
 raise TypeError(type(v).__name__)
def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,default=scalar)+'\n');temp.replace(path)
policy_path=R/f'policy_{a.arm}.json';policy=json.loads(policy_path.read_text());rt=policy['baseline']['runtime'];cfg=policy['case_settings']
assert source_tree_digest(E)==rt['engine_sources_sha256'] and source_tree_digest(C)==rt['case_sources_sha256'] and soil_builder_digest()==rt['soil_builder_sha256']
assert sha(Path(__file__))==next(x['sha256'] for x in policy['datasets'] if x['id']=='runner')
out=R/('diagnostics' if gate else 'runs')/(f'{a.arm}_{a.backend}_{a.instruments}'+a.tag if gate else a.arm)
assert not out.exists(),'Refuse overwrite';out.mkdir(parents=True)
status=out/'status.json' if gate else R/'run_status'/f'{a.arm}.json'
record=dict(arm=a.arm,mode=a.mode,backend=a.backend,instruments=bool(a.instruments),pid=os.getpid(),host=os.uname().nodename,state='PREPARING',output=str(out),policy_sha256=sha(policy_path))
def save(**kw):record.update(kw,updated_unix=time.time());dump(status,record)
save()
with gzip.open(R/f'surat_{a.arm}.pkl.gz','rb') as f:native=pickle.load(f)
with np.load(R/'surface_parameters.npz') as z:water=z['water_mask'].copy()
prepared=prepare_paper_case(policy_path,city='surat',nodes_xy=native.nodes_xy,triangles=native.triangles,bed_elevation_m=native.topology_host.bed_elevation_m,storage_porosity=native.topology_host.storage_porosity,water_mask=water,active_mask=np.asarray(native.topology_host.active_mask)>.5,forcing_path=R/'rain_mps.csv',engine_family='1.8',runtime_contract=rt)
backend=get_array_backend(BackendConfig(name=a.backend));xp=backend.xp
host=lambda x:np.asarray(x.get() if hasattr(x,'get') else x)
soil={'infiltration':prepared.soil.infiltration,'soil_storage_options':SoilStorageOptions(prepared.soil.field_capacity_m,prepared.soil.drainage_rate_mps)}
case,inverse,layout=prepare(native,xp);order=np.argsort(inverse)
from paper_soil_adapter import reorder_soil_keywords
soil=reorder_soil_keywords(soil,order)
with np.load(R/'analysis_geometry.npz') as z:ward=z['ward'][order];people=z['people'][order]
topo=triangular_topology_to_backend(replace(case.topology_host,spatial_order=cfg['order']),backend)
storage=topo.cell_area_m2*topo.storage_porosity;arr=n1.to_arrays(case.network,xp)
tb.STAGE_BOUNDARY_VELOCITY=cfg['stage_bc'];n1.ADVECTION=bool(cfg['advection'])
sections=None
if a.instruments:
 left=np.asarray(case.topology_host.edge_left_cell);right=np.asarray(case.topology_host.edge_right_cell);rr=np.maximum(right,0)
 edges=np.flatnonzero((right>=0)&(ward[left]!=ward[rr]));lo=np.minimum(ward[left[edges]],ward[right[edges]]);hi=np.maximum(ward[left[edges]],ward[right[edges]])
 lines=[]
 for x,y in np.unique(np.column_stack([lo,hi]),axis=0):
  mask=(lo==x)&(hi==y);ee=edges[mask];sg=np.where(ward[left[ee]]==x,1.,-1.);lines.append(FluxLine(f'ward{x}_to_ward{y}',ee,sg))
 groups={f'network_to_ward{w}':np.flatnonzero(ward[case.coupling.cell]==w) for w in np.unique(ward[case.coupling.cell])}
 sections=ControlSections(lines=lines,exchange_groups=groups,snapshot_interval_s=None)
system=CoupledChannelSurface(surface_topology=topo,surface_storage_area_m2=storage,surface_forcing=case.forcing,network=arr,coupling=case.coupling,xp=xp,node_inflow_m3ps=xp.array(case.node_inflow.astype(np.float32)),fixed_level_nodes=xp.array(case.fixed_nodes.astype(np.int32)),fixed_level_fn=lambda t:xp.array(np.array([f.at(t) for f in case.fixed_fns],np.float32)),structures=st.to_arrays(case.structures,xp),cfl_2d=cfg['cfl'],exchange_scheme=cfg['exchange'],control_sections=sections,**soil)
surface=TriangularSurfaceState(xp.array(case.h0.astype(np.float32)),xp.zeros(len(case.h0),xp.float32),xp.zeros(len(case.h0),xp.float32))
net=n1.NetworkState(n1.volume_from_level(arr,xp.array(case.net_level0.astype(np.float32))),xp.array(case.net_q0.astype(np.float32)))
clock=0.
if gate:
 rain=native.forcing.rainfall_mps;valid=np.flatnonzero(rain.values>=1/3600000);assert len(valid);clock=float(rain.times_s[valid[0]]+.001)
t0=clock;end=50400.;steps=0;next_sample=clock+10.;next_depth=clock+60.;next_checkpoint=clock+900.;timings=[];stop=[False]
signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
tracker=EventMaxTracker(xp,len(case.h0));tracker.update(surface.h_m,clock)
exposure=ExposureIntegrator(xp,people,surface.h_m,clock) if a.instruments else None
timeline=[];s0=float(host(surface.h_m).astype(float)@host(storage).astype(float));v0=float(host(net.volume_m3).astype(float).sum())
def mass():
 lg=system.ledger;sf=float(host(surface.h_m).astype(float)@host(storage).astype(float));vf=float(host(net.volume_m3).astype(float).sum());external=sum(lg.get(k,0.) for k in ['sources_m3','network_inflow_m3','surface_boundary_net_m3','network_boundary_in_m3']);res=sf+vf-s0-v0-external+lg.get('infiltration_m3',0.)
 return dict(initial_surface_m3=s0,initial_network_m3=v0,final_surface_m3=sf,final_network_m3=vf,net_external_input_m3=external,residual_m3=res,relative_to_net_input=res/max(abs(external),1.),relative_to_initial_storage=res/max(s0+v0,1.))
def checkpoint():
 # Persist ledger before optional statistics and avoid the previous lost-summary failure.
 dump(out/'latest_ledger.json',{'t_s':clock,'steps':steps,'ledger_m3':system.ledger,'mass':mass(),'soil_balance':system.soil_infiltration.balance()})
 np.savez_compressed(out/'latest_state.npz',h=host(surface.h_m)[inverse],hu=host(surface.hu_m2ps)[inverse],hv=host(surface.hv_m2ps)[inverse],network_volume=host(net.volume_m3),network_q=host(net.q_m3ps),t_s=np.float64(clock),**{f'soil_state_{i}':(host(x)[inverse] if getattr(x,'ndim',0)==1 else host(x)) for i,x in enumerate(system.soil_infiltration.state_arrays())})
def sample():
 if exposure is not None:
  exposure.update(surface.h_m,clock)
  if a.backend=='mlx':xp.eval(*exposure.device_arrays())
 timeline.append({'t_s':clock,'ward_surface_m3':np.bincount(ward,weights=host(surface.h_m).astype(float)*host(storage).astype(float)).tolist(),'network_levels_m':host(n1.level_from_volume(arr,net.volume_m3)).tolist(),'network_q_m3ps':host(net.q_m3ps).tolist()})
(out/'depth60').mkdir();np.savez_compressed(out/'depth60/t000000000.npz',h=host(surface.h_m)[inverse],t_s=np.float64(clock))
started=time.monotonic();last_window=(0,started);slow=0;dt=cfg['max_dt'];save(state='RUNNING',gate_clock_s=clock if gate else None)
try:
 while clock<end-1e-6 and (not gate or steps<300):
  if stop[0]:raise RuntimeError('Stopped by signal; preserve partial output')
  if time.monotonic()-started>(180 if gate else 28800):raise RuntimeError('Wall-time budget exceeded')
  if steps%20==0:dt=min(float(system.stable_dt(surface))*.9,cfg['max_dt'])
  step=float(min(dt,end-clock,next_sample-clock));assert step>1e-7 and np.isfinite(step)
  tick=time.perf_counter();surface,net=system.step(surface,net,clock,step);clock+=step;steps+=1;tracker.update(surface.h_m,clock)
  if clock>=next_sample-1e-6:sample();next_sample+=10.
  if clock>=next_depth-1e-6:
   np.savez_compressed(out/'depth60'/f't{int(round(clock)):09d}.npz',h=host(surface.h_m)[inverse],t_s=np.float64(clock));next_depth+=60.
  if clock>=next_checkpoint-1e-6:checkpoint();next_checkpoint+=900.
  if steps>100:timings.append((time.perf_counter()-tick)*1000)
  if steps%500==0:
   now=time.monotonic();recent=1000*(now-last_window[1])/(steps-last_window[0]);last_window=(steps,now)
   progress=dict(steps=steps,simulated_s=clock,horizon_s=end,wall_s=now-started,ms_per_step=(now-started)*1000/steps,recent_ms_per_step=recent)
   dump(out/'progress.json',progress);save(state='RUNNING',progress=progress);print('RUN_PROGRESS',json.dumps(progress),flush=True)
   if not gate:
    limit=json.loads((R/'launch_manifests'/f'{a.arm}.json').read_text())['slowdown_ms_per_step'];slow=slow+1 if recent>limit else 0
    if slow>=3:raise RuntimeError('Unexplained sustained slowdown; inspect before continuing')
 if exposure is not None and clock>exposure.t:sample()
 checkpoint()
 h=host(surface.h_m);assert np.isfinite(h).all() and (h>=0).all() and np.isfinite(host(net.volume_m3)).all() and (host(net.volume_m3)>=0).all()
 sb=system.soil_infiltration.balance();assert abs(sb['soil_balance_residual_m3'])/max(sb['initial_retained_m3'],sb['cumulative_infiltration_m3'],1.)<1e-6
 np.savez_compressed(out/'max_depth.npz',max_depth=host(tracker.max_depth_m)[inverse],time_of_max=host(tracker.time_of_max_s)[inverse])
 if exposure is not None:
  cells=exposure.cell_person_hours()[:,inverse];np.savez_compressed(out/'exposure_cells.npz',person_hours=cells,thresholds_m=exposure.thresholds)
  dump(out/'exposure.json',dict(**exposure.summary(),sample_cadence_s=10.,person_hours_by_ward=[np.bincount(ward,weights=row).tolist() for row in exposure.cell_person_hours()]))
  dump(out/'transfers.json',{'surface_ward_lines':system.flux_line_volumes,'network_to_ward':system.exchange_group_volumes,'conventions':'Exact donor-limited 2D flux and bank exchange, gross directions retained; repeated crossings are not unique water. Internal1D Q is sampled10s in timeline, not an exact substep flux ledger.'})
 dump(out/'timeline.json',timeline)
 summary=dict(completed=bool(not gate and clock>=end-1e-6),arm=a.arm,backend=a.backend,mode=a.mode,instruments=bool(a.instruments),steps=steps,simulated_s=clock,wall_s=time.monotonic()-started,warm_ms_per_step=float(np.mean(timings)),policy_sha256=sha(policy_path),runtime=rt,layout=layout,ledger_m3=system.ledger,mass=mass(),soil_balance=sb,preflight=prepared.receipt,metrics_file=str(out/'exposure.json') if exposure else None)
 dump(out/'summary.json',summary);save(state='COMPLETE' if summary['completed'] else 'COMPLETE_GATE',summary=str(out/'summary.json'))
 print('RUN_FINISHED',json.dumps({k:summary[k] for k in ['arm','mode','completed','steps','wall_s','warm_ms_per_step']}),flush=True)
except BaseException as exc:
 try:checkpoint()
 except Exception as ck:record['checkpoint_error']=repr(ck)
 save(state='HOLD',reason=repr(exc));raise
