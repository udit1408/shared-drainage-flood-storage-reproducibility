"""Prepare the tide-only (neap) contrast for the IRS design arms 0, A, AB from frozen adverse capsules; no solver steps.
Adapted from research_execution_20261102/prepare_benign.py. W reuses benign_original/runs/0."""
from pathlib import Path
from dataclasses import replace
import os,sys,json,pickle,gzip,hashlib,subprocess
import numpy as np
R=Path(__file__).resolve().parent;LAB=R.parents[1];O=R/'benign';O.mkdir(exist_ok=True)
E=LAB/'bridge/runtime_snapshots/engine_5edbc09/src';C=LAB/'irs_surat-codex-paper-policy/case';sys.path[:0]=[str(E),str(C)]
import surat_case as sc
from floodastra.forcing import TimeSeries
from floodastra.paper_adapter import prepare_paper_case,source_tree_digest
sha=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
digest=lambda obj:hashlib.sha256(pickle.dumps(obj,protocol=5)).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
sc.RUN_HOURS=14.;sc.TIDE_PERIOD_H=None;sc.TIDE_HW='mhws';high=sc._boundary_tide(TimeSeries.constant(0.));sc.BOUNDARY_INFO.clear();sc.TIDE_HW='neap';low=sc._boundary_tide(TimeSeries.constant(0.));info=dict(sc.BOUNDARY_INFO)
selection=json.loads((R/'SURAT_IRS_SELECTION.json').read_text());selection.update(status='TIDE_ONLY_CONTRAST_FROZEN_BEFORE_BENIGN_OUTCOMES',parent_selection_sha256=sha(R/'SURAT_IRS_SELECTION.json'));selection['forcing']['tide']='neap existing monsoon-high-water selection aligned to h10';selection['boundary_selection']=info
dump(O/'SURAT_IRS_SELECTION.json',selection)
(O/'feature_manifest.md').write_text((R/'feature_manifest.md').read_text().replace('Surat IRS design block','Surat IRS design block, benign (neap) tide').replace('MHWS design tide','Neap design tide'))
for name in ['run_surat.py','study_metrics.py','analysis_geometry.npz','surface_parameters.npz','soil_design.npz','soil_recipe.json','soil_design_Bterrain.npz','soil_recipe_Bterrain.json','design_initial_state.json','rain_mps.csv','validation_observations.zip','roads.json']:
 if not (O/name).exists():subprocess.run(['/bin/cp','-c','-p',str(R/name),str(O/name)],check=True)
audit={}
for arm in ['0','A','AB']:
 out=O/f'surat_{arm}.pkl.gz';assert not out.exists(),'Refuse to overwrite prepared capsule'
 with gzip.open(R/out.name,'rb') as f:c=pickle.load(f)
 assert len(c.forcing.stage_boundaries)==1
 original=c.forcing.stage_boundaries[0].level
 np.testing.assert_array_equal(original.times_s,high.times_s);np.testing.assert_array_equal(original.values,high.values)
 ids=[i for i,x in enumerate(c.fixed_fns) if x is original];assert len(ids)==3,ids
 invariant=digest({k:v for k,v in vars(c).items() if k not in ['forcing','fixed_fns']})
 unchanged_forcing={k:digest(v) for k,v in vars(c.forcing).items() if k!='stage_boundaries'}
 c.forcing=replace(c.forcing,stage_boundaries=[replace(b,level=low) for b in c.forcing.stage_boundaries]);c.fixed_fns=[low if i in ids else x for i,x in enumerate(c.fixed_fns)]
 assert digest({k:v for k,v in vars(c).items() if k not in ['forcing','fixed_fns']})==invariant
 assert {k:digest(v) for k,v in vars(c.forcing).items() if k!='stage_boundaries'}==unchanged_forcing
 for i in range(len(c.fixed_fns)):
  if i not in ids:assert len(c.fixed_fns[i].times_s)==1
 assert all(c.fixed_fns[i] is low for i in ids)
 with gzip.open(out,'wb',compresslevel=1) as f:pickle.dump(c,f,protocol=5)
 p=json.loads((R/f'policy_{arm}.json').read_text());p['policy_id']=f'surat-IRS-benign-{arm}-5edbc09-v1';p['case_settings']['tide']='neap';p['features']['A2']['reason']='Neap tide selected from existing monsoon record, high water aligned to h10; upstream heads unchanged';p['declared_assumptions']['boundary_contrast']='Only 2D stage and three existing 1D tidal nodes changed to the same neap series. Identical initial state retained by design; cold-start rule unchanged.'
 for x in p['datasets']:x['sha256']=sha(O/x['path'])
 dump(O/f'policy_{arm}.json',p)
 with np.load(O/'surface_parameters.npz') as z:water=z['water_mask'].copy()
 q=prepare_paper_case(O/f'policy_{arm}.json',city='surat',nodes_xy=c.nodes_xy,triangles=c.triangles,bed_elevation_m=c.topology_host.bed_elevation_m,storage_porosity=c.topology_host.storage_porosity,water_mask=water,active_mask=np.asarray(c.topology_host.active_mask)>.5,forcing_path=O/'rain_mps.csv',engine_family='1.8',runtime_contract=p['baseline']['runtime'])
 dump(O/f'preflight_{arm}.json',q.receipt)
 audit[arm]={'capsule_sha256':sha(out),'policy_sha256':sha(O/f'policy_{arm}.json'),'non_boundary_case_fields_unchanged':True,'rain_and_non_stage_forcing_unchanged':True,'initial_state_unchanged':True,'tidal_1d_nodes':c.fixed_nodes[ids].tolist(),'tidal_2d_edges':len(c.forcing.stage_boundaries[0].edge_ids),'old_max_m':float(high.values[(high.times_s>=0)&(high.times_s<=50400)].max()),'new_max_m':float(low.values[(low.times_s>=0)&(low.times_s<=50400)].max())}
 print('CPU_PREFLIGHT_PASS',arm,flush=True)
 dump(O/'PREPARATION_AUDIT.json',{'status':'CPU_TIDE_ONLY_PREFLIGHT_PASS','arms':audit,'selection':info,'no_physics_source_change':True,'no_solver_steps':True})
