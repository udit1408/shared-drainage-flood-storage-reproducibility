"""Freeze IRS design sources, terrain-matched design soil and adverse policies; CPU only.
Adapted from research_execution_20261102/freeze_inputs.py. W reuses the existing D-block arm-0 runs (physics identical),
so policies are written for 0, A and AB. B-terrain arms get the same mapped soil with the water-table rule on their own bed."""
from pathlib import Path
import json,sys,gzip,pickle,hashlib,shutil
import numpy as np
R=Path(__file__).resolve().parent;LAB=R.parents[1];OLD=LAB/'bridge/night_20261101';D=LAB/'bridge/research_execution_20261102'
E=LAB/'bridge/runtime_snapshots/engine_5edbc09/src';C=LAB/'irs_surat-codex-paper-policy/case'
sys.path[:0]=[str(E),str(C)]
from floodastra.paper_adapter import RAW_FIELDS,arrays_digest,source_tree_digest,soil_builder_digest,prepare_paper_case
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert (R/'PREPARATION_COMPLETE.json').exists()
audit=json.loads((R/'SURAT_IRS_CASE_AUDIT.json').read_text());assert audit['W']['physics_identical_to_existing_D_arm0']
# Soil for the B-terrain arms (0, A): identical recipe to soil_design.npz, water table held at its mapped absolute surface.
with gzip.open(R/'surat_0.pkl.gz','rb') as f:base=pickle.load(f)
with np.load(OLD/'speed_lts/surat_jun2025_soil_raw.npz') as z:raw={k:z[k].copy() for k in RAW_FIELDS};old_mesh=str(z['mesh_sha256'])
mesh=arrays_digest(np.asarray(base.nodes_xy,dtype='<f8'),np.asarray(base.triangles,dtype='<i8'));assert mesh==old_mesh
bedB=np.asarray(base.topology_host.bed_elevation_m,dtype='<f4');terrainB=arrays_digest(bedB)
raw['theta_i']=raw['theta_fc'].copy()
with np.load(OLD/'speed_lts/surat_jun2025_soil_mapping.npz') as z:wtd=z['water_table_depth_m'].copy();known=z['water_table_valid'].copy()
old_bed=np.load(OLD/'speed_lts/surat_terrain_native.npy')
delta=bedB.astype(float)-old_bed.astype(float)
old_closed=raw['lower_boundary_closed'].copy();raw['lower_boundary_closed']=(wtd+delta<=.8)|~known
np.savez_compressed(R/'soil_design_Bterrain.npz',**raw,mesh_sha256=mesh,terrain_sha256=terrainB,parameter_area_basis='pervious_soil')
with np.load(R/'soil_design.npz') as z:assert str(z['terrain_sha256'])!=terrainB
recipeB={'source':'Same mapped SoilGrids/OLM/Fan bundle as soil_design.npz, no conductivity/retention retuning','source_sha256':sha(OLD/'speed_lts/surat_jun2025_soil_raw.npz'),'mapping_sha256':sha(OLD/'speed_lts/surat_jun2025_soil_mapping.npz'),'moisture':'Design scenario at field capacity, identical in every arm','water_table_rule':'Hold mapped absolute groundwater surface fixed; depth changes by Bbed minus native bed; closed if depth<=.8m or unknown','lower_boundary_cells_changed_vs_mapped':int(np.count_nonzero(old_closed!=raw['lower_boundary_closed'])),'terrain_delta_min_m':float(delta.min()),'terrain_delta_max_m':float(delta.max())}
dump(R/'soil_recipe_Bterrain.json',recipeB)
shutil.copy2(D/'rain_mps.csv',R/'rain_mps.csv')
depth=base.forcing.rainfall_mps.integral(0,50400)*1000;assert abs(depth-324.75)<1e-6
np.testing.assert_allclose(np.loadtxt(R/'rain_mps.csv',delimiter=',',skiprows=1),np.column_stack([base.forcing.rainfall_mps.times_s,base.forcing.rainfall_mps.values]))
template=json.loads((OLD/'surat_july_nominal/paper_policy.json').read_text())
template['features']['A2']['reason']='MHWS design tide from existing monsoon record; common fixed upstream heads; not an observed event'
template['features']['A3']['reason']='MIKE design initial levels/discharge and cold surface; arm-dependent initial volume explicitly retained'
template['features']['A4']['reason']='Prescribed design-soil field capacity; no observed antecedent calendar'
template['features']['F1']['reason']='Validation context only, not rescored as observed event: user-accepted Surat June qualified pass; July nominal-date discrimination evidence'
codes={'direct_input':'RES','resolved_geometry':'RES','subgrid_parameterization':'SUB','exposure_only':'EXP','absent':'ABS','not_applicable':'N/A','excluded':'EXCL'}
(R/'feature_manifest.md').write_text('# Surat IRS design block (0=B, A=S2, W=S3 wetlands only, AB=S3)\n\n| # | Item | Surat |\n|---|---|---|\n'+''.join(f"| {k} | {k} | {codes[v['representation']]}, {v['reason']} |\n" for k,v in template['features'].items()))
runtime=dict(engine_commit='5edbc09832ea3f8450e62b8d80f1cc55ad84a4c4',engine_sources_sha256=source_tree_digest(E),case_commit='e38a8555616d692e30b8768e3b5e22f85ff6eec8',case_sources_sha256=source_tree_digest(C),soil_builder_sha256=soil_builder_digest(),physical_dtype='float32',snapshot_interval_s=900.,horizon_s=50400.,observer_enabled=False,scoring_contract='bc3b89e')
with np.load(R/'surface_parameters.npz') as z:water=z['water_mask'].copy()
units={'rain':'m/s','case':'SI native geometry/forcing/initial state','soil':'SI raw pervious-soil parameters','soil_recipe':'mapping provenance','moisture':'prescribed field capacity','surface':'fractions/masks','manifest':'feature statuses','exposure':'people,wards,geometry','observations':'validation context','roads':'OSM geometry','runner':'executable source','metrics':'output-only analysis source','selection':'predeclared arm and forcing definitions'}
scen={'0':'B','A':'S2','AB':'S3'};policies={}
for arm in ['0','A','AB']:
 with gzip.open(R/f'surat_{arm}.pkl.gz','rb') as f:c=pickle.load(f)
 bterrain=scen[arm] in ('B','S2')
 soil=R/('soil_design_Bterrain.npz' if bterrain else 'soil_design.npz');recipe=R/('soil_recipe_Bterrain.json' if bterrain else 'soil_recipe.json')
 terrain=arrays_digest(np.asarray(c.topology_host.bed_elevation_m,dtype='<f4'))
 with np.load(soil) as z:assert str(z['terrain_sha256'])==terrain and str(z['mesh_sha256'])==mesh
 p=json.loads(json.dumps(template));p.update(policy_id=f'surat-IRS-adverse-{arm}-5edbc09-v1',status='frozen')
 p['case_settings']=dict(scenario=scen[arm],project_arm=arm,design_rain_scale=1.,tide='mhws',hours=14.,cfl=.45,max_dt=2.,order=2,stage_bc='riemann',exchange='implicit',hotstart_q=1,advection=1,roughness='mike',warm_start=0,snapshot_seconds=900.,exposure_cadence_s=10.,auxiliary_depth_cadence_s=60.)
 p['baseline']=dict(mesh_sha256=mesh,terrain_sha256=terrain,runtime=runtime)
 p['forcing'].update(kind='design_storm',rainfall='gross',losses_preapplied=False,source_id='rain')
 p['initial_moisture'].update(mode='prescribed_scenario',scenario_name='design_field_capacity')
 p['declared_assumptions']={'type':'Development factorial on Ashish Surat scenarios; not an observed-event validation or held-out prediction','arms':'0=B existing, A=S2 creek modification, W=S3 wetland deepening only (existing D-block arm-0 runs reused), AB=S3 both','geometry':'B terrain for 0 and A; S3 terrain for W and AB; mesh, rain, inflows, boundaries identical','power':'No pumps or outage inference in this Surat block','water_table':'Terrain-matched soil lower boundary (soil_recipe*.json)','threshold_reference':'Compare arms and additive depth reference at the SAME 60s cadence'}
 files={'rain':R/'rain_mps.csv','case':R/f'surat_{arm}.pkl.gz','soil':soil,'soil_recipe':recipe,'moisture':R/'design_initial_state.json','surface':R/'surface_parameters.npz','manifest':R/'feature_manifest.md','exposure':R/'analysis_geometry.npz','observations':R/'validation_observations.zip','roads':R/'roads.json','runner':R/'run_surat.py','metrics':R/'study_metrics.py','selection':R/'SURAT_IRS_SELECTION.json'}
 p['datasets']=[dict(id=k,path=v.name,sha256=sha(v),units=units[k],crs='EPSG:32643' if k not in ['rain','soil','moisture'] else 'declared source native',spatial_support='scenario_definition',coverage_rule='Frozen exact study input; no silent fill',missing_value_rule='Reject missing or changed file') for k,v in files.items()]
 path=R/f'policy_{arm}.json';dump(path,p)
 prepared=prepare_paper_case(path,city='surat',nodes_xy=c.nodes_xy,triangles=c.triangles,bed_elevation_m=c.topology_host.bed_elevation_m,storage_porosity=c.topology_host.storage_porosity,water_mask=water,active_mask=np.asarray(c.topology_host.active_mask)>.5,forcing_path=R/'rain_mps.csv',engine_family='1.8',runtime_contract=runtime)
 dump(R/f'preflight_{arm}.json',prepared.receipt);policies[arm]=sha(path)
 print('PREFLIGHT_PASS',arm,policies[arm][:12],flush=True)
dump(R/'INPUT_FREEZE.json',{'status':'CPU_SOURCE_SOIL_PREFLIGHT_PASS','runtime':runtime,'rain_depth_mm':depth,'soil_recipe_Bterrain':recipeB,'policies':policies,'W':'reuses research_execution_20261102/runs/0 (adverse) and benign_original/runs/0 (benign); physics identical per SURAT_IRS_CASE_AUDIT.json'})
