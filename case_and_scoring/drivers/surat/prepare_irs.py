"""CPU-only construction of the IRS design arms (0=B, A=S2 creeks, W=S3 wetlands only, AB=S3) and audit; no simulations.
Adapted from research_execution_20261102/prepare_surat.py (Claude, 3 Nov 2026, Udit's go). Same case settings, coverage and
rain truncation. Terrain may differ between arms (B terrain for 0/A, S3 terrain for W/AB); everything else is checked."""
from pathlib import Path
from types import SimpleNamespace
import sys, json, gzip, pickle, hashlib, time, gc, dataclasses
import numpy as np
R=Path(__file__).resolve().parent
LAB=R.parents[1];OLD=LAB/'bridge/research_execution_20261102'
ENGINE=LAB/'bridge/runtime_snapshots/engine_5edbc09/src'
CASE=LAB/'irs_surat-codex-paper-policy/case'
sys.path[:0]=[str(ENGINE),str(CASE)]
import surat_case as sc
from floodastra.paper_adapter import arrays_digest,source_tree_digest
from floodastra.forcing import TimeSeries
from floodastra.physics import network1d as n1
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plain=lambda v:v.item() if isinstance(v,np.generic) else v
def write(name, value): (R/name).write_text(json.dumps(value,indent=2,default=plain)+'\n')
sc.EVENT=None;sc.RUN_HOURS=14.;sc.ROUGHNESS_RULE='mike';sc.CREST_SOURCE='highest';sc.WARM_START=False
sc.TIDE_HW='mhws';sc.RAIN_SCALE=1.;sc.ADVECTION=1
coverage=R/'coverage_pathremapped.npz'   # path-only remap of night_20261101/surat_buildings/coverage.npz (identical arrays and source hashes)
arms={'0':('B',None),'A':('S2',None),'W':('S3',set()),'AB':('S3',None)}
selection={'status':'PREDECLARED_BEFORE_IRS_DESIGN_OUTCOMES','decided':'Udit, 3 Nov 2026 ("yes" to arms 0/A/W/AB at high and low tide)',
 '0':{'scenario':'B','type':'existing city: baseline creeks and baseline terrain (Ashish B)'},
 'A':{'scenario':'S2','type':'local conveyance: all supplied trapezoidal creek modifications on baseline terrain (Ashish S2)'},
 'W':{'scenario':'S3 with no channel package','type':'receiver storage only: connected wetlands deepened 1 m, baseline creeks (new arm; same build as research_execution_20261102 arm 0)'},
 'AB':{'scenario':'S3','type':'coordinated: creek modifications plus wetland deepening (Ashish S3)'},
 'hypotheses':{'H1':'A benefit under benign vs adverse tide','H2':'A transfer of burden to non-designated land and other wards','H3':'interaction I = E(AB)-E(A)-E(W)+E(0)'},
 'hypothesis_outcomes':'No sign/reversal guaranteed; retain nulls',
 'forcing':{'design_rain_scale':1.,'tide':'mhws existing monsoon-high-water selection aligned to h10 (adverse); neap for benign','horizon_s':50400.,'calendar':'design storm, not an observed event'},
 'initial':'MIKE design levels/discharge, cold surface level 0.2 m, soil at field capacity; initial stored volumes differ physically with section area and terrain',
 'sources':{'case_tree_sha256':source_tree_digest(CASE),'engine_tree_sha256':source_tree_digest(ENGINE),'building_coverage_sha256':sha(coverage)}}
write('SURAT_IRS_SELECTION.json',selection)
def digest(x):return arrays_digest(np.asarray(x))
def common_of(c):
 out={k:digest(getattr(c.topology_host,k)) for k in ['bed_elevation_m','cell_area_m2','manning_n','storage_porosity','edge_open_fraction','active_mask']}
 out.update(mesh=arrays_digest(c.nodes_xy,c.triangles),h0=digest(c.h0),net_level0=digest(c.net_level0),net_q0=digest(c.net_q0),rain=arrays_digest(c.forcing.rainfall_mps.times_s,c.forcing.rainfall_mps.values),inflows=digest(c.node_inflow),fixed_nodes=digest(c.fixed_nodes),fixed_heads=hashlib.sha256(b''.join(np.asarray(x.times_s).tobytes()+np.asarray(x.values).tobytes() for x in c.fixed_fns)).hexdigest())
 return out
def attr_digest(obj):return {k:hashlib.sha256(pickle.dumps(v,protocol=5)).hexdigest() for k,v in vars(obj).items()}
TERRAIN_FIELDS={'bed_elevation_m','h0'}             # allowed to differ between B-terrain and S3-terrain arms
MUST_MATCH={'mesh','cell_area_m2','rain','inflows','active_mask'}
records={};reference=None
for arm,(scen,reaches) in arms.items():
 start=time.monotonic();out=R/f'surat_{arm}.pkl.gz'
 assert not out.exists(),'Refuse to overwrite capsule'
 c=sc.build(scen,packaged_reaches=reaches,building_coverage_path=coverage)
 network_parts=sc.build_network(scen,packaged_reaches=reaches)
 np.testing.assert_array_equal(c.network.link_up,network_parts[0].link_up)
 np.testing.assert_array_equal(c.network.link_dn,network_parts[0].link_dn)
 c.link_meta=network_parts[3]
 rain=c.forcing.rainfall_mps
 c.forcing=dataclasses.replace(c.forcing,rainfall_mps=TimeSeries(np.r_[rain.times_s[rain.times_s<=50400],50400.001],np.r_[rain.values[rain.times_s<=50400],0.]))
 assert not c.lateral
 common=common_of(c)
 if reference is None:reference=common
 differs=sorted(k for k in common if common[k]!=reference[k])
 assert MUST_MATCH.isdisjoint(differs),('Mesh/area/rain/inflow differ',arm,differs)
 arr=n1.to_arrays(c.network,np)
 rec={'arm':arm,'scenario':scen,'packaged_reaches':None if reaches is None else sorted(reaches),'cells':len(c.h0),'links':len(c.link_meta),
      'fields_differing_from_arm0':differs,'common_hashes':common,
      'initial_network_volume_m3':float(n1.volume_from_level(arr,c.net_level0.astype(np.float32)).astype(float).sum()),
      'package_info':c.package_info}
 if arm=='W':
  with gzip.open(OLD/'surat_0.pkl.gz','rb') as f:old=pickle.load(f)
  a,b=attr_digest(SimpleNamespace(**vars(c))),attr_digest(old)
  mism=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))
  rec['identical_to_existing_D_arm0']=not mism;rec['attributes_differing_from_existing_D_arm0']=mism
  # Physics identity: every array the solver reads, plus network tables and forcing, ignoring provenance strings.
  def tables(n):return hashlib.sha256(b''.join(np.asarray(getattr(t,f)).tobytes() for t in n.link_tables for f in ['invert_m','dz_m','area_m2','width_m','radius_m','conveyance'])+np.asarray(n.link_manning_n).tobytes()).hexdigest()
  phys_same=(common_of(old)==common and tables(old.network)==tables(c.network) and attr_digest(old.forcing)==attr_digest(c.forcing)
             and attr_digest(old.coupling)==attr_digest(c.coupling) and attr_digest(old.topology_host)==attr_digest(c.topology_host))
  rec['physics_identical_to_existing_D_arm0']=bool(phys_same)
  del old
 with gzip.open(out,'wb',compresslevel=1) as f:pickle.dump(SimpleNamespace(**vars(c)),f,protocol=5)
 rec.update(capsule_sha256=sha(out),capsule_bytes=out.stat().st_size,cpu_preparation_s=time.monotonic()-start)
 records[arm]=rec;write('SURAT_IRS_CASE_AUDIT.json',records)
 print('ARM_PREPARED',arm,scen,len(c.h0),'links',len(c.link_meta),'differs',differs,rec.get('identical_to_existing_D_arm0',''),round(rec['cpu_preparation_s'],1),flush=True)
 del c;gc.collect()
write('PREPARATION_COMPLETE.json',dict(status='CPU_CONSTRUCTION_PASS_NOT_LAUNCH_READY',arms=list(records),preparation_only=True))
