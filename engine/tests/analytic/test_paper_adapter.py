"""Actual mesh/runtime binding must survive a valid build and reject stale evidence."""
import json,hashlib
import numpy as np
import pytest
from test_paper_policy import policy
from floodastra.paper_adapter import prepare_paper_case,arrays_digest,soil_builder_digest,RAW_FIELDS
from floodastra.paper_policy import PaperPolicyError


def setup(policy,tmp_path):
    xy=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    tri=np.array([[0,1,2],[0,2,3]],np.int64);bed=np.zeros(2,np.float32)
    mesh=arrays_digest(xy.astype('<f8'),tri.astype('<i8'));terrain=arrays_digest(bed)
    raw=dict(theta_s=.45,theta_fc=.3,theta_wp=.1,theta_i=.2,depth_m=.3,ksat_mps=1e-6,
             drainage_ksat_mps=1e-7,decay_per_s=4/3600.,pervious_fraction=.5,lower_boundary_closed=True,f0_to_ksat=4.)
    file=tmp_path/'parameters.data'
    with file.open('wb') as f:np.savez(f,**{k:np.array(v) for k,v in raw.items()},mesh_sha256=mesh,terrain_sha256=terrain,parameter_area_basis='pervious_soil')
    next(s for s in policy['datasets'] if s['id']=='parameters')['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    runtime=dict(engine_commit='fixture-core',engine_sources_sha256='1'*64,case_commit='fixture-case',case_sources_sha256='2'*64,
        soil_builder_sha256=soil_builder_digest(),physical_dtype='float32',snapshot_interval_s=900.,horizon_s=3600.,observer_enabled=False,scoring_contract='bc3b89e')
    policy['infiltration']['formulation']='finite_storage_horton_reference'
    policy['features']['C2']['formulation']='finite_storage_horton_reference'
    policy['baseline'].update(mesh_sha256=mesh,terrain_sha256=terrain,runtime=runtime)
    path=tmp_path/'policy.json';path.write_text(json.dumps(policy))
    args=dict(city='surat',nodes_xy=xy,triangles=tri,bed_elevation_m=bed,storage_porosity=np.full(2,.75),
        water_mask=np.zeros(2,bool),active_mask=np.ones(2,bool),forcing_path=tmp_path/'rain.data',engine_family='1.8',runtime_contract=runtime)
    return path,args


def test_valid_bound_case_scales_open_area_once(policy,tmp_path):
    path,args=setup(policy,tmp_path);result=prepare_paper_case(path,**args)
    np.testing.assert_allclose(result.soil.area_ratio,2/3)
    np.testing.assert_allclose(result.soil.infiltration.f_c_mps,1e-6*2/3)
    np.testing.assert_array_equal(result.soil.drainage_rate_mps,0.)


def test_mesh_change_and_runtime_change_cannot_reuse_frozen_inputs(policy,tmp_path):
    path,args=setup(policy,tmp_path);args['nodes_xy']=args['nodes_xy'].copy();args['nodes_xy'][0,0]=.001
    with pytest.raises(PaperPolicyError,match='mesh'):prepare_paper_case(path,**args)
    path,args=setup(policy,tmp_path);args['runtime_contract']={**args['runtime_contract'],'case_commit':'another'}
    with pytest.raises(PaperPolicyError,match='runtime'):prepare_paper_case(path,**args)
