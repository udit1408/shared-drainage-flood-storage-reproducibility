"""Real native-mesh mapped soil remains tied to its geometry through runtime ordering."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_runtime_layout import fixture
from paper_soil_adapter import mapped_soil,reorder_soil_keywords
from floodastra.paper_adapter import arrays_digest


def data(tmp_path):
    case=fixture()
    # Recover the fixture's native nodes (the fixture's triangles keep these IDs).
    x,y=np.meshgrid(np.arange(6)*10.,np.arange(5)*10.)
    case.nodes_xy=np.column_stack([x.ravel(),y.ravel()])
    n=len(case.h0);p=.1+.3*case.centroids[:,0]/50.
    raw=dict(theta_s=np.full(n,.45),theta_fc=np.full(n,.3),theta_wp=np.full(n,.1),theta_i=np.full(n,.2),
        depth_m=np.array(.3),ksat_mps=np.full(n,1e-6),drainage_ksat_mps=np.full(n,1e-7),
        decay_per_s=np.array(4/3600.),pervious_fraction=p,lower_boundary_closed=np.zeros(n,bool),f0_to_ksat=np.array(4.))
    path=tmp_path/'soil.npz';surface=tmp_path/'surface.npz'
    np.savez(path,**raw,mesh_sha256=arrays_digest(case.nodes_xy.astype('<f8'),case.triangles.astype('<i8')),
        terrain_sha256=arrays_digest(np.asarray(case.topology_host.bed_elevation_m,dtype='<f4')),parameter_area_basis='pervious_soil')
    np.savez(surface,water_mask=np.zeros(n,bool),pervious_fraction=p)
    args=SimpleNamespace(soil_parameters=str(path),surface_parameters=str(surface),paper_policy='')
    return case,args


def mapped(case,args,tmp_path):
    return mapped_soil(case,args,engine_identity='test',case_identity='test',engine_src=tmp_path,case_src=tmp_path,forcing_path=tmp_path/'rain.csv')


def test_native_area_conversion_then_pure_runtime_permutation(tmp_path):
    case,args=data(tmp_path);kw,receipt=mapped(case,args,tmp_path)
    phi=case.topology_host.storage_porosity;p=.1+.3*case.centroids[:,0]/50.
    factor=p/phi;factor[np.asarray(case.topology_host.active_mask)<.5]=0
    np.testing.assert_allclose(kw['infiltration'].f_c_mps,1e-6*factor)
    order=np.arange(len(p))[::-1];runtime=reorder_soil_keywords(kw,order)
    np.testing.assert_array_equal(runtime['infiltration'].f_c_mps,kw['infiltration'].f_c_mps[order])
    np.testing.assert_array_equal(runtime['soil_storage_options'].field_capacity_m,kw['soil_storage_options'].field_capacity_m[order])
    assert receipt['paper_configuration_preflight']=='DIAGNOSTIC_NOT_FROZEN'


def test_surface_and_soil_cannot_use_different_pervious_fields(tmp_path):
    case,args=data(tmp_path)
    np.savez(args.surface_parameters,water_mask=np.zeros(len(case.h0),bool),pervious_fraction=np.zeros(len(case.h0)))
    with pytest.raises(ValueError,match='disagree'):mapped(case,args,tmp_path)
