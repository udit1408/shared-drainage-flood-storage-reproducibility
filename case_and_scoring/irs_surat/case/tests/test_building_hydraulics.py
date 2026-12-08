import numpy as np
import pytest
from building_hydraulics import hydraulic_fields


def test_full_roofs_are_inactive_and_total_plan_rain_is_conserved():
    area=np.array([2.,3.,5.]);xy=np.array([[0.,0.],[1.,0.],[3.,0.]])
    f=hydraulic_fields([1.,.5,0.],[0.,.5,1.],area,xy)
    np.testing.assert_array_equal(f['active_mask'],[0,1,1])
    np.testing.assert_allclose(f['rainfall_cell_factor'],[0,1.+2./3.,1.])
    assert np.dot(f['rainfall_cell_factor'],area)==area.sum()
    assert f['info']['active_porosity_regularised_cells']==0
    # Engine rainfall is plan depth / open storage, applied only to active cells.
    h=.001*f['rainfall_cell_factor']/f['storage_porosity']*f['active_mask']
    assert np.dot(h,area*f['storage_porosity'])==pytest.approx(.001*area.sum())


def test_equal_distance_roof_routing_has_fixed_cell_id_tie_rule():
    f=hydraulic_fields([1.,0.,0.],[0.,1.],np.ones(3),np.array([[0.,0.],[-1.,0.],[1.,0.]]))
    np.testing.assert_array_equal(f['rainfall_cell_factor'],[0.,2.,1.])


def test_fully_blocked_domain_cannot_discard_roof_rain():
    with pytest.raises(ValueError,match='no roof-runoff recipient'):
        hydraulic_fields([1.],[0.],np.ones(1),np.zeros((1,2)))


def test_short_hydraulic_cells_and_enclosures_route_rain_and_close_faces():
    area=np.array([100.,1.,10.,100.]);xy=np.array([[0.,0.],[2.,0.],[3.,0.],[10.,0.]])
    fields=hydraulic_fields([0.,.9,0.,0.],np.ones(4),area,xy,
        edge_left=[0,1,0,3],edge_right=[1,2,-1,-1],edge_length=[2,2,2,2],
        geometric_length=np.full(4,10.))
    np.testing.assert_array_equal(fields['active_mask'],[1,0,0,1])
    np.testing.assert_array_equal(fields['edge_open_fraction'],[0,0,1,1])
    assert fields['info']['quality_filtered_cells']==1
    assert fields['info']['enclosed_filtered_cells']==1
    assert fields['info']['hydraulic_min_after_m']>=2
    assert np.dot(area,fields['rainfall_cell_factor'])==pytest.approx(area.sum())


def test_bank_reattachment_keeps_shape_and_active_endpoints():
    from building_hydraulics import reattach_bank_cells
    cells,dist=reattach_bank_cells([0,1,2],[1,0,1],np.array([[0.,0.],[1.,0.],[2.,0.]]))
    np.testing.assert_array_equal(cells,[0,0,2])
    np.testing.assert_array_equal(dist,[0,1,0])


def test_engine_rain_path_conserves_roof_rain_and_closed_face_has_no_flux():
    from floodastra.core.triangular_backend import (build_triangular_surface_topology,
        triangular_topology_to_backend,TriangularSurfaceState,step_triangular_surface)
    from floodastra.core.backends import get_array_backend
    from floodastra.core.config import BackendConfig
    from floodastra.forcing import SurfaceForcingBuilder,TimeSeries
    xy=np.array([[0.,0.],[100.,0.],[100.,100.],[0.,100.]])
    tri=np.array([[0,1,2],[0,2,3]])
    topo=build_triangular_surface_topology(xy,tri,bed_elevation_m=np.zeros(2),manning_n=.03,boundary_mode='closed')
    cent=xy[tri].mean(axis=1)
    fields=hydraulic_fields([1.,.25],np.ones(len(topo.edge_left_cell)),topo.cell_area_m2,cent,
        edge_left=topo.edge_left_cell,edge_right=topo.edge_right_cell,edge_length=topo.edge_length_m,
        geometric_length=topo.characteristic_length_m)
    topo=build_triangular_surface_topology(xy,tri,bed_elevation_m=np.zeros(2),manning_n=.03,
        boundary_mode='closed',**{k:fields[k] for k in ('active_mask','storage_porosity','edge_open_fraction')})
    topo=triangular_topology_to_backend(topo,get_array_backend(BackendConfig(name='numpy')))
    builder=SurfaceForcingBuilder(topo,cent,rainfall_mps=TimeSeries.constant(.001),
                                  rainfall_cell_factor=fields['rainfall_cell_factor'])
    initial=TriangularSurfaceState(np.zeros(2,np.float32),np.zeros(2,np.float32),np.zeros(2,np.float32))
    interior=np.flatnonzero(topo.edge_right_cell>=0)
    state,diag=step_triangular_surface(initial,topo,builder.forcing(0.,1.,np),1.,probe_edges=interior)
    assert state.h_m[0]==0
    assert np.dot(state.h_m,topo.cell_area_m2*topo.storage_porosity)==pytest.approx(.001*topo.cell_area_m2.sum(),rel=1e-6)
    state,diag=step_triangular_surface(state,topo,builder.forcing(1.,1.,np),1.,probe_edges=interior)
    np.testing.assert_array_equal(diag.probe_edge_volume_m3,0.)
