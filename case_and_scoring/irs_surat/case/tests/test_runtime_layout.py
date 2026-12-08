"""Index locality preserves geometry, native IDs, forcing and the coupled equations."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from runtime_layout import ordered,prepare
from floodastra.core.triangular_backend import (build_triangular_surface_topology,triangular_topology_to_backend,TriangularSurfaceState)
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.coupling.channel_surface import BankCoupling,CoupledChannelSurface
from floodastra.forcing import SurfaceForcingBuilder,TimeSeries,StageBoundary,PointSource
from floodastra.physics import network1d as n1


def fixture():
    nx,ny=5,4
    x,y=np.meshgrid(np.arange(nx+1)*10.,np.arange(ny+1)*10.)
    xy=np.column_stack([x.ravel(),y.ravel()]);idx=np.arange(len(xy)).reshape(ny+1,nx+1)
    a,b,c,d=idx[:-1,:-1].ravel(),idx[:-1,1:].ravel(),idx[1:,:-1].ravel(),idx[1:,1:].ravel()
    tri=np.concatenate([np.column_stack([a,b,d]),np.column_stack([a,d,c])])
    tri=tri[np.random.default_rng(21).permutation(len(tri))];cent=xy[tri].mean(1);n=len(tri)
    phi=.5+.5*cent[:,0]/50.;active=np.ones(n,np.float32);active[2]=0
    topo=build_triangular_surface_topology(xy,tri,bed_elevation_m=2.+.001*cent[:,0],manning_n=.04,
        boundary_mode='dirichlet_stage',storage_porosity=phi,active_mask=active)
    topo=replace(topo,spatial_order=2)
    boundary=np.flatnonzero(topo.edge_right_cell<0)
    factor=1.+cent[:,1]/40.;factor[2]=0
    forcing=SurfaceForcingBuilder(topo,cent,rainfall_mps=TimeSeries.constant(1.e-5),rainfall_cell_factor=factor,
        stage_boundaries=[StageBoundary(boundary,TimeSeries.constant(2.35))],
        point_sources=[PointSource(tuple(cent[7]),TimeSeries.constant(.003))])
    coupling=BankCoupling(np.array([0,0,1]),np.array([1,7,18]),np.full(3,2.2),np.full(3,2.),.385)
    return SimpleNamespace(topology_host=topo,forcing=forcing,centroids=cent,cell_area=np.asarray(topo.cell_area_m2),
        h0=np.where(active>.5,.4,0.).astype(np.float32),triangles=tri,coupling=coupling,element_map=np.arange(n))


def test_roundtrip_geometry_and_forcing_keep_all_native_ids():
    case=fixture();runtime,inv,receipt=prepare(case,np)
    _,cells,_,edges,einv=ordered(case.topology_host,case.centroids)
    for k in ('centroids','cell_area','h0','triangles'):
        np.testing.assert_array_equal(getattr(runtime,k)[inv],getattr(case,k))
    for k in ('bed_elevation_m','manning_n','cell_area_m2','characteristic_length_m','active_mask','storage_porosity'):
        np.testing.assert_array_equal(getattr(runtime.topology_host,k)[inv],getattr(case.topology_host,k))
    left=runtime.topology_host.edge_left_cell[einv];right=runtime.topology_host.edge_right_cell[einv]
    np.testing.assert_array_equal(cells[left],case.topology_host.edge_left_cell)
    np.testing.assert_array_equal(np.where(right>=0,cells[np.maximum(right,0)],right),case.topology_host.edge_right_cell)
    for k in ('edge_normal_x','edge_normal_y','edge_length_m','boundary_code','edge_second_order'):
        np.testing.assert_array_equal(getattr(runtime.topology_host,k)[einv],getattr(case.topology_host,k))
    np.testing.assert_array_equal(cells[runtime.coupling.cell],case.coupling.cell)
    np.testing.assert_array_equal(cells[runtime.element_map],case.element_map)
    native=case.forcing.forcing(0.,.2,np);ordered_f=runtime.forcing.forcing(0.,.2,np)
    np.testing.assert_array_equal(ordered_f.rainfall_rate_mps[inv],native.rainfall_rate_mps)
    np.testing.assert_array_equal(ordered_f.boundary_stage_m[einv],native.boundary_stage_m)
    np.testing.assert_array_equal(runtime.forcing.stage_at(0.,np)[einv],case.forcing.stage_at(0.,np))
    # Project arm masks A, B and AB remain the same physical cells after round-trip.
    for mask in (case.centroids[:,0]<20,case.centroids[:,1]<20,(case.centroids[:,0]<20)|(case.centroids[:,1]<20)):
        np.testing.assert_array_equal(mask[cells][inv],mask)
    assert receipt['public_output_cell_ids']=='original'


def test_short_coupled_run_and_flux_lines_are_equivalent_after_inverse_map():
    from floodastra.outputs.flux_lines import ControlSections,FluxLine
    case=fixture();runtime,inv,_=prepare(case,np)
    network=n1.chain_network([n1.SectionTable.trapezoid(8.,1.5,invert_m=0.,height_m=3.) for _ in range(2)],spacing_m=20.,manning_n=.03)
    backend=get_array_backend(BackendConfig(name='numpy'));arr=n1.to_arrays(network,np)
    results=[]
    for c in (case,runtime):
        topo=triangular_topology_to_backend(c.topology_host,backend)
        line=FluxLine.from_cells('west_to_east',topo,c.centroids[:,0]<25.)
        sy=CoupledChannelSurface(topo,topo.cell_area_m2*topo.storage_porosity,c.forcing,arr,c.coupling,np,
            exchange_scheme='implicit',control_sections=ControlSections(lines=[line]))
        state=TriangularSurfaceState(c.h0.copy(),np.zeros(len(c.h0),np.float32),np.zeros(len(c.h0),np.float32))
        net=n1.NetworkState(n1.volume_from_level(arr,np.full(2,2.6,np.float32)),np.zeros(1,np.float32))
        for j in range(30):state,net=sy.step(state,net,j*.05,.05)
        results.append((state,net,sy.ledger,sy.flux_line_volumes))
    for field in ('h_m','hu_m2ps','hv_m2ps'):
        np.testing.assert_allclose(getattr(results[1][0],field)[inv],getattr(results[0][0],field),rtol=1e-5,atol=2e-6)
    np.testing.assert_allclose(results[1][1].volume_m3,results[0][1].volume_m3,rtol=1e-6)
    for key in results[0][2]:assert results[1][2][key]==pytest.approx(results[0][2][key],rel=2e-5,abs=1e-6)
    assert results[1][3]['west_to_east']['net_m3']==pytest.approx(results[0][3]['west_to_east']['net_m3'],rel=1e-5,abs=1e-6)


def test_invalid_centroids_do_not_silently_create_an_order():
    c=fixture();xy=c.centroids.copy();xy[0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):ordered(c.topology_host,xy)
