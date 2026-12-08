"""Case runtime locality leaves external process indices and flux probes native."""
from dataclasses import replace
import numpy as np
from floodastra.cases.runtime_layout import OrderedSurfaceStepper,ordered
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (TriangularSurfaceState,TriangularSurfaceForcing,build_triangular_surface_topology,
    triangular_topology_to_backend,step_triangular_surface)


def fixture():
    x,y=np.meshgrid(np.arange(6)*10.,np.arange(5)*10.);xy=np.column_stack([x.ravel(),y.ravel()])
    idx=np.arange(len(xy)).reshape(5,6);a,b,c,d=idx[:-1,:-1].ravel(),idx[:-1,1:].ravel(),idx[1:,:-1].ravel(),idx[1:,1:].ravel()
    tri=np.concatenate([np.column_stack([a,b,d]),np.column_stack([a,d,c])]);tri=tri[np.random.default_rng(7).permutation(len(tri))]
    cent=xy[tri].mean(1);n=len(tri)
    topo=build_triangular_surface_topology(xy,tri,bed_elevation_m=.002*cent[:,0],manning_n=.03,
        boundary_mode='dirichlet_stage',storage_porosity=np.linspace(.5,1,n))
    return replace(topo,spatial_order=2),cent


def test_geometry_and_original_ids_roundtrip_exactly():
    topo,cent=fixture();new,cells,inverse,edges,einv=ordered(topo,cent)
    np.testing.assert_array_equal(cent[cells][inverse],cent)
    for name in ('cell_area_m2','bed_elevation_m','manning_n','characteristic_length_m','storage_porosity'):
        np.testing.assert_array_equal(getattr(new,name)[inverse],getattr(topo,name))
    for name in ('edge_normal_x','edge_normal_y','edge_length_m','edge_left_dx_m','edge_right_dx_m','edge_second_order'):
        np.testing.assert_array_equal(getattr(new,name)[einv],getattr(topo,name))
    np.testing.assert_array_equal(edges[new.cell_edges[inverse]],topo.cell_edges)


def test_native_boundary_keeps_external_soil_pump_indices_and_probes():
    host,cent=fixture();backend=get_array_backend(BackendConfig(name='numpy'))
    topo=triangular_topology_to_backend(host,backend);fast=OrderedSurfaceStepper(host,cent,backend)
    n=len(cent);edges=np.array([0,3,7,15],np.int32)
    forcing=TriangularSurfaceForcing(rainfall_rate_mps=np.linspace(0,1e-4,n).astype(np.float32),
        boundary_stage_m=np.linspace(.3,.4,topo.edge_count).astype(np.float32))
    results=[]
    for reordered in (False,True):
        s=TriangularSurfaceState(np.full(n,.3,np.float32),np.zeros(n,np.float32),np.zeros(n,np.float32));flux=[]
        for j in range(25):
            if reordered:s,d=fast.step(s,forcing,.05,probe_edges=edges)
            else:s,d=step_triangular_surface(s,topo,forcing,.05,probe_edges=edges)
            # External finite infiltration and a fixed-ID intake/outlet remain native.
            h=s.h_m.copy();h*=np.float32(.9999);take=min(float(h[1]),.0001);h[1]-=take;h[27]+=take
            s=replace(s,h_m=h);flux.append(d.probe_edge_volume_m3)
        results.append((s,np.array(flux)))
    for name in ('h_m','hu_m2ps','hv_m2ps'):
        np.testing.assert_allclose(getattr(results[0][0],name),getattr(results[1][0],name),rtol=1e-5,atol=2e-6)
    np.testing.assert_allclose(results[0][1],results[1][1],rtol=1e-5,atol=1e-6)
