"""Thacker's translating planar cap and reconstructed-bed balance.

The 1% period and 1 ppm volume limits are the unchanged independent R1.8
review gates. The two grids, domain, duration and centroid fit match that
review; this is not a tolerance change or a finer replacement for the 5 m case.
Reference: Clawpack Geoclaw bowl-slosh example (Thacker planar solution).
"""
from dataclasses import replace
import numpy as np
import pytest
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core import triangular_backend as tb

BACKENDS=['numpy']
try:
    import cupy
    BACKENDS.append('cupy')
except ImportError:
    pass
try:
    import mlx.core as mx
    if not getattr(mx, '__floodastra_cupy_shim__', False):
        BACKENDS.append('mlx')
except ImportError:
    pass

G=9.80665
pytestmark=pytest.mark.analytic


def mesh(n, dx):
    x,y=np.meshgrid(np.arange(n+1)*dx, np.arange(n+1)*dx)
    nodes=np.column_stack([x.ravel(),y.ravel()])
    idx=np.arange((n+1)**2).reshape(n+1,n+1)
    a,b,c,d=(idx[:-1,:-1].ravel(),idx[:-1,1:].ravel(),
             idx[1:,:-1].ravel(),idx[1:,1:].ravel())
    tris=np.concatenate([np.column_stack([a,b,d]),np.column_stack([a,d,c])])
    return nodes,tris


def test_bed_representation_is_explicit_and_survives_backend_copy():
    nodes,tris=mesh(4,5.);bed=np.zeros(len(tris),np.float32)
    topo=tb.build_triangular_surface_topology(nodes,tris,bed_elevation_m=bed)
    assert topo.bed_reconstruction=='constant'
    with pytest.raises(ValueError,match='bed_reconstruction'):
        replace(topo,bed_reconstruction='auto')
    smooth=replace(topo,bed_reconstruction='linear')
    copied=tb.triangular_topology_to_backend(smooth,get_array_backend(BackendConfig(name='numpy')))
    assert copied.bed_reconstruction=='linear'


@pytest.mark.parametrize('backend_name', BACKENDS)
@pytest.mark.parametrize('dx', [5.,2.5])
def test_planar_thacker_cap_period_and_volume(dx,backend_name,request):
    nodes,tris=mesh(round(300/dx),dx);nodes-=150.
    cent=nodes[tris].mean(axis=1)
    k=1e-4;excursion=25.;omega=np.sqrt(2*G*k);period=2*np.pi/omega
    bed=(k*(cent*cent).sum(axis=1)).astype(np.float32)
    topo=replace(tb.build_triangular_surface_topology(nodes,tris,
        bed_elevation_m=bed,manning_n=0.,boundary_mode='closed'),spatial_order=2,bed_reconstruction='linear')
    area=np.asarray(topo.cell_area_m2,dtype=float)
    backend=get_array_backend(BackendConfig(name=backend_name));xp=backend.xp
    if backend_name!='numpy':topo=tb.triangular_topology_to_backend(topo,backend)
    host=(lambda v:xp.asnumpy(v)) if backend_name=='cupy' else np.asarray
    h0=np.maximum(1.-k*((cent-[excursion,0.])**2).sum(axis=1),0.)
    dtype=np.float64 if backend_name=='numpy' else np.float32
    h=xp.array(h0.astype(dtype));state=tb.TriangularSurfaceState(h,h*0,h*float(excursion*omega))
    initial=host(h).astype(float)@area
    t=0.;next_sample=period/40;orbit=[];max_l1=0.;max_mass=0.;steps=0
    for target in np.linspace(period/4,2*period,8):
        while t<target-1e-10:
            dt=min(.9*tb.stable_triangular_timestep_s(topo,state,cfl=.45),
                   target-t,next_sample-t if next_sample>t+1e-10 else target-t)
            state,_=tb.step_triangular_surface(state,topo,tb.TriangularSurfaceForcing(),timestep_s=dt)
            t+=dt;steps+=1
            if t>=next_sample-1e-9:
                hh=host(state.h_m).astype(float);cm=((hh*area)@cent)/(hh@area)
                orbit.append([t,*cm]);next_sample+=period/40
        hh,hu,hv=(host(v).astype(float) for v in (state.h_m,state.hu_m2ps,state.hv_m2ps))
        assert all(np.isfinite(v).all() for v in (hh,hu,hv)) and hh.min()>=0
        center=excursion*np.array([np.cos(omega*t),np.sin(omega*t)])
        he=np.maximum(1.-k*((cent-center)**2).sum(axis=1),0.)
        max_l1=max(max_l1,float(abs(hh-he)@area/(he@area)))
        max_mass=max(max_mass,float(abs(hh@area-initial)/initial))
    orbit=np.array(orbit);phase=np.unwrap(np.arctan2(orbit[:,2],orbit[:,1]))
    omega_fit=np.polyfit(orbit[:,0],phase,1)[0];error=float(abs(omega/omega_fit-1))
    request.node.user_properties.extend([('period_relative_error',error),
        ('max_relative_L1_depth',max_l1),('max_mass_relative',max_mass),('steps',steps)])
    assert error<=.01,error
    baseline_l1={5.:.114984017,2.5:.058326644}[dx]
    assert max_l1<=1.05*baseline_l1,max_l1
    assert max_mass<=1e-6,max_mass


@pytest.mark.parametrize('backend_name', BACKENDS)
def test_reconstructed_bed_lake_with_mask_porosity_and_barrier(backend_name):
    nodes,tris=mesh(12,5.);cent=nodes[tris].mean(axis=1);n=len(tris)
    bed=(.02*cent[:,0]+.15*np.sin(cent[:,1]/7)).astype(np.float32)
    bed[cent[:,0]>50]=3.
    active=np.ones(n,np.float32);active[(cent[:,0]>25)&(cent[:,0]<35)&(cent[:,1]<25)]=0
    storage=np.where(cent[:,1]>30,.4,.8).astype(np.float32)
    topo=tb.build_triangular_surface_topology(nodes,tris,bed_elevation_m=bed,manning_n=.03,
        active_mask=active,storage_porosity=storage,derive_edge_open_fraction_from_storage=True,boundary_mode='closed')
    crest=np.full(len(topo.edge_left_cell),-1e3,np.float32);crest[::13]=3.
    topo=replace(topo,spatial_order=2,edge_barrier_crest_m=crest,bed_reconstruction='linear')
    backend=get_array_backend(BackendConfig(name=backend_name));xp=backend.xp
    topo=tb.triangular_topology_to_backend(topo,backend)
    host=(lambda v:xp.asnumpy(v)) if backend_name=='cupy' else np.asarray
    h=np.where(active>0,np.maximum(2.-bed,0),0).astype(np.float32)
    state=tb.TriangularSurfaceState(xp.array(h),xp.array(h*0),xp.array(h*0))
    for _ in range(300):
        state,_=tb.step_triangular_surface(state,topo,tb.TriangularSurfaceForcing(),timestep_s=.05)
    hh,hu,hv=(host(v) for v in (state.h_m,state.hu_m2ps,state.hv_m2ps))
    assert abs(hh-h).max()<1e-6
    assert max(abs(hu).max(),abs(hv).max())<1e-5
    assert np.all(hh[(active==0)|(h==0)]==0)
