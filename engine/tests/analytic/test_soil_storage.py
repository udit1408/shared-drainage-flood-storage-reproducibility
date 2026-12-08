"""Tiny physics fixtures before any long run of the new optional soil law."""
import math
import numpy as np
import pytest

from floodastra.physics.soil_infiltration import InfiltrationParams,SoilInfiltration
from floodastra.physics.soil_storage import StorageDrivenInfiltration


def parameters(initial=.5):
    return InfiltrationParams(8.e-6,2.e-6,4./3600.,.02,initial)


def test_closed_boundary_preserves_old_physical_path_bitwise():
    area=np.array([1.,2.,3.],dtype=np.float32)
    params=InfiltrationParams(np.array([8.e-6,4.e-6,0.]),np.array([2.e-6,1.e-6,0.]),
                             4./3600.,np.array([.02,.01,0.]),.4)
    old=SoilInfiltration(params,area,np,fused=False)
    new=StorageDrivenInfiltration(params,area,np,np.array([.005,.004,0.]),0.,fused=False)
    left=[np.array([.03,.02,.01],dtype=np.float32),np.ones(3,dtype=np.float32),np.ones(3,dtype=np.float32)]
    right=[v.copy() for v in left]
    for _ in range(100):
        a=old.apply(*left,5.);b=new.apply(*right,5.)
        for u,v in zip(a,b):np.testing.assert_array_equal(u,v)
        left=list(a[:3]);right=list(b[:3])
    np.testing.assert_array_equal(old.cumulative_m,new.retained_m)
    assert float(new.deep_percolation_m3)==0.


def test_drainage_matches_exact_linear_drawdown_without_surface_water():
    area=np.array([2.])
    p=InfiltrationParams(8.e-6,2.e-6,4./3600.,.1,.8)
    soil=StorageDrivenInfiltration(p,area,np,.04,1.e-6,fused=False)
    empty=np.zeros(1)
    soil.apply(empty,empty,empty,3600.)
    expected=(.08-.04)*(-math.expm1(-1.e-6*3600./(.1-.04)))
    assert float(soil.deep_percolation_m3)==pytest.approx(expected*2,abs=1.e-15)
    assert float(soil.retained_m[0])==pytest.approx(.08-expected,abs=1.e-15)
    assert abs(soil.balance()['soil_balance_residual_m3'])<1.e-14


def test_soil_does_not_drain_below_field_capacity():
    soil=StorageDrivenInfiltration(parameters(.2),np.ones(1),np,.01,1.e-4,fused=False)
    empty=np.zeros(1)
    for _ in range(10):soil.apply(empty,empty,empty,3600.)
    assert float(soil.retained_m[0])==.004
    assert float(soil.deep_percolation_m3)==0.


def test_saturation_recovery_and_combined_mass_with_separate_flux_ledgers():
    area=np.ones(1)
    soil=StorageDrivenInfiltration(parameters(1.),area,np,.005,1.e-5,fused=False)
    h=np.array([.1]);u=np.zeros(1);v=u.copy();total=.12
    result=soil.apply(h,u,v,10.)
    assert result[0][0]==h[0]  # initially full: no room during first ingress operation
    assert soil.retained_m[0]<.02
    h,u,v=result[:3];last_i=0.;last_d=0.
    for _ in range(200):
        h,u,v,loss=soil.apply(h,u,v,2.)
        assert float(soil.cumulative_infiltration_m3)>=last_i
        assert float(soil.deep_percolation_m3)>=last_d
        last_i=float(soil.cumulative_infiltration_m3);last_d=float(soil.deep_percolation_m3)
        assert float(h[0]+soil.retained_m[0]+soil.deep_percolation_m3)==pytest.approx(total,abs=2.e-13)
    assert last_i>0.
    assert abs(soil.balance()['soil_balance_residual_m3'])<2.e-13


def test_water_limited_and_impervious_cells_keep_nonnegative_surface_and_momentum():
    p=InfiltrationParams(np.array([8.e-6,0.]),np.array([2.e-6,0.]),4./3600.,np.array([.02,0.]),0.)
    soil=StorageDrivenInfiltration(p,np.ones(2,dtype=np.float32),np,np.array([.005,0.]),
                                  np.array([1.e-6,0.]),fused=False)
    h=np.array([1.e-8,.1],np.float32);u=np.array([.01,.02],np.float32);v=u.copy()
    hn,un,vn,_=soil.apply(h,u,v,10.)
    assert hn[0]==0 and un[0]==0 and vn[0]==0
    assert hn[1]==h[1] and un[1]==u[1] and vn[1]==v[1]
    assert hn.dtype==np.float32 and soil.retained_m.dtype==np.float32


def test_split_soil_law_converges_with_timestep_refinement():
    def run(dt):
        soil=StorageDrivenInfiltration(parameters(.6),np.ones(1),np,.005,1.e-5,fused=False)
        h=np.array([.1]);u=np.zeros(1);v=u.copy()
        for _ in range(round(600/dt)):h,u,v,_=soil.apply(h,u,v,dt)
        return h[0]
    reference=run(.625)
    errors=[abs(run(dt)-reference) for dt in (10.,5.,2.5)]
    assert errors[2]<errors[1]<errors[0]
    assert errors[0]<1.e-4


@pytest.mark.parametrize(('threshold','rate'),[(.03,1.e-6),(-.1,0.),(.005,-1.e-5),(.005,np.nan)])
def test_invalid_drainage_fields_rejected(threshold,rate):
    with pytest.raises(ValueError):
        StorageDrivenInfiltration(parameters(),np.ones(1),np,threshold,rate)


@pytest.mark.parametrize('dt',[2.,np.float64(2.)])
def test_draining_scalar_parameters_never_promote_float32_state(dt):
    soil=StorageDrivenInfiltration(parameters(.6),np.ones(3,dtype=np.float32),np,.005,1.e-6)
    state=[np.full(3,x,dtype=np.float32) for x in (.1,.01,.005)]
    for _ in range(20):
        state=list(soil.apply(*state,dt)[:3])
        assert all(a.dtype==np.float32 for a in (*state,*soil._soil.state_arrays()))


def test_small_flux_ledgers_use_compensated_float32_accumulation():
    soil=StorageDrivenInfiltration(parameters(.6),np.ones(1,dtype=np.float32),np,.005,1.e-6)
    increment=np.float32(.000127)
    for _ in range(20000):
        soil._add_flux('cumulative_infiltration_m3',increment)
        soil._add_flux('deep_percolation_m3',increment/np.float32(3.))
    assert float(soil.cumulative_infiltration_m3)==pytest.approx(float(increment)*20000,rel=1.e-7)
    assert float(soil.deep_percolation_m3)==pytest.approx(float(increment/np.float32(3.))*20000,rel=1.e-7)


def test_drainage_between_pulses_frees_room_without_claiming_dry_soil_capacity():
    # Wet WP-referenced soil can drain yet remain near its saturated Horton rate.
    p=InfiltrationParams(8.e-6,2.e-6,4/3600.,.1,1.)
    soil=StorageDrivenInfiltration(p,np.ones(1),np,.05,1.e-4,fused=False)
    empty=np.zeros(1)
    for _ in range(20):soil.apply(empty,empty,empty,200.)
    assert soil.retained_m[0]<.051
    capacity=soil._soil._fc+soil._soil._dfc*np.exp(-soil._soil._k*soil._soil.equivalent_time_s[0])
    assert capacity==pytest.approx(2.e-6,rel=1.e-8)
    h=np.array([.01]);hnew,_,_,ingress=soil.apply(h,empty,empty,100.)
    assert ingress>0 and hnew[0]<h[0]
    assert soil.deep_percolation_m3>0
    assert abs(soil.balance()['soil_balance_residual_m3'])<1.e-13
