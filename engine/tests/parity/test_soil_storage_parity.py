"""GPU correctness gate for mapped heterogeneous soils, including impermeable cells."""
import numpy as np
import pytest

from floodastra.physics.soil_infiltration import InfiltrationParams
from floodastra.physics.soil_storage import StorageDrivenInfiltration


def test_cuda_draining_mapped_parameters_match_array_reference():
    cp=pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount()==0:pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    n=769;rng=np.random.default_rng(14391)
    fc=rng.uniform(.3e-6,5.e-6,n);f0=4*fc;k=rng.uniform(2.,8.,n)/3600
    fc[::11]=0.;f0[::11]=0.
    f0[1::17]=fc[1::17];k[1::17]=0.
    capacity=rng.uniform(.02,.12,n);fraction=rng.uniform(0.,1.,n)
    threshold=.4*capacity;rate=.5*fc
    params=InfiltrationParams(f0,fc,k,capacity,fraction)
    area=cp.array(rng.uniform(1.,900.,n).astype(np.float32))
    models=[StorageDrivenInfiltration(params,area,cp,threshold,rate,fused=f) for f in (False,None)]
    initial=[cp.array(a.astype(np.float32)) for a in (rng.uniform(0.,.1,n),rng.uniform(-.01,.01,n),rng.uniform(-.01,.01,n))]
    states=[[a.copy() for a in initial] for _ in models]
    for step in range(300):
        dt=(.5,2.,5.)[step%3]
        for j,m in enumerate(models):
            states[j]=list(m.apply(*states[j],dt)[:3])
            assert all(a.dtype==cp.float32 for a in (*states[j],*m._soil.state_arrays()))
    for a,b in zip(states[0],states[1]):
        np.testing.assert_allclose(cp.asnumpy(a),cp.asnumpy(b),rtol=1.e-5,atol=3.e-7)
    np.testing.assert_allclose(cp.asnumpy(models[0].retained_m),cp.asnumpy(models[1].retained_m),rtol=2.e-6,atol=3.e-8)
    np.testing.assert_allclose(cp.asnumpy(models[0]._soil.equivalent_time_s),cp.asnumpy(models[1]._soil.equivalent_time_s),rtol=2.e-6,atol=2.e-3)
    for m in models:
        balance=m.balance()
        # Float32 end reduction and ledgers; no tolerance on city validation changes.
        scale=max(balance['initial_retained_m3']+balance['cumulative_infiltration_m3'],1.)
        assert abs(balance['soil_balance_residual_m3'])/scale<2.e-6


def test_cuda_closed_wrapper_preserves_original_outputs_bitwise():
    cp=pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount()==0:pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:pytest.skip('CUDA unavailable')
    from floodastra.physics.soil_infiltration import SoilInfiltration
    n=269;area=cp.ones(n,cp.float32)
    p=InfiltrationParams(np.linspace(4.e-6,8.e-6,n),np.linspace(1.e-6,2.e-6,n),4/3600.,.02,.4)
    old=SoilInfiltration(p,area,cp)
    new=StorageDrivenInfiltration(p,area,cp,.005,0.)
    states=[[cp.full(n,v,dtype=cp.float32) for v in (.03,.01,.005)] for _ in range(2)]
    for _ in range(100):
        left=old.apply(*states[0],np.float64(2.));right=new.apply(*states[1],np.float64(2.))
        for a,b in zip(left,right):np.testing.assert_array_equal(cp.asnumpy(a),cp.asnumpy(b))
        states=[list(left[:3]),list(right[:3])]
