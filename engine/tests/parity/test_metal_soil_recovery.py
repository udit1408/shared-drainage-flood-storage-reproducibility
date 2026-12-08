"""Parity against the existing array operator, including repeated wet/dry transfers."""
import os
import numpy as np
import pytest
mx=pytest.importorskip('mlx.core')
if getattr(mx,'__floodastra_cupy_shim__',False):
    pytest.skip('Native Metal parity requires real MLX; shim routing is checked separately',allow_module_level=True)
from floodastra.physics.soil_infiltration import InfiltrationParams
from floodastra.physics.soil_storage import StorageDrivenInfiltration

@pytest.mark.parametrize('dt',[.001,.024,5.,3600.])
def test_metal_recovery_matches_array_bitwise(monkeypatch,dt):
    rng=np.random.default_rng(187);n=1031
    capacity=rng.uniform(.0001,.1,n).astype('f');fc=rng.uniform(1.e-9,5.e-5,n).astype('f')
    f0=4*fc;k=np.full(n,4/3600.,dtype='f');fraction=rng.uniform(0,1,n).astype('f')
    capacity[:4]=0;f0[:4]=0;fc[:4]=0
    f0[4:8]=fc[4:8] # constant infiltration capacity
    threshold=capacity*.5;rate=fc.copy();rate[8:16]=0
    p=InfiltrationParams(f0,fc,k,capacity,fraction)
    area=mx.array(rng.uniform(.1,1000,n).astype('f'))
    operators=[StorageDrivenInfiltration(p,area,mx,threshold,rate) for _ in range(2)]
    states=[[mx.array(rng.uniform(0,.2,n).astype('f')),mx.ones(n),mx.ones(n)] for _ in range(1)]
    states=[states[0],[v for v in states[0]]]
    for step in range(12):
        outputs=[]
        for j in range(2):
            monkeypatch.setenv('FLOODASTRA_METAL_SOIL_RECOVERY',str(j))
            out=operators[j].apply(*states[j],dt);mx.eval(*out,*operators[j].state_arrays());states[j]=list(out[:3]);outputs.append(out)
        for index,(a,b) in enumerate(zip((*outputs[0],*operators[0].state_arrays()),(*outputs[1],*operators[1].state_arrays()))):
            x,y=np.asarray(a),np.asarray(b)
            assert np.isfinite(y).all()
            if not np.array_equal(x,y):
                ulp=np.max(np.abs(x.view('i4').astype('i8')-y.view('i4').astype('i8')))
                pytest.fail(f'dt={dt} step={step} field={index} maxabs={np.max(np.abs(x-y))} maxULP={ulp}')
    assert operators[1].retained_m.dtype==mx.float32
    print(f'dt={dt}: 12 steps all physical fields, soil state and flux ledgers BITWISE 0 ULP')
