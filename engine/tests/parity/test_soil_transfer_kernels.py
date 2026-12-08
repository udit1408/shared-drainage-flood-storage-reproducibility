"""Fused paired-transfer kernels conserve and handle rounding-cap edge cases."""
import numpy as np
import pytest
from floodastra.physics.soil_infiltration import InfiltrationParams,SoilInfiltration
from floodastra.outputs.flux_ledger import FluxLedger

BACKENDS=[]
try:
    import mlx.core as mx
    if not getattr(mx,'__floodastra_cupy_shim__',False):BACKENDS.append(('mlx',mx))
except ImportError:pass
try:
    import cupy as cp
    BACKENDS.append(('cupy',cp))
except ImportError:pass


def host(a):return a.get() if hasattr(a,'get') else np.asarray(a)


@pytest.mark.parametrize('name,xp',BACKENDS)
def test_fused_actual_transfer_closes_without_a_water_carry(name,xp):
    h0=np.array([4.,.02,1.e-8,0.,4.,4.],np.float32)
    down=float(np.float32(4.)-np.nextafter(np.float32(4.),np.float32(0.)))
    cap=np.array([.1,.1,.1,.1,down*.6,down*1.1],np.float32)
    p=InfiltrationParams(np.full(6,1.e-7),np.full(6,1.e-7),0.,cap)
    states=[]
    for fused in (False,True):
        op=SoilInfiltration(p,xp.ones(6,dtype=xp.float32),xp,fused=fused)
        h=xp.array(h0);z=xp.zeros_like(h);ledger=FluxLedger(xp,['I']);before=h0.astype(float).sum()
        for _ in range(512):
            h,_,_,v=op.apply(h,z,z,.1);ledger.add('I',v)
            if name=='mlx':xp.eval(h,*op.state_arrays(),*ledger.state_arrays())
        after=host(h).astype(float).sum();flux=float(host(ledger['I']))
        retained=host(op.cumulative_m).astype(float)-host(op.roundoff_m).astype(float)
        assert abs(before-after-flux)<2.e-10
        assert abs(retained.sum()-flux)<2.e-10
        assert float(host(h)[4])==4.  # insufficient room for one representable debit
        assert float(host(op.cumulative_m)[5])<=float(cap[5])
        assert h.dtype==xp.float32 and op.pending_m.dtype==xp.float32
        states.append((host(h),host(op.pending_m),retained))
    for a,b in zip(*states):np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)
