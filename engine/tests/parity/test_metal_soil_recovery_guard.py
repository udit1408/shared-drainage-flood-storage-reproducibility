"""CPU-only: switches and CUDA's MLX stand-in never enter native Metal."""
import types
import numpy as np
import pytest
from floodastra.physics.soil_infiltration import InfiltrationParams
from floodastra.physics.soil_storage import StorageDrivenInfiltration
from floodastra.kernels import metal_soil_recovery as native

@pytest.mark.parametrize('condition',['shim','disabled','reference','float64','empty'])
def test_native_recovery_fallback_guards(monkeypatch,condition):
    xp=types.ModuleType('mlx.core');xp.__getattr__=lambda name:getattr(np,name)
    xp.__floodastra_cupy_shim__=condition=='shim'
    monkeypatch.setenv('FLOODASTRA_METAL_SOIL_RECOVERY','0' if condition=='disabled' else '1')
    monkeypatch.setattr(native,'apply_metal',lambda *a,**k:(_ for _ in ()).throw(AssertionError('native path selected')))
    n=0 if condition=='empty' else 3;dtype=np.float64 if condition=='float64' else np.float32
    p=InfiltrationParams(8.e-6,2.e-6,4/3600.,.1,.8)
    soil=StorageDrivenInfiltration(p,np.ones(n,dtype=dtype),xp,.04,1.e-6,fused=False)
    # Isolate recovery dispatch from the ingress operator's real-MLX API.
    monkeypatch.setattr(soil._soil,'apply',lambda h,u,v,*a,**k:(h,u,v,np.array(0.,dtype=dtype)))
    if condition!='reference':soil.fused=None
    h=np.zeros(n,dtype=dtype);result=soil.apply(h,h.copy(),h.copy(),5.)
    assert all(np.isfinite(v).all() for v in result)
    assert soil.retained_m.dtype==dtype


def test_native_recovery_is_opt_in(monkeypatch):
    monkeypatch.delenv('FLOODASTRA_METAL_SOIL_RECOVERY',raising=False)
    assert not native.enabled()
