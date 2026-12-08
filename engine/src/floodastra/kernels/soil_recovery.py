"""Fused CUDA twin of the optional storage-driven soil recovery array path.

This only combines existing per-cell arithmetic; it does not change the soil law.
No atomics: deep-drainage volume uses CuPy's deterministic reduction separately.
"""
from functools import lru_cache


@lru_cache(maxsize=1)
def _cuda_kernel():
    import cupy as cp
    return cp.ElementwiseKernel(
        'float32 before, float32 old_carry, float32 threshold, float32 coefficient, '
        'float32 fc, float32 dfc, float32 kk, float32 dd, float32 area, float32 dt',
        'float32 retained, float32 carry, float32 capacity_time, float32 volume',
        r'''
        const float drained = fmaxf(before-threshold,0.f)*(-expm1f(-coefficient*dt));
        const float corrected = -drained-old_carry;
        const float updated = before+corrected;
        const float floor = fminf(before,threshold);
        retained = fmaxf(updated,floor);
        carry = updated >= floor ? (updated-before)-corrected : 0.f;
        float tt = 0.f;
        if (fc+dfc > 0.f) {
            tt = fmaxf(retained/fmaxf(fc+dfc,1.e-30f),0.f);
            if (fc > 0.f) tt=fmaxf(tt,(retained-dd)/fmaxf(fc,1.e-30f));
            for (int j=0; j<8; ++j) {
                const float decay=expf(-kk*tt);
                const float integral=fc*tt+dd*(-expm1f(-kk*tt));
                const float derivative=fmaxf(fc+dfc*decay,1.e-30f);
                tt=fmaxf(tt+(retained-integral)/derivative,0.f);
            }
        }
        capacity_time=tt;
        volume=drained*area;
        ''', 'floodastra_storage_soil_recovery', options=('--fmad=false',))


def apply_cuda(before, old_carry, threshold, coefficient, params, area, dt):
    """Return retained water, roundoff, capacity time and per-cell drained volume."""
    import numpy as np
    return _cuda_kernel()(before,old_carry,threshold,coefficient,*params,area,np.float32(dt))
