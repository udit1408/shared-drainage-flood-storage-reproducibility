"""Explicit soil storage and optional, threshold-limited deep drainage.

The zero-drainage reference delegates unchanged to SoilInfiltration. With drainage
enabled, retained storage drives Horton recovery; this is a NEW, named physical
option, not an arithmetic optimisation of the old cumulative-infiltration law.

Depths/rates use the same effective storage-area convention as SoilInfiltration.
Case builders must convert pervious-soil depths to that area exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from floodastra.physics.soil_infiltration import InfiltrationParams, SoilInfiltration


@dataclass(frozen=True)
class SoilStorageOptions:
    """Optional soil lower-boundary configuration, over the solver storage area."""
    field_capacity_m: Any
    drainage_rate_mps: Any = 0.0


@dataclass
class StorageDrivenInfiltration:
    """Storage-driven Horton, preserving separate retained water and flux totals.

    Drainage follows dS/dt = -Kd * (S-Sfc)+ / (C-Sfc), integrated exactly after
    infiltration. Kd=0 declares a closed lower boundary. Water below Sfc never
    drains. Soil/groundwater maps, not this operator, determine that boundary.
    Groundwater head feedback and evapotranspiration are outside this option.
    """

    params: InfiltrationParams
    storage_area_m2: Any
    xp: Any
    field_capacity_m: Any
    drainage_rate_mps: Any = 0.0
    fused: bool | None = None

    def __post_init__(self):
        n=int(self.storage_area_m2.shape[0])
        shape=(n,)
        arrays=[np.broadcast_to(np.asarray(v,dtype=np.float64),shape) for v in (
            self.params.f_0_mps,self.params.f_c_mps,self.params.decay_per_s,
            self.params.s_max_m,self.params.initial_storage_fraction,
            self.field_capacity_m,self.drainage_rate_mps)]
        f0,fc,k,capacity,fraction,threshold,rate=arrays
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError('Soil-water parameters must be finite; no silent missing-soil fill.')
        if np.any((threshold<0)|(threshold>capacity)) or np.any(rate<0):
            raise ValueError('Need 0 <= field_capacity_m <= capacity and drainage_rate_mps >= 0.')
        if np.any((fc==0)&(f0>0)&(capacity>=(f0-fc)/np.maximum(k,1.e-30))):
            raise ValueError('Zero-final-capacity Horton storage must remain below its finite asymptote.')
        self._soil=SoilInfiltration(self.params,self.storage_area_m2,self.xp,fused=self.fused)
        xp=self.xp;dtype=self.storage_area_m2.dtype
        self._threshold=xp.array(threshold).astype(dtype)
        self._recovery_params=tuple(xp.array(a).astype(dtype) for a in
                                    (fc,f0-fc,k,np.divide(f0-fc,k,out=np.zeros_like(k),where=k>0)))
        self._tiny=xp.array(1.e-30,dtype=dtype)
        self._positive_fc=xp.array(fc>0)
        self._positive_f0=xp.array(f0>0)
        width=capacity-threshold
        # Coefficients are static: no rate/width division in the step loop.
        coefficient=np.divide(rate,width,out=np.zeros_like(rate),where=width>0)
        self._drain_coefficient=xp.array(coefficient).astype(dtype)
        self._has_drainage=bool(np.any(coefficient>0))
        self.cumulative_infiltration_m3=xp.array(0.,dtype=dtype)
        self.deep_percolation_m3=xp.array(0.,dtype=dtype)
        self._flux_roundoff={name:xp.array(0.,dtype=dtype) for name in
                             ('cumulative_infiltration_m3','deep_percolation_m3')}
        actual_initial=np.asarray(self.retained_m.get() if hasattr(self.retained_m,'get') else self.retained_m,
                                  dtype=np.float64)
        self._initial_volume_m3=float(np.dot(actual_initial,np.asarray(
            self.storage_area_m2.get() if hasattr(self.storage_area_m2,'get') else self.storage_area_m2,
            dtype=np.float64)))

    @property
    def retained_m(self):
        """Current soil water above the declared reference, not cumulative infiltration."""
        return self._soil.cumulative_m

    def _capacity_time(self, retained):
        """Inverse Horton integral for the NEW storage-driven capacity state.

        Starting below the concave integral's inverse keeps Newton steps bounded.
        The inverse is only used in the drainage option; the reference stays exact.
        """
        xp=self.xp;soil=self._soil
        fc,dfc,k,d=self._recovery_params
        tiny=self._tiny
        time=xp.where(self._positive_f0,xp.maximum(retained/xp.maximum(fc+dfc,tiny),0.),0.)
        time=xp.maximum(time,xp.where(self._positive_fc,(retained-d)/xp.maximum(fc,tiny),0.))
        for _ in range(8):
            decay=xp.exp(-k*time)
            integral=fc*time+d*(-xp.expm1(-k*time))
            derivative=xp.maximum(fc+dfc*decay,tiny)
            time=xp.maximum(time+(retained-integral)/derivative,0.)
        return xp.where(self._positive_f0,time,0.).astype(retained.dtype)

    def _add_flux(self,name,value):
        total=getattr(self,name)
        corrected=value-self._flux_roundoff[name]
        updated=total+corrected
        self._flux_roundoff[name]=(updated-total)-corrected
        setattr(self,name,updated)

    def apply(self,h,hu,hv,dt:float,*,min_depth_m:float=1.e-5):
        dt=float(dt)
        if not np.isfinite(dt) or dt<=0:
            raise ValueError('Soil timestep must be finite and positive.')
        self._last_before_ingress=self.retained_m
        h_new,hu_new,hv_new,infiltrated=self._soil.apply(h,hu,hv,dt,min_depth_m=min_depth_m)
        self._last_after_ingress=self.retained_m
        self._add_flux('cumulative_infiltration_m3',infiltrated)
        if not self._has_drainage:
            return h_new,hu_new,hv_new,infiltrated
        xp=self.xp
        before=self._soil.cumulative_m
        if self._soil._fused and xp.__name__=='cupy' and before.dtype==xp.float32:
            from floodastra.kernels.soil_recovery import apply_cuda
            retained,carry,capacity_time,volumes=apply_cuda(
                before,self._soil.roundoff_m,self._threshold,self._drain_coefficient,
                self._recovery_params,self.storage_area_m2,dt)
            self._soil.cumulative_m=retained
            self._soil.roundoff_m=carry
            self._soil.equivalent_time_s=capacity_time
            self._add_flux('deep_percolation_m3',xp.sum(volumes))
            return h_new,hu_new,hv_new,infiltrated
        if self.fused is not False and before.size>0 and xp.__name__=='mlx.core' and before.dtype==xp.float32 and not getattr(xp,'__floodastra_cupy_shim__',False):
            from floodastra.kernels.metal_soil_recovery import enabled,apply_metal
            if enabled():
                retained,carry,capacity_time,volumes=apply_metal(
                    before,self._soil.roundoff_m,self._threshold,self._drain_coefficient,
                    self._recovery_params,self.storage_area_m2,dt)
                self._soil.cumulative_m=retained
                self._soil.roundoff_m=carry
                self._soil.equivalent_time_s=capacity_time
                self._add_flux('deep_percolation_m3',xp.sum(volumes))
                return h_new,hu_new,hv_new,infiltrated
        excess=xp.maximum(before-self._threshold,0.)
        drained=excess*(-xp.expm1(-self._drain_coefficient*dt))
        # Compensated retained-storage update, matching the old soil state's
        # treatment of small increments. Gross infiltration is NEVER decremented.
        corrected=-drained-self._soil.roundoff_m
        updated=before+corrected
        floor=xp.minimum(before,self._threshold)
        carry=(updated-before)-corrected
        self._soil.cumulative_m=xp.maximum(updated,floor)
        self._soil.roundoff_m=xp.where(updated>=floor,carry,0.)
        self._soil.equivalent_time_s=self._capacity_time(self._soil.cumulative_m)
        self._add_flux('deep_percolation_m3',xp.sum(drained*self.storage_area_m2))
        return h_new,hu_new,hv_new,infiltrated

    @property
    def gross_infiltration_depth_m(self):
        """Ingress only, captured BEFORE drainage; used by compensated surface updates."""
        return self._last_after_ingress-self._last_before_ingress

    def state_arrays(self):
        return (*self._soil.state_arrays(),self.cumulative_infiltration_m3,self.deep_percolation_m3,
                *self._flux_roundoff.values())

    def balance(self):
        """Host-side end-of-run receipt; calling this may synchronise a GPU."""
        def scalar(value):
            return float(value.get() if hasattr(value,'get') else np.asarray(value))
        retained_host=np.asarray(self.retained_m.get() if hasattr(self.retained_m,'get') else self.retained_m,
                                 dtype=np.float64)
        area_host=np.asarray(self.storage_area_m2.get() if hasattr(self.storage_area_m2,'get') else self.storage_area_m2,
                             dtype=np.float64)
        retained=float(np.dot(retained_host,area_host))
        incoming=scalar(self.cumulative_infiltration_m3)
        outgoing=scalar(self.deep_percolation_m3)
        return {'initial_retained_m3':self._initial_volume_m3,'retained_m3':retained,
                'cumulative_infiltration_m3':incoming,'deep_percolation_m3':outgoing,
                'soil_balance_residual_m3':self._initial_volume_m3+incoming-outgoing-retained,
                'unrealised_demand_m3':scalar(self._soil.unrealised_demand_m3()),
                'conservative_surface_transfer':self._soil.conservative_transfer,
                'formulation':'storage_horton_v1' if self._has_drainage else 'finite_storage_horton_reference',
                'groundwater_feedback':False}
