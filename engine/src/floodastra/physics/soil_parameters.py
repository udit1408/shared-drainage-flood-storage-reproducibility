"""One explicit theta/soil-area to surface-storage conversion for paper adapters.

Inputs are SI parameters over pervious soil. Outputs use the solver's effective
storage area. This maps supplied values; it does not infer soils, fill missing
maps, choose groundwater boundaries or establish field calibration.
"""
from dataclasses import dataclass
import numpy as np
from floodastra.physics.soil_infiltration import InfiltrationParams


@dataclass(frozen=True)
class PreparedSoil:
    infiltration: InfiltrationParams
    field_capacity_m: np.ndarray
    drainage_rate_mps: np.ndarray
    area_ratio: np.ndarray
    receipt: dict


def prepare_soil(*,theta_s,theta_fc,theta_wp,theta_i,depth_m,ksat_mps,
                 drainage_ksat_mps,decay_per_s,pervious_fraction,storage_porosity,
                 lower_boundary_closed,water_mask,active_mask=None,f0_to_ksat=4.):
    """Scale f0, fc, C, Sfc AND Kd by p/porosity exactly once.

    The lower-boundary mask is required evidence from the case builder. Saturated
    water content, field capacity and wilting point must be ordered; only initial
    moisture outside [WP, saturation] is clipped, with counts in the receipt.
    """
    raw=[theta_s,theta_fc,theta_wp,theta_i,depth_m,ksat_mps,drainage_ksat_mps,
         decay_per_s,pervious_fraction,storage_porosity,f0_to_ksat]
    arrays=np.broadcast_arrays(*[np.asarray(a,dtype=np.float64) for a in raw])
    ts,tfc,twp,ti,L,ks,kd,k,p,phi,ratio=arrays
    if not all(np.isfinite(a).all() for a in arrays):raise ValueError('Missing/non-finite soil parameters; no implicit fill.')
    if np.any((twp<0)|(twp>tfc)|(tfc>ts)|(ts>1)):
        raise ValueError('Need 0 <= theta_wp <= theta_fc <= theta_s <= 1.')
    if np.any((L<=0)|(ks<0)|(kd<0)|(k<0)|(ratio<1)|((ratio>1)&(ks>0)&(k<=0))):
        raise ValueError('Invalid soil depth, rates or Horton decay/ratio.')
    if np.any((p<0)|(p>1)|(phi<=0)|(phi>1)|(p>phi+1.e-12)):
        raise ValueError('Pervious share must lie within the open storage share (p <= porosity).')
    shape=ts.shape
    closed=np.broadcast_to(np.asarray(lower_boundary_closed),shape)
    water=np.broadcast_to(np.asarray(water_mask),shape)
    active=np.ones(shape,dtype=bool) if active_mask is None else np.broadcast_to(np.asarray(active_mask),shape)
    for mask in (closed,water,active):
        if not np.isin(mask,[False,True]).all():raise ValueError('Boundary/water/active masks must be boolean.')
    closed,water,active=closed.astype(bool),water.astype(bool),active.astype(bool)
    factor=np.where(active&~water,p/phi,0.)
    capacity=(ts-twp)*L*factor
    threshold=(tfc-twp)*L*factor
    initial=(np.clip(ti,twp,ts)-twp)*L*factor
    fraction=np.divide(initial,capacity,out=np.zeros_like(capacity),where=capacity>0)
    drainage=np.where(closed,0.,kd)*factor
    return PreparedSoil(InfiltrationParams(ratio*ks*factor,ks*factor,k,capacity,fraction),
                        threshold,drainage,factor,
                        {'storage_reference':'wilting_point','area_basis':'pervious_fraction / storage_porosity',
                         'scaled_once':['f0','fc','capacity','field_capacity','drainage_rate'],
                         'initial_moisture_clipped_below_wp':int((ti<twp).sum()),
                         'initial_moisture_clipped_above_saturation':int((ti>ts).sum()),
                         'closed_cells':int(closed.sum()),'water_or_inactive_cells':int((water|~active).sum()),
                         'calibration_claim':False})
