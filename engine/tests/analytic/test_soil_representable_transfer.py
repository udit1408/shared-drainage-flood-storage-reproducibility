"""Actual paired water transfers, including sub-ULP demand and changing availability."""
import numpy as np
from floodastra.physics.soil_infiltration import InfiltrationParams, SoilInfiltration


def soil(n=1, capacity=.1, rate=1.e-7):
    return SoilInfiltration(InfiltrationParams(rate, rate, 0., capacity),
                            np.ones(n, np.float32), np, fused=False, conservative_transfer=True)


def test_sub_ulp_removals_accumulate_without_crediting_nonexistent_transfers():
    op=soil();h=np.array([4.],np.float32);z=np.zeros_like(h);initial=float(h[0]);flux=0.
    for _ in range(10000):
        before=h.copy();h,_,_,v=op.apply(h,z,z,.1)
        actual=float(before[0])-float(h[0]);assert float(v)==actual
        flux+=float(v)
    assert abs(flux-.0001)<float(np.spacing(np.float32(4.)))
    assert abs(initial-float(h[0])-flux)<1.e-14
    assert abs(float(op.cumulative_m[0])-float(op.roundoff_m[0])-flux)<1.e-10


def test_pending_demand_is_not_physical_water_and_clears_on_drying():
    op=soil();h=np.array([4.],np.float32);z=np.zeros_like(h)
    h,_,_,v=op.apply(h,z,z,.1)
    assert v==0 and op.pending_m[0]>0 and op.cumulative_m[0]==0
    # An external drain removes all water. No previously credited soil is lost.
    h,_,_,v=op.apply(z,z,z,.1)
    assert v==0 and h[0]==0 and op.pending_m[0]==0 and op.cumulative_m[0]==0
    # Rewet at a much smaller depth/ULP; every transfer is still paired.
    h=np.array([1.e-8],np.float32)
    hn,_,_,v=op.apply(h,z,z,.1)
    assert hn[0]==0 and float(v)==float(h[0])


def test_room_cap_is_not_exceeded_by_rounding_up_a_surface_debit():
    # A demand just above half a 4m depth ULP must not overfill a tiny bucket.
    cap=float(np.float32(4.)-np.nextafter(np.float32(4.),np.float32(0.)))*.6
    op=soil(capacity=cap,rate=cap);h=np.array([4.],np.float32);z=np.zeros_like(h)
    for _ in range(8):
        before=h.copy();h,_,_,v=op.apply(h,z,z,1.)
        assert float(v)==float(before[0])-float(h[0])
        assert float(op.cumulative_m[0])<=np.float32(cap)
    assert h[0]==4. and op.cumulative_m[0]==0  # below the representable transfer quantum


def test_external_flux_and_soil_each_have_their_own_exact_bookkeeping():
    op=soil(4);h=np.array([4.,.02,1.e-8,0.],np.float32);z=np.zeros_like(h)
    inflow=0.;outflow=0.;infiltration=0.;initial=h.astype(float).sum()
    for k in range(1000):
        before=h.astype(float).sum()
        h=np.where(k%17==0, np.zeros_like(h), h).astype(np.float32)
        outflow+=before-h.astype(float).sum()
        before=h.astype(float).sum();h=h+np.float32(1.e-5)
        inflow+=h.astype(float).sum()-before
        before=h.astype(float).sum();h,_,_,v=op.apply(h,z,z,.1)
        assert abs(before-h.astype(float).sum()-float(v))<1.e-12
        infiltration+=float(v)
    assert abs(h.astype(float).sum()-initial-inflow+outflow+infiltration)<1.e-9


def test_long_sub_ulp_demand_stays_bounded_including_negative_pending():
    op=soil();h=np.array([4.],np.float32);z=np.zeros_like(h);flux=0.;negative=False
    ulp=float(np.float32(4.)-np.nextafter(np.float32(4.),np.float32(0.)))
    for _ in range(100000):
        h,_,_,v=op.apply(h,z,z,.1);flux+=float(v)
        pending=float(op.pending_m[0]);negative |= pending<0
        assert abs(pending)<=ulp
    assert negative
    assert abs(flux-.001)<ulp
