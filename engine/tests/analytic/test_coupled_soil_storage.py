"""Combined solver/soil/deep ledger, including compensated LTS ingress."""
import numpy as np
import pytest
from floodastra.core.triangular_backend import build_triangular_surface_topology,TriangularSurfaceState
from floodastra.coupling.channel_surface import CoupledChannelSurface,BankCoupling
from floodastra.forcing import SurfaceForcingBuilder,TimeSeries
from floodastra.physics import network1d as n1
from floodastra.physics.soil_infiltration import InfiltrationParams
from floodastra.physics.soil_storage import SoilStorageOptions


def fixture(lts,draining):
    xy=np.array([[0.,0.],[20.,0.],[20.,20.],[0.,20.]])
    tri=np.array([[0,1,2],[0,2,3]])
    topo=build_triangular_surface_topology(xy,tri,np.zeros(2),boundary_mode='closed',
                                         storage_porosity=np.array([.4,.8]),derive_edge_open_fraction_from_storage=True)
    area=topo.cell_area_m2*topo.storage_porosity
    forcing=SurfaceForcingBuilder(topo,xy[tri].mean(1),rainfall_mps=TimeSeries.constant(5.e-6))
    network=n1.chain_network([n1.SectionTable.trapezoid(2.,1.,invert_m=0.,height_m=2.) for _ in range(2)],spacing_m=20.,manning_n=.03)
    arr=n1.to_arrays(network,np)
    bank=BankCoupling(np.array([0,1]),np.array([0,1]),np.array([100.,100.]),np.array([1.,1.]))
    params=InfiltrationParams(8.e-5,2.e-5,4/3600,.01,1.)
    options=SoilStorageOptions(.002,1.e-4 if draining else 0.)
    system=CoupledChannelSurface(topo,area,forcing,arr,bank,np,infiltration=params,
                                 soil_storage_options=options,lts_levels=2 if lts else 1)
    state=TriangularSurfaceState(np.full(2,.02,np.float32),np.zeros(2,np.float32),np.zeros(2,np.float32))
    net=n1.NetworkState(n1.volume_from_level(arr,np.full(2,.01,np.float32)),np.zeros(1,np.float32))
    return system,state,net,area


@pytest.mark.parametrize('lts',[False,True])
def test_surface_soil_and_deep_water_balance_closes_without_returning_drainage(lts):
    system,state,net,area=fixture(lts,True)
    initial_surface=float(np.dot(state.h_m.astype(np.float64),area))
    initial_net=float(net.volume_m3.astype(np.float64).sum())
    for j in range(150):state,net=system.step(state,net,j*.2,.2)
    ledger=system.ledger
    assert ledger['deep_percolation_m3']>0 and ledger['infiltration_m3']>0
    surface_volume=float(np.dot(state.h_m.astype(np.float64),area))
    network_volume=float(net.volume_m3.astype(np.float64).sum())
    # Infiltration is an internal transfer; drainage is a separate subsurface outflux.
    final=surface_volume+network_volume+ledger['soil_retained_m3']+ledger['deep_percolation_m3']
    expected=initial_surface+initial_net+ledger['soil_initial_retained_m3']+ledger['sources_m3']
    expected+=ledger['network_inflow_m3']+ledger['network_boundary_in_m3']+ledger['surface_boundary_net_m3']
    assert final==pytest.approx(expected,rel=2.e-6,abs=2.e-5)
    assert surface_volume==pytest.approx(initial_surface+ledger['sources_m3']-ledger['infiltration_m3'],rel=2.e-6,abs=2.e-5)
    assert abs(ledger['soil_balance_residual_m3'])<2.e-6


def test_saturated_closed_soil_does_not_lose_surface_water():
    system,state,net,area=fixture(False,False)
    initial=float(np.dot(state.h_m.astype(np.float64),area))
    for j in range(20):state,net=system.step(state,net,j*.2,.2)
    assert system.ledger['infiltration_m3']==0.
    assert system.ledger['deep_percolation_m3']==0.
    assert float(np.dot(state.h_m.astype(np.float64),area))==pytest.approx(initial+system.ledger['sources_m3'],rel=2.e-6)
