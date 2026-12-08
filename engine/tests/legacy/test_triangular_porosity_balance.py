"""Hydrostatic pressure balance with spatially varying subgrid openings."""
from dataclasses import replace
import numpy as np
import pytest
from floodastra.core import triangular_backend as tb


def mesh():
    return np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]), np.array([[0,1,2],[0,2,3]])


@pytest.mark.parametrize('bed', [[0.,0.], [0.,.2], [0.,2.], [2.,0.]])
@pytest.mark.parametrize('opening', [0.,.15,.65])
def test_partially_blocked_lake_remains_at_rest(bed, opening):
    top=tb.build_triangular_surface_topology(*mesh(), np.array(bed),
        storage_porosity=np.array([.4,1.]), manning_n=0., boundary_mode='closed')
    edge_fraction=np.ones(top.edge_count)
    edge_fraction[top.edge_right_cell>=0]=opening
    top=replace(top, edge_open_fraction=edge_fraction)
    h=np.maximum(1.-np.array(bed),0.)
    state=tb.TriangularSurfaceState(h.copy(),np.zeros(2),np.zeros(2))
    for _ in range(50):
        result=tb._advance_triangular_swe(state,top,tb.TriangularSurfaceForcing(),.002,np)
        state=tb.TriangularSurfaceState(*result[:3])
    np.testing.assert_allclose(state.h_m,h,atol=1e-7,rtol=0)
    np.testing.assert_allclose(state.hu_m2ps,0.,atol=1e-7,rtol=0)
    np.testing.assert_allclose(state.hv_m2ps,0.,atol=1e-7,rtol=0)


def test_derived_openings_lake_on_gpu():
    mx=pytest.importorskip('mlx.core')
    host=tb.build_triangular_surface_topology(*mesh(),np.array([0.,.2]),
        storage_porosity=np.array([.4,1.]),derive_edge_open_fraction_from_storage=True,
        manning_n=0.,boundary_mode='closed')
    top=tb.triangular_topology_to_backend(host,mx)
    state=tb.TriangularSurfaceState(mx.array([1.,.8]),mx.zeros(2),mx.zeros(2))
    for _ in range(50):
        result=tb._advance_triangular_swe(state,top,tb.TriangularSurfaceForcing(),.002,mx)
        state=tb.TriangularSurfaceState(*result[:3])
        mx.eval(state.h_m,state.hu_m2ps,state.hv_m2ps)
    np.testing.assert_allclose(np.asarray(state.h_m),[1.,.8],atol=2e-6,rtol=0)
    np.testing.assert_allclose(np.asarray(state.hu_m2ps),0.,atol=2e-6,rtol=0)
    np.testing.assert_allclose(np.asarray(state.hv_m2ps),0.,atol=2e-6,rtol=0)


def test_unit_openings_match_unobstructed_operator():
    top=tb.build_triangular_surface_topology(*mesh(),np.array([0.,.2]),manning_n=.03,boundary_mode='closed')
    state=tb.TriangularSurfaceState(np.array([.8,.4]),np.array([.2,-.1]),np.array([.1,.05]))
    a=tb._advance_triangular_swe(state,top,tb.TriangularSurfaceForcing(),.002,np)
    b=tb._advance_triangular_swe(state,replace(top,edge_open_fraction=np.ones(top.edge_count)),tb.TriangularSurfaceForcing(),.002,np)
    for left,right in zip(a,b):
        np.testing.assert_allclose(left,right,atol=1e-8,rtol=0)
