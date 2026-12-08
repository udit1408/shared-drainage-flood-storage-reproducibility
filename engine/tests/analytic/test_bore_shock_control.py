"""Regression of strong wet-bed bore corrugation, discovered during R1.8 review.

These bounds are pinned after that diagnosis, not claimed as preregistered
validation. The frictionless case also has the exact Stoker solution. Endwalls
cannot reach the wave system before the final time.
"""
from dataclasses import replace
import numpy as np
import pytest
from floodastra.core.triangular_backend import (
    TriangularSurfaceState, TriangularSurfaceForcing, build_triangular_surface_topology,
    stable_triangular_timestep_s, step_triangular_surface, triangular_topology_to_backend, _advance_triangular_swe,
)
from test_conveyance_r18 import _grid
from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig

BACKENDS = ['numpy']
try:
    import cupy
    BACKENDS.append('cupy')
except ImportError:
    pass
try:
    import mlx.core as mx
    if not getattr(mx, '__floodastra_cupy_shim__', False):
        BACKENDS.append('mlx')
except ImportError:
    pass

G = 9.80665


def stoker(x, t, left_depth=10.):
    lo, hi = .5, left_depth
    for _ in range(80):
        hm = (lo+hi)/2
        if 2*(np.sqrt(G*left_depth)-np.sqrt(G*hm)) > (hm-.5)*np.sqrt(.5*G*(1/hm+2)):
            lo = hm
        else:
            hi = hm
    hs = (lo+hi)/2; us = 2*(np.sqrt(G*left_depth)-np.sqrt(G*hs))
    speed = hs*us/(hs-.5); xi = (x-1000)/t; cl = np.sqrt(G*left_depth)
    h = np.where(xi < -cl, left_depth, np.where(xi < us-np.sqrt(G*hs),
        (2*cl-xi)**2/(9*G), np.where(xi < speed, hs, .5)))
    u = np.where(xi < -cl, 0., np.where(xi < us-np.sqrt(G*hs),
        2*(cl+xi)/3, np.where(xi < speed, us, 0.)))
    return h, u, hs


@pytest.mark.parametrize('backend_name', BACKENDS)
@pytest.mark.parametrize('order,left_depth,manning,bed_reconstruction', [
    (2, 10., 0., 'constant'), (2, 10., .015, 'constant'),
    (1, 10., 0., 'constant'), (2, 6., 0., 'constant'),
    (2, 10., 0., 'linear'), (2, 6., 0., 'linear')],
    ids=['strong-inviscid', 'strong-lowroughness', 'firstorder-compensated-strong',
         'moderate-inviscid', 'linear-bed-strong', 'linear-bed-moderate'])
def test_strong_bore_has_bounded_front_and_decaying_transverse_noise(order, left_depth, manning, bed_reconstruction, backend_name, request):
    nodes, tris, _ = _grid(np.ones((24, 600), bool), 5.)
    cent = nodes[tris].mean(axis=1)
    topo = replace(build_triangular_surface_topology(nodes, tris,
        bed_elevation_m=np.zeros(len(tris)), manning_n=manning, boundary_mode='closed'),
        spatial_order=order, bed_reconstruction=bed_reconstruction)
    area = np.asarray(topo.cell_area_m2, dtype=float)
    backend = get_array_backend(BackendConfig(name=backend_name)); xp = backend.xp
    if backend_name != 'numpy':
        topo = triangular_topology_to_backend(topo, backend)
    h0 = np.where(cent[:, 0] < 1000, left_depth, .5)
    if backend_name != 'numpy':
        h0 = h0.astype(np.float32)
    hdev = xp.array(h0)
    state = TriangularSurfaceState(hdev, hdev*0, hdev*0)
    initial = h0.astype(float)@area
    host = (lambda v: xp.asnumpy(v)) if backend_name == 'cupy' else np.asarray
    _, _, hs = stoker(cent[:, 0], 90., left_depth)
    # The strict first-order float32 ledger uses the existing Kahan stage carry.
    # The plain stage drifts ~1.42 ppm on c0ada52 and ~1.44 ppm on this candidate;
    # those failed 1 ppm diagnostics are retained separately, not relabelled PASS.
    compensated = order == 1 and backend_name != 'numpy'
    roundoff = xp.zeros_like(hdev) if compensated else None
    request.node.user_properties.append(('precision_mode', 'compensated-float32' if compensated else str(hdev.dtype)))
    request.node.user_properties.append(('bed_reconstruction', bed_reconstruction))
    t = 0.; noise = []
    for target in (30., 60., 90.):
        while t < target-1e-9:
            dt = min(.9*stable_triangular_timestep_s(topo, state, cfl=.45), target-t)
            if compensated:
                stage = _advance_triangular_swe(state, topo, TriangularSurfaceForcing(), dt, xp,
                                                depth_roundoff_m=roundoff)
                state = TriangularSurfaceState(*stage[:3]); roundoff = stage[6]
            else:
                state, _ = step_triangular_surface(state, topo, TriangularSurfaceForcing(), timestep_s=dt)
            t += dt
        h, hv = host(state.h_m), host(state.hv_m2ps)
        front = cent[h > (hs+.5)/2, 0].max()
        band = (cent[:, 0] < front-60) & (cent[:, 0] > front-300)
        noise.append(float(np.sqrt(np.mean(hv[band]**2))))
    h, hu, hv = (host(v) for v in (state.h_m, state.hu_m2ps, state.hv_m2ps))
    row = np.floor(cent[:, 1]/5).astype(int)
    fronts = [cent[(row == k) & (h > (hs+.5)/2), 0].max() for k in range(24)]
    spread = float(max(fronts)-min(fronts))
    mass = float((h@area-initial)/initial)
    request.node.user_properties.extend([('front_spread_m', spread), ('noise_30_60_90', str(noise)), ('mass_relative', mass)])
    assert all(np.isfinite(v).all() for v in (h, hu, hv)) and h.min() >= 0
    assert abs(mass) < 1e-6
    assert spread <= 5.+1e-8, spread
    assert noise[2] <= noise[1], noise
    if manning == 0 and order == 2:
        he, ue, _ = stoker(cent[:, 0], 90., left_depth)
        assert abs(h-he)@area/(he@area) < .01
        assert abs(hu-he*ue)@area/(abs(he*ue)@area) < .01
