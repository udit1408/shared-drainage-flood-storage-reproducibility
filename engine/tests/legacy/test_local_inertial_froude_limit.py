"""Froude limiting in the local-inertial discharge update.

Context: the Gurugram citywide 107 mm run produced a raw maximum velocity of
3491.9 m/s and a 92.78 m water column on a cell whose own 900 s snapshots never
exceeded 0.132 m - a transient sub-timestep blow-up recorded only in the
running maxima. Velocity there is Q/A with the area floored at 1e-8 m2, so a
film of water can report an unbounded speed. These tests pin the safeguard.
"""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.core.local_inertial import local_inertial_discharge_update as update

GRAVITY = 9.80665


def _velocity(discharge, area):
    return np.abs(discharge) / np.maximum(area, 1.0e-12)


def test_default_is_unchanged_without_froude_cap():
    """Opt-in only: omitting max_froude must reproduce the previous result exactly."""
    q0 = np.array([1.0e-3, 0.1, 1.0])
    area = np.array([1.0e-8, 0.5, 5.0])
    radius = np.array([1.0e-6, 0.05, 0.5])
    slope = np.full(3, 0.01)
    manning = np.full(3, 0.03)

    baseline = update(q0, area, radius, slope, manning, 0.24)
    with_none = update(q0, area, radius, slope, manning, 0.24, max_froude=None, flow_depth_m=np.full(3, 0.1))

    assert np.array_equal(baseline, with_none)


def test_semi_implicit_friction_already_damps_thin_interfaces():
    """The pipe update is NOT the source of the citywide supersonic velocities.

    An earlier hypothesis blamed this function: velocity is Q/A with the area
    floored at 1e-8 m2, so a film ought to blow up. It does not - the |Q| term
    in the semi-implicit friction denominator damps it hard. Measured here:
    ~0.002 m/s on an interface with 1e-5 m depth.

    The citywide 3491.9 m/s maxima come from the SURFACE solver, where
    velocity = sqrt(hu^2+hv^2)/max(h,1e-6) and the reported gate only excludes
    h <= 0.05 m. A gated maximum of 1138 m/s therefore implies cells deeper
    than 5 cm carrying hu ~ 57 m2/s - diverging momentum, not a small-depth
    division artefact. Any fix belongs in the surface momentum update, not
    here. This test pins that conclusion so the wrong module is not patched
    again.
    """
    q0 = np.array([0.5])
    area = np.array([1.0e-6])
    radius = np.array([1.0e-4])
    slope = np.array([0.02])
    manning = np.array([0.03])

    unlimited = update(q0, area, radius, slope, manning, 0.24)
    speed = _velocity(unlimited, area)[0]

    assert speed < 1.0, f"pipe interface unexpectedly fast ({speed:.3f} m/s); revisit the hypothesis"


def test_froude_cap_bounds_velocity_at_critical():
    """With the cap, velocity may not exceed Fr * sqrt(g*h) on any interface."""
    q0 = np.array([0.5, 2.0, 10.0])
    area = np.array([1.0e-6, 1.0e-3, 0.05])
    radius = np.array([1.0e-4, 0.01, 0.1])
    depth = np.array([1.0e-5, 0.01, 0.2])
    slope = np.full(3, 0.02)
    manning = np.full(3, 0.03)

    for froude in (0.8, 1.0, 2.0):
        limited = update(
            q0, area, radius, slope, manning, 0.24,
            max_froude=froude, flow_depth_m=depth,
        )
        speed = _velocity(limited, area)
        critical = froude * np.sqrt(GRAVITY * depth)
        assert np.all(speed <= critical + 1.0e-9), (
            f"Fr={froude}: speed {speed} exceeded critical {critical}"
        )


def test_cap_preserves_sign_and_does_not_touch_subcritical_flow():
    """Limiting must not reverse flow, nor alter already-subcritical interfaces."""
    depth = np.array([0.5, 0.5])
    area = np.array([5.0, 5.0])
    radius = np.array([0.5, 0.5])
    slope = np.array([0.001, -0.001])   # opposite driving directions
    manning = np.full(2, 0.03)
    q0 = np.array([1.0, -1.0])

    unlimited = update(q0, area, radius, slope, manning, 0.24)
    limited = update(q0, area, radius, slope, manning, 0.24, max_froude=1.0, flow_depth_m=depth)

    # These interfaces are far below critical, so the cap is inert.
    assert np.allclose(unlimited, limited)
    assert np.sign(limited[0]) == np.sign(unlimited[0])
    assert np.sign(limited[1]) == np.sign(unlimited[1])


def test_dry_interface_yields_zero_discharge_under_cap():
    """Zero depth means zero critical velocity, so the interface must shut."""
    limited = update(
        np.array([1.0]), np.array([1.0e-8]), np.array([1.0e-6]),
        np.array([0.05]), np.array([0.03]), 0.24,
        max_froude=1.0, flow_depth_m=np.array([0.0]),
    )
    assert limited[0] == pytest.approx(0.0, abs=1.0e-12)
