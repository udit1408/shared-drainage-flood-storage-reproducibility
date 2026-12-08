"""Hydraulic structures on 1D network links (backend-neutral array code).

A structure replaces the momentum equation of its link with a quasi-steady
discharge law Q(H_up, H_dn) (positive = from link_up node to link_dn node). Donor
limiting in ``network1d.step`` still applies, so mass is conserved exactly.

Kinds:
  WEIR (1)       broad-crested weir, free flow with Villemonte submergence
  FLAP_WEIR (2)  weir passing flow only up -> dn
  GATE (3)       sluice/orifice gate with adjustable opening; weir law when the
                 upstream level is below the gate lip
  FLAP_GATE (4)  one-way gate (non-return / tide gate), up -> dn only
  CULVERT (5)    Q = A_eff sqrt(2 g |dH| / K), A_eff from upstream depth (partially full)
  PUMP (6)       fixed rate up -> dn while the upstream level exceeds the start level

2D line structures (embankments, road crests) are represented by edge barrier
crests in the surface solver (``edge_barrier_crest_m``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

GRAVITY = 9.80665
WEIR, FLAP_WEIR, GATE, FLAP_GATE, CULVERT, PUMP = 1, 2, 3, 4, 5, 6
_SQRT_2G = math.sqrt(2.0 * GRAVITY)


@dataclass
class Structures:
    """Host description; one entry per structure link."""

    link: np.ndarray                 # network link index carrying the structure
    kind: np.ndarray                 # kind code (see module docstring)
    crest_or_sill_m: np.ndarray      # weir crest / gate sill / culvert invert / pump start level
    width_m: np.ndarray              # weir/gate width; culvert width (rectangular) or diameter
    coefficient: np.ndarray          # weir C (~0.385) / gate Cd (~0.6) / culvert loss K (>= 1)
    opening_m: np.ndarray            # gate opening; culvert height (rise); unused otherwise
    pump_rate_m3ps: np.ndarray       # pump capacity; unused otherwise

    @classmethod
    def empty(cls) -> Structures:
        z = np.zeros(0)
        return cls(z.astype(np.int64), z.astype(np.int64), z, z, z, z, z)


@dataclass
class StructureArrays:
    link: Any
    kind: Any
    crest: Any
    width: Any
    coef: Any
    opening: Any        # may be updated between steps (gate operation)
    pump_rate: Any


def to_arrays(s: Structures, xp: Any) -> StructureArrays:
    f = lambda a: xp.array(np.asarray(a, dtype=np.float32))  # noqa: E731
    return StructureArrays(xp.array(np.asarray(s.link, dtype=np.int32)), xp.array(np.asarray(s.kind, dtype=np.int32)),
                           f(s.crest_or_sill_m), f(s.width_m), f(s.coefficient), f(s.opening_m), f(s.pump_rate_m3ps))


def structure_discharge(xp: Any, sa: StructureArrays, h_up: Any, h_dn: Any) -> Any:
    """Discharge (m3/s, positive up -> dn) for each structure from the node levels."""
    hi = xp.maximum(h_up, h_dn)
    lo = xp.minimum(h_up, h_dn)
    forward = h_up >= h_dn
    # weir (free + submerged)
    hu = xp.maximum(hi - sa.crest, 0.0)
    hd = xp.maximum(lo - sa.crest, 0.0)
    ratio = xp.where(hu > 0.0, hd / xp.maximum(hu, 1e-9), 0.0)
    q_weir = (sa.coef * _SQRT_2G) * sa.width * hu ** 1.5 * xp.maximum(1.0 - ratio ** 1.5, 0.0) ** 0.385
    # orifice gate: submerged/free orifice limited by the weir law at low heads
    head = xp.maximum(hi - xp.maximum(lo, sa.crest + 0.5 * sa.opening), 0.0)
    q_orifice = sa.coef * sa.width * sa.opening * _SQRT_2G * xp.sqrt(head)
    q_gate = xp.where(sa.opening > 0.0, xp.minimum(_weir_like(xp, sa, hu, ratio), q_orifice), 0.0)
    # culvert (rectangular width x rise, partially full from the upstream depth over invert)
    depth_up = xp.maximum(hi - sa.crest, 0.0)
    area_eff = sa.width * xp.minimum(depth_up, sa.opening)
    q_culvert = area_eff * _SQRT_2G * xp.sqrt(xp.maximum(hi - xp.maximum(lo, sa.crest), 0.0) / xp.maximum(sa.coef, 1.0))
    kind = sa.kind
    magnitude = xp.where(
        (kind == WEIR) | (kind == FLAP_WEIR), q_weir,
        xp.where((kind == GATE) | (kind == FLAP_GATE), q_gate,
                 xp.where(kind == CULVERT, q_culvert, 0.0 * q_weir)))
    signed = xp.where(forward, magnitude, -magnitude)
    one_way = (kind == FLAP_WEIR) | (kind == FLAP_GATE)
    signed = xp.where(one_way, xp.maximum(signed, 0.0), signed)
    pump = xp.where(h_up > sa.crest, sa.pump_rate, 0.0 * sa.pump_rate)
    return xp.where(kind == PUMP, pump, signed)


def _weir_like(xp: Any, sa: StructureArrays, hu: Any, ratio: Any) -> Any:
    """Weir law with the standard broad-crested coefficient (gate open, free surface)."""
    return (0.385 * _SQRT_2G) * sa.width * hu ** 1.5 * xp.maximum(1.0 - ratio ** 1.5, 0.0) ** 0.385
