"""Tests for urban domain compilation and static refinement planning."""

import numpy as np

from floodastra.core import (
    AdaptiveGridConfig,
    InfiltrationConfig,
    UrbanLayerConfig,
    UrbanRasterDomain,
    build_static_refinement_plan,
    compile_hydraulic_fields,
)


def test_compile_hydraulic_fields_blocks_solid_buildings() -> None:
    """Solid buildings should be inactive and should have zero infiltration."""

    bed = np.zeros((4, 5), dtype=float)
    building = np.zeros_like(bed, dtype=bool)
    road = np.zeros_like(bed, dtype=bool)
    building[1, 2] = True
    road[2, :] = True
    domain = UrbanRasterDomain(
        bed_elevation_m=bed,
        building_mask=building,
        road_mask=road,
    )

    fields = compile_hydraulic_fields(domain)

    assert fields.solid_mask[1, 2]
    assert not fields.active_mask[1, 2]
    assert float(fields.infiltration_capacity_mps[1, 2]) == 0.0
    assert fields.manning_n[2, 0] < fields.manning_n[0, 0]


def test_compile_hydraulic_fields_applies_impervious_infiltration_scale() -> None:
    """Impervious fractions should reduce but not necessarily eliminate infiltration."""

    bed = np.zeros((2, 2), dtype=float)
    domain = UrbanRasterDomain(
        bed_elevation_m=bed,
        building_mask=np.zeros_like(bed, dtype=bool),
        road_mask=np.zeros_like(bed, dtype=bool),
        pervious_fraction=np.asarray([[1.0, 0.0], [0.5, 0.25]], dtype=float),
    )
    fields = compile_hydraulic_fields(
        domain,
        urban=UrbanLayerConfig(impervious_infiltration_scale=0.1),
        infiltration=InfiltrationConfig(model="green_ampt", green_ampt_ks_mmhr=10.0),
    )

    assert fields.infiltration_capacity_mps[0, 0] > fields.infiltration_capacity_mps[0, 1]
    assert fields.infiltration_capacity_mps[0, 1] > 0.0


def test_static_refinement_plan_prioritizes_inlets_over_roads() -> None:
    """Higher-priority inlet cells should receive higher refinement levels."""

    road = np.zeros((4, 5), dtype=bool)
    inlet = np.zeros_like(road)
    road[2, :] = True
    inlet[2, 3] = True
    plan = build_static_refinement_plan(
        road.shape,
        config=AdaptiveGridConfig(max_refinement_level=3, road_level=1, inlet_level=3),
        road_mask=road,
        inlet_mask=inlet,
    )

    assert int(plan.levels[2, 0]) == 1
    assert int(plan.levels[2, 3]) == 3
    assert plan.refined_cell_size_m[2, 3] < plan.refined_cell_size_m[2, 0]

