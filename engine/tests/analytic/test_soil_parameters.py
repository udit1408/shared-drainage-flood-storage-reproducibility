import numpy as np
import pytest
from floodastra.physics.soil_parameters import prepare_soil


def inputs():
    return dict(theta_s=.45,theta_fc=.3,theta_wp=.1,theta_i=.2,depth_m=.3,
                ksat_mps=2.e-6,drainage_ksat_mps=1.e-6,decay_per_s=4/3600,
                pervious_fraction=.3,storage_porosity=.6,lower_boundary_closed=False,water_mask=False)


def test_theta_builder_scales_every_depth_and_rate_and_preserves_drainage_time():
    p=prepare_soil(**inputs())
    assert p.infiltration.s_max_m==pytest.approx(.105*.5)
    assert p.field_capacity_m==pytest.approx(.06*.5)
    assert p.infiltration.initial_storage_fraction*p.infiltration.s_max_m==pytest.approx(.03*.5)
    assert p.infiltration.f_0_mps==pytest.approx(8.e-6*.5)
    assert p.infiltration.f_c_mps==pytest.approx(2.e-6*.5)
    assert p.drainage_rate_mps==pytest.approx(1.e-6*.5)
    assert (p.infiltration.s_max_m-p.field_capacity_m)/p.drainage_rate_mps==pytest.approx((.105-.06)/1.e-6)


def test_water_inactive_and_closed_boundary_are_explicit():
    a=inputs();a.update(pervious_fraction=[.3,.3,.3,.3],water_mask=[0,1,0,0],
                       active_mask=[1,1,0,1],lower_boundary_closed=[0,0,0,1])
    p=prepare_soil(**a)
    np.testing.assert_array_equal(p.area_ratio,[.5,0.,0.,.5])
    np.testing.assert_array_equal(p.drainage_rate_mps,[.5e-6,0.,0.,0.])


def test_initial_moisture_clipping_is_counted_not_hidden():
    a=inputs();a['theta_i']=[-.1,.9];p=prepare_soil(**a)
    np.testing.assert_array_equal(p.infiltration.initial_storage_fraction,[0.,1.])
    assert p.receipt['initial_moisture_clipped_below_wp']==1
    assert p.receipt['initial_moisture_clipped_above_saturation']==1


@pytest.mark.parametrize('change',[{'theta_fc':.5},{'theta_s':np.nan},{'pervious_fraction':.7},
                                   {'ksat_mps':-1.},{'lower_boundary_closed':2}])
def test_invalid_or_inconsistent_soil_inputs_are_not_filled(change):
    a=inputs();a.update(change)
    with pytest.raises(ValueError):prepare_soil(**a)
