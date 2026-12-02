"""Tests for the Prandtl root/tip loss factor."""

from fanblades.processing.bem_fan import prandtl_loss


def test_loss_factor_between_zero_and_one():
    r_outer, r_hub, n_blades = 0.5334, 0.100, 5
    mid = 0.5 * (r_hub + r_outer)
    f = prandtl_loss(mid, r_outer, r_hub, n_blades, phi=0.3)
    assert 0.0 < f <= 1.0


def test_loss_factor_drops_toward_tip():
    r_outer, r_hub, n_blades = 0.5334, 0.100, 5
    f_inner = prandtl_loss(0.3, r_outer, r_hub, n_blades, phi=0.3)
    f_near_tip = prandtl_loss(0.5, r_outer, r_hub, n_blades, phi=0.3)
    assert f_near_tip < f_inner


def test_loss_factor_ignores_root_when_hub_zero():
    r_outer, n_blades = 0.5334, 5
    f = prandtl_loss(0.3, r_outer, 0.0, n_blades, phi=0.3)
    assert 0.0 < f <= 1.0


def test_loss_factor_handles_null_flow_angle():
    r_outer, r_hub, n_blades = 0.5334, 0.100, 5
    f = prandtl_loss(0.3, r_outer, r_hub, n_blades, phi=0.0)
    assert f > 0.0
