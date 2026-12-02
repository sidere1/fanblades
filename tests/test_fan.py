"""Tests for the fan and rotor parameter definitions."""

import pytest

from fanblades.processing.bem_fan import Fan


def test_default_fan_parameters():
    fan = Fan()
    assert fan.diameter == pytest.approx(1.0668)
    assert fan.hub_radius == pytest.approx(0.100)
    assert fan.blades == 5
    assert fan.rpm == pytest.approx(150.0)


def test_rotor_properties():
    fan = Fan()
    assert fan.R == pytest.approx(0.5334)
    assert fan.omega == pytest.approx(2.0 * 3.141592653589793 * 150.0 / 60.0)
    expected_area = 3.141592653589793 * (0.5334**2 - 0.100**2)
    assert fan.annulus_area == pytest.approx(expected_area)
    assert fan.shaft_power_limit == pytest.approx(30.0 * 0.75)


def test_validate_passes_for_valid_fan():
    Fan().validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"diameter": 0.0},
        {"diameter": -1.0},
        {"hub_radius": -2.0},
    ],
)
def test_validate_rejects_nonpositive_diameter_or_hub(kwargs):
    with pytest.raises(ValueError):
        Fan(**kwargs).validate()


def test_validate_rejects_hub_greater_than_outer_radius():
    fan = Fan(diameter=1.0, hub_radius=0.6)
    with pytest.raises(ValueError):
        fan.validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"blades": 0},
        {"blades": -3},
        {"rpm": 0},
        {"rpm": -150},
    ],
)
def test_validate_rejects_bad_blades_or_rpm(kwargs):
    with pytest.raises(ValueError):
        Fan(**kwargs).validate()


def test_validate_rejects_too_few_sections():
    with pytest.raises(ValueError):
        Fan(n_sections=3).validate()


@pytest.mark.parametrize(
    "efficiency",
    [0.0, -1.0, 1.5],
)
def test_validate_rejects_bad_drive_efficiency(efficiency):
    with pytest.raises(ValueError):
        Fan(drive_efficiency=efficiency).validate()
