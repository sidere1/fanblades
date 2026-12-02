"""Tests for the local BEM section calculation and rotor integration."""

import numpy as np
import pandas as pd
import pytest

from fanblades.processing.bem_fan import Fan, PolarDatabase, calculate_rotor, calculate_section


def wide_polar(tmp_path):
    """A synthetic polar with a wide Re range so sections converge."""
    rows = []
    for log_re in np.linspace(3.0, 7.0, 20):  # Re from 1e3 to 1e7
        rows.append(
            {
                "Re": 10**log_re,
                "alpha_optim": 4.0,
                "cl": 0.7,
                "cd": 0.02,
            }
        )
    path = tmp_path / "wide_polar.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return PolarDatabase(path)


def test_calculate_section_returns_physical_values(tmp_path):
    fan = Fan()
    polar = wide_polar(tmp_path)
    r = 0.3
    section = calculate_section(r, vi=0.5, fan=fan, polar=polar)

    assert section["chord"] > 0
    assert section["Re"] > 0
    assert section["W"] > 0
    assert 0.0 < section["F"] <= 1.0
    # Thrust and torque residuals should be small (equations balanced).
    assert abs(section["thrust_residual"]) < 1.0e-6
    assert abs(section["torque_residual"]) < 1.0e-6


def test_calculate_section_respects_vi(tmp_path):
    fan = Fan()
    polar = wide_polar(tmp_path)
    section = calculate_section(0.3, vi=0.5, fan=fan, polar=polar)
    assert section["vi"] == pytest.approx(0.5)
    assert section["chord"] > 0


def test_calculate_rotor_returns_member_arrays(tmp_path):
    fan = Fan(n_sections=8)
    polar = wide_polar(tmp_path)
    res = calculate_rotor(0.5, fan, polar)

    assert len(res["r"]) == fan.n_sections
    assert (res["chord"] > 0).all()
    assert (res["Re"] > 0).all()
    assert res["thrust"] > 0
    assert res["power"] > 0
    assert res["power"] == pytest.approx(res["torque"] * fan.omega)
    assert res["flow_m3_h"] == pytest.approx(fan.annulus_area * 0.5 * 3600.0)
