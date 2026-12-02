"""Tests for the power-constrained optimization procedure."""

import warnings

import numpy as np
import pandas as pd
import pytest

from fanblades.processing.bem_fan import Fan, PolarDatabase, optimize_for_power


def wide_polar(tmp_path):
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


# Keep the optimisation tests fast: a small scan grid and a light bisection.
FAST_SCAN_POINTS = 9
FAST_BISECT = 12


def run_optimize(fan, polar):
    return optimize_for_power(
        fan, polar, scan_points=FAST_SCAN_POINTS, bisection_iterations=FAST_BISECT
    )


def test_optimize_respects_power_limit(tmp_path):
    fan = Fan()
    polar = wide_polar(tmp_path)
    result = run_optimize(fan, polar)
    assert result["power"] <= fan.shaft_power_limit * 1.01


def test_optimize_selects_small_system_with_moderate_drive_efficiency(tmp_path):
    fan = Fan(motor_electrical_power=30.0, drive_efficiency=0.75)
    polar = wide_polar(tmp_path)
    result = run_optimize(fan, polar)

    # The found design must sit within the searched induced-velocity range.
    assert fan.vi_min <= result["vi_design"] <= fan.vi_max
    assert result["power"] > 0


def test_optimize_warns_when_limit_not_reached(tmp_path):
    # A very large power budget means nothing exceeds the limit, so the search
    # hits vi_max rather than the power boundary.
    fan = Fan(motor_electrical_power=1e6, drive_efficiency=1.0)
    polar = wide_polar(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_optimize(fan, polar)
        limit_warnings = [w for w in caught if "la plage vi" in str(w.message)]

    assert len(limit_warnings) == 1
    assert result["power"] <= fan.shaft_power_limit


def test_optimize_raises_when_nothing_feasible(tmp_path):
    # Extremely low power limit makes every candidate exceed the budget.
    fan = Fan(motor_electrical_power=1e-6, drive_efficiency=1.0)
    polar = wide_polar(tmp_path)
    with pytest.raises(RuntimeError, match="depasse la puissance"):
        run_optimize(fan, polar)
