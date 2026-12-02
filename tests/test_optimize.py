"""Tests for the power-constrained optimization procedure."""

import warnings

import numpy as np
import pandas as pd
import pytest

from fanblades.processing.bem_fan import Fan, PolarDatabase, optimize_for_power

# A modest number of radial stations exercises the same code paths as the full
# rotor but makes the heavy optimization tests much faster.
TEST_SECTIONS = 8

# Keep the optimisation tests fast: a small scan grid and a light bisection.
FAST_SCAN_POINTS = 6
FAST_BISECT = 8


@pytest.fixture(scope="module")
def wide_polar(tmp_path_factory):
    """A synthetic polar with a wide Re range so sections converge."""
    rows = [
        {
            "Re": 10**log_re,
            "alpha_optim": 4.0,
            "cl": 0.7,
            "cd": 0.02,
        }
        for log_re in np.linspace(3.0, 7.0, 20)  # Re from 1e3 to 1e7
    ]
    path = tmp_path_factory.mktemp("polar") / "wide_polar.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return PolarDatabase(path)


def optimize(fan, polar):
    return optimize_for_power(
        fan, polar, scan_points=FAST_SCAN_POINTS, bisection_iterations=FAST_BISECT
    )


# The default configuration used by the two tests below. Computed once per
# module and shared, rather than re-running the expensive optimizer each time.
@pytest.fixture(scope="module")
def default_optimize_result(wide_polar):
    return optimize(Fan(n_sections=TEST_SECTIONS), wide_polar)


def test_optimize_respects_power_limit(default_optimize_result):
    fan = Fan(n_sections=TEST_SECTIONS)
    result = default_optimize_result
    assert result["power"] <= fan.shaft_power_limit * 1.01


def test_optimize_selects_small_system_with_moderate_drive_efficiency(
    default_optimize_result,
):
    fan = Fan(n_sections=TEST_SECTIONS)
    result = default_optimize_result

    # The found design must sit within the searched induced-velocity range.
    assert fan.vi_min <= result["vi_design"] <= fan.vi_max
    assert result["power"] > 0


def test_optimize_warns_when_limit_not_reached(wide_polar):
    # A very large power budget means nothing exceeds the limit, so the search
    # hits vi_max rather than the power boundary.
    fan = Fan(motor_electrical_power=1e6, drive_efficiency=1.0, n_sections=TEST_SECTIONS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = optimize(fan, wide_polar)
        limit_warnings = [w for w in caught if "la plage vi" in str(w.message)]

    assert len(limit_warnings) == 1
    assert result["power"] <= fan.shaft_power_limit


def test_optimize_raises_when_nothing_feasible(wide_polar):
    # Extremely low power limit makes every candidate exceed the budget.
    fan = Fan(motor_electrical_power=1e-6, drive_efficiency=1.0, n_sections=TEST_SECTIONS)
    with pytest.raises(RuntimeError, match="depasse la puissance"):
        optimize(fan, wide_polar)
