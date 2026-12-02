"""Tests for the airfoil (polar) database loading and interpolation."""

import numpy as np
import pandas as pd
import pytest

from fanblades.processing.bem_fan import PolarDatabase


def write_csv(tmp_path, rows):
    path = tmp_path / "polar.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def default_rows():
    return [
        {"Re": 10000, "alpha_optim": 2.0, "cl": 0.10, "cd": 0.025},
        {"Re": 20000, "alpha_optim": 2.5, "cl": 0.12, "cd": 0.018},
        {"Re": 40000, "alpha_optim": 3.0, "cl": 0.78, "cd": 0.028},
    ]


def test_database_loads_and_sorts_by_Re(tmp_path):
    polar = PolarDatabase(write_csv(tmp_path, default_rows()))
    assert (polar.Re == np.array([10000.0, 20000.0, 40000.0])).all()
    assert polar.log_Re[0] == pytest.approx(np.log10(10000.0))


def test_database_rejects_missing_columns(tmp_path):
    rows = [
        {"Re": 10000, "cl": 0.10, "cd": 0.025},
        {"Re": 20000, "cl": 0.12, "cd": 0.018},
    ]
    with pytest.raises(ValueError, match="Colonnes absentes"):
        PolarDatabase(write_csv(tmp_path, rows))


def test_database_rejects_duplicate_reynolds(tmp_path):
    rows = default_rows() + [{"Re": 20000, "alpha_optim": 9.0, "cl": 0.9, "cd": 0.04}]
    polar = PolarDatabase(write_csv(tmp_path, rows))
    assert len(polar.Re) == len(default_rows())


def test_database_rejects_too_few_rows(tmp_path):
    rows = [{"Re": 10000, "alpha_optim": 2.0, "cl": 0.10, "cd": 0.025}]
    with pytest.raises(ValueError, match="deux valeurs"):
        PolarDatabase(write_csv(tmp_path, rows))


def test_database_rejects_nonpositive_reynolds(tmp_path):
    rows = [
        {"Re": -5000, "alpha_optim": 2.0, "cl": 0.10, "cd": 0.025},
        {"Re": 20000, "alpha_optim": 2.5, "cl": 0.12, "cd": 0.018},
    ]
    with pytest.raises(ValueError, match="strictement positifs"):
        PolarDatabase(write_csv(tmp_path, rows))


def test_database_rejects_nonpositive_cd(tmp_path):
    rows = [
        {"Re": 10000, "alpha_optim": 2.0, "cl": 0.10, "cd": 0.0},
        {"Re": 20000, "alpha_optim": 2.5, "cl": 0.12, "cd": -0.018},
    ]
    with pytest.raises(ValueError, match="cd"):
        PolarDatabase(write_csv(tmp_path, rows))


def test_coefficients_interpolate_in_logspace(tmp_path):
    polar = PolarDatabase(write_csv(tmp_path, default_rows()))
    # Midpoint in log-space between Re=10000 and Re=20000 (a non-tabulated Re).
    mid_re = np.sqrt(10000.0 * 20000.0)
    alpha, cl, cd = polar.coefficients(mid_re)
    expected_alpha = 0.5 * (2.0 + 2.5)
    assert alpha == pytest.approx(expected_alpha)
    assert cl == pytest.approx(0.5 * (0.10 + 0.12))
    assert cd == pytest.approx(0.5 * (0.025 + 0.018))


def test_coefficients_at_exact_reynolds(tmp_path):
    polar = PolarDatabase(write_csv(tmp_path, default_rows()))
    alpha, cl, cd = polar.coefficients(20000.0)
    assert alpha == pytest.approx(2.5)
    assert cl == pytest.approx(0.12)
    assert cd == pytest.approx(0.018)


def test_coefficients_rejects_out_of_domain(tmp_path):
    polar = PolarDatabase(write_csv(tmp_path, default_rows()))
    with pytest.raises(ValueError, match="hors domaine"):
        polar.coefficients(5000.0)
    with pytest.raises(ValueError, match="hors domaine"):
        polar.coefficients(100000.0)


def test_coefficients_rejects_nonpositive_cl(tmp_path):
    rows = [
        {"Re": 10000, "alpha_optim": 2.0, "cl": 0.0, "cd": 0.025},
        {"Re": 20000, "alpha_optim": 2.5, "cl": 0.12, "cd": 0.018},
    ]
    polar = PolarDatabase(write_csv(tmp_path, rows))
    with pytest.raises(ValueError, match="cl"):
        polar.coefficients(10000.0)
