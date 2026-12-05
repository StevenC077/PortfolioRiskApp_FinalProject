import numpy as np
import pandas as pd
import pytest

from app.risk import historical_var, parametric_var


def make_portfolio_returns():
    """101 evenly spaced daily returns from -5.0% to +5.0%, so percentiles are easy to check by hand."""
    return pd.Series(np.round(np.arange(-0.050, 0.0505, 0.001), 3))


def test_historical_var_and_es():
    result = historical_var(make_portfolio_returns(), confidence=0.95)

    # the 5th percentile of -5.0%...+5.0% is -4.5%
    assert result["var"] == pytest.approx(0.045)
    # the worst days are -5.0%, -4.9%, ..., -4.5%, which average -4.75%
    assert result["es"] == pytest.approx(0.0475)


def test_parametric_var_uses_the_normal_z_score():
    returns = make_portfolio_returns()
    result = parametric_var(returns, confidence=0.95)

    assert result["var"] == pytest.approx(1.6449 * returns.std(), rel=1e-4)


@pytest.mark.parametrize("method", [historical_var, parametric_var])
def test_higher_confidence_means_bigger_var(method):
    returns = make_portfolio_returns()

    assert method(returns, 0.99)["var"] > method(returns, 0.95)["var"]


@pytest.mark.parametrize("method", [historical_var, parametric_var])
def test_expected_shortfall_is_at_least_var(method):
    result = method(make_portfolio_returns(), 0.95)

    assert result["es"] >= result["var"]