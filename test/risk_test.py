import numpy as np
import pandas as pd
import pytest

from app.risk import historical_var, parametric_var, monte_carlo_var, scale_to_horizon


def make_portfolio_returns():
    """101 evenly spaced daily returns from -5.0% to +5.0%, so percentiles are easy to check by hand."""
    return pd.Series(np.round(np.arange(-0.050, 0.0505, 0.001), 3))

def make_stock_returns(n_days=1000):
    """Random but repeatable daily returns for two stocks."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "AAA": rng.normal(0.0005, 0.02, n_days),
        "BBB": rng.normal(0.0003, 0.01, n_days),
    })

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

def test_monte_carlo_matches_parametric_for_normal_returns():
    stock_returns = make_stock_returns()
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})
    portfolio_returns = stock_returns @ weights

    monte_carlo = monte_carlo_var(stock_returns, weights)
    parametric = parametric_var(portfolio_returns)

    # both assume normal returns, so they should land within about 5% of each other
    assert monte_carlo["var"] == pytest.approx(parametric["var"], rel=0.05)


def test_monte_carlo_is_repeatable_with_a_seed():
    stock_returns = make_stock_returns()
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})

    first = monte_carlo_var(stock_returns, weights, seed=7)
    second = monte_carlo_var(stock_returns, weights, seed=7)

    assert first["var"] == second["var"]


def test_scale_to_horizon():
    assert scale_to_horizon(0.02, 1) == pytest.approx(0.02)
    assert scale_to_horizon(0.02, 4) == pytest.approx(0.04)  # sqrt(4) = 2