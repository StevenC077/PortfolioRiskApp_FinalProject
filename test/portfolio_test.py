import numpy as np
import pandas as pd
import pytest

from app.portfolio import compute_returns, summarize_holdings, compute_portfolio_returns


def make_prices():
    """Three days of made-up prices that are easy to check by hand."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    return pd.DataFrame({
        "AAA": [100.0, 110.0, 99.0],   # +10%, then -10%
        "BBB": [300.0, 300.0, 330.0],  # flat, then +10%
    }, index=dates)


def test_simple_returns():
    returns = compute_returns(make_prices())

    assert len(returns) == 2  # one less row than prices
    assert returns["AAA"].tolist() == pytest.approx([0.10, -0.10])
    assert returns["BBB"].tolist() == pytest.approx([0.0, 0.10])


def test_log_returns():
    returns = compute_returns(make_prices(), method="log")

    assert returns["AAA"].iloc[0] == pytest.approx(np.log(1.10))


def test_unknown_return_method():
    with pytest.raises(ValueError):
        compute_returns(make_prices(), method="banana")

def test_summarize_holdings():
    holdings = summarize_holdings(make_prices(), {"AAA": 10, "BBB": 3})

    # latest prices: AAA = 99, BBB = 330
    assert holdings.loc["AAA", "value"] == pytest.approx(990)
    assert holdings.loc["BBB", "value"] == pytest.approx(990)
    assert holdings["weight"].sum() == pytest.approx(1.0)
    assert holdings.loc["AAA", "weight"] == pytest.approx(0.5)


def test_summarize_holdings_rejects_unknown_ticker():
    with pytest.raises(ValueError):
        summarize_holdings(make_prices(), {"AAA": 10, "ZZZ": 5})


def test_summarize_holdings_rejects_zero_shares():
    with pytest.raises(ValueError):
        summarize_holdings(make_prices(), {"AAA": 10, "BBB": 0})


def test_portfolio_returns_use_todays_weights():
    returns = compute_returns(make_prices())
    weights = pd.Series({"AAA": 0.25, "BBB": 0.75})

    portfolio_returns = compute_portfolio_returns(returns, weights)

    # day 1: 0.25 * 10% + 0.75 * 0% = 2.5%
    # day 2: 0.25 * -10% + 0.75 * 10% = 5.0%
    assert portfolio_returns.tolist() == pytest.approx([0.025, 0.05])