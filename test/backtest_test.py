import pandas as pd
import pytest

from app.backtest import rolling_backtest
from app.risk import historical_var


def make_returns():
    """30 days: a repeating pattern of small moves, with one -10% crash on the last day."""
    dates = pd.bdate_range("2024-01-01", periods=30)
    pattern = [0.01, -0.01, 0.005, -0.005, 0.0] * 6
    pattern[-1] = -0.10
    return pd.Series(pattern, index=dates)


def test_rolling_backtest_only_uses_past_days():
    returns = make_returns()
    results = rolling_backtest(returns, confidence=0.95, window=10)

    assert len(results) == 20  # 30 days minus the first 10 used for the first forecast
    # the first forecast must come from days 1-10 only
    assert results["var"].iloc[0] == pytest.approx(historical_var(returns.iloc[:10], 0.95)["var"])


def test_rolling_backtest_flags_the_crash():
    results = rolling_backtest(make_returns(), confidence=0.95, window=10)

    assert results["exception"].iloc[-1]  # the -10% day
    assert results["exception"].sum() == 1  # and nothing else


def test_rolling_backtest_needs_enough_history():
    with pytest.raises(ValueError):
        rolling_backtest(make_returns(), window=30)