import numpy as np
import pandas as pd
import pytest

from app.backtest import rolling_backtest, kupiec_test, summarize_backtest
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


def test_kupiec_passes_when_exceptions_match_expectations():
    # exactly 5 exceptions in 100 days is exactly what a 95% VaR predicts
    assert kupiec_test(5, 100, 0.95) == pytest.approx(1.0)


def test_kupiec_fails_with_too_many_exceptions():
    assert kupiec_test(20, 100, 0.95) < 0.05


def test_kupiec_handles_zero_exceptions():
    p_value = kupiec_test(0, 100, 0.95)

    assert 0 <= p_value <= 1
    assert not np.isnan(p_value)


def test_summarize_backtest():
    results = pd.DataFrame({"exception": [True] * 3 + [False] * 97})
    summary = summarize_backtest(results, confidence=0.95)

    assert summary["days_tested"] == 100
    assert summary["exceptions"] == 3
    assert summary["expected_exceptions"] == pytest.approx(5)
    assert summary["passed"]  # 3 exceptions vs 5 expected is a little low, but within normal luck