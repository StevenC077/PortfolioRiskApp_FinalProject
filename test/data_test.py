import numpy as np
import pandas as pd
import pytest

from app import data
from app.data import clean_prices, fetch_ticker_prices


def make_prices(n_days=300):
    """Builds a small fake price table, so tests never need the internet."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    return pd.DataFrame({
        "AAA": np.linspace(100, 130, n_days),
        "BBB": np.linspace(50, 40, n_days),
    }, index=dates)


def test_clean_prices_with_complete_data():
    prices = make_prices()
    clean, warnings = clean_prices(prices)

    assert len(clean) == 300
    assert warnings == []


def test_clean_prices_warns_about_a_late_starting_ticker():
    prices = make_prices()
    prices.iloc[:20, prices.columns.get_loc("BBB")] = np.nan  # BBB "listed" 20 days late

    clean, warnings = clean_prices(prices)

    assert len(clean) == 280
    assert len(warnings) == 1
    assert "BBB" in warnings[0]


def test_clean_prices_rejects_too_little_history():
    prices = make_prices(n_days=100)

    with pytest.raises(ValueError):
        clean_prices(prices)


FAKE_CSV = """timestamp,open,high,low,close,adjusted_close,volume,dividend_amount,split_coefficient
2026-12-02,1,1,1,1,103.0,100,0,1
2026-12-01,1,1,1,1,102.0,100,0,1
2026-11-28,1,1,1,1,101.0,100,0,1
"""

RATE_LIMIT_MESSAGE = '{"Note": "Thank you for using Alpha Vantage! Please slow down."}'


def test_fetch_ticker_prices_sorts_oldest_first(monkeypatch):
    # Pretend to be AlphaVantage: a CSV with the newest date first, like the real API
    monkeypatch.setattr(data, "request_alphavantage", lambda symbol: FAKE_CSV)

    prices = fetch_ticker_prices("FAKE")

    assert prices.name == "FAKE"
    assert list(prices.values) == [101.0, 102.0, 103.0]


def test_fetch_ticker_prices_raises_on_unknown_symbol(monkeypatch):
    error = '{"Error Message": "Invalid API call."}'
    monkeypatch.setattr(data, "request_alphavantage", lambda symbol: error)

    with pytest.raises(ValueError, match="Invalid API call"):
        fetch_ticker_prices("NOT_A_TICKER")


def test_fetch_ticker_prices_retries_after_rate_limit(monkeypatch):
    responses = [RATE_LIMIT_MESSAGE, FAKE_CSV]  # rate limited once, then succeeds
    monkeypatch.setattr(data, "request_alphavantage", lambda symbol: responses.pop(0))
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)  # don't actually wait

    prices = fetch_ticker_prices("FAKE")

    assert len(prices) == 3


def test_fetch_ticker_prices_gives_up_after_repeated_rate_limits(monkeypatch):
    monkeypatch.setattr(data, "request_alphavantage", lambda symbol: RATE_LIMIT_MESSAGE)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)

    with pytest.raises(ValueError, match="rate limit"):
        fetch_ticker_prices("FAKE", max_attempts=3)