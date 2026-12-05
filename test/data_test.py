import numpy as np
import pandas as pd
import pytest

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


def test_fetch_ticker_prices_sorts_oldest_first(monkeypatch):
    # Pretend to be AlphaVantage: newest date first, like the real API
    fake_csv = pd.DataFrame({
        "timestamp": ["2026-12-02", "2026-12-01", "2026-11-28"],
        "adjusted_close": [103.0, 102.0, 101.0],
    })
    monkeypatch.setattr(pd, "read_csv", lambda url: fake_csv)

    prices = fetch_ticker_prices("FAKE")

    assert prices.name == "FAKE"
    assert list(prices.values) == [101.0, 102.0, 103.0]


def test_fetch_ticker_prices_raises_on_api_error(monkeypatch):
    # On errors, AlphaVantage returns a message instead of price columns
    fake_error = pd.DataFrame({"{": ['"Error Message": "Invalid API call."']})
    monkeypatch.setattr(pd, "read_csv", lambda url: fake_error)

    with pytest.raises(ValueError):
        fetch_ticker_prices("NOT_A_TICKER")