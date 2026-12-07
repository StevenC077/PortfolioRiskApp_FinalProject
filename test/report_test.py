import numpy as np
import pandas as pd
import pytest

from app import report as report_module
from app.report import parse_holdings, build_report, plain_english_summary


def test_parse_holdings():
    holdings = parse_holdings("NVDA:13, amzn: 3,\nIVV:4.5,")

    assert holdings == {"NVDA": 13.0, "AMZN": 3.0, "IVV": 4.5}


def test_parse_holdings_rejects_missing_colon():
    with pytest.raises(ValueError, match="TICKER:SHARES"):
        parse_holdings("NVDA 13")


def test_parse_holdings_rejects_non_numeric_shares():
    with pytest.raises(ValueError, match="must be a number"):
        parse_holdings("NVDA:lots")


def test_parse_holdings_rejects_duplicates():
    with pytest.raises(ValueError, match="more than once"):
        parse_holdings("NVDA:13, nvda:2")


def test_parse_holdings_rejects_empty_input():
    with pytest.raises(ValueError):
        parse_holdings("  ")


def fake_get_prices(tickers, start_date, end_date):
    """Stands in for the real download: 400 days of random but repeatable prices."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=400)
    daily_returns = rng.normal(0.0005, 0.015, (400, len(tickers)))
    return pd.DataFrame(100 * np.cumprod(1 + daily_returns, axis=0), index=dates, columns=sorted(tickers))


def test_build_report_end_to_end(monkeypatch):
    monkeypatch.setattr(report_module, "get_prices", fake_get_prices)

    report = build_report({"AAA": 10, "BBB": 5})

    assert report["total_value"] == pytest.approx(report["holdings"]["value"].sum())
    assert len(report["risk"]) == 6  # 3 methods x 2 confidence levels
    assert len(report["backtests"]) == 4  # 2 methods x 2 confidence levels
    for result in report["risk"]:
        assert result["var_dollars"] == pytest.approx(result["var"] * report["total_value"])


def test_plain_english_summary(monkeypatch):
    monkeypatch.setattr(report_module, "get_prices", fake_get_prices)
    report = build_report({"AAA": 10, "BBB": 5})

    sentences = plain_english_summary(report)

    assert len(sentences) == 2
    assert "1 trading day in 20" in sentences[0]
    assert "$" in sentences[0]