import pytest

from app.report import parse_holdings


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