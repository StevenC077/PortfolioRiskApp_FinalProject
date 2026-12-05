import numpy as np
import pandas as pd
import pytest

from app.portfolio import compute_returns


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