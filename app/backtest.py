"""
Backtests VaR estimates: would they have warned us about real losses in time?

Each day's VaR is estimated using only the days before it (a rolling window),
then compared to what actually happened that day. This is called an
out-of-sample test, because the estimate never gets to "see" the day it is graded on.
"""
# Developed with help from Claude (Anthropic)

import numpy as np
import pandas as pd
from scipy import stats

from app.risk import historical_var


def rolling_backtest(portfolio_returns, confidence=0.95, window=250, method=historical_var):
    """
    Forecasts each day's VaR from the previous `window` days, then checks it against the actual return.

    Params:
        portfolio_returns (Series) daily portfolio returns, oldest first
        confidence (float) like 0.95 for 95%
        window (int) number of past days used for each forecast (250 is about one trading year)
        method (function) a VaR function that takes (returns, confidence), like historical_var

    Returns a DataFrame indexed by date, with columns:
        var (the forecast loss), actual (the real return), exception (True if the loss exceeded VaR).
    """
    if len(portfolio_returns) <= window:
        raise ValueError(f"Need more than {window} days of returns to backtest, got {len(portfolio_returns)}.")

    rows = []
    for day in range(window, len(portfolio_returns)):
        past_returns = portfolio_returns.iloc[day - window:day]  # only days before this one
        forecast = method(past_returns, confidence)["var"]
        actual = portfolio_returns.iloc[day]
        rows.append({
            "date": portfolio_returns.index[day],
            "var": forecast,
            "actual": actual,
            "exception": actual < -forecast,
        })

    return pd.DataFrame(rows).set_index("date")