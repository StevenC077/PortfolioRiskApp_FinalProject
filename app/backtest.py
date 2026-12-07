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


def kupiec_test(n_exceptions, n_days, confidence=0.95):
    """
    Checks whether the number of VaR exceptions is consistent with the confidence level
    (Kupiec's proportion-of-failures test).

    A 95% VaR should be exceeded on about 5% of days. Far more exceptions means VaR is
    too low (risk is understated); far fewer means it is too high (overly cautious).

    Params:
        n_exceptions (int) days where the loss exceeded VaR
        n_days (int) total days tested
        confidence (float) like 0.95 for 95%

    Returns the p-value. Below 0.05 means the exception count is suspicious.
    """
    expected_rate = 1 - confidence
    actual_rate = n_exceptions / n_days

    # log-likelihood of the exceptions if the true rate were the expected rate...
    log_likelihood_expected = (n_days - n_exceptions) * np.log(1 - expected_rate) + n_exceptions * np.log(expected_rate)

    # ...versus if the true rate were the one we actually observed (0 * log(0) counts as 0)
    log_likelihood_actual = 0.0
    if 0 < n_exceptions:
        log_likelihood_actual += n_exceptions * np.log(actual_rate)
    if n_exceptions < n_days:
        log_likelihood_actual += (n_days - n_exceptions) * np.log(1 - actual_rate)

    likelihood_ratio = -2 * (log_likelihood_expected - log_likelihood_actual)
    return float(1 - stats.chi2.cdf(likelihood_ratio, df=1))


def summarize_backtest(results, confidence=0.95):
    """
    Summarizes a rolling backtest into a few plain numbers.

    Returns a dict with: days tested, exceptions, expected exceptions, exception rate,
    Kupiec p-value, and whether the VaR model passed (p-value of at least 0.05).
    """
    n_days = len(results)
    n_exceptions = int(results["exception"].sum())
    p_value = kupiec_test(n_exceptions, n_days, confidence)

    return {
        "days_tested": n_days,
        "exceptions": n_exceptions,
        "expected_exceptions": n_days * (1 - confidence),
        "exception_rate": n_exceptions / n_days,
        "p_value": p_value,
        "passed": bool(p_value >= 0.05),
    }