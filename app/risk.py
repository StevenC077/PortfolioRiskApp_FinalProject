"""
Value at Risk (VaR) and Expected Shortfall (ES) using three methods:
Historical Simulation, Parametric (Normal), and Monte Carlo.

All results are expressed as positive loss fractions: a VaR of 0.031 means a 3.1% loss.
"""
# Developed with help from Claude (Anthropic)

import numpy as np
from scipy import stats


def historical_var(portfolio_returns, confidence=0.95):
    """
    Estimates VaR and ES from the actual distribution of past returns, with no assumptions about its shape.

    Params:
        portfolio_returns (Series) daily portfolio returns
        confidence (float) like 0.95 for 95%

    Returns a dict with the method name, confidence, VaR, and ES.
    """
    alpha = 1 - confidence
    cutoff = np.quantile(portfolio_returns, alpha)  # e.g. the 5th percentile return
    tail = portfolio_returns[portfolio_returns <= cutoff]  # the worst days

    return {
        "method": "Historical",
        "confidence": confidence,
        "var": -cutoff,
        "es": -tail.mean(),
    }


def parametric_var(portfolio_returns, confidence=0.95):
    """
    Estimates VaR and ES assuming returns follow a normal distribution.

    The mean is ignored (treated as zero), which is standard and slightly conservative
    for a one-day horizon. Real returns have fatter tails than a normal distribution,
    so this method tends to understate risk, especially at 99%.

    Params:
        portfolio_returns (Series) daily portfolio returns
        confidence (float) like 0.95 for 95%

    Returns a dict with the method name, confidence, VaR, and ES.
    """
    sigma = portfolio_returns.std()
    z = stats.norm.ppf(confidence)  # 1.645 for 95%, 2.326 for 99%

    return {
        "method": "Parametric",
        "confidence": confidence,
        "var": z * sigma,
        "es": sigma * stats.norm.pdf(z) / (1 - confidence),
    }