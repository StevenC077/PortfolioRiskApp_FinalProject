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


def monte_carlo_var(returns, weights, confidence=0.95, n_simulations=100_000, seed=42):
    """
    Estimates VaR and ES by simulating many possible days from each stock's
    average return, volatility, and correlations (a multivariate normal distribution).

    Params:
        returns (DataFrame) daily stock returns, dates x tickers
        weights (Series) ticker -> portfolio weight
        confidence (float) like 0.95 for 95%
        n_simulations (int) number of simulated days
        seed (int) makes the random simulation repeatable

    Returns a dict with the method name, confidence, VaR, and ES.
    """
    returns = returns[weights.index]
    rng = np.random.default_rng(seed)

    zero_mean = np.zeros(len(weights))  # match the parametric method, which also ignores the average return
    simulated_returns = rng.multivariate_normal(zero_mean, returns.cov().values, n_simulations)
    simulated_portfolio = simulated_returns @ weights.values

    alpha = 1 - confidence
    cutoff = np.quantile(simulated_portfolio, alpha)
    tail = simulated_portfolio[simulated_portfolio <= cutoff]

    return {
        "method": "Monte Carlo",
        "confidence": confidence,
        "var": -cutoff,
        "es": -tail.mean(),
    }


def scale_to_horizon(one_day_value, days):
    """
    Scales a 1-day VaR or ES to a multi-day horizon using the square-root-of-time rule.

    Assumes each day's return is independent of the others, so treat horizons
    beyond about 10 days with caution.
    """
    return one_day_value * np.sqrt(days)