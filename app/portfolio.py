"""
Turns prices and share counts into portfolio holdings, weights, and daily returns.
"""
# Developed with help from Claude (Anthropic)

import numpy as np
import pandas as pd


def compute_returns(prices, method="simple"):
    """
    Calculates daily returns from prices.

    Params:
        prices (DataFrame) dates x tickers, oldest date first
        method (str) "simple" (percent change) or "log" (log of the price ratio)

    Returns a DataFrame of daily returns, with one less row than prices.
    """
    if method == "simple":
        returns = prices.pct_change()
    elif method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError(f"Unknown return method: '{method}'. Use 'simple' or 'log'.")

    return returns.dropna()  # the first day has no previous price to compare to