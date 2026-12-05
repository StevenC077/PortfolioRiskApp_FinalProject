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

def summarize_holdings(prices, shares):
    """
    Values each position at the latest price and computes its weight in the portfolio.

    Params:
        prices (DataFrame) dates x tickers
        shares (dict) ticker -> number of shares, like {"NVDA": 13, "AMZN": 3}

    Returns a DataFrame indexed by ticker, with columns: shares, price, value, weight.
    """
    missing = [ticker for ticker in shares if ticker not in prices.columns]
    if missing:
        raise ValueError(f"No prices for: {missing}")

    if any(count <= 0 for count in shares.values()):
        raise ValueError("Share counts must be positive numbers.")

    holdings = pd.DataFrame({"shares": pd.Series(shares, dtype=float)})
    holdings["price"] = prices.iloc[-1][holdings.index]
    holdings["value"] = holdings["shares"] * holdings["price"]
    holdings["weight"] = holdings["value"] / holdings["value"].sum()

    return holdings.sort_values("weight", ascending=False)


def compute_portfolio_returns(returns, weights):
    """
    Applies today's portfolio weights to every past day's stock returns.

    This answers "how would the portfolio I hold today have done on each past day?",
    which is what Value at Risk needs. Using each day's own closing weights instead
    would leak that day's return into its weights (look-ahead bias).

    Params:
        returns (DataFrame) daily returns, dates x tickers
        weights (Series) ticker -> portfolio weight, summing to 1

    Returns a Series of daily portfolio returns.
    """
    portfolio_returns = returns[weights.index] @ weights
    portfolio_returns.name = "portfolio"
    return portfolio_returns