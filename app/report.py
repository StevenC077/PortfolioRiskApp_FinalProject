"""
Builds a complete risk report for a portfolio and prints it in plain English.

Run from the command line:
    python -m app.report
"""
# Developed with help from Claude (Anthropic)

import pandas as pd

from app.data import get_prices, clean_prices
from app.portfolio import compute_returns, summarize_holdings, compute_portfolio_returns
from app.risk import historical_var, parametric_var, monte_carlo_var
from app.backtest import rolling_backtest, summarize_backtest

CONFIDENCE_LEVELS = [0.95, 0.99]
LOOKBACK_YEARS = 3

def parse_holdings(text):
    """
    Turns text like "NVDA:13, AMZN:3, ivv:4" into a dict like {"NVDA": 13.0, "AMZN": 3.0, "IVV": 4.0}.

    Holdings can be separated by commas or new lines, and tickers can be any case.
    Raises ValueError with a helpful message if the text can't be read.
    """
    holdings = {}

    for item in text.replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue  # skip blank entries, like a trailing comma

        if ":" not in item:
            raise ValueError(f"Couldn't read '{item}'. Use the format TICKER:SHARES, like NVDA:13.")

        ticker, shares = item.split(":", 1)
        ticker = ticker.strip().upper()

        try:
            shares = float(shares)
        except ValueError:
            raise ValueError(f"The number of shares for {ticker} must be a number.")

        if ticker in holdings:
            raise ValueError(f"{ticker} is listed more than once.")

        holdings[ticker] = shares

    if not holdings:
        raise ValueError("Please enter at least one holding, like NVDA:13.")

    return holdings


def build_report(shares, years=LOOKBACK_YEARS):
    """
    Runs the full analysis: prices -> returns -> VaR and ES for each method -> backtests.

    Params:
        shares (dict) ticker -> number of shares
        years (int) how many years of history to use

    Returns a dict with everything needed to display the results.
    """
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.DateOffset(years=years)

    raw_prices = get_prices(list(shares), str(start_date.date()), str(end_date.date()))
    prices, warnings = clean_prices(raw_prices)

    holdings = summarize_holdings(prices, shares)
    total_value = holdings["value"].sum()
    weights = holdings["weight"]

    returns = compute_returns(prices)
    portfolio_returns = compute_portfolio_returns(returns, weights)

    risk = []
    for confidence in CONFIDENCE_LEVELS:
        for result in [
            historical_var(portfolio_returns, confidence),
            parametric_var(portfolio_returns, confidence),
            monte_carlo_var(returns, weights, confidence),
        ]:
            result["var_dollars"] = result["var"] * total_value
            result["es_dollars"] = result["es"] * total_value
            risk.append(result)

    backtests = []
    for confidence in CONFIDENCE_LEVELS:
        for name, method in [("Historical", historical_var), ("Parametric", parametric_var)]:
            summary = summarize_backtest(rolling_backtest(portfolio_returns, confidence, method=method), confidence)
            summary["method"] = name
            summary["confidence"] = confidence
            backtests.append(summary)

    return {
        "holdings": holdings,
        "total_value": total_value,
        "warnings": warnings,
        "start_date": prices.index[0].date(),
        "end_date": prices.index[-1].date(),
        "trading_days": len(portfolio_returns),
        "daily_volatility": portfolio_returns.std(),
        "risk": risk,
        "backtests": backtests,
    }


def find_result(report, method, confidence):
    """Finds one method's VaR/ES result in a report, like ("Historical", 0.95)."""
    for result in report["risk"]:
        if result["method"] == method and result["confidence"] == confidence:
            return result
    raise KeyError(f"No result for {method} at {confidence:.0%}")


def plain_english_summary(report):
    """
    Explains the headline risk numbers in everyday language, using the Historical method.

    Returns a list of sentences.
    """
    typical_bad_day = find_result(report, "Historical", 0.95)
    very_bad_day = find_result(report, "Historical", 0.99)

    return [
        f"On a bad day (about 1 trading day in 20), you could lose ${typical_bad_day['var_dollars']:,.0f} or more. "
        f"On those days, the average loss is about ${typical_bad_day['es_dollars']:,.0f}.",
        f"On a very bad day (about 1 trading day in 100), you could lose ${very_bad_day['var_dollars']:,.0f} or more. "
        f"On those days, the average loss is about ${very_bad_day['es_dollars']:,.0f}.",
    ]


def print_report(report):
    """Prints a report to the command line."""
    print("\n" + "=" * 70)
    print("PORTFOLIO RISK REPORT")
    print("=" * 70)

    for warning in report["warnings"]:
        print(f"Note: {warning}")

    print(f"\nPortfolio value: ${report['total_value']:,.2f}")
    print(f"History used: {report['start_date']} to {report['end_date']} ({report['trading_days']} trading days)")
    print(f"Typical daily move: about {report['daily_volatility']:.2%}")

    print("\nHOLDINGS")
    holdings = report["holdings"]
    for ticker, row in holdings.iterrows():
        print(f"  {ticker:6} {row['shares']:>8g} shares  ${row['value']:>11,.2f}  {row['weight']:>6.1%}")

    print("\nIN PLAIN ENGLISH")
    for sentence in plain_english_summary(report):
        print(f"  {sentence}")

    print("\nVALUE AT RISK (1 day)")
    print(f"  {'Method':12} {'Level':>5}  {'VaR':>16}  {'Expected Shortfall':>20}")
    for r in report["risk"]:
        var_text = f"{r['var']:.2%} (${r['var_dollars']:,.0f})"
        es_text = f"{r['es']:.2%} (${r['es_dollars']:,.0f})"
        print(f"  {r['method']:12} {r['confidence']:>5.0%}  {var_text:>16}  {es_text:>20}")

    print("\nBACKTEST (would these estimates have held up?)")
    for b in report["backtests"]:
        result = "PASS" if b["passed"] else "FAIL"
        print(f"  {b['method']:12} {b['confidence']:>4.0%}  losses beyond VaR: {b['exceptions']:>3} "
              f"(expected {b['expected_exceptions']:.1f})  p = {b['p_value']:.2f}  {result}")

    print("\nThis tool is for educational purposes only and is not investment advice.")


if __name__ == "__main__":
    text = input("Enter your holdings as TICKER:SHARES separated by commas (e.g. NVDA:13, AMZN:3, IVV:4): ")

    try:
        shares = parse_holdings(text)
        report = build_report(shares)
    except ValueError as err:
        print(f"Error: {err}")
    else:
        print_report(report)