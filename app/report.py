"""
Builds a complete risk report for a portfolio and prints it in plain English.

Run from the command line:
    python -m app.report
"""
# Developed with help from Claude (Anthropic)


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