"""
Fetches and cleans daily price data for a list of stock tickers, using the AlphaVantage API.
"""
# Developed with help from Claude (Anthropic)

import io
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # loads environment variables from the ".env" file

ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY")

# Cache folder at the repo root, no matter which folder the script is run from
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CACHE_MAX_AGE_HOURS = 24
SECONDS_BETWEEN_DOWNLOADS = 1  # spacing out requests makes rate limits less likely


class RateLimitError(Exception):
    """Raised when AlphaVantage says too many requests were sent too quickly."""


def request_alphavantage(symbol):
    """
    Sends one request to AlphaVantage for a ticker's full adjusted daily history.

    This is the only function that touches the internet, so tests can replace it with a fake.

    Returns the response body as text (a CSV on success, a JSON message on errors).
    """
    request_url = (
        "https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED"
        f"&symbol={symbol}&outputsize=full&datatype=csv&apikey={ALPHAVANTAGE_API_KEY}"
    )
    with urllib.request.urlopen(request_url) as response:
        return response.read().decode("utf-8")


def parse_prices(text, symbol):
    """
    Turns an AlphaVantage response into a Series of adjusted closing prices (oldest first).

    Raises RateLimitError if AlphaVantage asked us to slow down,
    or ValueError for any other problem (like an unknown symbol).
    """
    # On errors, AlphaVantage sends a JSON message like {"Error Message": "..."} instead of a CSV
    if text.lstrip().startswith("{"):
        message = json.loads(text)
        if "Note" in message or "Information" in message:
            raise RateLimitError(message.get("Note") or message.get("Information"))
        raise ValueError(f"No price data for '{symbol}': {message.get('Error Message', message)}")

    df = pd.read_csv(io.StringIO(text))
    prices = df.set_index(pd.to_datetime(df["timestamp"]))["adjusted_close"]
    prices = prices.sort_index()  # AlphaVantage returns newest dates first
    prices.name = symbol
    return prices


def fetch_ticker_prices(symbol, max_attempts=4, wait_seconds=15):
    """
    Downloads one ticker's prices, waiting and retrying if AlphaVantage is rate limiting us.

    Params:
        symbol (str) like "NVDA"
        max_attempts (int) how many times to try before giving up
        wait_seconds (int) how long to pause after a rate limit before trying again

    Returns a pandas Series of adjusted closing prices, indexed by date (oldest first).
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return parse_prices(request_alphavantage(symbol), symbol)
        except RateLimitError:
            if attempt == max_attempts:
                raise ValueError(f"AlphaVantage rate limit: gave up on '{symbol}' after {max_attempts} tries.")
            print(f"Rate limited on {symbol}. Waiting {wait_seconds} seconds (attempt {attempt} of {max_attempts})...")
            time.sleep(wait_seconds)

def is_fresh(cache_file):
    """Returns True if the cache file was saved within the last CACHE_MAX_AGE_HOURS."""
    age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
    return age_hours < CACHE_MAX_AGE_HOURS


def get_prices(tickers, start_date, end_date, force_refresh=False):
    """
    Gets adjusted daily prices for several tickers, using a local cache when possible.

    Params:
        tickers (list of str) like ["AAPL", "NVDA"]
        start_date (str) like "2023-09-19"
        end_date (str) like "2026-12-02"
        force_refresh (bool) if True, ignore the cache and download again

    Returns a DataFrame with dates as the index and one column per ticker.
    """
    if not ALPHAVANTAGE_API_KEY:
        raise ValueError("Missing ALPHAVANTAGE_API_KEY. See the Configuration section of the README.")

    all_prices = []

    for symbol in sorted(set(t.strip().upper() for t in tickers)):
        cache_file = DATA_DIR / f"{symbol}.parquet"

        if cache_file.exists() and is_fresh(cache_file) and not force_refresh:
            prices = pd.read_parquet(cache_file)[symbol]
        else:
            print(f"Downloading {symbol}...")
            try:
                prices = fetch_ticker_prices(symbol)
            except ValueError as err:
                print(f"Warning: {err}")
                continue  # skip this ticker, keep going with the rest
            DATA_DIR.mkdir(exist_ok=True)
            prices.to_frame().to_parquet(cache_file)
            time.sleep(SECONDS_BETWEEN_DOWNLOADS)

        all_prices.append(prices)

    if not all_prices:
        raise ValueError("No price data was downloaded. Check the ticker symbols.")

    combined = pd.concat(all_prices, axis=1)  # one column per ticker, lined up by date
    return combined.loc[start_date:end_date]

def clean_prices(prices, min_days=250):
    """
    Keeps only the dates where every ticker has a price, and explains what was lost.

    Params:
        prices (DataFrame) raw prices, dates x tickers
        min_days (int) minimum number of shared trading days needed for a reliable estimate

    Returns a tuple of (clean prices DataFrame, list of warning messages).
    """
    warnings = []

    # The first date each ticker has a price. The latest of these limits the whole portfolio.
    first_dates = prices.apply(lambda column: column.first_valid_index())
    limiting_ticker = first_dates.idxmax()
    common_start = first_dates.max()

    if common_start > prices.index[0]:
        warnings.append(
            f"{limiting_ticker} only has prices from {common_start.date()}, "
            f"so the analysis starts there instead of {prices.index[0].date()}."
        )

    clean = prices.dropna()

    if len(clean) < min_days:
        raise ValueError(
            f"Only {len(clean)} trading days of shared history. At least {min_days} are needed."
        )

    return clean, warnings