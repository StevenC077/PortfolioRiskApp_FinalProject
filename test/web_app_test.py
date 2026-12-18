import numpy as np
import pandas as pd
import pytest

from app import report as report_module
from web_app import create_app


def fake_get_prices(tickers, start_date, end_date):
    """Stands in for the real download: 400 days of random but repeatable prices."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=400)
    daily_returns = rng.normal(0.0005, 0.015, (400, len(tickers)))
    return pd.DataFrame(100 * np.cumprod(1 + daily_returns, axis=0), index=dates, columns=sorted(tickers))


@pytest.fixture()
def client():
    """A test browser that sends requests to the app without starting a real server."""
    app = create_app()
    app.config.update({"TESTING": True})
    return app.test_client()


def test_home_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Check My Risk" in response.data


def test_about_page(client):
    response = client.get("/about")

    assert response.status_code == 200
    assert b"Expected Shortfall" in response.data


def test_risk_form(client):
    response = client.get("/risk/form")

    assert response.status_code == 200
    assert b'name="holdings"' in response.data


def test_risk_dashboard_shows_a_report(client, monkeypatch):
    monkeypatch.setattr(report_module, "get_prices", fake_get_prices)  # no real downloads

    response = client.post("/risk/dashboard", data={"holdings": "AAA:10, BBB:5"})

    assert response.status_code == 200
    assert b"1 trading day in 20" in response.data
    assert b"Monte Carlo" in response.data
    assert b"not investment advice" in response.data


def test_risk_dashboard_shows_bad_input_on_the_form(client):
    response = client.post("/risk/dashboard", data={"holdings": "AAA 10"})

    assert response.status_code == 200
    assert b"TICKER:SHARES" in response.data  # the error message is shown
    assert b"AAA 10" in response.data  # and the user's original text is kept in the box
