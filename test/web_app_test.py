import pytest

from web_app import create_app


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
