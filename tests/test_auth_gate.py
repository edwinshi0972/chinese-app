"""Tests for the shared-password gate (app.py `require_password`).

The gate reads its password from `app.config["APP_PASSWORD"]`; these tests set it
directly and reset it in a finally so the (default-open) state doesn't leak into
other test modules.
"""

from base64 import b64encode

import pytest

import app as appmod
from models import db


@pytest.fixture
def client():
    with appmod.app.app_context():
        db.create_all()
        yield appmod.app.test_client()
        db.session.remove()
        db.drop_all()


def _basic(user, password):
    token = b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def test_no_password_configured_leaves_app_open(client):
    appmod.app.config["APP_PASSWORD"] = None
    assert client.get("/").status_code == 200


def test_missing_credentials_are_challenged(client):
    appmod.app.config["APP_PASSWORD"] = "s3cret"
    try:
        resp = client.get("/")
        assert resp.status_code == 401
        assert "Basic" in resp.headers.get("WWW-Authenticate", "")
    finally:
        appmod.app.config["APP_PASSWORD"] = None


def test_wrong_password_is_rejected(client):
    appmod.app.config["APP_PASSWORD"] = "s3cret"
    try:
        assert client.get("/", headers=_basic("x", "nope")).status_code == 401
    finally:
        appmod.app.config["APP_PASSWORD"] = None


def test_correct_password_is_allowed(client):
    appmod.app.config["APP_PASSWORD"] = "s3cret"
    try:
        # Username is ignored — only the password is checked.
        assert client.get("/", headers=_basic("anyone", "s3cret")).status_code == 200
    finally:
        appmod.app.config["APP_PASSWORD"] = None
