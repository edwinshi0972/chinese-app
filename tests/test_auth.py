"""Tests for accounts: signup, login, logout, and @login_required (app.py).

Logged-in state is checked through the nav bar (base.html shows the username
and a Log out button only when someone is logged in), the same way a user
would see it.
"""

from conftest import TEST_PASSWORD, log_in, make_user
from models import User


def _signup(client, username, password):
    return client.post("/signup", data={"username": username, "password": password})


def _is_logged_in_as(client, username):
    body = client.get("/").get_data(as_text=True)
    return username in body and "Log out" in body


# --- Signup -----------------------------------------------------------------

def test_signup_creates_user_and_logs_in(anon_client):
    resp = _signup(anon_client, "bob", "long-enough-pw")

    assert resp.status_code == 302
    user = User.query.filter_by(username="bob").one()
    assert user.password_hash != "long-enough-pw"  # stored hashed, never as typed
    assert user.check_password("long-enough-pw")
    assert _is_logged_in_as(anon_client, "bob")


def test_signup_rejects_short_password(anon_client):
    body = _signup(anon_client, "bob", "short").get_data(as_text=True)

    assert "at least 8 characters" in body
    assert User.query.count() == 0


def test_signup_rejects_empty_username(anon_client):
    _signup(anon_client, "   ", "long-enough-pw")  # whitespace only -> empty after strip()
    assert User.query.count() == 0


def test_signup_rejects_too_long_username(anon_client):
    _signup(anon_client, "x" * 31, "long-enough-pw")
    assert User.query.count() == 0


def test_signup_rejects_taken_username(anon_client):
    make_user("bob")
    body = _signup(anon_client, "bob", "long-enough-pw").get_data(as_text=True)

    assert "already taken" in body
    assert User.query.count() == 1


# --- Login / logout ------------------------------------------------------------

def test_login_with_correct_password(anon_client):
    make_user("bob")
    log_in(anon_client, "bob")  # asserts the 302 redirect itself
    assert _is_logged_in_as(anon_client, "bob")


def test_login_wrong_password_and_unknown_user_get_same_message(anon_client):
    make_user("bob")
    wrong_pw = anon_client.post("/login", data={"username": "bob", "password": "nope-nope"})
    no_user = anon_client.post("/login", data={"username": "nobody", "password": TEST_PASSWORD})

    # Same message either way, so the form doesn't reveal which usernames exist.
    for resp in (wrong_pw, no_user):
        assert resp.status_code == 200
        assert "Wrong username or password." in resp.get_data(as_text=True)
    assert not _is_logged_in_as(anon_client, "bob")


def test_logout_ends_the_session(client, user):
    assert _is_logged_in_as(client, user.username)

    resp = client.post("/logout")

    assert resp.status_code == 302
    assert not _is_logged_in_as(client, user.username)
    assert client.get("/review").status_code == 302  # study pages locked again


# --- @login_required -----------------------------------------------------------

def test_review_page_redirects_logged_out_visitors_to_login(anon_client):
    resp = anon_client.get("/review")
    assert resp.status_code == 302
    assert resp.headers["Location"].startswith("/login")


def test_study_actions_require_login(anon_client):
    for path in ("/words/1/study", "/words/1/reset", "/study/level/1", "/review/1/grade"):
        resp = anon_client.post(path, data={"rating": "good"})
        assert resp.status_code == 302, path
        assert resp.headers["Location"].startswith("/login"), path


def test_browsing_stays_public(anon_client):
    assert anon_client.get("/").status_code == 200
    assert anon_client.get("/words").status_code == 200
