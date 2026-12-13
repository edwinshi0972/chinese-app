# Its presence at the project root makes pytest add the root to sys.path, so
# tests can `import srs` / `import app` without any package install step.
#
# It also holds the setup shared by the route tests: which database they use,
# fresh tables per test, and a logged-in test client.
import os

# Tests run against a SEPARATE Postgres database (`chinese_app_test`), never the
# real one, and on Postgres rather than SQLite so they exercise the same database
# (types, constraints, SQL) as the app. This must be set BEFORE app.py is
# imported: flask-sqlalchemy binds its engine once, at import. TEST_DATABASE_URL
# can point elsewhere (e.g. in CI); DATABASE_URL is deliberately ignored so a
# shell that has the real/production URL exported can't get its data wiped.
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://localhost/chinese_app_test"
)
# Every route test drops all tables. Refuse anything that doesn't look like a
# throwaway test database.
assert "test" in TEST_DATABASE_URL.rsplit("/", 1)[-1], (
    f"Refusing to run tests against {TEST_DATABASE_URL!r}: name must contain 'test'"
)
os.environ["DATABASE_URL"] = TEST_DATABASE_URL

import pytest  # noqa: E402  (imports below must come after the env var is set)
from flask import g  # noqa: E402
from flask.testing import FlaskClient  # noqa: E402

import app as appmod  # noqa: E402
from models import User, db  # noqa: E402

TEST_PASSWORD = "correct-horse-battery"


class FreshUserClient(FlaskClient):
    """A test client that makes every request look up its own logged-in user.

    Why this exists: the fixtures keep one app context open for the whole test
    (so tests can use db.session directly), and Flask reuses an already-open app
    context for test requests. Flask-Login caches the current user on `g` for the
    rest of that context, so without this, the user from one request would leak
    into the next. That breaks logout and any test with two users. Clearing the
    cache before each request makes each request read the user from its own
    session cookie, as it does in production.
    """

    def open(self, *args, **kwargs):
        g.pop("_login_user", None)
        return super().open(*args, **kwargs)


@pytest.fixture
def app_ctx():
    """Fresh, empty tables for one test, inside an app context.

    drop_all first as well as after: if a previous run crashed mid-test, its
    tables would otherwise still be there with old rows in them.
    """
    # Tests post forms without first fetching a page for a CSRF token.
    appmod.app.config["WTF_CSRF_ENABLED"] = False
    appmod.app.test_client_class = FreshUserClient
    with appmod.app.app_context():
        db.drop_all()
        db.create_all()
        appmod.reset_embedding_cache()  # memoized matrix must not leak between tests
        yield
        db.session.remove()
        db.drop_all()
        appmod.reset_embedding_cache()


def make_user(username):
    """Create and return a User with TEST_PASSWORD."""
    user = User(username=username)
    user.set_password(TEST_PASSWORD)
    db.session.add(user)
    db.session.commit()
    return user


def log_in(client, username):
    """Log `client` in through the real /login route (so it gets a session cookie)."""
    resp = client.post("/login", data={"username": username, "password": TEST_PASSWORD})
    assert resp.status_code == 302, "test login failed"


@pytest.fixture
def anon_client(app_ctx):
    """A test client that is NOT logged in."""
    return appmod.app.test_client()


@pytest.fixture
def user(app_ctx):
    """The user the `client` fixture is logged in as."""
    return make_user("alice")


@pytest.fixture
def client(user):
    """A test client logged in as `user`."""
    c = appmod.app.test_client()
    log_in(c, user.username)
    return c
