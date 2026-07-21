# Its presence at the project root makes pytest add the root to sys.path, so
# tests can `import srs` / `import app` without any package install step.
#
# We also force the app onto a throwaway in-memory database here, BEFORE any
# test imports app.py. flask-sqlalchemy binds its engine once (at import), so
# this env var — read by app.py — is the only way to keep tests off the real
# words.db. conftest.py is loaded before test modules, so this runs in time.
import os

os.environ["DATABASE_URL"] = "sqlite:///:memory:"
