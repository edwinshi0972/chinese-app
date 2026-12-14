# Runtime image for the Chinese vocab trainer.
#
# Deliberately excludes the embedding model / torch (see requirements-batch.txt):
# the running app only reads precomputed vectors from the database, so the image
# stays small (Flask + NumPy, not hundreds of MB of ML deps).
#
# No data is baked in: the database is a remote Postgres server (DATABASE_URL,
# a Fly secret), and its tables come from the migrations, applied by fly.toml's
# release_command (`flask db upgrade`).
FROM python:3.13-slim

WORKDIR /app

# Install runtime deps first, in their own layer, so they're cached across code
# changes (only re-run when requirements.txt changes).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code: the Python modules the app imports, the migration scripts (needed by
# `flask db upgrade` in the release step), plus templates and static CSS.
# (static/audio is gitignored/ephemeral; ensure_audio recreates it on first play.)
COPY app.py cli.py models.py srs.py tts.py similarity.py ./
COPY migrations/ migrations/
COPY templates/ templates/
COPY static/ static/

EXPOSE 8080
# One worker with threads: the embedding matrix is cached per process, so one
# process keeps one copy in RAM; threads still give concurrency for the slow
# TTS / Claude calls. --timeout 60 leaves room for a first-view nuance call.
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--timeout", "60", "--bind", "0.0.0.0:8080", "app:app"]
