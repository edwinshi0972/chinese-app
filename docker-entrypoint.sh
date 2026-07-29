#!/bin/sh
# Container entrypoint: seed the database onto the persistent volume on first
# boot, then start the web server.
#
# Seeding only when /data/words.db is ABSENT means a redeploy reuses the volume's
# database as-is, preserving the reviews (personal progress) written since the
# last deploy. The baked seed at /app/seed/words.db is only ever used to
# initialise a brand-new volume. DATABASE_URL (set in fly.toml) points the app at
# /data/words.db.
set -e

if [ ! -f /data/words.db ]; then
  echo "No database on volume — seeding from baked image copy..."
  cp /app/seed/words.db /data/words.db
fi

# One worker with threads keeps all SQLite access in a single process (avoids
# cross-process lock contention); threads still give concurrency for the slow
# TTS / Claude calls. --timeout 60 leaves room for a first-view nuance call.
exec gunicorn --workers 1 --threads 8 --timeout 60 --bind 0.0.0.0:8080 app:app
