# Runtime image for the Chinese vocab trainer.
#
# Deliberately excludes the embedding model / torch (see requirements-batch.txt):
# the running app only reads precomputed vectors from words.db, so the image
# stays small (Flask + NumPy, not hundreds of MB of ML deps).
FROM python:3.13-slim

WORKDIR /app

# Install runtime deps first, in their own layer, so they're cached across code
# changes (only re-run when requirements.txt changes).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code: the Python modules the app imports, plus templates and static CSS.
# (static/audio is gitignored/ephemeral; ensure_audio recreates it on first play.)
COPY app.py models.py srs.py tts.py similarity.py ./
COPY templates/ templates/
COPY static/ static/

# Bake the prebuilt words.db (HSK words + embeddings + cached nuance) as a seed.
# The entrypoint copies it onto the persistent volume on FIRST boot only, so the
# reviews table (personal progress) survives redeploys.
COPY instance/words.db /app/seed/words.db

COPY docker-entrypoint.sh /app/
RUN chmod +x /app/docker-entrypoint.sh

EXPOSE 8080
CMD ["/app/docker-entrypoint.sh"]
