# Chinese Vocab Trainer

A small Flask web app for learning HSK vocabulary through spaced repetition
(SM-2), with generated pronunciation audio and a meaning-based "similar words"
feature backed by text embeddings and a short Claude-written nuance explanation.

Solo learning project — the code favours clarity over cleverness, and the
non-obvious design decisions are written down (here and in comments) so they can
be explained later.

![Browse page — filter by HSK level and add a whole level to the study list](docs/browse_page_ss.png)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
# runtime deps + the batch-only embedding model (see Deploy for why they're split)
pip install -r requirements.txt -r requirements-batch.txt

python load_hsk.py            # load the HSK dataset into the words table
python generate_embeddings.py # embed every word's meaning (downloads MiniLM once)
# optional: python generate_audio.py               # pre-warm the audio cache
# optional: python generate_explanations_batch.py  # pre-warm all nuance blurbs (Batch API)

export ANTHROPIC_API_KEY=...  # needed for the "similar words" nuance blurb
flask run
```

## Tests

```bash
pytest
```

Tests are fully offline: the SM-2 scheduler, TTS, and similarity math are pure
and unit-tested directly, and the Claude call is exercised through an injected
fake client (no network, no API key).

## Deploy (Fly.io)

Deployable to Fly.io. Requires `flyctl` and a Fly account with billing (Fly has
no free tier). From a logged-in shell (`fly auth login`):

```bash
fly apps create <your-app-name>        # then set `app` in fly.toml to match
fly volumes create data --size 1 --region ord
fly secrets set \
  SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))") \
  ANTHROPIC_API_KEY=sk-ant-... \
  APP_PASSWORD=choose-a-password
fly deploy
```

Redeploying after a code change is just `fly deploy`. The three non-obvious
design decisions:

**The runtime image excludes the embedding model.** At serve time the app only
reads precomputed vectors from `words.db` and never loads MiniLM, so
`sentence-transformers` (which pulls in torch, hundreds of MB) lives in
`requirements-batch.txt`, not `requirements.txt`. Only the runtime file is
installed into the image, so it builds to ~80 MB instead of hundreds.

**The database is baked as a seed, then owned by a volume.** The image bakes the
current `words.db`; the entrypoint copies it onto a persistent volume *only when
the volume is empty* (first boot). After that the volume's copy is authoritative,
so `reviews` (personal progress) survive every redeploy. Deploy *after* warming
the nuance cache so the seeded DB already has every explanation.
`DATABASE_URL=sqlite:////data/words.db` points the app at the volume.

**Scale-to-zero.** The machine stops when idle and wakes on the next request
(`fly.toml`), so a personal deployment costs roughly the price of the 1 GB
volume. `SECRET_KEY`, `ANTHROPIC_API_KEY`, and `APP_PASSWORD` are supplied via
`fly secrets`, never baked into the image.

**One shared password.** The app is single-user — one global study list, no
accounts — so publicly it sits behind a single password via HTTP Basic Auth. Set
`APP_PASSWORD` (a Fly secret) and every request is challenged; leave it unset
(local dev, tests) and the gate is off. Change it any time with
`fly secrets set APP_PASSWORD=...`.

## Layout

- `app.py` — Flask entry point and routes
- `models.py` — SQLAlchemy models (`words`, `reviews`) + the schema-migration helper
- `srs.py` — SM-2 algorithm, tested independently (no Flask/ORM imports)
- `tts.py` — lazy TTS audio generation + on-disk cache
- `similarity.py` — embeddings, cosine retrieval, and the RAG nuance call
- `load_hsk.py` / `generate_embeddings.py` / `generate_audio.py` / `generate_explanations_batch.py` — one-off setup scripts
- `Dockerfile` / `docker-entrypoint.sh` / `fly.toml` — Fly.io deployment (see Deploy)

## Design notes

**Two tables, kept separate.** `words` is shared reference data loaded once from
the HSK dataset; `reviews` is per-word personal SRS progress. They're never
merged — "what the word is" vs "how well I know it" have different lifecycles.

**SM-2 lives in its own pure module.** `srs.py` has no Flask or SQLAlchemy
imports, so the scheduling logic is unit-testable in isolation. The DB↔scheduler
translation is a thin seam on the `Review` model (`to_card_state` / `apply`).

**Audio is generated, not stored in the dataset, and cached lazily.** HSK data is
text-only, so pronunciation clips are synthesized with gTTS on first play and
cached as files named by word id — no `audio_path` column needed.

**Similar words = embeddings + brute-force cosine, no vector database.** Each
word's meaning is embedded once (local multilingual MiniLM, 384-dim) and stored
as float32 bytes on `words.embedding`. Finding neighbours is a single
NumPy matrix–vector product over the whole set — about 5,000 × 384 floats (~7.5
MB) held in memory, an exact top-k scan that runs in well under a millisecond. A
vector DB (FAISS, pgvector, …) exists to make *approximate* search tractable over
millions of vectors; at this scale it would add a dependency and an operational
concept while being slower and less exact than the brute-force scan. It earns its
place somewhere north of hundreds of thousands of vectors — a long way from here.

**The nuance explanation is RAG, generated lazily and cached.** The retrieved
neighbours become the context for one Claude (Sonnet) call that explains how the
target word differs from them. The result is cached on `words.nuance` on first
view, so later views are instant and cost nothing; a missing API key or network
error degrades gracefully to just the neighbour list.

**Embeddings, not pinyin, for meaning.** The embedded text is hanzi + English
gloss only — pinyin is phonetic, and including it would leak sound-similarity
into a feature that is meant to be about meaning.
