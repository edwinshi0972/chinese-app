# Chinese Vocab Trainer

A small Flask web app for learning HSK vocabulary through spaced repetition
(SM-2), with generated pronunciation audio and a meaning-based "similar words"
feature backed by text embeddings and a short Claude-written nuance explanation.

Solo learning project — the code favours clarity over cleverness, and the
non-obvious design decisions are written down (here and in comments) so they can
be explained later.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python load_hsk.py            # load the HSK dataset into the words table
python generate_embeddings.py # embed every word's meaning (downloads MiniLM once)
# optional: python generate_audio.py  # pre-warm the audio cache

export ANTHROPIC_API_KEY=...  # needed only for the "similar words" nuance blurb
flask run
```

## Tests

```bash
pytest
```

Tests are fully offline: the SM-2 scheduler, TTS, and similarity math are pure
and unit-tested directly, and the Claude call is exercised through an injected
fake client (no network, no API key).

## Layout

- `app.py` — Flask entry point and routes
- `models.py` — SQLAlchemy models (`words`, `reviews`) + the schema-migration helper
- `srs.py` — SM-2 algorithm, tested independently (no Flask/ORM imports)
- `tts.py` — lazy TTS audio generation + on-disk cache
- `similarity.py` — embeddings, cosine retrieval, and the RAG nuance call
- `load_hsk.py` / `generate_embeddings.py` / `generate_audio.py` — one-off setup scripts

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
