# CLAUDE.md

Persistent context for this project. For the build roadmap and phase order, see `plan.md`
(read it when starting a work session) — do not duplicate that plan here.

## Project
Chinese vocabulary trainer: a Flask web app for learning HSK vocab via spaced repetition
(SM-2), with TTS-generated audio and an embeddings/RAG "similar words" feature. Solo
learning project — prioritize clarity and understandability over cleverness.

## Stack
- Python + Flask, Jinja templates (no separate JS framework)
- SQLite via SQLAlchemy (ORM — avoid raw SQL)
- TTS library/API for audio generation
- Text embedding model + NumPy cosine similarity for meaning-similarity (no vector DB)

## Conventions
- Keep the SM-2 spaced-repetition logic in its own module (`srs.py`), decoupled from
  Flask routes, so it can be unit-tested on its own.
- Two core tables: `words` (shared reference data, loaded once from the HSK dataset) and
  `reviews` (per-word personal progress). Keep them separate — don't merge progress
  columns into `words`.
- Prefer standard-library and well-known packages; add a dependency only when it clearly
  earns its place, and note why.
- Explain non-obvious design decisions in comments or the README, since a goal of this
  project is being able to explain the code later.

## Commands
(Fill in exact commands as the project takes shape.)
- Run the app: `flask run`
- Run tests: `pytest`
- Install deps: `pip install -r requirements.txt`

## Layout
(Update as files are created.)
- `app.py` — Flask entry point and routes
- `models.py` — SQLAlchemy models (`words`, `reviews`)
- `srs.py` — SM-2 algorithm, tested independently
- `similarity.py` — embeddings + cosine similarity + RAG explanation (added later)
- `templates/` — Jinja templates
- `plan.md` — build roadmap and phase order
