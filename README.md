# Chinese Vocab Trainer

A small Flask web app for learning HSK vocabulary through spaced repetition
(SM-2), with generated pronunciation audio and a meaning-based "similar words"
feature backed by text embeddings and a short Claude-written nuance explanation.
Anyone can sign up; each account keeps its own study list and review schedule.

Solo learning project — the code favours clarity over cleverness, and the
non-obvious design decisions are written down (here and in comments) so they can
be explained later.

Link: https://hsk-vocab-trainer.fly.dev/

![Browse page — filter by HSK level and add a whole level to the study list](docs/browse_page_ss.png)

## Setup

Runs on PostgreSQL. Locally that's a Postgres server on your machine (macOS /
Homebrew shown):

```bash
brew install postgresql@17 && brew services start postgresql@17
createdb chinese_app          # the app's database
createdb chinese_app_test     # used (and wiped) by the tests

python -m venv .venv && source .venv/bin/activate
# runtime + test deps, plus the batch-only embedding model (see Deploy for why they're split)
pip install -r requirements-dev.txt -r requirements-batch.txt

flask db upgrade              # create the tables by running the migrations
python load_hsk.py            # load the HSK dataset into the words table
python generate_embeddings.py # embed every word's meaning (downloads MiniLM once)
# optional: python generate_audio.py               # pre-warm the audio cache
# optional: python generate_explanations_batch.py  # pre-warm all nuance blurbs (Batch API)

flask create-user <username>  # or sign up in the browser
export ANTHROPIC_API_KEY=...  # needed for the "similar words" nuance blurb
flask run
```

The app connects to `postgresql+psycopg://localhost/chinese_app` unless
`DATABASE_URL` says otherwise.

**Account commands** (`cli.py`), since there's no email for password resets:

```bash
flask create-user <username>
flask reset-password <username>
```

## Tests

```bash
pytest
```

Route tests run against the separate `chinese_app_test` Postgres database (so
Postgres must be running), with fresh tables per test. They cover signup/login,
the review flow, and multi-user isolation: two logged-in clients, checking that
neither user's studying, grading, or daily new-card budget affects the other.
Nothing calls the network: the SM-2 scheduler, TTS, and similarity math are pure
and unit-tested directly, and the Claude call goes through an injected fake client.

## Changing the schema (migrations)

Tables are defined by the models in `models.py` and created/changed only by
Alembic migration scripts in `migrations/versions/` (via Flask-Migrate):

```bash
# 1. edit a model in models.py
flask db migrate -m "describe the change"   # drafts a migration script
# 2. READ the draft: autogenerate misses renames and may leave constraints unnamed
flask db upgrade                            # apply it
# 3. commit the model change and the migration script together
```

Production applies the same scripts automatically on every deploy (see below).

## Deploy (Fly.io + Neon)

The web app runs on Fly.io; the database is a Neon Postgres database (free plan)
that Fly reaches over the network. Requires `flyctl`, a Fly account with billing,
and a Neon project. From a logged-in shell (`fly auth login`):

```bash
fly apps create <your-app-name>        # then set `app` in fly.toml to match
fly secrets set \
  SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))") \
  ANTHROPIC_API_KEY=sk-ant-... \
  DATABASE_URL='postgresql://...'      # Neon's *direct* (non-pooled) connection string
fly deploy
```

To load data into a fresh production database, copy a fully set-up local one
with `pg_dump` (tables, rows, constraints, and sequence positions in one go):

```bash
pg_dump --no-owner --no-privileges chinese_app \
  | psql "$NEON_URL" --single-transaction -v ON_ERROR_STOP=1
```

Redeploying after a code change is just `fly deploy`. The non-obvious design
decisions:

**Migrations run as the release step.** `fly.toml` sets
`release_command = "flask db upgrade"`: on every deploy, Fly runs pending
migrations in a temporary machine *before* the new version starts serving. If a
migration fails, the deploy stops and the old version keeps running, so new code
never goes live against a schema it doesn't expect.

**The database lives outside Fly.** Nothing is baked into the image and there's
no volume: the app is stateless, and `DATABASE_URL` (a Fly secret, since it
contains the password) points it at Neon. Neon's region (AWS us-east-2, Ohio) is
close to the Fly region (`ord`, Chicago), keeping each query's round-trip short.
Standard `postgresql://` URLs are rewritten to name the psycopg 3 driver
(`app._sqlalchemy_url`).

**Everything scales to zero.** The Fly machine stops when idle and wakes on the
next request; Neon suspends the database after ~5 idle minutes and resumes on the
next query. The cost is a few seconds on the first request after a quiet spell.
Because Neon closes idle connections when it suspends, the connection pool uses
`pool_pre_ping` to test each connection before use and reconnect if it's dead.

**The runtime image excludes the embedding model.** At serve time the app only
reads precomputed vectors from the database and never loads MiniLM, so
`sentence-transformers` (which pulls in torch, hundreds of MB) lives in
`requirements-batch.txt`, not `requirements.txt`. Only the runtime file is
installed into the image, so it builds to ~80 MB instead of hundreds.

## Layout

- `app.py` — Flask entry point, login setup, and routes
- `models.py` — SQLAlchemy models (`users`, `words`, `reviews`)
- `cli.py` — account commands (`flask create-user`, `reset-password`, `claim-reviews`)
- `migrations/` — Alembic migration scripts (the schema's history)
- `srs.py` — SM-2 algorithm, tested independently (no Flask/ORM imports)
- `tts.py` — lazy TTS audio generation + on-disk cache
- `similarity.py` — embeddings, cosine retrieval, and the RAG nuance call
- `load_hsk.py` / `generate_embeddings.py` / `generate_audio.py` / `generate_explanations_batch.py` — one-off setup scripts
- `migrate_sqlite_to_postgres.py` — one-off copy from the original SQLite database
- `conftest.py` / `tests/` — test setup (test database, logged-in clients) and tests
- `Dockerfile` / `fly.toml` — Fly.io deployment (see Deploy)

## Design notes

**Shared words, per-user progress.** `words` is shared reference data loaded once
from the HSK dataset; `reviews` is SRS progress, one row per (user, word),
enforced by a `UNIQUE(user_id, word_id)` constraint; `users` holds accounts. Words
are never duplicated per user, and progress is never merged into `words`. "What
the word is" and "how well *I* know it" have different lifecycles and owners.

**Every review query is scoped to the logged-in user.** Routes look up reviews by
`(user_id = current_user.id, word_id)` rather than following a word's
relationship to *all* its reviews, so one user can never see or grade another's
cards: a grade for a word you aren't studying is a 404. The multi-user tests
check this from two logged-in clients.

**Login: Flask-Login + hashed passwords, no email.** Passwords are stored only
as salted hashes (werkzeug); Flask-Login keeps the user id in Flask's signed
session cookie and provides `current_user` / `@login_required`. Login gives the
same error for an unknown username and a wrong password, so it doesn't reveal
which usernames exist. Logout is a POST (with a CSRF token), not a link. With no
email, forgotten passwords are reset with `flask reset-password`.

**PostgreSQL, with Alembic migrations.** The app started on SQLite, which suited
a single user: one file, no server. Going multi-user and hosted made a real
database server the better fit: it's shared over the network by the app (and any
future extra machines), it enforces column types and constraints strictly, and
it's what the hosting options provide. Schema changes go through Alembic so
laptop, tests, and production all build their tables from the same
version-controlled scripts. Turning single-user reviews into per-user ones used
the expand → backfill → contract pattern: add a nullable `user_id`, assign the
existing reviews to the first account (`flask claim-reviews`), then make it
`NOT NULL` and swap the unique constraint.

**SM-2 lives in its own pure module.** `srs.py` has no Flask or SQLAlchemy
imports, so the scheduling logic is unit-testable in isolation. The DB↔scheduler
translation is a thin seam on the `Review` model (`to_card_state` / `apply`).

**Audio is generated, not stored in the dataset, and cached lazily.** HSK data is
text-only, so pronunciation clips are synthesized with gTTS on first play and
cached as files named by word id — no `audio_path` column needed.

**Similar words = embeddings + brute-force cosine, no vector database.** Each
word's meaning is embedded once (local multilingual MiniLM, 384-dim) and stored
as float32 bytes on `words.embedding` (Postgres `bytea`). Finding neighbours is a
single NumPy matrix–vector product over the whole set — about 5,000 × 384 floats
(~7.5 MB) held in memory, an exact top-k scan that runs in well under a
millisecond. A vector DB (FAISS, pgvector, …) exists to make *approximate* search
tractable over millions of vectors; at this scale it would add a dependency and
an operational concept while being slower and less exact than the brute-force
scan. It earns its place somewhere north of hundreds of thousands of vectors — a
long way from here.

**The nuance explanation is RAG, generated lazily and cached.** The retrieved
neighbours become the context for one Claude (Sonnet) call that explains how the
target word differs from them. The result is cached on `words.nuance` on first
view, so later views are instant and cost nothing; a missing API key or network
error degrades gracefully to just the neighbour list.

**Embeddings, not pinyin, for meaning.** The embedded text is hanzi + English
gloss only — pinyin is phonetic, and including it would leak sound-similarity
into a feature that is meant to be about meaning.
