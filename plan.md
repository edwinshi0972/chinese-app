# Chinese Vocab Trainer — Project Plan

Web app for learning Chinese vocab via spaced repetition (SM-2), with TTS audio and an
embeddings/RAG "similar words" feature. Scoped to ~5-6 weeks part-time.

## Stack
- Backend: Flask (Python)
- Frontend: Jinja templates (no JS framework)
- DB: SQLite via SQLAlchemy (ORM, no raw SQL)
- Audio: generated via TTS library/API (not from a dataset)
- Content: open HSK vocab dataset (hanzi, pinyin, English, level)
- Similarity: text embeddings + brute-force cosine similarity (no vector DB), plus an
  LLM call to explain nuance between matches

## Schema
`words` (reference data, loaded once): `id` PK, `chinese`, `pinyin`, `english`,
`hsk_level`, `audio_path`, `embedding` (added Phase 6).

`reviews` (SRS progress, one row/word): `id` PK, `word_id` FK→words.id, `ease_factor`
(float, ~2.5 start), `interval_days` int, `next_review_date` date, `review_count` int,
`last_reviewed` date.

## SM-2 algorithm
After each review: wrong → interval resets to 1 day; right → interval ×= ease_factor
(spacing out on success), and ease_factor nudges up/down by how easy it felt. Build as
its own module, decoupled from Flask routes; test standalone with fake histories before
wiring in.

## Similarity engine (embeddings + RAG)
- Meaning-similar (快乐 vs 高兴) → embedding vectors + cosine similarity. **Committed feature.**
- Look-alike (shared components) → stretch, structural lookup, not embeddings.
- Sound-alike (pinyin/tone) → stretch, edit distance, not embeddings.

Flow: retrieve nearest words by embedding → pass as context to an LLM prompt that
explains the nuance (= RAG). Dataset is only a few thousand words, so vectors live in
SQLite and compare via NumPy — no vector DB (note this as a deliberate choice in README).

## Audio
HSK datasets are text-only. Generate pronunciation clips from hanzi via TTS after
loading vocab into `words`.

## Roadmap (~5-6 weeks part-time)
Depth column = where to slow down vs. let Claude Code move fast.

| Phase | Focus | Time | Depth |
|---|---|---|---|
| 1 | Flask setup; load HSK dataset into `words` | 2-4d | fast |
| 2 | `reviews` table; browse/detail pages (CRUD) | 3-5d | fast |
| 3 | SM-2 algorithm, tested standalone | 4-6d | **slow** |
| 4 | Review session flow (rate, next word) | 3-5d | medium |
| 5 | TTS audio pipeline | 2-4d | fast |
| 6 | Embeddings similarity + RAG explanations | 5-8d | **slow** |
| 7 | Polish (CSS, README), deploy | 3-5d | fast |

Stretch: look-alike/sound-alike strategies, stats dashboard, multi-user, React frontend.

## Working note
On **slow** phases, have Claude Code explain the approach and draft it, then trace it
line by line and modify something yourself. Bar for moving on: could you explain this
code and *why* it's built this way to an interviewer?
