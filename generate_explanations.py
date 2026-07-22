"""Pre-generate the nuance explanation for every word.

Optional convenience script, like generate_audio.py. The app generates each
explanation lazily on first view, so you never *need* to run this — but running
it once warms the whole cache so no user ever waits on a Claude call, and turns
the (bounded) API cost into a predictable one-time batch instead of a slow drip.
It shares the exact code path the web route uses (app.similar_words), so a cached
explanation made here and one made on demand are identical.

    python generate_explanations.py           # fill in any missing explanations
    python generate_explanations.py --force   # re-generate all, overwriting

Prerequisites: run generate_embeddings.py first (explanations need the neighbour
vectors), and set ANTHROPIC_API_KEY (the explanation is a Claude call).

Cost/time note: this makes one Claude call per uncached word — at ~5k words that
is a few dollars once and takes a while (calls are sequential). Because the cache
lives on the shared `words` table, that is also the lifetime ceiling: every user
afterwards is served from the cache for free.
"""

import argparse

from app import app, similar_words
from models import Word


def generate(force=False):
    # An app context is required so SQLAlchemy knows which database to use.
    with app.app_context():
        words = Word.query.filter(Word.embedding.isnot(None)).order_by(Word.id).all()

        attempted = 0
        for word in words:
            # Resumable: a plain re-run skips words already explained, so a crash
            # (or hitting Ctrl-C) just picks up where it left off.
            if not force and word.nuance is not None:
                continue
            if force:
                word.nuance = None  # clear so similar_words regenerates it

            attempted += 1
            similar_words(word)  # computes neighbours + generates & commits nuance
            status = "ok" if word.nuance is not None else "FAILED (left blank to retry)"
            print(f"[{attempted}] {word.chinese}: {status}")

        have = Word.query.filter(Word.nuance.isnot(None)).count()
        print(f"Done. {have}/{len(words)} words now have an explanation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-generate word nuance explanations.")
    parser.add_argument(
        "--force", action="store_true", help="re-generate every explanation, overwriting"
    )
    generate(force=parser.parse_args().force)
