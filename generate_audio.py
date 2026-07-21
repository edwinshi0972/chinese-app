"""Pre-generate pronunciation clips for every word in the database.

Optional convenience script. The app generates clips lazily on first play, so
you never *need* to run this — but running it once warms the whole cache so no
review ever waits on a network round-trip. Shares the exact code path the web
route uses (`tts.ensure_audio`), so a clip made here and one made on demand are
identical.

    python generate_audio.py           # generate any missing clips
    python generate_audio.py --force   # re-generate all, overwriting existing

Because ensure_audio() skips words that already have a file, a plain re-run only
fills in the gaps.
"""

import argparse

import tts
from app import app
from models import Word


def generate(force=False):
    # An app context is required so SQLAlchemy knows which database to query.
    with app.app_context():
        words = Word.query.order_by(Word.id).all()
        made = 0
        for word in words:
            if force:
                # --force: drop the cached clip so ensure_audio rebuilds it.
                tts.audio_path_for(word.id).unlink(missing_ok=True)
            path = tts.audio_path_for(word.id)
            existed = path.exists()
            tts.ensure_audio(word)
            if not existed:
                made += 1

        print(f"{len(words)} words checked; generated {made} new clip(s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-generate word audio clips.")
    parser.add_argument(
        "--force", action="store_true", help="re-generate all clips, overwriting"
    )
    generate(force=parser.parse_args().force)
