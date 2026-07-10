"""Load the HSK vocabulary dataset into the `words` table.

This is a one-off *setup* script, not a web route: populating ~5k rows is a task
you run once when setting up the database, not something a user triggers over
HTTP. Run it with the project's virtualenv:

    python load_hsk.py            # load once (no-op if already loaded)
    python load_hsk.py --force    # clear existing words and reload

Data source: drkameleon/complete-hsk-vocabulary (MIT), vendored at
data/complete.min.json. See data/README.md for provenance.
"""

import argparse
import json
from pathlib import Path

from app import app
from models import db, Word

# Resolve the data file relative to THIS script, so it works regardless of the
# directory you run the script from.
DATA_FILE = Path(__file__).parent / "data" / "complete.min.json"


def old_hsk_level(entry):
    """Return the word's old-HSK level as an int 1-6, or None if the word is
    not part of the old HSK 1-6 list.

    Levels are stored as tags like "o1".."o6" (old HSK) alongside "n1".."n7"
    (new HSK 3.0). A few words carry more than one old tag; we take the lowest,
    i.e. the earliest level at which a learner first meets the word.
    """
    levels = [int(tag[1:]) for tag in entry["l"] if tag.startswith("o")]
    return min(levels) if levels else None


def build_words(raw):
    """Transform raw dataset entries into Word objects (old HSK 1-6 only)."""
    words = []
    for entry in raw:
        level = old_hsk_level(entry)
        if level is None:
            continue  # not in old HSK 1-6 — skip it

        # A handful of entries list several "forms" (traditional variants or
        # alternate readings). We keep the primary form; documented simplification.
        form = entry["f"][0]

        words.append(
            Word(
                chinese=entry["s"],                 # simplified hanzi
                pinyin=form["i"]["y"],              # diacritic pinyin, e.g. "ài"
                english="; ".join(form["m"]),       # join all senses
                hsk_level=level,
            )
        )
    return words


def load(force=False):
    # An app context is required so SQLAlchemy knows which app's database to use.
    with app.app_context():
        existing = Word.query.count()
        if existing and not force:
            print(
                f"words table already has {existing} rows; nothing to do. "
                "Re-run with --force to clear and reload."
            )
            return
        if existing and force:
            print(f"--force: deleting {existing} existing rows...")
            Word.query.delete()
            db.session.commit()

        raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        words = build_words(raw)
        db.session.add_all(words)
        db.session.commit()
        print(f"Loaded {len(words)} words into the database.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load HSK vocab into the DB.")
    parser.add_argument(
        "--force", action="store_true", help="clear existing words and reload"
    )
    load(force=parser.parse_args().force)
