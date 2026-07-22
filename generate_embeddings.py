"""Generate meaning embeddings for every word in the database.

A one-off *setup* script, like load_hsk.py — not a web route. It reads each
word, embeds its meaning with the local sentence-transformer in similarity.py,
and stores the vector as bytes on words.embedding.

    python generate_embeddings.py           # embed any words still missing one
    python generate_embeddings.py --force   # re-embed everything

The default run is RESUMABLE: it only touches rows where embedding IS NULL, so
if it crashes (or you reload the dataset later) a plain re-run just fills the
gap. --force re-embeds all rows from scratch.

Requires the Phase 6 deps (numpy, sentence-transformers) — see requirements.txt.
The first run downloads the model (~120 MB), then it's cached on disk.
"""

import argparse

import similarity
from app import app
from models import db, Word

# Embed this many words per encode() call before committing. Batching is much
# faster than one word at a time; committing per chunk is what makes a crash
# resumable — everything already embedded stays saved.
CHUNK_SIZE = 256


def compose_text(word) -> str:
    """The text we actually embed: hanzi + English gloss, no pinyin.

    English carries the meaning signal; pinyin is phonetic and would leak
    sound-similarity into a meaning-similarity feature, so it's left out.
    """
    return f"{word.chinese}: {word.english}"


def generate(force=False):
    # An app context is required so SQLAlchemy knows which database to query.
    with app.app_context():
        # Pick the rows to embed. --force does all of them; a normal run does
        # only the ones still missing an embedding (the resumable path).
        query = Word.query.order_by(Word.id)
        if not force:
            query = query.filter(Word.embedding.is_(None))
        words = query.all()

        print(f"{len(words)} word(s) to embed.")

        for start in range(0,len(words), CHUNK_SIZE):
            chunk = words[start:start + CHUNK_SIZE]
            texts = [compose_text(w) for w in chunk]
            vecs = similarity.embed_texts(texts)
            for w, vec in zip(chunk, vecs):
                w.embedding = similarity.to_blob(vec)
            db.session.commit()
            print(f"Embedded {start + len(chunk)} / {len(words)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate word meaning embeddings.")
    parser.add_argument(
        "--force", action="store_true", help="re-embed every word, not just missing ones"
    )
    generate(force=parser.parse_args().force)
