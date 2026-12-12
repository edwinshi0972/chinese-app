"""One-off: copy all data from the old SQLite file into Postgres.

Run once, after `flask db upgrade` has created the (empty) tables in Postgres:

    python migrate_sqlite_to_postgres.py

Source: instance/words.db (SQLite). Destination: whatever the app is configured
for (DATABASE_URL, defaulting to the local `chinese_app` Postgres database), so
the same script can later load production by pointing DATABASE_URL elsewhere.

Rows are copied with their ids unchanged, so reviews.word_id still points at the
same words. Tables are copied with SQLAlchemy *Core* (Table objects + select /
insert) rather than ORM objects: this is a bulk table-to-table copy, and Core
works with plain row dicts without building thousands of Word objects.
"""

import sys
from pathlib import Path

from sqlalchemy import create_engine, func, insert, select, text

from app import app
from models import db, Word, Review
from similarity import from_blob  # verify an embedding survived the trip

SQLITE_PATH = Path(__file__).parent / "instance" / "words.db"

# Parents before children: reviews.word_id references words.id, so Postgres's
# foreign key rejects a review whose word hasn't been inserted yet.
TABLES = [Word.__table__, Review.__table__]


def copy_table(src_conn, table):
    # Copy every row of `table` from the SQLite connection into Postgres.

    rows = src_conn.execute(select(table)).mappings().all()
    result = db.session.execute(insert(table), rows)
    return len(rows)


def reset_sequence(table):
    # Point table's id sequence past the highest copied id.

    max_id = db.session.scalar(select(func.max(table.c.id)))

    if max_id is None:
        return 

    db.session.execute(
        text("SELECT setval(pg_get_serial_sequence(:table, 'id'), :max_id)"),
        {"table": table.name, "max_id": max_id},
    )


def verify(src_conn):
    """Check the copy: row counts match, and an embedding decodes intact.

    TODO (you):
      - For each table, compare the SQLite count (src_conn.scalar(...)) with the
        Postgres count (db.session.scalar(...)), using
        select(func.count()).select_from(table), and print both.
      - Fetch one Word that has an embedding from Postgres, decode it with
        from_blob(), and print its shape (should be (384,) for MiniLM).
    Return True if everything matches.
    """
    ok = True
    for table in TABLES:
        count_query = select(func.count()).select_from(table)
        sqlite_count = src_conn.scalar(count_query)
        pg_count = db.session.scalar(count_query)
        print(f"{table.name}: sqlite={sqlite_count} postgres = {pg_count}")
        if sqlite_count != pg_count:
            ok = False

    word = Word.query.filter(Word.embedding.isnot(None)).first()
    vector = from_blob(word.embedding)
    print(f"embedding for {word.chinese}: shape {vector.shape}")
    if vector.shape != (384,):
        ok = False
    return ok


def main():
    if not SQLITE_PATH.exists():
        sys.exit(f"No SQLite database at {SQLITE_PATH}")

    src_engine = create_engine(f"sqlite:///{SQLITE_PATH}")

    with app.app_context(), src_engine.connect() as src_conn:
        # Safety: refuse to run twice (it would hit duplicate-id errors anyway,
        # but a clear message beats a stack trace).
        if db.session.scalar(select(func.count()).select_from(Word.__table__)):
            sys.exit("Postgres `words` already has rows — refusing to copy again.")

        for table in TABLES:
            n = copy_table(src_conn, table)
            print(f"copied {n} rows into {table.name}")
        for table in TABLES:
            reset_sequence(table)
        db.session.commit()

        ok = verify(src_conn)
        print("OK" if ok else "MISMATCH — check the counts above")


if __name__ == "__main__":
    main()
