"""SQLAlchemy models for the Chinese vocab trainer.

`db` is created here (unattached to any app) so other modules can import it
without a circular dependency. `app.py` attaches it with `db.init_app(app)`.
"""

import sqlite3
from datetime import date

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import event
from sqlalchemy.engine import Engine

import srs  # pure module (no Flask/ORM imports), so this can't cause a cycle

db = SQLAlchemy()


# SQLite does NOT enforce foreign keys unless told to, per-connection. This runs
# `PRAGMA foreign_keys=ON` on every new SQLite connection so the database itself
# rejects orphaned reviews (a review pointing at a missing word). The isinstance
# guard means it only fires for SQLite, so other databases are unaffected.
@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, connection_record):
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


class Word(db.Model):
    """One vocabulary entry from the HSK dataset.

    This is shared reference data, loaded once from the dataset. Personal
    review progress lives in a separate `reviews` table (added in Phase 2),
    so we never mix "what the word is" with "how well I know it".
    """

    __tablename__ = "words"

    id = db.Column(db.Integer, primary_key=True)
    chinese = db.Column(db.String, nullable=False)
    pinyin = db.Column(db.String, nullable=False)
    english = db.Column(db.String, nullable=False)
    # Indexed because browsing/filtering by HSK level is a core use case.
    hsk_level = db.Column(db.Integer, nullable=False, index=True)

    # One-to-one link to personal review progress. uselist=False makes
    # `word.review` a single Review (or None), not a list. A word has no review
    # until you first study it (created lazily in Phase 2's write actions).
    review = db.relationship("Review", back_populates="word", uselist=False)

    def __repr__(self):
        return f"<Word {self.chinese}>"


class Review(db.Model):
    """Personal spaced-repetition progress for a single word.

    Kept in its own table (not merged into `words`) because it is per-user,
    mutable state, whereas `words` is shared, read-only reference data. One row
    per word for now — effectively one-to-one, since this is a single-user app.
    A multi-user version would drop the uniqueness and add a user_id.
    """

    __tablename__ = "reviews"

    id = db.Column(db.Integer, primary_key=True)
    # unique=True enforces the one-to-one: a word can't have two review rows.
    word_id = db.Column(
        db.Integer, db.ForeignKey("words.id"), unique=True, nullable=False
    )

    # SM-2 state. These defaults are just the starting point for a new card;
    # Phase 3's srs.py is what actually updates them after each review.
    ease_factor = db.Column(db.Float, nullable=False, default=2.5)
    interval_days = db.Column(db.Integer, nullable=False, default=1)
    next_review_date = db.Column(db.Date, nullable=False, default=date.today)
    review_count = db.Column(db.Integer, nullable=False, default=0)
    last_reviewed = db.Column(db.Date, nullable=True)  # None until first review

    word = db.relationship("Word", back_populates="review")

    def __repr__(self):
        return f"<Review word_id={self.word_id} next={self.next_review_date}>"

    # --- Translation to/from srs.CardState (Phase 4) -----------------------
    # These are the whole seam between the DB and the pure scheduler: they keep
    # srs.py free of ORM knowledge and keep the column<->field mapping (the only
    # rename is review_count <-> repetitions) in one place, next to the columns.

    def to_card_state(self) -> srs.CardState:
        """Read this row's SM-2 columns into a pure `CardState` for `srs`.

        The only non-obvious mapping is `review_count` -> `repetitions` (the
        SM-2 "n"). `last_reviewed` has no CardState counterpart — it's
        bookkeeping, not a scheduling input — so it is not read here.
        """
        return srs.CardState(
            repetitions = self.review_count,
            ease_factor = self.ease_factor,
            interval_days = self.interval_days,
            next_review_date = self.next_review_date
        )

    def apply(self, state: srs.CardState, today: date) -> None:
        """Write a graded `CardState` back onto this row, in place.

        Copies the four SM-2 fields back (`repetitions` -> `review_count`) and
        stamps `last_reviewed = today`. Mutates the row but does NOT commit —
        the calling route owns the session/transaction.
        """
        self.ease_factor = state.ease_factor
        self.interval_days = state.interval_days
        self.next_review_date = state.next_review_date
        self.review_count = state.repetitions
        self.last_reviewed = today
