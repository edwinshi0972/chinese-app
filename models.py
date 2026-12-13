"""SQLAlchemy models for the Chinese vocab trainer.

`db` is created here (unattached to any app) so other modules can import it
without a circular dependency. `app.py` attaches it with `db.init_app(app)`.
"""

from datetime import date, datetime, timezone

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

import srs  # pure module (no Flask/ORM imports), so this can't cause a cycle

db = SQLAlchemy()

# Schema changes are managed by Alembic (via Flask-Migrate) — see migrations/.
# When you change a model here, run `flask db migrate -m "..."` to draft a
# migration script, READ it, then `flask db upgrade` to apply it. Postgres always
# enforces foreign keys, so the old SQLite `PRAGMA foreign_keys=ON` hook is gone.

class User(UserMixin, db.Model):
    """An account. Owns a set of reviews (that user's study progress).

    UserMixin (Flask-Login) adds the few members Flask-Login expects on a user
    object: get_id() (returns str(self.id), which is what gets stored in the
    session cookie) and is_authenticated / is_active / is_anonymous.
    """

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    # unique=True -> Postgres rejects a second account with the same username.
    # String(30) -> Postgres type varchar(30): it rejects anything longer.
    username = db.Column(db.String(30), unique=True, nullable=False)
    # Never the password itself. Only a one-way hash of it (see set_password).
    password_hash = db.Column(db.String(255), nullable=False)
    # timezone=True -> Postgres "timestamptz": stores an exact moment in time.
    # lambda: the default is computed fresh on each insert, not once at import.
    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # user.reviews -> a list of this user's Review rows (the other side is Review.user).
    reviews = db.relationship("Review", back_populates="user")

    def set_password(self, password):
        """Hash `password` and store the hash. Werkzeug adds a random salt, so two
        users with the same password still get different hashes."""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        """True if `password` matches. It hashes the attempt the same way and compares."""
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f"<User {self.username}>"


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

    # Meaning embedding as raw float32 bytes, or NULL until generate_embeddings.py
    # has run. LargeBinary (not text) because a vector is compact binary, not a
    # string; nullable so every pre-Phase-6 row stays valid with embedding=NULL,
    # which is what keeps the migration painless. Serialized/read via similarity.py.
    embedding = db.Column(db.LargeBinary, nullable=True)

    # Cached RAG "nuance" paragraph (Phase 6), or NULL until the word is first
    # viewed. Generated lazily on the detail page from this word + its nearest
    # neighbours, then stored so we don't re-call Claude on every view (same
    # lazy-cache idea as the TTS clips). Text because it's a short paragraph.
    nuance = db.Column(db.Text, nullable=True)

    # Every user's review of this word: a list, since each user studying it has
    # their own row. Routes almost never want *all* of them, only the current
    # user's, so they query Review by (user_id, word_id) instead of reading this.
    # It's kept for queries like "words this user isn't studying yet":
    # ~Word.reviews.any(Review.user_id == ...).
    reviews = db.relationship("Review", back_populates="word")

    def __repr__(self):
        return f"<Word {self.chinese}>"


class Review(db.Model):
    """Personal spaced-repetition progress for a single word.

    Kept in its own table (not merged into `words`) because it is per-user,
    mutable state, whereas `words` is shared, read-only reference data.
    """

    __tablename__ = "reviews"

    # One review per (user, word): each user has at most one progress row per
    # word, but different users can each have their own row for the same word.
    # Named explicitly so migrations can refer to it (same lesson as the FK).
    __table_args__ = (
        db.UniqueConstraint("user_id", "word_id", name="uq_reviews_user_id_word_id"),
    )

    id = db.Column(db.Integer, primary_key=True)

    word_id = db.Column(db.Integer, db.ForeignKey("words.id"), nullable=False)

    # Who this progress belongs to. Required: every review has an owner.
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)

    # SM-2 state. These defaults are just the starting point for a new card;
    # Phase 3's srs.py is what actually updates them after each review.
    ease_factor = db.Column(db.Float, nullable=False, default=2.5)
    interval_days = db.Column(db.Integer, nullable=False, default=1)
    next_review_date = db.Column(db.Date, nullable=False, default=date.today)
    review_count = db.Column(db.Integer, nullable=False, default=0)
    last_reviewed = db.Column(db.Date, nullable=True)  # None until first review
    # The date this card was first reviewed ("introduced"). NULL means it's never
    # been reviewed — still a brand-new card. Fixed on the first grade (last_reviewed
    # moves every review; this doesn't), so the review route can count how many new
    # cards were introduced on a given day and cap new introductions per day.
    introduced_on = db.Column(db.Date, nullable=True)

    word = db.relationship("Word", back_populates="reviews")
    user = db.relationship("User", back_populates="reviews")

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

        Copies the four SM-2 fields back (`repetitions` -> `review_count`),
        stamps `last_reviewed = today`, and records `introduced_on` the first
        time the card is graded. Mutates the row but does NOT commit — the
        calling route owns the session/transaction.
        """
        self.ease_factor = state.ease_factor
        self.interval_days = state.interval_days
        self.next_review_date = state.next_review_date
        self.review_count = state.repetitions
        self.last_reviewed = today
        if self.introduced_on is None:  # first review -> when this card was introduced
            self.introduced_on = today
