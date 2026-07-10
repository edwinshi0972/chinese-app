"""SQLAlchemy models for the Chinese vocab trainer.

`db` is created here (unattached to any app) so other modules can import it
without a circular dependency. `app.py` attaches it with `db.init_app(app)`.
"""

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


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

    def __repr__(self):
        return f"<Word {self.chinese}>"
