"""Flask entry point for the Chinese vocab trainer.

Creates the app, attaches the database, ensures the tables exist, and defines
the routes. Run locally with `flask run`.
"""

from flask import Flask, render_template, request

from models import db, Word

app = Flask(__name__)

# Where the SQLite file lives. A relative path is resolved inside Flask's
# instance/ folder (which we gitignore), so the DB is treated as generated data.
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///words.db"

# Bind the (previously unattached) db from models.py to THIS app and its config.
# This is the deferred-initialization pattern that avoids a circular import.
db.init_app(app)

# Turn the model definitions into real tables. create_all() only creates tables
# that don't already exist, so it's safe on every startup. It needs an app
# context so SQLAlchemy knows which app's database to build.
with app.app_context():
    db.create_all()


@app.route("/")
def index():
    """Home page: prove the wiring works by showing the current word count
    and a small sample from the database."""
    word_count = Word.query.count()
    sample = Word.query.order_by(Word.hsk_level, Word.id).limit(20).all()
    return render_template("index.html", word_count=word_count, sample=sample)


# How many words to show per page in the browse view.
WORDS_PER_PAGE = 50


@app.route("/words")
def words():
    """Browse vocabulary, optionally filtered by HSK level, one page at a time.

    Reads two query-string parameters:
      ?level=<1-6>  optional HSK level filter (absent = all levels)
      ?page=<n>     which page of results (defaults to 1)
    """
    # request.args holds the URL query string. type=int coerces and, if the
    # value is missing or non-numeric, falls back to the default (None here).
    level = request.args.get("level", type=int)
    page = request.args.get("page", default=1, type=int)

    query = Word.query
    if level:
        # Uses the hsk_level index we added in Phase 1.
        query = query.filter_by(hsk_level=level)
    query = query.order_by(Word.hsk_level, Word.pinyin)

    # paginate() runs a windowed query (LIMIT/OFFSET) plus a count, and returns
    # a Pagination object with .items and navigation helpers. error_out=False
    # makes an out-of-range page return empty instead of a 404.
    pagination = query.paginate(page=page, per_page=WORDS_PER_PAGE, error_out=False)

    return render_template(
        "words.html", pagination=pagination, words=pagination.items, level=level
    )


@app.route("/words/<int:word_id>")
def word_detail(word_id):
    """Show one word in full, including its review status if it has one.

    <int:word_id> is a URL converter: Flask only matches integer paths here and
    passes the value in as word_id (so /words/abc won't match this route).
    """
    # get_or_404 fetches by primary key, or aborts with a 404 page if there's no
    # such word — saves us writing the "if None: not found" check by hand.
    word = db.get_or_404(Word, word_id)
    return render_template("word_detail.html", word=word)
