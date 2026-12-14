"""Flask entry point for the Chinese vocab trainer.

Creates the app, attaches the database (tables come from the Alembic migrations,
not from here), sets up login, and defines the routes. Run locally with `flask run`.
"""

import os
from datetime import date

import markdown as markdown_lib
import numpy as np
from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from flask_wtf import CSRFProtect
from markupsafe import Markup

from flask_migrate import Migrate

import similarity
import srs
import tts
from cli import USERNAME_MAX_LEN, register_commands
from models import db, Review, User, Word

app = Flask(__name__)

# Which database to connect to. The default is the local Postgres server's
# `chinese_app` database ("postgresql+psycopg" = Postgres dialect, psycopg
# driver; no user/password because Homebrew's Postgres trusts local connections
# from your own Mac user). Production and tests override it via DATABASE_URL;
# flask-sqlalchemy binds the engine once at import, so overriding config after
# the fact wouldn't take — the env var is the only seam.
def _sqlalchemy_url(url):
    """Make a standard Postgres URL use the psycopg (v3) driver.

    Hosts like Neon hand out `postgresql://...` (or the older `postgres://...`).
    Given no driver name, SQLAlchemy assumes psycopg2, which we don't install;
    "postgresql+psycopg://" names the driver we do have. Other URLs pass through.
    """
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


app.config["SQLALCHEMY_DATABASE_URI"] = _sqlalchemy_url(
    os.environ.get("DATABASE_URL", "postgresql+psycopg://localhost/chinese_app")
)
# SQLAlchemy keeps a pool of open connections and reuses them. A remote server
# can silently close an idle one (Neon suspends the whole database after ~5 idle
# minutes), and reusing a dead connection fails the request. pool_pre_ping runs a
# tiny "SELECT 1" check when a connection is taken from the pool and reconnects if
# it's dead. That costs one extra round-trip per checkout, which is fine at this scale.
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"pool_pre_ping": True}

# Secret key that signs the session cookie and the CSRF tokens below. It must be
# a real, stable secret in production (supplied via the SECRET_KEY env var, e.g.
# a Fly secret); the dev fallback exists only so `flask run` works locally with
# no setup. Changing it invalidates every existing session and outstanding token.
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-not-for-production")

# App-wide CSRF protection. Flask-WTF requires each state-changing POST to carry
# a token that we issued and signed with SECRET_KEY, which stops another site
# from forging our study / reset / grade requests. Templates emit the token via
# {{ csrf_token() }}; the route tests set WTF_CSRF_ENABLED=False to post without it.
csrf = CSRFProtect(app)

# Bind the (previously unattached) db from models.py to THIS app and its config.
# This is the deferred-initialization pattern that avoids a circular import.
db.init_app(app)

# Registers the `flask db ...` commands (Alembic). The app no longer creates
# tables on startup: the schema comes only from the migration scripts in
# migrations/versions/, applied with `flask db upgrade`. That way laptop and
# production build their tables from the exact same, version-controlled steps.
migrate = Migrate(app, db)

# Adds `flask create-user`, `flask reset-password`, `flask claim-reviews` (cli.py).
register_commands(app)

# --- Login (Flask-Login) ----------------------------------------------------
# How a login "sticks": after a correct password, login_user(user) stores the
# user's id in Flask's session cookie, which is signed with SECRET_KEY so the
# browser can't edit it into someone else's id. On every later request,
# Flask-Login reads that id back and calls load_user() below to turn it into a
# User, available everywhere as `current_user` (also inside templates).
login_manager = LoginManager(app)
# Where @login_required sends logged-out visitors (it adds ?next=<page they wanted>).
login_manager.login_view = "login"
login_manager.login_message = "Please log in to study."


@login_manager.user_loader
def load_user(user_id):
    """Turn the id stored in the session cookie back into a User (or None if
    that user no longer exists, which logs the visitor out)."""
    return db.session.get(User, int(user_id))


@app.template_filter("markdown")
def render_markdown(text):
    """Render a Markdown string to safe HTML for templates.

    Claude's nuance explanations come back as light Markdown (a lead sentence
    plus one bullet per neighbour), so we convert to HTML here and wrap it in
    Markup so Jinja doesn't escape it. The input is model-generated, never user
    input, so treating it as trusted HTML is acceptable for this single-user app.
    """
    if not text:
        return ""
    return Markup(markdown_lib.markdown(text))


@app.route("/")
def index():
    """Home page: a simple landing that points into the two main flows."""
    return render_template("index.html")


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


# How many meaning-similar neighbours to show on a word's detail page.
SIMILAR_K = 5

# The embedding matrix never changes after generate_embeddings.py runs, so we
# build it once and keep it in memory rather than reloading ~5k vectors per
# request: a (N, 384) float32 matrix, the parallel word-id list (row i -> id),
# and the reverse id -> row lookup.
_embedding_cache = None


def get_embedding_cache():
    """Return (matrix, word_ids, index_of), building and memoizing on first use.

    Only words that actually have an embedding are included; ordering by id makes
    row i correspond to word_ids[i].

    The matrix is L2-normalized here, once. The embeddings are fixed after
    generate_embeddings.py runs, so normalizing at build time lets every later
    cosine_top_k query skip re-normalizing all ~5k rows and run as a single dot
    product (it's called with matrix_is_normalized=True below).
    """
    global _embedding_cache
    if _embedding_cache is None:
        words = Word.query.filter(Word.embedding.isnot(None)).order_by(Word.id).all()
        matrix = np.array([similarity.from_blob(w.embedding) for w in words], dtype="float32")
        # Guard the empty case: with no embedded words the array is 1-D (shape
        # (0,)) and `axis=1` would raise. neighbours_for never scans an empty
        # matrix (its index_of is empty), so leaving it un-normalized is safe.
        if words:
            matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        word_ids = [w.id for w in words]
        index_of = {wid: i for i, wid in enumerate(word_ids)}
        _embedding_cache = (matrix, word_ids, index_of)
    return _embedding_cache


def reset_embedding_cache():
    """Drop the cached matrix so it rebuilds on next use.

    Used by tests, whose seeded rows differ from one test to the next; the real
    app never needs this because the embeddings are fixed after the batch script.
    """
    global _embedding_cache
    _embedding_cache = None


def neighbours_for(word):
    """Return up to SIMILAR_K meaning-nearest Word rows for `word`, ranked.

    The pure retrieval half of the "similar words" feature, factored out so the
    detail route (`similar_words`) and the batch warm script build neighbours the
    same way. Returns [] if the word has no embedding (or predates the cache).
    """
    if word.embedding is None:
        return []

    matrix, word_ids, index_of = get_embedding_cache()
    if word.id not in index_of:  # cache predates this word (not expected in prod)
        return []

    target_index = index_of[word.id]
    # The cached matrix is already L2-normalized (see get_embedding_cache), so
    # tell cosine_top_k to skip the per-query renormalization.
    top = similarity.cosine_top_k(
        matrix[target_index], matrix, k=SIMILAR_K, exclude_index=target_index,
        matrix_is_normalized=True,
    )
    # exclude_index masks the target's own score, but if there are fewer than
    # SIMILAR_K other embedded words it can still slip in — drop it defensively.
    neighbour_ids = [word_ids[i] for i, _score in top if word_ids[i] != word.id]

    # One IN query, then re-sort to the ranking (SQL IN returns arbitrary order).
    by_id = {w.id: w for w in Word.query.filter(Word.id.in_(neighbour_ids)).all()}
    return [by_id[i] for i in neighbour_ids]


def similar_words(word):
    """Return (neighbours, nuance) for `word`.

    `neighbours` is up to SIMILAR_K meaning-nearest Word rows in ranked order;
    `nuance` is a Claude-generated paragraph on the difference between them,
    generated lazily on first view and cached on `word.nuance` so later views are
    instant. Returns ([], None) if the word has no embedding. A Claude failure
    (no API key, network down) degrades to the neighbour list with no explanation
    and leaves `word.nuance` NULL so a later view can retry.
    """
    neighbours = neighbours_for(word)
    if not neighbours:
        return [], None

    if word.nuance is None:
        try:
            word.nuance = similarity.explain_nuance(word, neighbours)
            db.session.commit()
        except Exception:
            db.session.rollback()  # leave nuance NULL; the page still lists neighbours

    return neighbours, word.nuance


@app.route("/words/<int:word_id>")
def word_detail(word_id):
    """Show one word in full, including its review status if it has one.

    <int:word_id> is a URL converter: Flask only matches integer paths here and
    passes the value in as word_id (so /words/abc won't match this route).
    """
    # get_or_404 fetches by primary key, or aborts with a 404 page if there's no
    # such word — saves us writing the "if None: not found" check by hand.
    word = db.get_or_404(Word, word_id)
    neighbours, _nuance = similar_words(word)  # template reads word.nuance directly
    review = my_review(word.id) if current_user.is_authenticated else None
    return render_template("word_detail.html", word=word, neighbours=neighbours, review=review)


@app.route("/words/<int:word_id>/audio")
def word_audio(word_id):
    """Serve the pronunciation clip for a word, generating it on first request.

    Lazy pipeline: tts.ensure_audio() synthesizes+caches the mp3 the first time
    it's asked for, then serves straight off disk on every later hit. It's a GET
    even though the first call writes a file, because that write is an idempotent
    cache fill (same input -> same file), which a GET is allowed to do.
    """
    word = db.get_or_404(Word, word_id)
    path = tts.ensure_audio(word)
    return send_file(path, mimetype="audio/mpeg")


# The two routes below CHANGE data, so they only accept POST, never GET. A GET
# should be safe to repeat (browsers prefetch and cache them); writes must not
# ride on GET. After handling the write we redirect back to the detail page --
# the Post/Redirect/Get pattern -- so refreshing the page doesn't resubmit.
#
# CSRF is enforced app-wide by the CSRFProtect(app) above: each form carries a
# {{ csrf_token() }} hidden field, and a POST without a valid token is rejected.

def my_review(word_id):
    """The current user's Review of this word, or None if they aren't studying it."""
    return Review.query.filter_by(user_id=current_user.id, word_id=word_id).first()


@app.route("/words/<int:word_id>/study", methods=["POST"])
@login_required
def start_study(word_id):
    """Start studying a word by creating its review record."""
    word = db.get_or_404(Word, word_id)
    if my_review(word.id) is None:
        db.session.add(Review(word=word, user_id=current_user.id))
        db.session.commit()
    return redirect(url_for("word_detail", word_id=word_id))


@app.route("/words/<int:word_id>/reset", methods=["POST"])
@login_required
def reset_study(word_id):
    """Remove a word from the study list by deleting its review record."""
    review = my_review(word_id)
    if review is not None:
        db.session.delete(review)
        db.session.commit()
    return redirect(url_for("word_detail", word_id=word_id))


@app.route("/study/level/<int:level>", methods=["POST"])
@login_required
def start_study_level(level):
    """Add every not-yet-studied word in an HSK level to the study list at once.

    The bulk version of start_study: create a Review for each word in `level`
    that doesn't already have one. Words this user is already studying are skipped 
    (~Word.reviews.any(...) is a NOT EXISTS), so clicking twice is harmless.
    """
    words = Word.query.filter(
        Word.hsk_level == level,
        ~Word.reviews.any(Review.user_id == current_user.id)
    ).all()
    for word in words:
        db.session.add(Review(word=word, user_id=current_user.id))
    db.session.commit()

    if words:
        flash(f"Added {len(words)} word{'' if len(words) == 1 else 's'} "
              f"from HSK {level} to your study list.")
    else:
        flash(f"All HSK {level} words are already in your study list.")
    return redirect(url_for("words", level=level))


# --- Review session (Phase 4) ----------------------------------------------

# SM-2 grades recall 0-5, but that scale is awkward to present. Instead the UI
# shows four named buttons and we map each to a quality here, so the 0-5 detail
# stays out of the template. The one hard constraint: "Again" must map below
# srs.PASSING_QUALITY (3) so it counts as a lapse and resets the card.
BUTTON_QUALITY = {
    "again": 2,  # failed to recall -> lapse
    "hard": 3,   # recalled, but with real effort
    "good": 4,   # recalled correctly (the "normal pass")
    "easy": 5,   # recalled instantly
}


# How many brand-new (never-reviewed) cards to introduce per calendar day. Actual
# reviews of already-seen cards are never capped — only new introductions are, so
# bulk-adding a whole HSK level doesn't dump the entire level on you at once.
NEW_CARDS_PER_DAY = 20


@app.route("/review")
@login_required
def review():
    """Serve the next card to review today, and the count of what's due.

    Two kinds of card are due:
      * Reviews — cards seen before (introduced_on set) whose next_review_date has
        arrived. Never capped: the SM-2 scheduler decided these are due.
      * New cards — never-reviewed cards (introduced_on NULL) that are ready
        (next_review_date <= today, which is the default for a freshly added
        word). Capped at NEW_CARDS_PER_DAY *introductions* per day.

    Reviews are served first (clearing what's genuinely due), then new cards while
    the daily budget lasts. Grading redirects back here, which serves the next
    one; grading a new card stamps introduced_on=today, which shrinks the budget.
    """
    today = date.today()

    due_reviews = Review.query.filter(
        Review.user_id == current_user.id,
        Review.introduced_on.isnot(None), 
        Review.next_review_date <= today,
    )
    new_cards = Review.query.filter(
        Review.user_id == current_user.id,
        Review.introduced_on.is_(None), 
        Review.next_review_date <= today,
    )

    # Budget = the daily cap minus new cards already introduced today.
    introduced_today = Review.query.filter(
        Review.user_id == current_user.id,
        Review.introduced_on == today,
    ).count()

    new_budget = max(0, NEW_CARDS_PER_DAY - introduced_today)

    # word_id is a stable tie-break so equal due-dates come out in a fixed order.
    card = due_reviews.order_by(Review.next_review_date, Review.word_id).first()
    if card is None and new_budget > 0:
        card = new_cards.order_by(Review.word_id).first()

    due_count = due_reviews.count() + min(new_budget, new_cards.count())
    return render_template("review.html", card=card, due_count=due_count)


@app.route("/review/<int:word_id>/grade", methods=["POST"])
@login_required
def grade(word_id):
    """Grade the card for `word_id`, reschedule it, and move to the next card.

    This is the one place the DB<->scheduler seam runs: load the row, hand its
    state to the pure srs.schedule(), then write the result back. Post/Redirect/
    Get (redirect to /review) means a refresh won't re-grade the same card.
    """
    # The form posts a rating NAME ("good"), not a raw 0-5. An unknown value is
    # a malformed request, so reject it rather than guessing a quality.
    quality = BUTTON_QUALITY.get(request.form.get("rating"))
    if quality is None:
        abort(400)

    review_row = Review.query.filter_by(word_id=word_id, user_id=current_user.id).first_or_404()
    today = date.today()
    graded = srs.schedule(review_row.to_card_state(), quality, today)
    review_row.apply(graded, today)
    db.session.commit()

    return redirect(url_for("review"))


# --- Accounts: signup / login / logout (Phase 8) ------------------------------
# Each form page is one route handling two HTTP methods:
#   GET  -> someone opened the page: show the empty form.
#   POST -> someone submitted the form: read request.form, check it, then either
#           redirect (success) or re-show the form with an error (failure).
# Errors are shown with flash(...), which base.html already renders.

MIN_PASSWORD_LEN = 8


@app.route("/signup", methods=["GET", "POST"])
def signup():
    """Create an account, then log the new user straight in."""
    if request.method == "GET":
        return render_template("signup.html")

    # request.form holds the submitted fields, keyed by each <input>'s name="".
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    # TODO (you). Syntax you'll need:
    #
    #   Reject bad input. Each check: flash a message, re-show the form, stop.
    #   Passing username=username refills the username box so they don't retype it.
    #       if not username:
    #           flash("Pick a username.")
    #           return render_template("signup.html", username=username)
    #   Checks to write, in this style:
    #     - username empty
    #     - username longer than USERNAME_MAX_LEN (30); len(username) gives the length
    #     - password shorter than MIN_PASSWORD_LEN (8)
    #     - username already taken:
    #           User.query.filter_by(username=username).first() is not None
    #
    #   All good -> create the user. Same three lines as `flask create-user` in cli.py:
    #       user = User(username=username)
    #       user.set_password(password)
    #       db.session.add(user)
    #       db.session.commit()
    #
    #   Log them in and send them somewhere useful:
    #       login_user(user)
    #       return redirect(url_for("index"))
    
    if not username:
        flash("Pick a username.")
        return render_template("signup.html", username=username)

    if len(username) > USERNAME_MAX_LEN:
        flash("Username too long. Pick another username.")
        return render_template("signup.html", username=username)

    if len(password) < MIN_PASSWORD_LEN:
        flash(f"Password must be at least {MIN_PASSWORD_LEN} characters. Pick another password.")
        return render_template("signup.html", username=username)

    if User.query.filter_by(username=username).first() is not None:
        flash("Username already taken. Pick another username.")
        return render_template("signup.html", username=username)

    # all checks passed, create user
    user = User(username=username)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()

    login_user(user)
    return redirect(url_for("index"))


@app.route("/login", methods=["GET", "POST"])
def login():
    """Check a username + password and start a logged-in session."""
    if request.method == "GET":
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    # TODO (you):
    #   1. Look up the user by username (same .filter_by(...).first() as above;
    #      gives None if there's no such user).
    #   2. If there's no user OR user.check_password(password) is False:
    #          flash("Wrong username or password.")
    #          return render_template("login.html", username=username)
    #      Use ONE message for both cases. Saying "no such user" separately would
    #      tell an attacker which usernames exist.
    #   3. Otherwise: login_user(user), then redirect to url_for("review").
    user = User.query.filter_by(username=username).first() 

    if (user is None) or (not user.check_password(password)):
        flash("Wrong username or password.")
        return render_template("login.html", username=username)

    login_user(user)
    return redirect(url_for("review"))    


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    """End the session. POST (a button), not a plain link: a GET link could be
    triggered by another site embedding it, logging you out without asking."""
    # TODO (you): two lines. logout_user() clears the session, then redirect to
    # url_for("index").
    logout_user()
    return redirect(url_for("index"))
