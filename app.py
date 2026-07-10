"""Flask entry point for the Chinese vocab trainer.

Creates the app, attaches the database, ensures the tables exist, and defines
the routes. Run locally with `flask run`.
"""

from flask import Flask, render_template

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
