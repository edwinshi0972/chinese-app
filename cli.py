"""Account-admin commands, run from the terminal as `flask <command>`.

    flask create-user <username>      # prompts for the password (hidden, typed twice)
    flask reset-password <username>   # the "forgot password" path, since there's no email
    flask claim-reviews <username>    # one-off: give ownerless reviews to a user

Flask's CLI is built on Click: `@app.cli.command("name")` turns a function into a
`flask name` command, and `@click.argument` / `@click.option` declare its inputs.
Commands registered on the app run inside an app context automatically, so the
database is usable with no `with app.app_context():` here.

They live in their own module (instead of app.py) because they're admin tools,
not web routes; app.py just calls register_commands(app).
"""

import click
from sqlalchemy import update

from models import db, Review, User

USERNAME_MAX_LEN = 30  # must match String(30) on User.username


def _ask_password():
    """Prompt for a password without echoing it, asking twice to catch typos."""
    return click.prompt("Password", hide_input=True, confirmation_prompt=True)


def register_commands(app):
    @app.cli.command("create-user")
    @click.argument("username")
    def create_user(username):
        """Create an account from the terminal."""
        if len(username) > USERNAME_MAX_LEN:
            raise click.ClickException(f"Username must be at most {USERNAME_MAX_LEN} characters.")
        if User.query.filter_by(username=username).first():
            raise click.ClickException(f"User '{username}' already exists.")

        user = User(username=username)
        user.set_password(_ask_password())
        db.session.add(user)
        db.session.commit()
        click.echo(f"Created user '{username}' (id {user.id}).")

    @app.cli.command("reset-password")
    @click.argument("username")
    def reset_password(username):
        """Set a new password for an existing account."""
        user = User.query.filter_by(username=username).first()
        if user is None:
            raise click.ClickException(f"No user '{username}'.")

        user.set_password(_ask_password())
        db.session.commit()
        click.echo(f"Password updated for '{username}'.")

    @app.cli.command("claim-reviews")
    @click.argument("username")
    def claim_reviews(username):
        """Assign every review with no owner (user_id IS NULL) to `username`.

        TODO (you) — the backfill step of expand -> backfill -> contract:

          1. Look up the user, and stop with an error if it doesn't exist.
             Same pattern as reset_password above:
                 user = User.query.filter_by(username=username).first()
                 if user is None:
                     raise click.ClickException(f"No user '{username}'.")

          2. Update all ownerless reviews in ONE SQL statement. SQLAlchemy's
             update() builds  UPDATE reviews SET user_id = ... WHERE user_id IS NULL:
                 result = db.session.execute(
                     update(Review)
                     .where(Review.user_id.is_(None))   # .is_(None) -> SQL "IS NULL"
                     .values(user_id=user.id)
                 )
             (Why not `== None`? In SQL, NULL = NULL is never true, so SQL needs
             the special IS NULL. .is_(None) generates exactly that.)

          3. db.session.commit() to save it.

          4. Report how many rows changed. `result.rowcount` is the number of
             rows the UPDATE touched:
                 click.echo(f"Assigned {result.rowcount} reviews to '{username}'.")
        """
        user = User.query.filter_by(username=username).first()
        if user is None:
            raise click.ClickException(f"No user '{username}'.")

        result = db.session.execute(update(Review).where(Review.user_id.is_(None)).values(user_id=user.id))

        db.session.commit()

        click.echo(f"Assigned {result.rowcount} reviews to '{username}'.")
