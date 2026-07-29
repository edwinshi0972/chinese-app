"""Warm the nuance cache in bulk via the Message Batches API.

Faster and ~50% cheaper than the per-word loop in generate_explanations.py:
Anthropic processes every request server-side and asynchronously, so this
survives the local process dying — unlike the sequential script, a laptop going
to sleep mid-run doesn't lose the work.

Resumable in two ways:
  * Only words that have an embedding but no cached nuance are included, so
    re-running never regenerates an explanation that already exists.
  * The in-flight batch id is saved to instance/nuance_batch_id. If you Ctrl-C
    (or the machine sleeps) while polling, just run it again: it reattaches to
    the same batch instead of resubmitting, then writes whatever has finished.

Flow: build one request per un-explained word (its prompt keyed by word id) ->
submit the batch -> poll until it ends -> write each result back onto the word.

Prereqs: run generate_embeddings.py first, and set ANTHROPIC_API_KEY.
"""

import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

import similarity
from app import app, neighbours_for
from models import db, Word

# Remembers the in-flight batch so an interrupted run can reattach instead of
# resubmitting (and double-paying). Lives under instance/, which is gitignored.
BATCH_ID_FILE = Path("instance/nuance_batch_id")


def build_requests():
    """One batch Request per un-explained word: its prompt, keyed by word id.

    custom_id is "word-<id>" so results (which come back in arbitrary order) can
    be matched to the right row. Shares neighbours_for() with the web route, so a
    batch-generated explanation is grounded in exactly the same neighbours a live
    view would use.
    """
    remaining = (
        Word.query.filter(Word.embedding.isnot(None), Word.nuance.is_(None))
        .order_by(Word.id)
        .all()
    )
    requests = []
    for word in remaining:
        neighbours = neighbours_for(word)
        if not neighbours:
            continue
        requests.append(
            Request(
                custom_id=f"word-{word.id}",
                params=MessageCreateParamsNonStreaming(
                    model=similarity.EXPLAIN_MODEL,
                    max_tokens=1024,
                    system=similarity.EXPLAIN_SYSTEM,
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": similarity._build_prompt(word, neighbours)}],
                ),
            )
        )
    return requests


def submit(client):
    """Create the batch, remember its id, and return it (or None if nothing to do)."""
    requests = build_requests()
    if not requests:
        print("Nothing to do — every embedded word already has a nuance.")
        return None
    print(f"Submitting a batch of {len(requests)} requests...")
    batch = client.messages.batches.create(requests=requests)
    BATCH_ID_FILE.write_text(batch.id)
    print(f"Submitted batch {batch.id} (saved to {BATCH_ID_FILE}).")
    return batch.id


def poll_and_write(client, batch_id):
    """Wait for the batch to finish, then write each explanation onto its word."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            break
        c = batch.request_counts
        print(f"  {batch.processing_status}: processing={c.processing} succeeded={c.succeeded} errored={c.errored}")
        time.sleep(30)

    ok = failed = 0
    for result in client.messages.batches.results(batch_id):
        word_id = int(result.custom_id.split("-", 1)[1])
        if result.result.type == "succeeded":
            text = "".join(
                b.text for b in result.result.message.content if b.type == "text"
            )
            word = db.session.get(Word, word_id)
            if word is not None and text:
                word.nuance = text
                ok += 1
                if ok % 500 == 0:  # commit periodically so a crash keeps progress
                    db.session.commit()
                    print(f"  ...{ok} written")
        else:
            failed += 1  # errored/expired/canceled — stays NULL, retried next run
    db.session.commit()
    print(f"Done. Wrote {ok} explanations; {failed} did not succeed (retry by re-running).")


def main():
    client = anthropic.Anthropic()
    with app.app_context():
        if BATCH_ID_FILE.exists():
            batch_id = BATCH_ID_FILE.read_text().strip()
            print(f"Reattaching to in-flight batch {batch_id}.")
        else:
            batch_id = submit(client)
            if batch_id is None:
                return
        poll_and_write(client, batch_id)
        # Clear the marker so a later run starts a fresh batch for any stragglers
        # (errored/expired requests) rather than re-polling this finished one.
        BATCH_ID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
