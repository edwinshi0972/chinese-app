# Vendored data

## `complete.min.json`

HSK vocabulary dataset, vendored (committed into this repo) so that loading the
database works offline and stays reproducible even if the upstream source moves.

- **Source:** [drkameleon/complete-hsk-vocabulary](https://github.com/drkameleon/complete-hsk-vocabulary)
- **License:** MIT
- **Upstream commit:** `7ac65bf1a6387d35f1ade478906172a19311c7f9`
- **Retrieved:** 2026-07-10

We use the **old HSK** levels (`o1`–`o6`) → `hsk_level` 1–6. The transform from
this file into the `words` table lives in `load_hsk.py`.
