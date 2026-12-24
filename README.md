# DSL Alpha

Research system for ranking S&P 500 stocks inside their sectors from daily price and volume.
Private, single user, no live trading. **Read [docs/STATE.md](docs/STATE.md) before quoting
any number from this project.**

## How it fits together

```
reference tables + Tiingo prices
  -> immutable price snapshot            data/
  -> typed formulas                      dsl/
  -> signals: fixed library, or search   studies/, search/
  -> statistical tests                   validation/
  -> combination, past data only         ensemble/
  -> simulated book after costs          backtesting/
  -> stored evidence and verdicts        library/   (PostgreSQL)
commands and orchestration               research/
```

## Set up

```bash
python3.12 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements-lock.txt
cp .env.example .env          # add TIINGO_API_KEY
createdb dsl_alpha && createdb dsl_alpha_test
.venv/bin/python -m library migrate
.venv/bin/python -m research doctor
bash scripts/check.sh full
```

## Everyday commands

| Goal | Command |
|---|---|
| Rebuild membership and sectors, losing corrections made by hand | `python -m data.universe` |
| Download prices | `python -m data.ingest` |
| Build a full release | `python -m data.release` |
| Cut the files research may read | `python -m data.publish` |
| Check the environment | `python -m research doctor` |
| Search for formulas | `python -m research --help` |
| Test stored alphas | `python -m library validate --help` |
| Run everything GATE-A asks for, on a clean commit | `bash scripts/check.sh gate-a` |
| Write the list of tests that `gate-a` insists on, after adding or removing one | `bash scripts/check.sh list-tests` |
| Judge the combined strategy | `python -m research strategy --help` |
| Read the evidence | `python -m library show --help` |

`--help` is the authority on flags. Data refresh, backup and recovery are in
[docs/OPERATIONS.md](docs/OPERATIONS.md).

## Documents

| File | Answers |
|---|---|
| `CLAUDE.md` | How should an agent work here? |
| `docs/STATE.md` | What is true now, and what is next? |
| `docs/CONFORMANCE.md` | What may a change never break? |
| `docs/DECISIONS.md` | Why is it built this way? |
| `docs/OPERATIONS.md` | How do I run, back up and recover it? |
| `docs/spec/` | How do the data and the DSL behave? |
| `studies/` | What was promised before a study was run? |

Anything older is in Git: `git show pre-overhaul:docs/BLUEPRINT.md`.
