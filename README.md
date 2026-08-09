# DSL_Alpha

An end-to-end alpha generation system for U.S. equities (S&P 500), built around a custom
DSL for expressing sector-neutral, cross-sectional trading signals. A genetic algorithm
searches the space of DSL expressions; survivors are validated for predictive power,
redundancy and factor exposure before being combined into a forecast.

- **[docs/BLUEPRINT.md](docs/BLUEPRINT.md)** — architecture decisions and design rationale.
  Settled decisions; changes get flagged before they're made.
- **[docs/STATE.md](docs/STATE.md)** — current progress, open questions, what's next.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # then add your Tiingo API token
```

## Commands

```bash
.venv/bin/pytest tests/           # test suite
.venv/bin/ruff check .            # lint
.venv/bin/ruff format .           # format
```

## Reference data

Point-in-time S&P 500 membership and sector classifications live in `data/reference/` and
are **committed** — they are curated inputs, not cache. Regenerate with:

```bash
.venv/bin/python -m data.universe
```

This scrapes Wikipedia for index membership and current GICS sectors, and queries SEC
EDGAR for sector *suggestions* on departed names. It writes:

| File | Contents |
|---|---|
| `sp500_membership.csv` | `(ticker, start_date, end_date)` membership intervals since 2004 |
| `sp500_sectors.csv` | Authoritative sectors only — `manual` and `wikipedia_gics` |
| `sector_gaps.csv` | Names still needing a sector, some with a suggestion to verify |
| `ticker_renames.csv` | Index renames Wikipedia doesn't log, needing completion |
| `sectors_manual.csv` | Hand-curated overrides; wins over every other source |

Sector data is never guessed at. EDGAR's SIC codes are emitted as suggestions rather than
written through, because two-digit SIC groups don't align with GICS and because EDGAR
resolves tickers to their *current* registrant — so a recycled ticker returns a different
company entirely. A wrong sector silently breaks the sector-neutrality invariant by
ranking a stock against the wrong peer group; a missing one is visible. See
[BLUEPRINT](docs/BLUEPRINT.md#sector-reference-data).

`data/cache/` is scratch and gitignored. Everything under `data/reference/` is tracked.
