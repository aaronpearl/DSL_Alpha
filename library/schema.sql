-- The alpha library.
--
-- Two ideas shape this schema.
--
-- An alpha's identity is its canonical expression, not a surrogate key. The hash has
-- existed since the DSL's representation layer precisely so that the same expression
-- discovered twice is recognised as one alpha, whichever run found it.
--
-- A metric is meaningless without the data it was measured on. Tiingo restates history
-- on every corporate action, so the same alpha scored in January and June sees
-- different inputs. Every evaluation therefore references a data snapshot, and
-- reproducing a number means reproducing the snapshot it came from.

CREATE TABLE IF NOT EXISTS data_snapshot (
    snapshot_id   SERIAL PRIMARY KEY,
    as_of         DATE        NOT NULL,
    start_date    DATE        NOT NULL,
    end_date      DATE        NOT NULL,
    n_dates       INTEGER     NOT NULL,
    n_tickers     INTEGER     NOT NULL,
    -- Fingerprint of the panel contents, so a silently restated snapshot is detectable.
    content_hash  TEXT        NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (as_of, content_hash)
);

CREATE TABLE IF NOT EXISTS alpha (
    alpha_hash    TEXT        PRIMARY KEY,
    expression    TEXT        NOT NULL UNIQUE,
    complexity    INTEGER     NOT NULL,
    lookback      INTEGER     NOT NULL,
    first_seen    TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Set when a better, near-identical alpha supersedes this one. Marked rather than
    -- deleted: the deflated Sharpe ratio needs the true count of candidates examined,
    -- and removing the losers would make every survivor look more significant than it is.
    superseded_by TEXT        REFERENCES alpha (alpha_hash)
);

-- Provenance: which search produced a candidate, and how many others it examined.
-- The trial count is not bookkeeping — the deflated Sharpe ratio needs it, and an
-- alpha whose origin is unknown cannot be corrected for selection bias.
CREATE TABLE IF NOT EXISTS search_run (
    run_id         SERIAL PRIMARY KEY,
    snapshot_id    INTEGER     NOT NULL REFERENCES data_snapshot (snapshot_id),
    seed           INTEGER     NOT NULL,
    generations    INTEGER     NOT NULL,
    population     INTEGER     NOT NULL,
    distinct_trials INTEGER    NOT NULL,
    train_start    DATE        NOT NULL,
    train_end      DATE        NOT NULL,
    config         JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS search_result (
    run_id      INTEGER NOT NULL REFERENCES search_run (run_id) ON DELETE CASCADE,
    alpha_hash  TEXT    NOT NULL REFERENCES alpha (alpha_hash),
    fitness     DOUBLE PRECISION,
    ic_mean     DOUBLE PRECISION,
    icir        DOUBLE PRECISION,
    monotonicity DOUBLE PRECISION,
    turnover    DOUBLE PRECISION,
    PRIMARY KEY (run_id, alpha_hash)
);

-- One row per (alpha, segment, snapshot). The segment matters: an in-sample number and
-- a holdout number are different claims and must never be compared as if they were not.
CREATE TABLE IF NOT EXISTS evaluation (
    evaluation_id   SERIAL PRIMARY KEY,
    alpha_hash      TEXT    NOT NULL REFERENCES alpha (alpha_hash),
    snapshot_id     INTEGER NOT NULL REFERENCES data_snapshot (snapshot_id),
    segment         TEXT    NOT NULL CHECK (segment IN ('train', 'validation', 'holdout')),
    horizon         INTEGER NOT NULL,
    start_date      DATE    NOT NULL,
    end_date        DATE    NOT NULL,
    ic_mean         DOUBLE PRECISION,
    icir            DOUBLE PRECISION,
    ic_tstat        DOUBLE PRECISION,
    spread_sharpe   DOUBLE PRECISION,
    turnover        DOUBLE PRECISION,
    coverage        DOUBLE PRECISION,
    n_dates         INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (alpha_hash, snapshot_id, segment, horizon)
);

-- The acceptance decision, and the gate that stopped it. Rejections are kept
-- deliberately: knowing which gate rejects most candidates is how the search gets
-- improved, and a library of only successes cannot show that.
CREATE TABLE IF NOT EXISTS verdict (
    verdict_id        SERIAL PRIMARY KEY,
    alpha_hash        TEXT    NOT NULL REFERENCES alpha (alpha_hash),
    snapshot_id       INTEGER NOT NULL REFERENCES data_snapshot (snapshot_id),
    run_id            INTEGER REFERENCES search_run (run_id),
    accepted          BOOLEAN NOT NULL,
    rejected_by       TEXT    NOT NULL DEFAULT '',
    n_trials          INTEGER NOT NULL,
    oos_icir          DOUBLE PRECISION,
    deflated_sharpe   DOUBLE PRECISION,
    permutation_p     DOUBLE PRECISION,
    alpha_tstat       DOUBLE PRECISION,
    factor_r2         DOUBLE PRECISION,
    dominant_factor   TEXT,
    max_correlation   DOUBLE PRECISION,
    monotonicity      DOUBLE PRECISION,
    notes             TEXT NOT NULL DEFAULT '',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (alpha_hash, snapshot_id)
);

-- Pairwise correlation between accepted alphas, feeding the redundancy screen and the
-- ensemble. Stored once per unordered pair.
CREATE TABLE IF NOT EXISTS alpha_correlation (
    snapshot_id INTEGER NOT NULL REFERENCES data_snapshot (snapshot_id),
    alpha_a     TEXT    NOT NULL REFERENCES alpha (alpha_hash),
    alpha_b     TEXT    NOT NULL REFERENCES alpha (alpha_hash),
    correlation DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (snapshot_id, alpha_a, alpha_b),
    CHECK (alpha_a < alpha_b)
);

CREATE INDEX IF NOT EXISTS evaluation_alpha_idx ON evaluation (alpha_hash);
CREATE INDEX IF NOT EXISTS verdict_accepted_idx ON verdict (accepted) WHERE accepted;
CREATE INDEX IF NOT EXISTS search_result_alpha_idx ON search_result (alpha_hash);

-- Columns added after the first databases were created. `CREATE TABLE IF NOT EXISTS`
-- above leaves an existing table untouched, so new fields have to arrive this way or
-- they never reach a database that already has rows in it.
ALTER TABLE alpha   ADD COLUMN IF NOT EXISTS superseded_by TEXT REFERENCES alpha (alpha_hash);
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS window_retention       DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS window_sign_agreement  DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS walk_forward_agreement DOUBLE PRECISION;
-- The two numbers that explain a multiple-testing rejection. Without them the verdict
-- says "failed" and gives no way to see whether the alpha was weak or the bar was high.
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS spread_sharpe     DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS n_trials_charged  DOUBLE PRECISION;
-- Which way round the alpha trades, decided in sample, and whether the out-of-sample IC
-- kept that sign. Storing the orientation is what makes the verdict reproducible.
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS orientation         DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS sign_agrees         BOOLEAN;
ALTER TABLE verdict ADD COLUMN IF NOT EXISTS walk_forward_decay  DOUBLE PRECISION;
