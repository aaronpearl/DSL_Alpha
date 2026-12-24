-- Which dates have been looked at, keyed by the dates themselves.
--
-- The ledger was keyed by snapshot, so a new download of the same sessions came with a fresh
-- claim. Nothing here refers to a snapshot, and emptying the library does not name this table.
-- `before_008.sql` has checked that every old use has its dates.

CREATE TABLE exposed_dates (
    first_date  DATE NOT NULL,
    last_date   DATE NOT NULL,
    purpose     TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (first_date <= last_date)
);

INSERT INTO exposed_dates (first_date, last_date, purpose, recorded_at)
SELECT e.start_date, e.end_date, coalesce(a.purpose, 'an old holdout evaluation'),
       coalesce(a.first_accessed_at, min(e.created_at))
FROM evaluation e LEFT JOIN holdout_access a USING (snapshot_id)
WHERE e.segment = 'holdout'
GROUP BY e.start_date, e.end_date, a.purpose, a.first_accessed_at;

-- The reserve was the last fifth of the pinned panel, 5685 sessions from 2004-01-02. Its
-- first session was 2022-01-26; closing from the start of that year leaves no doubt.
INSERT INTO exposed_dates (first_date, last_date, purpose)
SELECT DATE '2022-01-01', greatest(DATE '2026-08-17', max(end_date)), 'read as the reserved segment'
FROM data_snapshot;

-- The old ledger stays whole, for audit. Emptying the snapshots may not empty it.
ALTER TABLE holdout_access DROP CONSTRAINT holdout_access_snapshot_id_fkey;
COMMENT ON TABLE holdout_access IS 'Audit only: replaced by exposed_dates. Nothing reads it.';
