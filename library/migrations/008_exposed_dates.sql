-- Which dates have been looked at, keyed by the dates themselves.
--
-- The ledger was keyed by snapshot, so a new download of the same sessions came with a
-- fresh claim, and emptying the snapshot table emptied the ledger with it. Nothing here
-- refers to a snapshot, and emptying the library does not name this table.

ALTER TABLE holdout_access RENAME TO exposed_dates;
ALTER TABLE exposed_dates RENAME COLUMN first_accessed_at TO recorded_at;
ALTER TABLE exposed_dates ADD COLUMN first_date DATE NOT NULL DEFAULT DATE '2022-01-01';
ALTER TABLE exposed_dates ADD COLUMN last_date DATE;

UPDATE exposed_dates e SET last_date = s.end_date
FROM data_snapshot s WHERE s.snapshot_id = e.snapshot_id;

ALTER TABLE exposed_dates DROP COLUMN snapshot_id;
ALTER TABLE exposed_dates DROP COLUMN status;

-- The reserve was the last fifth of the pinned panel, 5685 sessions from 2004-01-02. Its
-- first session was 2022-01-26; closing from the start of that year leaves no doubt.
INSERT INTO exposed_dates (last_date, purpose)
SELECT greatest(DATE '2026-08-17', max(end_date)), 'read as the reserved segment'
FROM data_snapshot;

ALTER TABLE exposed_dates ALTER COLUMN first_date DROP DEFAULT;
ALTER TABLE exposed_dates ALTER COLUMN last_date SET NOT NULL;
ALTER TABLE exposed_dates ADD CHECK (first_date <= last_date);
