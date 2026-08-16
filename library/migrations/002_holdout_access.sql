CREATE TABLE IF NOT EXISTS holdout_access (
    snapshot_id       INTEGER PRIMARY KEY REFERENCES data_snapshot (snapshot_id),
    status            TEXT NOT NULL CHECK (status IN ('claimed', 'legacy_compromised')),
    purpose           TEXT NOT NULL,
    first_accessed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO holdout_access (snapshot_id, status, purpose, first_accessed_at)
SELECT DISTINCT snapshot_id, 'legacy_compromised', 'pre-ledger holdout evaluation', min(created_at)
FROM evaluation
WHERE segment = 'holdout'
GROUP BY snapshot_id
ON CONFLICT (snapshot_id) DO NOTHING;
