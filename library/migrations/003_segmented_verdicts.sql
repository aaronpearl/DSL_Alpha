ALTER TABLE verdict ADD COLUMN IF NOT EXISTS segment TEXT NOT NULL DEFAULT 'validation';
ALTER TABLE verdict DROP CONSTRAINT IF EXISTS verdict_alpha_hash_snapshot_id_key;
CREATE UNIQUE INDEX IF NOT EXISTS verdict_alpha_snapshot_segment_uq
    ON verdict (alpha_hash, snapshot_id, segment);

ALTER TABLE evaluation ADD COLUMN IF NOT EXISTS ic_universe DOUBLE PRECISION;
