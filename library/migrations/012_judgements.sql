-- Judgements are only ever added. One row here is one run of `library validate`; its verdicts
-- point to it. Without it a second judgement replaced the first, whatever horizon it was for.

CREATE TABLE judgement (
    judgement_id  SERIAL PRIMARY KEY,
    snapshot_id   INTEGER NOT NULL REFERENCES data_snapshot (snapshot_id),
    segment       TEXT NOT NULL CHECK (segment = 'validation'),
    horizon       INTEGER NOT NULL,
    first_session DATE NOT NULL,
    last_session  DATE NOT NULL CHECK (first_session <= last_session),
    -- The thresholds, the code and a fingerprint of every input.
    settings      JSONB NOT NULL,
    -- Every try the bar was shared with, and the p-value each was counted at.
    trials        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

DROP INDEX verdict_alpha_snapshot_segment_uq;
-- Empty for verdicts from before this table. They count as tried and decide nothing.
ALTER TABLE verdict ADD COLUMN judgement_id INTEGER REFERENCES judgement (judgement_id);
CREATE UNIQUE INDEX verdict_alpha_judgement_uq ON verdict (alpha_hash, judgement_id);
ALTER TABLE verdict ADD CONSTRAINT verdict_is_complete CHECK (
    judgement_id IS NULL
    OR (decision_p IS NOT NULL AND p_bar IS NOT NULL AND judged_through IS NOT NULL)
);

CREATE FUNCTION refuse_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% rows are only ever added; judge again instead', TG_TABLE_NAME;
END $$;
CREATE TRIGGER only_added BEFORE UPDATE OR DELETE ON judgement
    FOR EACH ROW EXECUTE FUNCTION refuse_change();
CREATE TRIGGER only_added BEFORE UPDATE OR DELETE ON verdict
    FOR EACH ROW EXECUTE FUNCTION refuse_change();

-- A search knew nothing from this day or later: it trained before it, and so did every search
-- that found a formula it was offered. Its own last training day does not say the second. Empty
-- for the searches stored before this column, because nothing recorded it.
ALTER TABLE search_run ADD COLUMN offered_before DATE CHECK (train_end < offered_before);
