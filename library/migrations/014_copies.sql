-- A formula that restates a stronger one is not judged: the verdict on that one is its answer,
-- and it is no try of its own. The row names it, so that an older acceptance ends here too.
ALTER TABLE verdict ADD COLUMN restates TEXT REFERENCES alpha (alpha_hash);
ALTER TABLE verdict DROP CONSTRAINT verdict_is_complete;
ALTER TABLE verdict ADD CONSTRAINT verdict_is_complete CHECK (
    judgement_id IS NULL
    OR (judged_through IS NOT NULL AND CASE
        WHEN restates IS NULL THEN decision_p IS NOT NULL AND p_bar IS NOT NULL
        ELSE NOT accepted
    END)
);
