-- What a verdict was decided on, so that it can be checked from its own row: let in when
-- `decision_p` is no higher than `p_bar`, which `judged_with` tests had to share.

ALTER TABLE verdict ADD COLUMN decision_p DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN p_bar DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN judged_with INTEGER;
