-- How sure each verdict is that its IC is not zero, and how much data stood behind the
-- factor check. `permutation_p` stays for the old rows; nothing writes it any more.

ALTER TABLE verdict ADD COLUMN ic_tstat DOUBLE PRECISION;
ALTER TABLE verdict ADD COLUMN p_value DOUBLE PRECISION;
-- {"mean block length in sessions": [low, high]}, 95% intervals for the mean IC.
ALTER TABLE verdict ADD COLUMN ic_intervals JSONB;
-- Whether the stricter rule for a set of tests would also have let it in.
ALTER TABLE verdict ADD COLUMN strict_discovery BOOLEAN;
ALTER TABLE verdict ADD COLUMN attributed_sessions INTEGER;
ALTER TABLE verdict ADD COLUMN factor_days_lost INTEGER;
