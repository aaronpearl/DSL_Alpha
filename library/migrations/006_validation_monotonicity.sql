-- Validation owns quantile monotonicity, but the value was previously discarded
-- after deciding the gate. Persist it so CLI and audit reports can distinguish an
-- actually measured non-monotone signal from a legacy/unmeasured result.
ALTER TABLE verdict
    ADD COLUMN IF NOT EXISTS monotonicity DOUBLE PRECISION;
