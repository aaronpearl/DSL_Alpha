-- How long the work took, stored next to what the work produced.
--
-- Every cost projection in the build plan rests on a per-candidate scoring time measured
-- on a laptop against a six-feature panel. The feature set is now thirty, and nothing in
-- the system has ever recorded what a real campaign costs, so the assumption could not be
-- checked against a single run. These columns make each run report its own price.
--
-- `seconds_per_generation` is an array with one entry per generation and **null where a
-- generation did not complete** — a cycle that stopped on stagnation or memory has a
-- generation with no cost to report. Storing zero there would pull the median down and
-- flatter the machine.

ALTER TABLE search_run
    ADD COLUMN IF NOT EXISTS wall_seconds DOUBLE PRECISION;

ALTER TABLE search_run
    ADD COLUMN IF NOT EXISTS seconds_per_generation JSONB;

-- Per-candidate cost through the acceptance gauntlet, which is dominated by whichever
-- gate the candidate reached rather than by the candidate itself.
ALTER TABLE verdict
    ADD COLUMN IF NOT EXISTS eval_seconds DOUBLE PRECISION;
