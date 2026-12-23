-- The last session whose prices a verdict used. The strategy test refuses an alpha that was
-- let in on a session it is about to judge. A verdict from before this column says nothing
-- about its sessions, so it stays empty and is refused too.

ALTER TABLE verdict ADD COLUMN judged_through DATE;

-- Those verdicts also decided which of two similar alphas pruning kept. No alpha is lost:
-- `library prune` marks the weaker ones again, by training score.
UPDATE alpha SET superseded_by = NULL WHERE superseded_by IS NOT NULL;
