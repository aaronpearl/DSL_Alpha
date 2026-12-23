-- Reads only, and runs before 008 changes anything: every recorded use of the old reserve has to
-- have its own dates, all after the development period. If not, a person has to decide.
-- `python -m library migrate --check` runs this file too.
DO $$
DECLARE
    problems TEXT;
BEGIN
    SELECT string_agg(problem, '; ' ORDER BY snapshot_id, problem) INTO problems
    FROM (
        SELECT snapshot_id, 'snapshot ' || snapshot_id || ': ' || CASE
            WHEN start_date IS NULL THEN 'opened, but nothing says on which dates'
            WHEN start_date > end_date
                THEN format('read from %s to %s, which is not a period', start_date, end_date)
            WHEN start_date <= DATE '2021-12-31'
                THEN format('read from %s to %s, which overlaps the development period',
                            start_date, end_date)
        END AS problem
        FROM (
            SELECT snapshot_id FROM holdout_access
            UNION SELECT snapshot_id FROM evaluation WHERE segment = 'holdout'
            UNION SELECT snapshot_id FROM verdict WHERE segment = 'holdout'
        ) used
        LEFT JOIN (
            SELECT DISTINCT snapshot_id, start_date, end_date
            FROM evaluation WHERE segment = 'holdout'
        ) dated USING (snapshot_id)
    ) found;
    IF problems IS NOT NULL THEN
        RAISE EXCEPTION 'nothing was changed: the old record of the reserve is unclear. %', problems;
    END IF;
END $$;
