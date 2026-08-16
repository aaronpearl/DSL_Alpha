UPDATE search_run SET fitness_version = 1 WHERE fitness_version IS NULL;
UPDATE search_result SET fitness_version = 1 WHERE fitness_version IS NULL;

ALTER TABLE search_run ALTER COLUMN fitness_version SET NOT NULL;
ALTER TABLE search_result ALTER COLUMN fitness_version SET NOT NULL;
