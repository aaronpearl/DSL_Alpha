-- Everything from 2022 on is closed, whenever it happens. A period that ends with the last
-- download leaves the next one open. RS-07 will say which later dates a paper trade may use.
ALTER TABLE exposed_dates ALTER COLUMN last_date DROP NOT NULL;
INSERT INTO exposed_dates (first_date, last_date, purpose)
VALUES (DATE '2022-01-01', NULL, 'everything after the development period');
