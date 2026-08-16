-- Run as the database owner after replacing the role name if desired.
-- Migrations are deliberately not granted: use a separate owner DSN for `library migrate`.
CREATE ROLE dsl_alpha_app LOGIN NOINHERIT;
GRANT CONNECT ON DATABASE dsl_alpha TO dsl_alpha_app;
GRANT USAGE ON SCHEMA public TO dsl_alpha_app;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO dsl_alpha_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO dsl_alpha_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE ON TABLES TO dsl_alpha_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO dsl_alpha_app;
