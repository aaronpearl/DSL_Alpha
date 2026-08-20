-- Run as the database owner after replacing the role name if desired.
-- The database name below assumes `dsl_alpha`; `python -m library roles` reads it from
-- the connection instead, which is why that command is the one to use in deployment.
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

-- The dashboard's role. Read-only by grant, not by convention: the application has no
-- mutation route, but a route table is a claim about code while a grant is enforced by
-- the database whatever the code does.
--
-- Provisioned by `python -m library roles`, which supplies the password from the mounted
-- secret. It was previously referenced by the dashboard's DSN and created by nothing, so
-- bringing up that service would have failed on a role that did not exist.
CREATE ROLE dslalpha_reader LOGIN NOINHERIT;
GRANT CONNECT ON DATABASE dsl_alpha TO dslalpha_reader;
GRANT USAGE ON SCHEMA public TO dslalpha_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO dslalpha_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO dslalpha_reader;
