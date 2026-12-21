#!/usr/bin/env bash
# =============================================================================
# load_chinook.sh -- ONE-TIME DATA PREP (not part of the agent lesson)
#
# Gets the Chinook sample database into Postgres:
#   download MySQL dump -> convert to Postgres SQL -> create DB -> load -> make a
#   read-only user for the agent.
#
# Safe to re-run: it rebuilds the `chinook` database from scratch each time.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

CHINOOK_URL="https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/Mauh_UvY4eK2SkcHj_b8Tw/chinook-mysql.sql"
MYSQL_DUMP="data/chinook-mysql.sql"
PG_DUMP="data/chinook-postgres.sql"
DB_NAME="chinook"

# Make Homebrew's Postgres commands available if `psql` is not already on PATH.
if ! command -v psql >/dev/null && command -v brew >/dev/null; then
  export PATH="$(brew --prefix "${PG_FORMULA:-postgresql@17}")/bin:$PATH"
fi

# 1. Download (skipped if we already have it)
mkdir -p data
if [ ! -f "$MYSQL_DUMP" ]; then
  echo ">> Downloading Chinook (MySQL version) ..."
  curl -fL --retry 3 -o "$MYSQL_DUMP" "$CHINOOK_URL"
fi

# 2. Convert MySQL SQL -> Postgres SQL (read scripts/convert_mysql_to_postgres.py to see how)
echo ">> Converting to Postgres SQL ..."
uv run python scripts/convert_mysql_to_postgres.py "$MYSQL_DUMP" "$PG_DUMP"

# 3. (Re)create an empty database and load the data in ONE transaction:
#    either everything loads, or nothing does.
echo ">> Creating database '$DB_NAME' and loading data ..."
dropdb --if-exists "$DB_NAME"
createdb "$DB_NAME"
psql -q -v ON_ERROR_STOP=1 --single-transaction -d "$DB_NAME" -f "$PG_DUMP"

# 4. A READ-ONLY user for the agent.
#    The LLM writes SQL that we run automatically.  If it ever writes
#    `DROP TABLE` or `DELETE`, Postgres itself must say no.  This is a seat
#    belt: it works even when the AI makes a mistake.
echo ">> Creating read-only user 'agent_reader' ..."
psql -q -v ON_ERROR_STOP=1 -d "$DB_NAME" <<'SQL'
DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'agent_reader') THEN
    CREATE ROLE agent_reader LOGIN PASSWORD 'agent_reader';
  END IF;
END
$$;
ALTER ROLE agent_reader SET default_transaction_read_only = on;  -- belt and braces
GRANT CONNECT ON DATABASE chinook TO agent_reader;
GRANT USAGE ON SCHEMA public TO agent_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_reader;     -- SELECT only!
SQL

echo ">> Quick check:"
psql -d "$DB_NAME" -c "SELECT 'artist' AS tbl, COUNT(*) FROM artist
                       UNION ALL SELECT 'album', COUNT(*) FROM album
                       UNION ALL SELECT 'track', COUNT(*) FROM track
                       UNION ALL SELECT 'customer', COUNT(*) FROM customer
                       UNION ALL SELECT 'invoice', COUNT(*) FROM invoice;"
echo
echo "Done. Try:  uv run python sql_agent.py --prompt \"How many artists are there?\""
