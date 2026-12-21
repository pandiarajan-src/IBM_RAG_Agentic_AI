"""
convert_mysql_to_postgres.py  --  ONE-TIME DATA PREP (not part of the agent lesson)

WHAT IT DOES
    Reads the Chinook *MySQL* dump and writes a *Postgres*-compatible SQL file.

WHY WE NEED IT
    The Chinook sample database (a fake digital-music store) is published as a
    MySQL dump.  MySQL and Postgres speak slightly different SQL "dialects",
    like British vs American English: same language, different spellings.
    The main differences we fix here:

        MySQL                         ->  Postgres
        ----------------------------------------------------------------
        `Backtick` identifiers        ->  plain lowercase identifiers
        NVARCHAR(n)                   ->  VARCHAR(n)
        DATETIME                      ->  TIMESTAMP
        AUTO_INCREMENT, ENGINE=...    ->  removed (not needed to read data)
        N'text' string prefix         ->  'text'
        \\' escapes inside strings    ->  '' (doubled quote)
        FOREIGN KEYs inside CREATE    ->  moved to the END (after the data is
                                          loaded, so table order doesn't matter)

    WHY LOWERCASE NAMES?  Postgres folds unquoted names to lowercase, so
    "Album" and album are the same thing only if the table was created in
    lowercase.  Small local LLMs almost never write "Album" with quotes, so
    lowercase names make the agent far more reliable.

USAGE
    python scripts/convert_mysql_to_postgres.py data/chinook-mysql.sql data/chinook-postgres.sql
"""
from __future__ import annotations

import re
import sys

# --------------------------------------------------------------------------
# STEP 1: a tiny SQL "scanner".
# It walks the file character by character so we never touch text that is
# inside a string literal (e.g. a song called "Don't Stop" must stay intact).
# It yields statements split on ';' with comments removed.
# --------------------------------------------------------------------------


def _decode_mysql_string(raw: str) -> str:
    """Turn the inside of a MySQL string literal into the real text.

    MySQL lets you write  'It\\'s'  or  'It''s'.  Postgres only understands
    the second form, so we first decode, then re-encode in _pg_string().
    """
    escapes = {"0": "\0", "n": "\n", "r": "\r", "t": "\t", "b": "\b", "Z": "\x1a"}
    out, i = [], 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            if nxt in "%_":          # MySQL keeps the backslash for LIKE wildcards
                out.append("\\" + nxt)
            else:
                out.append(escapes.get(nxt, nxt))   # \\ -> \   \' -> '   \n -> newline
            i += 2
        elif ch == "'" and i + 1 < len(raw) and raw[i + 1] == "'":
            out.append("'")          # '' -> '
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _pg_string(text: str) -> str:
    """Write text as a Postgres string literal (only ' needs doubling)."""
    text = text.replace("\0", "")    # Postgres cannot store NUL characters
    return "'" + text.replace("'", "''") + "'"


def scan_statements(sql: str) -> list[str]:
    """Split a MySQL dump into statements.

    While scanning we also:
      * drop comments  (-- ..., # ..., /* ... */ including /*! ... */ hints)
      * convert `backtick` identifiers to lowercase bare words
      * convert 'string' / "string" literals to Postgres style
      * drop the N prefix in N'text'
    """
    statements: list[str] = []
    buf: list[str] = []
    i, n = 0, len(sql)

    def flush() -> None:
        text = "".join(buf).strip()
        if text:
            statements.append(text)
        buf.clear()

    while i < n:
        ch = sql[i]

        # ---- comments -----------------------------------------------------
        if sql.startswith("--", i) and (i + 2 >= n or sql[i + 2] in " \t\r\n"):
            i = sql.find("\n", i)
            i = n if i == -1 else i
            continue
        if ch == "#":
            i = sql.find("\n", i)
            i = n if i == -1 else i
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue

        # ---- `identifier` -> lowercase ------------------------------------
        if ch == "`":
            end = sql.index("`", i + 1)
            buf.append(sql[i + 1:end].lower())
            i = end + 1
            continue

        # ---- 'string' or "string" -----------------------------------------
        if ch in "'\"":
            quote, j = ch, i + 1
            while j < n:
                if sql[j] == "\\":
                    j += 2
                elif sql[j] == quote and j + 1 < n and sql[j + 1] == quote:
                    j += 2
                elif sql[j] == quote:
                    break
                else:
                    j += 1
            raw = sql[i + 1:j]
            # N'text' (national string): drop the N that was just written
            if buf and buf[-1][-1:] in "Nn" and not re.search(r"[A-Za-z0-9_]$", "".join(buf)[:-1] or " "):
                buf[-1] = buf[-1][:-1]
            buf.append(_pg_string(_decode_mysql_string(raw)))
            i = j + 1
            continue

        # ---- statement end ------------------------------------------------
        if ch == ";":
            flush()
            i += 1
            continue

        buf.append(ch)
        i += 1

    flush()
    return statements


# --------------------------------------------------------------------------
# STEP 2: translate one CREATE TABLE statement.
# --------------------------------------------------------------------------

# (pattern, replacement) pairs applied to column definitions.
# Order matters a little: more specific patterns first.
TYPE_MAP = [
    (r"\bNVARCHAR\b", "VARCHAR"),
    (r"\bNCHAR\b", "CHAR"),
    (r"\bDATETIME(\(\d+\))?", "TIMESTAMP"),
    (r"\bTINYINT(\(\d+\))?", "SMALLINT"),
    (r"\bMEDIUMINT(\(\d+\))?", "INTEGER"),
    (r"\bINT\(\d+\)", "INTEGER"),
    (r"\bBIGINT\(\d+\)", "BIGINT"),
    (r"\b(?:LONG|MEDIUM|TINY)TEXT\b", "TEXT"),
    (r"\b(?:LONG|MEDIUM|TINY)?BLOB\b", "BYTEA"),
    (r"\bVARBINARY\(\d+\)", "BYTEA"),
    (r"\bDOUBLE\b(?!\s+PRECISION)", "DOUBLE PRECISION"),
    (r"\bAUTO_INCREMENT\b", ""),
    (r"\bUNSIGNED\b", ""),
    (r"\bCHARACTER SET\s+\w+", ""),
    (r"\bCHARSET\s+\w+", ""),
    (r"\bCOLLATE\s+\w+", ""),
    (r"\bON UPDATE CURRENT_TIMESTAMP(\(\d*\))?", ""),
]


def _split_top_level(body: str) -> list[str]:
    """Split 'a INT, b VARCHAR(10), PRIMARY KEY (a)' on commas that are NOT
    inside parentheses or string literals."""
    parts, depth, cur, in_str, i = [], 0, [], False, 0
    while i < len(body):
        ch = body[i]
        if in_str:
            cur.append(ch)
            if ch == "'" and body[i + 1:i + 2] == "'":   # doubled quote
                cur.append("'")
                i += 1
            elif ch == "'":
                in_str = False
        elif ch == "'":
            in_str = True
            cur.append(ch)
        elif ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def convert_create_table(stmt: str) -> tuple[str, list[str]]:
    """Return (postgres CREATE TABLE, [deferred ALTER TABLE ... FOREIGN KEY])."""
    head = re.match(r"(CREATE\s+TABLE\s+(?:IF NOT EXISTS\s+)?(\w+))\s*\(", stmt, re.I)
    if not head:
        raise ValueError(f"Cannot parse CREATE TABLE: {stmt[:80]}")
    table = head.group(2)
    open_paren = stmt.index("(", head.end() - 1)
    close_paren = stmt.rindex(")")          # everything after is ENGINE=... options
    body = stmt[open_paren + 1:close_paren]

    columns: list[str] = []
    deferred: list[str] = []
    for definition in _split_top_level(body):
        upper = definition.upper()
        if re.match(r"(UNIQUE\s+)?(KEY|INDEX)\b|FULLTEXT\b", upper):
            # Plain indexes are only a speed-up; we skip them.
            # (UNIQUE KEY name (cols) becomes a real UNIQUE constraint.)
            m = re.match(r"UNIQUE\s+(?:KEY|INDEX)\s+\w+\s*(\(.*\))", definition, re.I)
            if m:
                columns.append(f"UNIQUE {m.group(1)}")
            continue
        if "FOREIGN KEY" in upper:
            # Foreign keys point at other tables, which may not exist yet.
            deferred.append(f"ALTER TABLE {table} ADD {definition}")
            continue
        for pattern, repl in TYPE_MAP:
            definition = re.sub(pattern, repl, definition, flags=re.I)
        columns.append(re.sub(r"\s{2,}", " ", definition).strip())

    return f"CREATE TABLE {table} (\n  " + ",\n  ".join(columns) + "\n)", deferred


# --------------------------------------------------------------------------
# STEP 3: put it all together.
# --------------------------------------------------------------------------

SKIP_PREFIXES = (
    "CREATE DATABASE", "DROP DATABASE", "USE ", "SET ", "LOCK TABLES",
    "UNLOCK TABLES", "START TRANSACTION", "BEGIN", "COMMIT",
)


def convert(mysql_sql: str) -> str:
    """Convert a whole MySQL dump (as text) into Postgres SQL (as text).

    Output order:  CREATE TABLEs -> data (INSERTs) -> indexes / foreign keys.
    """
    create_stmts: list[str] = []
    data_stmts: list[str] = []
    post_stmts: list[str] = []

    for stmt in scan_statements(mysql_sql):
        head = " ".join(stmt.split()).upper()
        if head.startswith(SKIP_PREFIXES):
            continue
        if head.startswith("DROP TABLE"):
            continue                        # the load script starts from an empty DB
        if head.startswith("CREATE TABLE"):
            table_sql, deferred = convert_create_table(stmt)
            create_stmts.append(table_sql)
            post_stmts.extend(deferred)
        elif head.startswith("INSERT"):
            data_stmts.append(stmt)
        elif head.startswith(("ALTER TABLE", "CREATE INDEX", "CREATE UNIQUE INDEX")):
            post_stmts.append(stmt)
        else:
            print(f"[convert] skipped unknown statement: {head[:60]}", file=sys.stderr)

    all_stmts = create_stmts + data_stmts + post_stmts
    return ";\n".join(all_stmts) + ";\n"


def read_text(path: str) -> str:
    """Read the dump; tolerate a BOM or a Latin-1 file."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, encoding="latin-1") as f:
            return f.read()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: convert_mysql_to_postgres.py <input-mysql.sql> <output-postgres.sql>")
    result = convert(read_text(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(result)
    print(f"Wrote {sys.argv[2]}  ({result.count('INSERT INTO')} INSERT statements)")
