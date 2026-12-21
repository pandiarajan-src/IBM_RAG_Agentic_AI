"""
Tests for scripts/convert_mysql_to_postgres.py

These need NO database and NO OpenAI key: they only check text-in -> text-out.
Run:  uv run pytest tests/test_converter.py -v
"""
import importlib.util
from pathlib import Path

# The converter lives in scripts/ (not a package), so load it by file path.
LAB_DIR = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("converter", LAB_DIR / "scripts" / "convert_mysql_to_postgres.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)

# A tiny dump in the same style as the real Chinook MySQL file.
SAMPLE = (Path(__file__).parent / "sample_chinook_mysql.sql").read_text()
RESULT = converter.convert(SAMPLE)


def test_backticks_become_lowercase_names():
    assert "`" not in RESULT
    assert "CREATE TABLE album" in RESULT
    assert "albumid" in RESULT and "AlbumId" not in RESULT


def test_mysql_types_are_translated():
    assert "NVARCHAR" not in RESULT and "VARCHAR(160)" in RESULT
    assert "DATETIME" not in RESULT and "TIMESTAMP" in RESULT
    assert "AUTO_INCREMENT" not in RESULT


def test_mysql_only_clauses_are_removed():
    assert "ENGINE" not in RESULT
    assert "CHARSET" not in RESULT
    assert "CREATE DATABASE" not in RESULT
    assert "USE " not in RESULT


def test_strings_are_converted_safely():
    # N'AC/DC' -> 'AC/DC'
    assert "'AC/DC'" in RESULT and "N'AC/DC'" not in RESULT
    # a quote inside a string stays doubled: Guns N' Roses
    assert "'Guns N'' Roses'" in RESULT
    # MySQL \' escape becomes '' and a ; inside a string does not split the statement
    assert """'Bj''ork; the "semi" colon'""" in RESULT


def test_foreign_keys_and_indexes_come_after_the_data():
    last_insert = RESULT.rindex("INSERT INTO")
    assert RESULT.index("FOREIGN KEY") > last_insert
    assert RESULT.index("CREATE INDEX") > last_insert


def test_row_count_is_preserved():
    assert RESULT.count("INSERT INTO") == SAMPLE.count("INSERT INTO")
