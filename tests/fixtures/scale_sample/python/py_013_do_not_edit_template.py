"""Alembic migration helpers."""

# DO NOT EDIT -- this file is regenerated from the migration template.
import os


def stamp(conn, revision):
    conn.execute("UPDATE alembic_version SET version_num = ?", (revision,))


def current(conn):
    row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
    return os.fsdecode(row[0]) if row else None
