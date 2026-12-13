"""Connection helper for the LIMIT experiment instance.

Deliberately tiny. Everything else in the harness imports `connect()` and
`vector_literal()` from here so the connection details live in exactly one file.

The DB-API driver is InterSystems' own:
    pip install intersystems-irispython
and the import name is `iris`, not `intersystems_iris`.
"""
from __future__ import annotations

import os
import sys

HOST = os.environ.get("IRIS_HOST", "127.0.0.1")
PORT = int(os.environ.get("IRIS_PORT", "1973"))        # compose maps 1973 -> 1972
NAMESPACE = os.environ.get("IRIS_NAMESPACE", "USER")
USER = os.environ.get("IRIS_USER", "_SYSTEM")
PASSWORD = os.environ.get("IRIS_PASSWORD", "limitvec")
SCHEMA = os.environ.get("IRIS_SCHEMA", "LIMITX")


def connect():
    try:
        import iris
    except ImportError:
        sys.exit(
            "The InterSystems DB-API driver is missing.\n"
            "    pip install intersystems-irispython\n"
            "(the import name is `iris`)."
        )
    try:
        return iris.connect(HOST, PORT, NAMESPACE, USER, PASSWORD)
    except Exception as e:
        sys.exit(
            f"Could not reach IRIS at {HOST}:{PORT}/{NAMESPACE} as {USER}.\n"
            f"  {type(e).__name__}: {e}\n\n"
            "Checklist:\n"
            "  1. Is Docker Desktop running?\n"
            "  2. docker compose up -d --build\n"
            "  3. docker compose ps          -> container healthy?\n"
            "  4. docker compose logs iris-limit | tail -40\n"
        )


def vector_literal(vec) -> str:
    """IRIS takes a vector as a comma-separated string fed to TO_VECTOR().

    Full repr() precision, because this harness exists to detect precision and
    fidelity loss; rounding here would manufacture the very effect we measure.
    """
    return ",".join(repr(float(x)) for x in vec)


def table_name(arm: str, dims: int) -> str:
    """One table per (arm, dimension) - a VECTOR column's width is fixed at DDL."""
    return f"{SCHEMA}.Doc_{arm}_{dims}"


def server_version(conn) -> str:
    cur = conn.cursor()
    cur.execute("SELECT $ZVERSION")
    return cur.fetchone()[0]
