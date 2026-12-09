"""DuckDB helpers shared by the workflow scripts.

Conventions: `con.execute(...)` for statements (SET, CREATE, COPY) and
`.fetchone()`, `con.sql(...).df()` for results as a DataFrame. Paths and
values go into SQL through `literal`, column names through `ident`.
"""

import os

import duckdb


def literal(value) -> str:
    """SQL string literal, e.g. a file path."""
    return "'" + str(value).replace("'", "''") + "'"


def ident(name: str) -> str:
    """Quoted SQL identifier, e.g. a column name with a dot such as `event.id`."""
    return '"' + name.replace('"', '""') + '"'


def file_list(paths) -> str:
    """SQL list of file paths, for read_parquet([...])."""
    return "[" + ", ".join(literal(p) for p in paths) + "]"


def read_parquet(paths) -> str:
    """Table expression over Parquet files that may differ in columns."""
    return f"read_parquet({file_list(paths)}, union_by_name = true)"


def read_haz_partitions(directory: str) -> str:
    """Table expression over a directory of `haz=*/*.parquet` files, with a string `haz` column."""
    pattern = os.path.join(directory, "haz=*", "*.parquet")
    return (
        f"read_parquet({literal(pattern)}, hive_partitioning = true, hive_types_autocast = false, "
        "union_by_name = true)"
    )


def connect(memory_limit: str | None = None, temp_directory: str | None = None) -> duckdb.DuckDBPyConnection:
    """A DuckDB connection, optionally with a memory limit and a spill directory."""
    con = duckdb.connect()
    if memory_limit:
        con.execute(f"SET memory_limit = {literal(memory_limit)}")
    if temp_directory:
        con.execute(f"SET temp_directory = {literal(temp_directory)}")
    return con


def copy_to_parquet(con: duckdb.DuckDBPyConnection, query: str, path: str, options: str = ""):
    """Write the result of `query` to a Parquet file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    extra = f", {options}" if options else ""
    con.execute(f"COPY ({query}) TO {literal(path)} (FORMAT parquet{extra})")
