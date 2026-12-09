"""Return period for each (HAZ, event), from event RPs at observation points.

Reads the regional event Parquet files written by `events_to_parquet.py`
with DuckDB, keeping only the OPs linked to a HAZ, so the full event set is
never loaded into memory. The RP for a HAZ is the geometric mean over its
OPs (see `jba_events.events`).

The output is sorted by HAZ, so per-HAZ jobs can read just their rows with a
parquet filter.

Example:

    python workflow/scripts/haz_event_rp.py \
        --links_path processed_data/prepared/events/haz_op_links.parquet \
        --output processed_data/prepared/events/Sim_haz_event_rp.parquet \
        processed_data/prepared/events/Sim/rp/R13.parquet processed_data/prepared/events/Sim/rp/R14.parquet
"""

import logging
import os

import click
import duckdb
import pandas as pd

from jba_events.events import EVENT_ID, HAZ_ID, OP_ID


def quote(path: str) -> str:
    return "'" + path.replace("'", "''") + "'"


@click.command()
@click.option("--links_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", required=True, type=click.Path(dir_okay=False, writable=True))
@click.option("--memory_limit", default="12GB", show_default=True)
@click.argument("events_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def main(links_path, output, memory_limit, events_paths):
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = {quote(os.path.join(os.path.dirname(output) or '.', '.duckdb_tmp'))}")
    links = pd.read_parquet(links_path, columns=[HAZ_ID, OP_ID])
    con.register("links", links)
    files = ", ".join(quote(p) for p in events_paths)
    con.execute(
        f"""COPY (
            SELECT l.{HAZ_ID}, e."{EVENT_ID}", exp(avg(ln(e.rp))) AS rp
            FROM read_parquet([{files}]) e JOIN links l ON e."{OP_ID}" = l."{OP_ID}"
            WHERE e.rp > 0
            GROUP BY l.{HAZ_ID}, e."{EVENT_ID}"
            ORDER BY l.{HAZ_ID}, e."{EVENT_ID}"
        ) TO {quote(output)} (FORMAT parquet, ROW_GROUP_SIZE 100000)"""
    )
    pairs, hazs, events = con.execute(
        f'SELECT count(*), count(DISTINCT {HAZ_ID}), count(DISTINCT "{EVENT_ID}") FROM read_parquet({quote(output)})'
    ).fetchone()
    logging.info("%d (HAZ, event) pairs over %d HAZs and %d events", pairs, hazs, events)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
