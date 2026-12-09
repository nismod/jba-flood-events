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
import pandas as pd

from jba_events.events import EVENT_ID, HAZ_ID, OP_ID, haz_event_rp_query
from jba_events.sql import connect, copy_to_parquet, ident, literal, read_parquet


@click.command()
@click.option("--links_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", required=True, type=click.Path(dir_okay=False, writable=True))
@click.option("--memory_limit", default="12GB", show_default=True, help="DuckDB memory limit")
@click.argument("events_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def main(links_path, output, memory_limit, events_paths):
    con = connect(memory_limit, os.path.join(os.path.dirname(output) or ".", ".duckdb_tmp"))
    con.register("links", pd.read_parquet(links_path, columns=[HAZ_ID, OP_ID]))
    query = haz_event_rp_query(read_parquet(events_paths), "links")
    copy_to_parquet(con, query, output, "ROW_GROUP_SIZE 100000")
    pairs, hazs, events = con.execute(
        f"SELECT count(*), count(DISTINCT {HAZ_ID}), count(DISTINCT {ident(EVENT_ID)}) "
        f"FROM read_parquet({literal(output)})"
    ).fetchone()
    logging.info("%d (HAZ, event) pairs over %d HAZs and %d events", pairs, hazs, events)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
