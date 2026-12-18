"""Collect the per-HAZ damage files of one event set and layer into one table.

Reads the files written by `event_damages.py` (one per HAZ, holding every
layer and event set), keeps the rows of --type and --layer, and writes them
sorted by HAZ, so the row-group statistics let readers skip other HAZs.
Columns: haz, then those of `jba_events.damage.asset_event_schema`.

    python workflow/scripts/gather_damages.py --type Sim --layer road_edges \
        --output processed_data/asset_event_damages/Sim/road_edges.parquet \
        scratch/asset_event_damages/haz=500_13_19495.parquet ...
"""

import logging

import click

from jba_events.sql import connect, copy_to_parquet, literal, read_parquet


@click.command()
@click.option("--type", "event_type", required=True)
@click.option("--layer", required=True)
@click.option("--memory_limit", default=None, help="DuckDB memory limit, e.g. 8GB")
@click.option("--temp_directory", default=None, help="DuckDB spill directory")
@click.option("--output", required=True, type=click.Path(dir_okay=False))
@click.argument("haz_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def main(event_type, layer, memory_limit, temp_directory, output, haz_paths):
    con = connect(memory_limit, temp_directory)
    query = (
        f"SELECT * EXCLUDE (type, layer) FROM {read_parquet(haz_paths)} "
        f"WHERE type = {literal(event_type)} AND layer = {literal(layer)} ORDER BY haz, id, adm1, event_id"
    )
    copy_to_parquet(con, query, output, "ROW_GROUP_SIZE 100000")
    n = con.execute(f"SELECT count(*) FROM read_parquet({literal(output)})").fetchone()[0]
    logging.info("%s %s: %d rows from %d HAZ files to %s", event_type, layer, n, len(haz_paths), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
