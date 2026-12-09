"""Convert one region's JBA event files to Parquet, checking them on the way.

Writes two files:

    --rp_output     event.id, op.id, rp           (from {TYPE}EventRp_*.csv)
    --years_output  event.id, region, year        (from {TYPE}EventInfo_*.csv, start.year)

DuckDB streams the CSV, so a region's file needn't fit in memory. Fails if
any (event.id, op.id) pair is repeated, rp is null or not positive, an event
ID doesn't start with the region code, or an event in the RP file is missing
from the info file.

    python workflow/scripts/events_to_parquet.py --region R13 \
        --rp_csv incoming_data/global_2021/GlobalEventSet/R13/SimEventRp_20171019.csv \
        --info_csv incoming_data/global_2021/GlobalEventSet/R13/SimEventInfo_20171019.csv \
        --rp_output processed_data/prepared/events/Sim/rp/R13.parquet \
        --years_output processed_data/prepared/events/Sim/years/R13.parquet
"""

import logging
import os

import click
import duckdb


def quote(path: str) -> str:
    return "'" + path.replace("'", "''") + "'"


@click.command()
@click.option("--region", required=True)
@click.option("--rp_csv", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--info_csv", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--rp_output", required=True, type=click.Path(dir_okay=False))
@click.option("--years_output", required=True, type=click.Path(dir_okay=False))
@click.option("--memory_limit", default="8GB", show_default=True)
def main(region, rp_csv, info_csv, rp_output, years_output, memory_limit):
    for path in (rp_output, years_output):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = duckdb.connect()
    con.sql(f"SET memory_limit = '{memory_limit}'")
    con.sql(f"SET temp_directory = {quote(os.path.dirname(rp_output) + '/.duckdb_tmp')}")
    con.sql("SET preserve_insertion_order = false")

    rp_source = (
        f"read_csv({quote(rp_csv)}, header = true, "
        "columns = {'event.id': 'VARCHAR', 'op.id': 'VARCHAR', 'rp': 'DOUBLE', "
        "'peak.day.id': 'VARCHAR', 'start.day.id': 'VARCHAR', 'end.day.id': 'VARCHAR'})"
    )
    partial = rp_output + ".part"
    con.sql(
        f'COPY (SELECT "event.id", "op.id", rp FROM {rp_source}) TO {quote(partial)} '
        "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)"
    )
    rp = f"read_parquet({quote(partial)})"

    info_source = f"read_csv({quote(info_csv)}, header = true, all_varchar = true)"
    con.sql(
        f"""COPY (
            SELECT "event.id", {quote(region)} AS region, CAST("start.year" AS INTEGER) AS year
            FROM {info_source}
        ) TO {quote(years_output)} (FORMAT parquet)"""
    )
    years = f"read_parquet({quote(years_output)})"

    errors = []
    rows, pairs, bad_rp, bad_prefix = con.execute(
        f"""SELECT count(*), count(DISTINCT ("event.id", "op.id")),
                   count(*) FILTER (WHERE rp IS NULL OR rp <= 0),
                   count(*) FILTER (WHERE NOT starts_with("event.id", {quote(region + '_')}))
            FROM {rp}"""
    ).fetchone()
    if pairs != rows:
        errors.append(f"{rows - pairs} repeated (event.id, op.id) rows")
    if bad_rp:
        errors.append(f"{bad_rp} rows with rp null or not positive")
    if bad_prefix:
        errors.append(f"{bad_prefix} rows whose event.id doesn't start with {region}_")
    n_events, n_years_missing, n_repeated = con.execute(
        f"""SELECT count(*), count(*) FILTER (WHERE year IS NULL), count(*) - count(DISTINCT "event.id")
            FROM {years}"""
    ).fetchone()
    if n_years_missing or n_repeated:
        errors.append(f"{info_csv}: {n_years_missing} events without start.year, {n_repeated} repeated event IDs")
    (no_info,) = con.execute(
        f"""SELECT count(*) FROM (SELECT DISTINCT "event.id" FROM {rp})
            ANTI JOIN {years} USING ("event.id")"""
    ).fetchone()
    if no_info:
        errors.append(f"{no_info} events in the RP file have no row in {info_csv}")
    if errors:
        os.remove(partial)
        raise click.ClickException(f"{region}: " + "; ".join(errors))

    os.replace(partial, rp_output)
    logging.info("%s: %d RP rows, %d events in info file", region, rows, n_events)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
