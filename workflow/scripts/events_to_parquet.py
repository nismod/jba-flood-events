"""Convert one region's JBA event files to Parquet, checking them on the way.

Writes two files:

    --rp_output     event.id, op.id, rp           (from {TYPE}EventRp_*.csv)
    --years_output  event.id, region, year        (from {TYPE}EventInfo_*.csv, start.year)

Event years are only needed for the risk event set (`risk.event_type`), whose
annual exceedance sums each simulated year. With --require_years, events
without start.year are an error. Without it, year is left null where
start.year is missing or blank: the Obs info file of R04 has no start.year
column.

DuckDB streams the CSV, so a region's file needn't fit in memory. Fails if
any (event.id, op.id) pair is repeated, rp is null or not positive, an event
ID doesn't start with the region code, an event in the RP file is missing
from the info file, or (with --require_years) an event has no start.year.

    python workflow/scripts/events_to_parquet.py --region R13 \
        --rp_csv incoming_data/global_2021/GlobalEventSet/R13/SimEventRp_20171019.csv \
        --info_csv incoming_data/global_2021/GlobalEventSet/R13/SimEventInfo_20171019.csv \
        --rp_output processed_data/prepared/events/Sim/rp/R13.parquet \
        --years_output processed_data/prepared/events/Sim/years/R13.parquet
"""

import logging
import os

import click

from jba_events.sql import connect, copy_to_parquet, literal


@click.command()
@click.option("--region", required=True)
@click.option("--rp_csv", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--info_csv", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--rp_output", required=True, type=click.Path(dir_okay=False))
@click.option("--years_output", required=True, type=click.Path(dir_okay=False))
@click.option("--memory_limit", default="8GB", show_default=True, help="DuckDB memory limit")
@click.option("--require_years", is_flag=True, help="Fail if any event has no start.year")
def main(region, rp_csv, info_csv, rp_output, years_output, memory_limit, require_years):
    con = connect(memory_limit, os.path.join(os.path.dirname(rp_output) or ".", ".duckdb_tmp"))
    con.execute("SET preserve_insertion_order = false")

    rp_source = (
        f"read_csv({literal(rp_csv)}, header = true, "
        "columns = {'event.id': 'VARCHAR', 'op.id': 'VARCHAR', 'rp': 'DOUBLE', "
        "'peak.day.id': 'VARCHAR', 'start.day.id': 'VARCHAR', 'end.day.id': 'VARCHAR'})"
    )
    partial = rp_output + ".part"
    copy_to_parquet(
        con, f'SELECT "event.id", "op.id", rp FROM {rp_source}', partial, "COMPRESSION zstd, ROW_GROUP_SIZE 1000000"
    )
    rp = f"read_parquet({literal(partial)})"

    info_source = f"read_csv({literal(info_csv)}, header = true, all_varchar = true)"
    info_columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {info_source}").fetchall()}
    year = 'CAST("start.year" AS INTEGER)' if "start.year" in info_columns else "CAST(NULL AS INTEGER)"
    copy_to_parquet(
        con,
        f'''SELECT "event.id", {literal(region)} AS region, {year} AS year
            FROM {info_source}''',
        years_output,
    )
    years = f"read_parquet({literal(years_output)})"

    errors = []
    rows, pairs, bad_rp, bad_prefix = con.execute(
        f"""SELECT count(*), count(DISTINCT ("event.id", "op.id")),
                   count(*) FILTER (WHERE rp IS NULL OR rp <= 0),
                   count(*) FILTER (WHERE NOT starts_with("event.id", {literal(region + '_')}))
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
    if n_repeated:
        errors.append(f"{info_csv}: {n_repeated} repeated event IDs")
    if n_years_missing and require_years:
        errors.append(f"{info_csv}: {n_years_missing} events without start.year")
    elif n_years_missing:
        logging.warning("%s: %d of %d events without start.year; year left null", info_csv, n_years_missing, n_events)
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
