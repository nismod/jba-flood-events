"""Expected annual values and exceedance values, at asset, HAZ, adm1 and adm0 level.

For one layer, give `--asset_events` and one `--event_losses_dir`. For totals
over several layers, give several `--event_losses_dir` and no `--asset_events`
(asset-level metrics are then skipped). See `jba_events.risk` for the method.

For each level this writes:

    {level}_expected_annual.parquet   key..., expected_annual_{value}...
    {level}_exceedance.parquet        key..., [region,] probability, return_period, {value}...

With --event_years, exceedance is on annual totals per JBA region; without,
it is on single events (occurrence).

Example:

    python workflow/scripts/risk_metrics.py --years 10000 \
        --probability 0.01 --probability 0.001 \
        --asset_events processed_data/asset_event_damages/Sim/road_edges \
        --event_losses_dir processed_data/event_losses/Sim/road_edges \
        --output_dir processed_data/risk/road_edges
"""

import logging
import os

import click

from jba_events.damage import ASSET_EVENT_VALUES
from jba_events.risk import exceedance_table, expected_annual, register_event_years
from jba_events.sql import connect, ident, read_haz_partitions, read_parquet

LEVEL_KEYS = {"haz": ["haz"], "adm1": ["adm1", "adm0"], "adm0": ["adm0"]}


@click.command()
@click.option("--years", required=True, type=float, help="Years represented by the event set")
@click.option("--probability", "probabilities", required=True, multiple=True, type=float)
@click.option(
    "--value", "values", multiple=True,
    help="Value columns to report; default: all summed values of the asset-event table",
)
@click.option("--asset_events", default=None, type=click.Path(exists=True, file_okay=False))
@click.option("--event_losses_dir", "loss_dirs", required=True, multiple=True, type=click.Path(exists=True, file_okay=False))
@click.option(
    "--event_years", "event_years_paths", multiple=True, type=click.Path(exists=True, dir_okay=False),
    help="Parquet files of event.id, region, year. If given, exceedance is per region on annual totals",
)
@click.option("--output_dir", required=True, type=click.Path(file_okay=False))
def main(years, probabilities, values, asset_events, loss_dirs, event_years_paths, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    con = connect()
    event_years = register_event_years(con, event_years_paths)
    values = list(values) or ASSET_EVENT_VALUES
    sums = ", ".join(f"sum({ident(v)}) AS {ident(v)}" for v in values)

    relations = {}
    if asset_events:
        # an asset can have rows in several HAZs and admin regions for one event
        con.execute(
            f"CREATE TEMP TABLE asset_events AS SELECT id, event_id, {sums} "
            f"FROM {read_haz_partitions(asset_events)} GROUP BY id, event_id"
        )
        relations["asset"] = (["id"], "asset_events")
    for level, keys in LEVEL_KEYS.items():
        files = [os.path.join(d, f"{level}.parquet") for d in loss_dirs]
        key_sql = ", ".join(keys)
        con.execute(
            f"CREATE TEMP TABLE {level}_events AS SELECT {key_sql}, event_id, {sums} "
            f"FROM {read_parquet(files)} GROUP BY {key_sql}, event_id"
        )
        relations[level] = (keys, f"{level}_events")

    for level, (keys, relation) in relations.items():
        ead = expected_annual(con, relation, keys, values, years)
        ead.to_parquet(os.path.join(output_dir, f"{level}_expected_annual.parquet"), index=False)
        exc = exceedance_table(con, relation, keys, values, years, probabilities, event_years)
        exc.to_parquet(os.path.join(output_dir, f"{level}_exceedance.parquet"), index=False)
        logging.info("%s: %d keys", level, len(ead))


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
