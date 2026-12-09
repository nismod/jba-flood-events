"""Depth and damage per asset and event, for every layer and event set in one HAZ.

Inputs are the wet pieces from `split_assets.py` and the (HAZ, event) return
periods from `haz_event_rp.py`. Depths are interpolated from the mapped RP
depths of each piece's cell (see `jba_events.depth`), then pieces are summed
to one row per (asset, adm1, event); see `jba_events.damage.asset_event_chunks`.

The piece-by-event table isn't stored. Rebuild it when needed with
`jba_events.damage.piece_event_table`.

Example:

    python workflow/scripts/event_damages.py \
        --haz_id 500_13_19495 --layer road_edges --layer railway_edges --type Obs --type Sim \
        --pieces_template 'processed_data/exposure/{layer}' \
        --haz_event_rp_template 'processed_data/prepared/events/{TYPE}_haz_event_rp.parquet' \
        --rp 20 --rp 50 --rp 100 --rp 200 --rp 500 --rp 1500 --horp 11 --growth_curve_k -0.163 \
        --cost_template 'processed_data/costs/{layer}.csv' \
        --curves_template 'processed_data/curves/{asset_type}' \
        --output_template 'processed_data/asset_event_damages/{TYPE}/{layer}/haz=500_13_19495/part.parquet'
"""

import logging
import os

import click
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from jba_events.damage import PieceCosting, asset_event_chunks, asset_event_schema
from jba_events.defences import GROWTH_CURVE_K
from jba_events.events import EVENT_ID, HAZ_ID
from jba_events.exposure import depth_column
from jba_events.layers import layer_asset_type, layer_kind
from jba_events.sql import connect, ident, literal


def read_haz_pieces(con, pieces_dir: str, haz_id: str, columns) -> tuple[pd.DataFrame, pa.DataType]:
    """The pieces of one HAZ from a layer's piece tables, and the Arrow type of their `id`.

    The tables are sorted by HAZ, so row groups of other HAZs are skipped.
    """
    pattern = os.path.join(pieces_dir, "part-*.parquet")
    select = ", ".join(ident(c) for c in columns)
    table = con.sql(
        f"SELECT {select} FROM read_parquet({literal(pattern)}, union_by_name = true) "
        f"WHERE haz = {literal(haz_id)} ORDER BY split_id"
    ).arrow()
    if hasattr(table, "read_all"):
        table = table.read_all()
    id_type = table.schema.field("id").type
    if pa.types.is_null(id_type) or pa.types.is_string_view(id_type) or pa.types.is_large_string(id_type):
        id_type = pa.string()
    return table.to_pandas(), id_type


@click.command()
@click.option("--haz_id", required=True)
@click.option("--layer", "layers", required=True, multiple=True)
@click.option("--type", "event_types", required=True, multiple=True)
@click.option("--pieces_template", required=True, help="Directory of piece tables (part-*.parquet), with {layer}")
@click.option("--haz_event_rp_template", required=True, help="(HAZ, event) RP path, with {TYPE}")
@click.option("--rp", "rps", required=True, multiple=True, type=float)
@click.option("--horp", required=True, type=float, help="Hazard onset return period")
@click.option("--growth_curve_k", default=GROWTH_CURVE_K, show_default=True, type=float,
              help="Shape of the defence growth curve; see jba_events.defences")
@click.option("--cost_template", required=True, help="Cost table path, with {layer}")
@click.option("--curves_template", required=True, help="Damage curve directory, with {asset_type}")
@click.option("--output_template", required=True, help="Output path, with {TYPE} and {layer}")
def main(haz_id, layers, event_types, pieces_template, haz_event_rp_template, rps, horp, growth_curve_k,
         cost_template, curves_template, output_template):
    con = connect()
    events = {}
    for event_type in event_types:
        path = haz_event_rp_template.format(TYPE=event_type)
        table = pd.read_parquet(path, filters=[(HAZ_ID, "==", str(haz_id))], columns=[EVENT_ID, "rp"])
        events[event_type] = (table, pq.read_schema(path).field(EVENT_ID).type)
        logging.info("%s: %d events for HAZ %s", event_type, len(table), haz_id)

    for layer in layers:
        depth_cols = [depth_column(rp) for rp in sorted(rps)]
        pieces_dir = pieces_template.format(layer=layer)
        splits, id_type = read_haz_pieces(
            con, pieces_dir, haz_id, ["split_id", "id", "adm1", "cost_type", "size", "sop", *depth_cols]
        )
        costing = PieceCosting(
            splits, rps, horp, layer_kind(layer), layer,
            cost_table=cost_template.format(layer=layer),
            curves_dir=curves_template.format(asset_type=layer_asset_type(layer)),
            growth_curve_k=growth_curve_k,
        )
        for event_type, (table, event_id_type) in events.items():
            output = output_template.format(TYPE=event_type, layer=layer)
            os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
            schema = asset_event_schema(event_id_type, id_type)
            n_rows = 0
            with pq.ParquetWriter(output, schema) as writer:
                for chunk in asset_event_chunks(costing, table, EVENT_ID):
                    writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False))
                    n_rows += len(chunk)
                if n_rows == 0:
                    writer.write_table(schema.empty_table())
            logging.info("%s %s: %d wet pieces, wrote %d (asset, event) rows", event_type, layer, len(costing), n_rows)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
