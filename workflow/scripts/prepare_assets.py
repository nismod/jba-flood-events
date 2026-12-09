"""Prepare a continental asset layer for fast bounding-box reads.

The output is in the hazard grid CRS, single-part, sorted along a Hilbert
curve and written as GeoParquet with a bbox covering column. A read with
`gpd.read_parquet(path, bbox=...)` then only touches nearby row groups.

IDs are made unique (see `jba_events.cost_type.unique_ids`), and a
`cost_type` is assigned by layer unless the source already has one (see
`jba_events.cost_type`).

Example:

    python workflow/scripts/prepare_assets.py \
        --layer road_edges \
        --asset_path processed_data/infrastructure/africa_road_edges_network.parquet \
        --grid processed_data/prepared/hazard_grid.json \
        --output processed_data/prepared/assets/road_edges.parquet
"""

import logging

import click
import geopandas as gpd
import numpy as np
import shapely

from jba_events.cost_type import apply_mapping, assign_cost_type, read_mapping, unique_ids
from jba_events.grid import HazardGrid
from jba_events.layers import layer_kind
from jba_events.split import check_geometry_types

ROW_GROUP_SIZE = 20_000


@click.command()
@click.option("--layer", required=True)
@click.option("--asset_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--grid", "grid_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--id_column", default="id", show_default=True)
@click.option(
    "--vulnerability_mapping", default=None, type=click.Path(exists=True, dir_okay=False),
    help="CSV of layer, cost_type, curve_id; cost_types with no curve become exposure-only",
)
@click.option("--output", required=True, type=click.Path(dir_okay=False, writable=True))
def main(layer, asset_path, grid_path, id_column, vulnerability_mapping, output):
    kind = layer_kind(layer)
    grid = HazardGrid.from_json(grid_path)

    assets = gpd.read_parquet(asset_path)
    logging.info("Read %d features from %s", len(assets), asset_path)
    if id_column not in assets.columns:
        raise click.ClickException(f"{asset_path}: no '{id_column}' column")
    if id_column != "id":
        assets = assets.rename(columns={id_column: "id"})
    if assets["id"].isna().any() or assets["id"].duplicated().any():
        # features of one facility can share its ID; keep it as facility_id
        logging.info(
            "%s: %d null and %d repeated IDs; made unique, original kept as facility_id",
            layer, assets["id"].isna().sum(), assets["id"].duplicated(keep=False).sum(),
        )
        assets["facility_id"] = assets["id"]
        assets["id"] = unique_ids(assets["id"], layer)
    if "cost_type" not in assets.columns:
        assets["cost_type"] = assign_cost_type(layer, assets)
    if vulnerability_mapping:
        assets["cost_type_source"] = assets["cost_type"]
        assets["cost_type"] = apply_mapping(assets["cost_type"], layer, read_mapping(vulnerability_mapping))
    logging.info("%s cost_type counts: %s", layer, assets["cost_type"].value_counts(dropna=False).to_dict())

    assets = assets[~(assets.geometry.isna() | assets.geometry.is_empty)]
    assets = assets.to_crs(grid.crs)
    assets.geometry = shapely.force_2d(assets.geometry.values)
    if kind == "polygon":
        invalid = ~assets.geometry.is_valid
        if invalid.any():
            logging.info("Repairing %d invalid polygons", invalid.sum())
            assets.loc[invalid, "geometry"] = assets.geometry[invalid].make_valid()
        # make_valid can return collections; keep only polygonal parts
        assets = assets.explode(ignore_index=True)
        assets = assets[assets.geometry.geom_type == "Polygon"]
    else:
        assets = assets.explode(ignore_index=True)
    check_geometry_types(assets, kind, layer)

    if len(assets):
        order = np.argsort(assets.geometry.hilbert_distance(total_bounds=assets.total_bounds).values)
        assets = assets.iloc[order].reset_index(drop=True)

    assets.to_parquet(output, write_covering_bbox=True, row_group_size=ROW_GROUP_SIZE)
    logging.info("Wrote %d single-part features to %s", len(assets), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
