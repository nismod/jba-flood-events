"""List the HAZs that hold any prepared asset, one ID per line.

A HAZ is kept if its polygon intersects the bounding box of at least one
asset in any layer. Bounding boxes come from the prepared layers' bbox
covering column, so no geometry is decoded. HAZs whose type is in
--exclude_type are dropped, as are HAZs with no ID.

    python workflow/scripts/select_hazs.py \
        --haz_path processed_data/basins/haz_500.gpkg --haz_id_column T500_ID \
        --haz_type_column T500_Type --exclude_type Coast \
        --output processed_data/prepared/haz_ids.txt \
        processed_data/prepared/assets/road_edges.parquet ...
"""

import logging

import click
import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import shapely


def asset_boxes(path):
    """Asset bounding boxes from a GeoParquet bbox covering column."""
    bbox = pq.read_table(path, columns=["bbox"]).column("bbox").combine_chunks()
    corners = [bbox.field(name).to_numpy(zero_copy_only=False) for name in ("xmin", "ymin", "xmax", "ymax")]
    return shapely.box(*corners)


@click.command()
@click.option("--haz_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--haz_id_column", required=True)
@click.option("--haz_type_column", default=None)
@click.option("--exclude_type", "exclude_types", multiple=True)
@click.option("--output", required=True, type=click.Path(dir_okay=False))
@click.argument("asset_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def main(haz_path, haz_id_column, haz_type_column, exclude_types, output, asset_paths):
    columns = [haz_id_column] + ([haz_type_column] if haz_type_column else [])
    haz = gpd.read_file(haz_path, columns=columns)
    haz = haz[haz[haz_id_column].notna()]
    if exclude_types:
        haz = haz[~haz[haz_type_column].isin(exclude_types)]
    logging.info("%d HAZ polygons after dropping null IDs and types %s", len(haz), list(exclude_types))

    tree = shapely.STRtree(haz.geometry.values)
    hit = np.zeros(len(haz), dtype=bool)
    for path in asset_paths:
        boxes = asset_boxes(path)
        _, haz_index = tree.query(boxes, predicate="intersects")
        hit[haz_index] = True
        logging.info("%s: %d assets, %d HAZ polygons hit so far", path, len(boxes), hit.sum())

    ids = sorted(haz.loc[hit, haz_id_column].astype(str).unique())
    with open(output, "w") as fh:
        fh.write("\n".join(ids) + "\n")
    logging.info("Wrote %d HAZ IDs to %s", len(ids), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
