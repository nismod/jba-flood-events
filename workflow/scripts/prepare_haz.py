"""HAZ polygons as a small, spatially sorted GeoParquet, read once.

The source GeoPackage is large (4.3 GB for haz_500), so every later step reads
this instead. Keeps the ID (as `haz_id`, a string) and geometry, drops HAZs
with no ID and those whose type is in --exclude_type, reprojects to the
hazard grid CRS, and writes a bbox covering column for filtered reads.

    python workflow/scripts/prepare_haz.py \
        --haz_path processed_data/basins/haz_500.gpkg --haz_id_column T500_ID \
        --haz_type_column T500_Type --exclude_type Coast \
        --grid processed_data/prepared/hazard_grid.json \
        --output processed_data/prepared/haz.parquet
"""

import logging
import os

import click
import numpy as np

from jba_events.grid import HazardGrid
from jba_events.io import read_vector


@click.command()
@click.option("--haz_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--haz_id_column", required=True)
@click.option("--haz_type_column", default=None)
@click.option("--exclude_type", "exclude_types", multiple=True)
@click.option("--grid", "grid_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", required=True, type=click.Path(dir_okay=False))
def main(haz_path, haz_id_column, haz_type_column, exclude_types, grid_path, output):
    if exclude_types and not haz_type_column:
        raise click.UsageError("--exclude_type needs --haz_type_column")
    columns = [haz_id_column] + ([haz_type_column] if haz_type_column else [])
    haz = read_vector(haz_path, columns=columns)
    n = len(haz)
    haz = haz[haz[haz_id_column].notna()]
    if exclude_types:
        haz = haz[~haz[haz_type_column].isin(exclude_types)]
    haz = haz.rename(columns={haz_id_column: "haz_id"})[["haz_id", "geometry"]]
    haz["haz_id"] = haz["haz_id"].astype(str)
    haz = haz.to_crs(HazardGrid.from_json(grid_path).crs)
    if len(haz):
        order = np.argsort(haz.geometry.hilbert_distance(total_bounds=haz.total_bounds).values)
        haz = haz.iloc[order]
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    haz.reset_index(drop=True).to_parquet(output, write_covering_bbox=True, row_group_size=10_000)
    logging.info(
        "Wrote %d of %d HAZ polygons (%d IDs) to %s, excluding null IDs and types %s",
        len(haz), n, haz.haz_id.nunique(), output, list(exclude_types),
    )


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
