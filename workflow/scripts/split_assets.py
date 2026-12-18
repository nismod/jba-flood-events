"""Split one chunk of a prepared asset layer on the continental hazard grid.

A chunk is a run of the layer's row groups: chunk k of n takes row groups
[k * G / n, (k + 1) * G / n). Only features inside the extent of the HAZs in
--haz_path (from select_area) are split, and pieces are kept only in those
HAZs. See `jba_events.exposure.split_chunk` for the method and columns.
Writes the wet pieces (sorted by HAZ) and a per-(HAZ, asset) summary of all
pieces.

Example:

    python workflow/scripts/split_assets.py --layer road_edges --chunk 0 --n_chunks 32 \
        --asset_path processed_data/prepared/assets/road_edges.parquet \
        --haz_path processed_data/prepared/area/haz.parquet \
        --grid processed_data/prepared/hazard_grid.json \
        --rp 20 --rp_path processed_data/hazard/flrf_ud_Q20.tif ... \
        --defended_path processed_data/defended_areas/defended_areas.gpkg --sop_column JBA_SoP \
        --admin_path processed_data/admin/adm1.gpkg --adm1_column shapeID \
        --output processed_data/exposure/road_edges/part-0.parquet \
        --summary_output processed_data/exposure_summary/road_edges/part-0.parquet
"""

import logging
import os

import click
import pyarrow.parquet as pq
import shapely

from jba_events.area import chunk_row_groups
from jba_events.exposure import split_chunk
from jba_events.grid import HazardGrid
from jba_events.io import parquet_bounds, read_parquet_row_groups, read_vector


@click.command()
@click.option("--layer", required=True)
@click.option("--chunk", required=True, type=int)
@click.option("--n_chunks", required=True, type=int)
@click.option("--asset_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--haz_path", required=True, type=click.Path(exists=True, dir_okay=False), help="From select_area")
@click.option("--grid", "grid_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--rp", "rps", required=True, multiple=True, type=float, help="Mapped RP, repeat in order")
@click.option("--rp_path", "rp_paths", required=True, multiple=True, type=click.Path(exists=True), help="RP map for each --rp")
@click.option("--defended_path", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--sop_column", default="JBA_SoP", show_default=True)
@click.option("--admin_path", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--adm1_column", default=None)
@click.option("--threads", default=1, show_default=True, type=int, help="Threads reading raster tiles")
@click.option("--output", required=True, type=click.Path(dir_okay=False))
@click.option("--summary_output", required=True, type=click.Path(dir_okay=False))
def main(layer, chunk, n_chunks, asset_path, haz_path, grid_path, rps, rp_paths, defended_path, sop_column,
         admin_path, adm1_column, threads, output, summary_output):
    if len(rps) != len(rp_paths) or list(rps) != sorted(rps):
        raise click.UsageError("Give one --rp_path per --rp, with --rp in increasing order")
    if not 0 <= chunk < n_chunks:
        raise click.UsageError(f"--chunk must be in 0..{n_chunks - 1}")
    grid = HazardGrid.from_json(grid_path)

    groups = chunk_row_groups(pq.ParquetFile(asset_path).num_row_groups, n_chunks, chunk)
    assets = read_parquet_row_groups(asset_path, groups, ["id", "cost_type"])
    n = len(assets)
    assets = assets.to_crs(grid.crs)
    # only features that can reach a selected HAZ
    extent = parquet_bounds(haz_path)
    assets = assets[assets.intersects(shapely.box(*extent))] if extent else assets.iloc[:0]
    logging.info(
        "%s chunk %d of %d: row groups %s, %d features, %d in the HAZ extent", layer, chunk, n_chunks, groups, n,
        len(assets),
    )

    # HAZ polygons near the chunk; not needed if the chunk is empty
    haz = read_vector(haz_path, bbox=tuple(assets.total_bounds), bbox_crs=grid.crs) if len(assets) else None
    pieces, summary = split_chunk(
        assets, layer, chunk, grid, None if haz is None else haz.to_crs(grid.crs), rps, rp_paths,
        defended_path, sop_column, admin_path, adm1_column, threads,
    )
    for path in (output, summary_output):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pieces.to_parquet(output, index=False, row_group_size=50_000)
    summary.to_parquet(summary_output, index=False)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
