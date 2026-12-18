"""Choose the HAZs to analyse, and the asset chunks to split for them.

With --adm0 (admin-0 codes, e.g. KEN), keeps every HAZ with any polygon
intersecting those countries, with all of its polygons, so HAZs that cross a
border are whole. Without --adm0, keeps every HAZ. Then lists, for each
asset layer, the chunks with any feature inside the extent of the kept HAZs
(see `jba_events.area`).

Writes the kept HAZ polygons (the same columns as prepare_haz) and a JSON file:
{"adm0": [...], "hazs": n, "extent": [xmin, ymin, xmax, ymax], "chunks": {layer: [chunk, ...]}}.

    python workflow/scripts/select_area.py \
        --haz_path processed_data/prepared/haz.parquet \
        --admin_path processed_data/admin/adm1.gpkg --adm0_column shapeGroup --adm0 KEN \
        --asset road_edges processed_data/prepared/assets/road_edges.parquet 64 ... \
        --haz_output processed_data/prepared/area/haz.parquet \
        --chunks_output processed_data/prepared/area/chunks.json
"""

import json
import logging
import os

import click
import shapely

from jba_events.area import chunks_in_extent, select_hazs
from jba_events.io import parquet_bounds, read_vector


@click.command()
@click.option("--haz_path", required=True, type=click.Path(exists=True, dir_okay=False), help="From prepare_haz")
@click.option("--admin_path", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--adm0_column", default=None)
@click.option("--adm0", "adm0", multiple=True, help="Admin-0 code to analyse; repeat for several. None: every HAZ")
@click.option("--asset", "assets", multiple=True, type=(str, click.Path(exists=True, dir_okay=False), int),
              help="LAYER PATH N_CHUNKS for each prepared asset layer")
@click.option("--haz_output", required=True, type=click.Path(dir_okay=False))
@click.option("--chunks_output", required=True, type=click.Path(dir_okay=False))
def main(haz_path, admin_path, adm0_column, adm0, assets, haz_output, chunks_output):
    if adm0 and not (admin_path and adm0_column):
        raise click.UsageError("--adm0 needs --admin_path and --adm0_column")
    if adm0:
        admin = read_vector(admin_path, columns=[adm0_column], isin=(adm0_column, adm0))
        missing = sorted(set(adm0) - set(admin[adm0_column].astype(str)))
        if missing:
            raise click.UsageError(f"No admin regions with {adm0_column} in {missing}")
        candidates = read_vector(haz_path, columns=["haz_id"], bbox=tuple(admin.total_bounds), bbox_crs=admin.crs)
        area = shapely.union_all(admin.to_crs(candidates.crs).geometry.values)
        ids = select_hazs(candidates, area)["haz_id"].unique()
        # all polygons of those HAZs, including any outside the candidates' bbox
        haz = read_vector(haz_path, columns=["haz_id"], isin=("haz_id", ids))
    else:
        haz = read_vector(haz_path, columns=["haz_id"])

    os.makedirs(os.path.dirname(haz_output) or ".", exist_ok=True)
    haz.reset_index(drop=True).to_parquet(haz_output, write_covering_bbox=True, row_group_size=10_000)
    extent = parquet_bounds(haz_output) if adm0 else None
    if adm0 and extent is None:
        raise click.UsageError(f"No HAZs intersect {list(adm0)}")
    chunks = {layer: chunks_in_extent(path, n_chunks, extent) for layer, path, n_chunks in assets}
    with open(chunks_output, "w") as fh:
        json.dump(
            {"adm0": list(adm0), "hazs": int(haz["haz_id"].nunique()), "extent": extent, "chunks": chunks},
            fh, indent=1,
        )
    logging.info(
        "%d HAZs (%d polygons) for %s, extent %s; chunks: %s",
        haz["haz_id"].nunique(), len(haz), list(adm0) or "everywhere", extent,
        {layer: len(c) for layer, c in chunks.items()},
    )


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
