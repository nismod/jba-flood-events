"""Urban centre polygons from the GHSL Urban Centre Database (GHS_UCDB R2024A).

Reads one theme layer of the UCDB GeoPackage, strips the byte-order marks
that prefix its field names (e.g. '\\ufeffID_UC_G0'), and writes the centre
ID, main name, country, 2025 population and geometry, reprojected from
Mollweide to EPSG:4326.

    python workflow/scripts/prepare_centres.py \
        --ucdb incoming_data/ghsl/GHS_UCDB_GLOBE_R2024A.gpkg \
        --layer GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A \
        --output processed_data/population/GHS_UCDB.gpkg
"""

import logging

import click

from jba_events.io import read_vector, write_gpkg

KEEP = {
    "ID_UC_G0": "ID_UC_G0",
    "GC_UCN_MAI_2025": "name",
    "GC_CNT_GAD_2025": "country",
    "GC_POP_TOT_2025": "population_2025",
}


@click.command()
@click.option("--ucdb", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--layer", required=True)
@click.option("--output", required=True, type=click.Path(dir_okay=False))
def main(ucdb, layer, output):
    centres = read_vector(ucdb, layer=layer)
    centres.columns = [c.lstrip("\ufeff") if c != centres.geometry.name else c for c in centres.columns]
    missing = sorted(set(KEEP) - set(centres.columns))
    if missing:
        raise click.ClickException(f"{ucdb}:{layer} has no fields {missing}")
    centres = centres[[*KEEP, centres.geometry.name]].rename(columns=KEEP)
    # published in Mollweide (EPSG:54009) only; reprojected once so every disconnection input is lon/lat
    centres = centres.to_crs("EPSG:4326")
    write_gpkg(centres, output, layer="urban_centres")
    logging.info("Wrote %d urban centres to %s", len(centres), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
