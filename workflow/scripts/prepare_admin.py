"""Admin-1 boundaries from geoBoundaries CGAZ ADM1, as a GeoPackage.

Keeps the admin-1 ID, the admin-0 code and the name, makes geometries valid
and multi-part. The GeoJSON is used because the CGAZ GeoPackage lacks shapeID
and shapeGroup.

    python workflow/scripts/prepare_admin.py \
        --source incoming_data/geoboundaries-cgaz/geoBoundariesCGAZ_ADM1.geojson \
        --adm1_column shapeID --adm0_column shapeGroup \
        --output processed_data/admin/adm1.gpkg
"""

import logging

import click
import numpy as np
import pyogrio
import shapely

from jba_events.io import write_gpkg


@click.command()
@click.option("--source", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--adm1_column", required=True)
@click.option("--adm0_column", required=True)
@click.option("--output", required=True, type=click.Path(dir_okay=False))
def main(source, adm1_column, adm0_column, output):
    admin = pyogrio.read_dataframe(source, columns=[adm1_column, adm0_column, "shapeName"])
    admin = admin.reset_index(drop=True)
    # make_valid can return collections; keep the polygonal parts of each area as one multipolygon
    parts, index = shapely.get_parts(shapely.make_valid(admin.geometry.values), return_index=True)
    polygonal = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    admin = admin.iloc[np.unique(index[polygonal])].copy()
    admin.geometry = shapely.multipolygons(parts[polygonal], indices=np.unique(index[polygonal], return_inverse=True)[1])
    write_gpkg(admin, output, layer="adm1")
    logging.info("Wrote %d admin-1 areas to %s", len(admin), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
