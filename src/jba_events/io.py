"""Writing outputs safely to the network filestore."""

import os
import shutil
import tempfile

import geopandas as gpd
import pyogrio


def write_gpkg(df: gpd.GeoDataFrame, path: str, layer: str):
    """Write a GeoPackage on local disk, then copy it to `path`.

    A GeoPackage is a SQLite database, and SQLite's file locking can hang on
    network (SMB/CIFS) mounts such as the data filestore. Writing locally and
    copying the finished file avoids that.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, os.path.basename(path))
        pyogrio.write_dataframe(df, local, layer=layer, driver="GPKG")
        partial = path + ".part"
        shutil.copyfile(local, partial)
        os.replace(partial, path)
