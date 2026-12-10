"""Reading and writing vector data.

pyogrio is the engine for GDAL formats (GeoPackage, GeoJSON); GeoParquet is
read with geopandas. GeoPackages are written on local disk and copied to the
network filestore.
"""

import json
import os
import shutil
import tempfile

import geopandas as gpd
import pyarrow.parquet as pq
import pyogrio
import shapely
from pyproj import CRS, Transformer


def is_parquet(path) -> bool:
    return str(path).lower().endswith((".parquet", ".geoparquet"))


def read_vector(path, columns=None, bbox=None, bbox_crs=None, layer=None, isin=None) -> gpd.GeoDataFrame:
    """Read a vector file, optionally only features intersecting `bbox`.

    `bbox` is (minx, miny, maxx, maxy) in `bbox_crs`, or in the file's CRS if
    `bbox_crs` is None. `isin` is (column, values): keep only features whose
    `column` is one of `values`.
    """
    if is_parquet(path):
        if bbox is not None and bbox_crs is not None:
            bbox = _to_crs_bounds(bbox, bbox_crs, _parquet_crs(path))
        filters = None if isin is None else [(isin[0], "in", list(isin[1]))]
        return gpd.read_parquet(
            path, columns=None if columns is None else [*columns, "geometry"], bbox=bbox, filters=filters
        )
    if bbox is not None and bbox_crs is not None:
        bbox = _to_crs_bounds(bbox, bbox_crs, pyogrio.read_info(path, layer=layer)["crs"])
    where = None
    if isin is not None:
        values = ", ".join("'" + str(v).replace("'", "''") + "'" for v in isin[1])
        where = f'"{isin[0]}" IN ({values})'
    return pyogrio.read_dataframe(path, columns=columns, bbox=bbox, layer=layer, where=where)


def parquet_bounds(path):
    """(xmin, ymin, xmax, ymax) of a GeoParquet file's primary geometry, from its metadata, or None if empty."""
    geo = json.loads(pq.read_schema(path).metadata[b"geo"])
    bbox = geo["columns"][geo["primary_column"]].get("bbox")
    if bbox is None:
        bounds = gpd.read_parquet(path, columns=["geometry"]).total_bounds
        return None if not (bounds == bounds).all() else tuple(float(b) for b in bounds)
    return tuple(float(b) for b in bbox) if len(bbox) == 4 and all(b == b for b in bbox) else None


def read_attributes(path, columns, layer=None):
    """Attribute columns only, as a DataFrame."""
    if is_parquet(path):
        return pq.read_table(path, columns=list(columns)).to_pandas()
    return pyogrio.read_dataframe(path, columns=columns, read_geometry=False, layer=layer)


def read_parquet_row_groups(path, row_groups, columns) -> gpd.GeoDataFrame:
    """Some row groups of a GeoParquet file, with `columns` and the geometry."""
    pf = pq.ParquetFile(path)
    geo = json.loads(pf.schema_arrow.metadata[b"geo"])
    name = geo["primary_column"]
    row_groups = list(row_groups)
    if row_groups:
        table = pf.read_row_groups(row_groups, columns=[*columns, name])
    else:
        table = pf.schema_arrow.empty_table().select([*columns, name])
    df = table.to_pandas()
    geometry = shapely.from_wkb(df.pop(name).to_numpy())
    return gpd.GeoDataFrame(df, geometry=geometry, crs=_geo_crs(geo))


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


def _geo_crs(geo: dict) -> CRS:
    """CRS from GeoParquet metadata: PROJJSON, or OGC:CRS84 if absent."""
    crs = geo["columns"][geo["primary_column"]].get("crs", "OGC:CRS84")
    return CRS.from_json_dict(crs) if isinstance(crs, dict) else CRS.from_user_input(crs)


def _parquet_crs(path) -> CRS:
    return _geo_crs(json.loads(pq.read_schema(path).metadata[b"geo"]))


def _to_crs_bounds(bounds, from_crs, to_crs):
    from_crs, to_crs = CRS.from_user_input(from_crs), CRS.from_user_input(to_crs)
    if from_crs == to_crs:
        return tuple(bounds)
    return Transformer.from_crs(from_crs, to_crs, always_xy=True).transform_bounds(*bounds, densify_pts=21)
