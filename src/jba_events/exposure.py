"""Split asset layers on the continental hazard grid, in chunks of features.

Each job splits a chunk of a prepared asset layer (a run of its row groups,
which are Hilbert-sorted, so a chunk covers a compact area) on the global
grid. Then, per piece:

- HAZ: the HAZ polygon containing the centre of the piece's grid cell. HAZs
  partition space, so every piece belongs to at most one HAZ and nothing is
  lost or counted twice at HAZ boundaries.
- Mapped depths: sampled from only the raster tiles that hold the pieces'
  cells (`jba_events.grid.sample_cells`).
- SoP and admin-1 region: from the defended areas and admin polygons
  containing a point on the piece.

Only wet pieces (depth > 0 at some mapped RP) are kept for the damage step,
with a per-(HAZ, asset) summary of all pieces for QA.
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from jba_events.grid import HazardGrid, sample_cells
from jba_events.io import read_vector
from jba_events.layers import layer_kind
from jba_events.split import piece_sizes, representative_points, split_on_window

SIZE_UNITS = {"line": "m", "polygon": "m2", "point": "count"}
# Piece IDs are chunk * SPLIT_ID_STRIDE + row, unique within a layer
SPLIT_ID_STRIDE = 1 << 32


def _as_strings(df: pd.DataFrame, columns, id_dtype=None) -> pd.DataFrame:
    """Cast text columns to the string dtype, so every chunk's table has the same
    schema even where a column is empty or all null. `id` is cast too unless
    the source IDs (`id_dtype`) are numeric."""
    for column in columns:
        if column == "id" and id_dtype is not None and pd.api.types.is_numeric_dtype(id_dtype):
            df[column] = df[column].astype(id_dtype)
        else:
            df[column] = df[column].astype("str")
    return df


def depth_column(rp: float) -> str:
    return f"depth_rp{rp:g}"


def assign_haz(x, y, haz: gpd.GeoDataFrame) -> np.ndarray:
    """ID of the HAZ containing each point (x, y), or None.

    A point on a shared boundary goes to the first HAZ in `haz` order, so
    the assignment is deterministic.
    """
    out = np.full(len(x), None, dtype=object)
    if len(x) == 0 or haz.empty:
        return out
    # a tree of the points, queried with each polygon: each polygon is prepared
    # once, which is much faster than testing every point against detailed polygons
    tree = shapely.STRtree(shapely.points(x, y))
    haz_idx, point_idx = tree.query(haz.geometry.values, predicate="intersects")
    if len(point_idx):
        first = pd.Series(haz_idx).groupby(point_idx).min()
        out[first.index.to_numpy()] = haz["haz_id"].to_numpy()[first.to_numpy()]
    return out


def split_chunk(
    assets: gpd.GeoDataFrame,
    layer: str,
    chunk: int,
    grid: HazardGrid,
    haz: gpd.GeoDataFrame,
    rps,
    rp_paths,
    defended_path=None,
    sop_column: str = "JBA_SoP",
    admin_path=None,
    adm1_column: str | None = None,
    threads: int = 1,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Wet pieces of a chunk of an asset layer, and a summary of all its pieces.

    `assets` are single-part features in the grid CRS with `id` and
    `cost_type`. `haz` has `haz_id` and geometry, in the grid CRS. The
    mapped RPs `rps` must be increasing, with the widest wet extent last.
    `threads` read raster tiles in parallel.

    Returns:
    - pieces: haz, split_id, id, cost_type, adm1, raster_i, raster_j, size,
      size_unit, sop, depth_rp{RP}..., geometry; only pieces in a HAZ and wet
      at some mapped RP, sorted by HAZ.
    - summary: haz, id, pieces, size, pieces_wet, size_wet; one row per
      (HAZ, asset), over all pieces in a HAZ, wet or dry.
    """
    kind = layer_kind(layer)
    rps = list(rps)
    id_dtype = assets["id"].dtype
    if assets.empty:
        return _finish(_empty_pieces(rps, grid.crs), _empty_summary(), id_dtype)

    window = grid.window_for_bounds(assets.total_bounds)
    pieces = split_on_window(assets[["id", "cost_type", "geometry"]], window, kind)
    raster_i = (pieces.i.to_numpy() + window.col_off).astype(np.int64)
    raster_j = (pieces.j.to_numpy() + window.row_off).astype(np.int64)

    # per distinct cell: HAZ, then depths (only for cells in a HAZ)
    codes = raster_j * grid.width + raster_i
    cells, inverse = np.unique(codes, return_inverse=True)
    cell_i, cell_j = cells % grid.width, cells // grid.width
    cell_haz = assign_haz(*grid.cell_centres(cell_i, cell_j), haz)
    in_haz = pd.notna(cell_haz)
    depths = np.zeros((len(cells), len(rps)), dtype=np.float32)
    # sample the widest extent (the highest RP) first; lower RPs only where it is wet
    sample = np.flatnonzero(in_haz)
    depths[sample, -1] = sample_cells(rp_paths[-1], cell_i[sample], cell_j[sample], threads)
    sample = sample[depths[sample, -1] > 0]
    for k in range(len(rps) - 1):
        depths[sample, k] = sample_cells(rp_paths[k], cell_i[sample], cell_j[sample], threads)
    cell_wet = (depths > 0).any(axis=1)
    logging.info(
        "%s chunk %d: %d pieces in %d cells, %d cells in a HAZ, %d wet",
        layer, chunk, len(pieces), len(cells), in_haz.sum(), cell_wet.sum(),
    )

    pieces["haz"] = cell_haz[inverse]
    pieces["cell"] = inverse
    pieces["raster_i"] = raster_i.astype(np.int32)
    pieces["raster_j"] = raster_j.astype(np.int32)
    pieces["wet"] = cell_wet[inverse]
    # the split_id is fixed before filtering, so it doesn't depend on what else is kept
    pieces["split_id"] = chunk * SPLIT_ID_STRIDE + np.arange(len(pieces), dtype=np.int64)
    pieces = pieces[pieces.haz.notna()].reset_index(drop=True)
    pieces["size"] = piece_sizes(pieces, kind).astype(np.float64)

    summary = (
        pieces.assign(size_wet=pieces["size"].where(pieces.wet, 0.0))
        .groupby(["haz", "id"], sort=True)
        .agg(pieces=("size", "size"), size=("size", "sum"), pieces_wet=("wet", "sum"), size_wet=("size_wet", "sum"))
        .reset_index()
    )

    wet = pieces[pieces.wet].reset_index(drop=True)
    for k, rp in enumerate(rps):
        wet[depth_column(rp)] = depths[wet.cell.to_numpy(), k]
    wet["size_unit"] = SIZE_UNITS[kind]
    points = representative_points(wet, kind)
    bounds = tuple(wet.total_bounds) if len(wet) else None
    if defended_path and len(wet):
        defended = read_vector(defended_path, columns=[sop_column], bbox=bounds, bbox_crs=grid.crs).to_crs(grid.crs)
        wet["sop"] = _piece_sop(points, defended, sop_column).to_numpy()
    else:
        wet["sop"] = np.nan
    if admin_path and len(wet):
        admin = read_vector(admin_path, columns=[adm1_column], bbox=bounds, bbox_crs=grid.crs).to_crs(grid.crs)
        wet["adm1"] = _piece_adm1(points, admin, adm1_column).to_numpy()
    else:
        wet["adm1"] = None
    wet["cost_type"] = wet["cost_type"].astype(object)

    columns = ["haz", "split_id", "id", "cost_type", "adm1", "raster_i", "raster_j", "size", "size_unit", "sop"]
    columns += [depth_column(rp) for rp in rps] + ["geometry"]
    wet = wet[columns].sort_values(["haz", "split_id"], kind="stable").reset_index(drop=True)
    logging.info("%s chunk %d: %d pieces in HAZs, %d wet", layer, chunk, len(pieces), len(wet))
    if wet.empty:
        return _finish(_empty_pieces(rps, grid.crs), summary, id_dtype)
    return _finish(gpd.GeoDataFrame(wet, geometry="geometry", crs=grid.crs), summary, id_dtype)


def _finish(pieces, summary, id_dtype):
    return (
        _as_strings(pieces, ["haz", "id", "cost_type", "adm1", "size_unit"], id_dtype),
        _as_strings(summary, ["haz", "id"], id_dtype),
    )


def _piece_sop(points: gpd.GeoSeries, defended, sop_column) -> pd.Series:
    """Highest standard of protection (as an RP) of the defended areas containing each piece."""
    sop = pd.Series(np.nan, index=points.index)
    if defended is None or defended.empty or points.empty:
        return sop
    defended = defended[defended[sop_column] > 0]
    joined = gpd.sjoin(
        gpd.GeoDataFrame(geometry=points), defended[[sop_column, "geometry"]], predicate="within", how="inner"
    )
    best = joined.groupby(level=0)[sop_column].max()
    sop.loc[best.index] = best.values
    return sop


def _piece_adm1(points: gpd.GeoSeries, admin, adm1_column) -> pd.Series:
    """Admin-1 region containing each piece; null if none."""
    adm1 = pd.Series([None] * len(points), index=points.index, dtype=object)
    if admin is None or admin.empty or points.empty:
        return adm1
    joined = gpd.sjoin(
        gpd.GeoDataFrame(geometry=points), admin[[adm1_column, "geometry"]], predicate="within", how="inner"
    )
    first = joined[~joined.index.duplicated()][adm1_column].astype(str)
    adm1.loc[first.index] = first.values
    return adm1


def _empty_pieces(rps, crs) -> gpd.GeoDataFrame:
    columns = {
        "haz": pd.Series(dtype=object), "split_id": pd.Series(dtype=np.int64), "id": pd.Series(dtype=object),
        "cost_type": pd.Series(dtype=object), "adm1": pd.Series(dtype=object),
        "raster_i": pd.Series(dtype=np.int32), "raster_j": pd.Series(dtype=np.int32),
        "size": pd.Series(dtype=np.float64), "size_unit": pd.Series(dtype=object), "sop": pd.Series(dtype=np.float64),
        **{depth_column(rp): pd.Series(dtype=np.float32) for rp in rps},
    }
    return gpd.GeoDataFrame(columns, geometry=gpd.GeoSeries([], crs=crs))


def _empty_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {"haz": pd.Series(dtype=object), "id": pd.Series(dtype=object), "pieces": pd.Series(dtype=np.int64),
         "size": pd.Series(dtype=np.float64), "pieces_wet": pd.Series(dtype=np.int64),
         "size_wet": pd.Series(dtype=np.float64)}
    )
