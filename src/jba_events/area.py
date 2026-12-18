"""Choose the HAZs to analyse, and the asset chunks that can reach them.

The unit of analysis is the HAZ. An area such as Kenya selects every HAZ that
intersects it, whole: a HAZ crossing a border keeps its polygons on both
sides. The asset chunks to split are then those with any feature inside the
extent of the selected HAZs, so pieces in the parts of border HAZs outside
the area are not missed.
"""

import geopandas as gpd
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely


def select_hazs(haz: gpd.GeoDataFrame, area) -> gpd.GeoDataFrame:
    """All polygons of every HAZ with any polygon intersecting `area`.

    `haz` has `haz_id` and geometry; `area` is a shapely geometry in the same
    CRS, or None for every HAZ.
    """
    if area is None:
        return haz
    hit = haz.geometry.intersects(area).to_numpy()
    return haz[haz["haz_id"].isin(haz.loc[hit, "haz_id"].unique())]


def chunk_row_groups(n_row_groups: int, n_chunks: int, chunk: int) -> range:
    """Row groups of chunk `chunk` of `n_chunks`: [k * G / n, (k + 1) * G / n)."""
    return range(chunk * n_row_groups // n_chunks, (chunk + 1) * n_row_groups // n_chunks)


def chunks_in_extent(path, n_chunks: int, extent) -> list[int]:
    """Chunks of a GeoParquet layer with any feature whose bbox meets `extent`.

    `extent` is (xmin, ymin, xmax, ymax) in the layer's CRS, or None for every
    chunk. Uses the layer's `bbox` covering column. The first chunk is always
    kept, so every layer has a piece table, which may be empty.
    """
    if extent is None:
        return list(range(n_chunks))
    pf = pq.ParquetFile(path)
    bbox = pf.read(columns=["bbox"]).column("bbox").combine_chunks()
    xmin, ymin, xmax, ymax = extent
    inside = np.asarray(
        pc.and_(
            pc.and_(pc.less_equal(bbox.field("xmin"), xmax), pc.greater_equal(bbox.field("xmax"), xmin)),
            pc.and_(pc.less_equal(bbox.field("ymin"), ymax), pc.greater_equal(bbox.field("ymax"), ymin)),
        )
    )
    ends = np.cumsum([pf.metadata.row_group(k).num_rows for k in range(pf.num_row_groups)])
    starts = ends - np.diff(ends, prepend=0)
    touched = {k for k in range(pf.num_row_groups) if inside[starts[k]:ends[k]].any()}
    chunks = [c for c in range(n_chunks) if touched & set(chunk_row_groups(pf.num_row_groups, n_chunks, c))]
    return chunks if 0 in chunks else [0, *chunks]


def extent_box(extent):
    """The extent as a polygon, or None."""
    return None if extent is None else shapely.box(*extent)
