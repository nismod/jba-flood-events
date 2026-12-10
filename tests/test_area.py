import geopandas as gpd
import pyarrow.parquet as pq
from shapely.geometry import LineString, box

from jba_events.area import chunk_row_groups, chunks_in_extent, select_hazs
from jba_events.io import parquet_bounds


def test_select_hazs_keeps_whole_hazs_across_borders():
    haz = gpd.GeoDataFrame(
        {"haz_id": ["A", "A", "B", "C"]},
        geometry=[box(0, 0, 1, 1), box(5, 5, 6, 6), box(1, 0, 2, 1), box(10, 10, 11, 11)],
        crs="EPSG:4326",
    )
    area = box(0.5, 0.5, 0.6, 0.6)
    assert sorted(select_hazs(haz, area).index) == [0, 1]  # both polygons of A, though one is far away
    assert select_hazs(haz, None) is haz


def test_chunks_in_extent(tmp_path):
    # 10 features at x = 0..9 in 5 row groups of 2; 3 chunks take row groups [0], [1, 2], [3, 4]
    assets = gpd.GeoDataFrame(
        {"id": [str(k) for k in range(10)]},
        geometry=[LineString([(k, 0), (k + 0.5, 0.5)]) for k in range(10)],
        crs="EPSG:4326",
    )
    path = tmp_path / "assets.parquet"
    assets.to_parquet(path, write_covering_bbox=True, row_group_size=2)
    assert pq.ParquetFile(path).num_row_groups == 5
    assert [list(chunk_row_groups(5, 3, c)) for c in range(3)] == [[0], [1, 2], [3, 4]]
    assert chunks_in_extent(path, 3, None) == [0, 1, 2]
    assert chunks_in_extent(path, 3, (2.2, 0, 3.1, 1)) == [0, 1]  # features 2 and 3 (row group 1); 0 is always kept
    assert chunks_in_extent(path, 3, (8.4, 0.4, 20, 1)) == [0, 2]  # touches feature 8's bbox corner
    assert chunks_in_extent(path, 3, (20, 20, 21, 21)) == [0]
    assert parquet_bounds(path) == (0.0, 0.0, 9.5, 0.5)
