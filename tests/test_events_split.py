
import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from shapely.geometry import LineString, Point, box

from jba_events.events import haz_event_rp_query, link_haz_op
from jba_events.exposure import assign_haz
from jba_events.grid import HazardGrid, sample_cells
from jba_events.split import piece_sizes, split_on_window


def test_link_haz_op_within_nearest_and_unlinked():
    haz = gpd.GeoDataFrame(
        {"T500_ID": ["A", "B", "C"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(10, 0, 11, 1)],
        crs="EPSG:4326",
    )
    # op 1 in A; B has none inside but op 2 is ~55 km from its edge; C is far from everything
    ops = gpd.GeoDataFrame({"op.id": [1, 2]}, geometry=[Point(0.5, 0.5), Point(2.5, 0.5)], crs="EPSG:4326")
    links = link_haz_op(haz, ops, "T500_ID", 100_000, "ESRI:102023").set_index("haz_id")
    assert links.loc["A", "op.id"] == 1 and links.loc["A", "link"] == "within"
    assert links.loc["B", "op.id"] == 2 and links.loc["B", "link"] == "nearest"
    assert 50_000 < links.loc["B", "distance_m"] < 60_000
    assert "C" not in links.index


def test_haz_event_rp_geometric_mean():
    links = pd.DataFrame({"haz_id": ["A", "A", "B"], "op.id": [1, 2, 3]})
    # OP 4 isn't linked to any HAZ; OP 2 is absent from event 8, so only OP 1 counts there
    events = pd.DataFrame(
        {"event.id": [7, 7, 7, 7, 8], "op.id": [1, 2, 3, 4, 1], "rp": [10.0, 1000.0, 50.0, 5.0, 20.0]}
    )
    con = duckdb.connect()
    con.register("events", events)
    con.register("links", links)
    out = con.sql(haz_event_rp_query("events", "links")).df()
    assert out[out["event.id"] == 8].rp.tolist() == pytest.approx([20.0])
    out = out[out["event.id"] == 7].set_index("haz_id")
    assert out.loc["A", "rp"] == pytest.approx(100.0)
    assert out.loc["B", "rp"] == pytest.approx(50.0)


@pytest.fixture
def grid():
    return HazardGrid(crs="EPSG:4326", width=100, height=60, transform=(0.01, 0, 10.0, 0, -0.01, 1.0))


def test_window_and_haz_by_cell_centre(grid):
    window = grid.window_for_bounds((10.103, 0.5, 10.2, 0.6))
    assert (window.col_off, window.row_off, window.width, window.height) == (10, 40, 10, 10)
    haz = gpd.GeoDataFrame(
        {"haz_id": ["W", "E"]}, geometry=[box(10.0, 0.0, 10.15, 1.0), box(10.15, 0.0, 11.0, 1.0)], crs="EPSG:4326"
    )
    # centres at x = 10.105 .. 10.195; those < 10.15 are in W
    x, y = grid.cell_centres(np.arange(10, 20), np.full(10, 40))
    assert assign_haz(x, y, haz).tolist() == ["W"] * 5 + ["E"] * 5
    # a centre exactly on the shared edge goes to the first HAZ only
    assert assign_haz(np.array([10.15]), np.array([0.5]), haz).tolist() == ["W"]


def test_sample_cells_reads_only_requested_cells(tmp_path):
    data = np.arange(600 * 700, dtype=np.float32).reshape(600, 700)
    data[5, 5] = -9999
    path = tmp_path / "depth.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=700, height=600, count=1, dtype="float32", crs="EPSG:4326",
        transform=Affine(0.01, 0, 0, 0, -0.01, 6), nodata=-9999, tiled=True, blockxsize=256, blockysize=256,
    ) as dst:
        dst.write(data, 1)
    i = np.array([0, 699, 300, 5, 300])
    j = np.array([0, 599, 300, 5, 10])
    out = sample_cells(path, i, j)
    expected = data[j, i].copy()
    expected[3] = 0  # nodata
    np.testing.assert_array_equal(out, expected)


def test_split_lines_conserve_length_and_partition(grid):
    line = LineString([(10.005, 0.705), (10.995, 0.705)])
    gdf = gpd.GeoDataFrame({"id": ["r1"]}, geometry=[line], crs="EPSG:4326")
    window = grid.window_for_bounds((10, 0.4, 11, 1))
    pieces = split_on_window(gdf, window, "line")
    assert len(pieces) == 100
    assert sorted(pieces.i.tolist()) == list(range(100))
    assert pieces.geometry.length.sum() == pytest.approx(line.length)  # planar, in degrees
    # a window only covering part of the line keeps only that part
    half = grid.window_for_bounds((10.0, 0.4, 10.5, 1.0))
    left = split_on_window(gdf, half, "line")
    assert left.geometry.length.sum() == pytest.approx(0.495)


def test_split_polygons(grid):
    poly = box(10.48, 0.6, 10.53, 0.62)
    gdf = gpd.GeoDataFrame({"id": ["f1"]}, geometry=[poly], crs="EPSG:4326")
    window = grid.window_for_bounds((10, 0.4, 11, 1))
    pieces = split_on_window(gdf, window, "polygon")
    assert len(pieces) == 10  # 5 columns x 2 rows
    assert pieces.geometry.to_crs(3857).area.sum() == pytest.approx(gdf.to_crs(3857).area.sum())
    assert set(pieces.i) == {48, 49, 50, 51, 52}
    assert set(pieces.j) == {38, 39}
    sizes = piece_sizes(pieces, "polygon")
    # about 5.5 km x 2.2 km near the equator
    assert sizes.sum() == pytest.approx(0.05 * 0.02 * 111_320**2, rel=0.01)


def test_piece_sizes_are_geodesic():
    # 0.01 degree of longitude at the equator is 1113.19 m on WGS84, anywhere
    lines = gpd.GeoDataFrame(
        geometry=[LineString([(12.0, 0.1), (12.01, 0.1)]), LineString([(36.0, -0.1), (36.01, -0.1)])], crs="EPSG:4326"
    )
    sizes = piece_sizes(lines, "line")
    assert sizes.tolist() == pytest.approx([1113.19, 1113.19], rel=1e-5)
    # a two-segment line sums its segments
    bent = gpd.GeoDataFrame(geometry=[LineString([(12.0, 0.0), (12.01, 0.0), (12.01, 0.01)])], crs="EPSG:4326")
    assert piece_sizes(bent, "line").iloc[0] == pytest.approx(1113.19 + 1105.74, rel=1e-4)
