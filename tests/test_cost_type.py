import pandas as pd
import pytest

from jba_events.cost_type import apply_mapping, assign_cost_type, unique_ids


def test_road_edges():
    df = pd.DataFrame({"bridge": [True, False, False, None], "paved": [True, True, False, True]})
    assert assign_cost_type("road_edges", df).tolist() == ["bridge", "roads_paved", "roads_unpaved", "roads_paved"]


def test_railway_edges():
    df = pd.DataFrame(
        {
            "gauge": ["1067", "1000", "1435", "1435", "1435", "1435", None, "1435"],
            "structure": [None, "bridge", None, None, "viaduct", "bridge", None, None],
            "status": ["disused", "open", "open", "rehabilitation", "open", "planned", "proposed", "abandoned"],
        }
    )
    assert assign_cost_type("railway_edges", df).tolist() == [
        "mgr_track",  # MGR track is costed whatever its status
        "mgr_bridge",
        "sgr_track_open",
        "sgr_track_construction",  # rehabilitation is costed as construction
        "mgr_bridge",  # open SGR bridges use the MGR bridge cost
        None,  # planned SGR bridges are left out
        "sgr_track_proposed",  # null gauge counts as SGR
        None,  # abandoned SGR track
    ]


def test_railway_nodes_cost_only_stations():
    df = pd.DataFrame({"infra": ["station", "level_crossing", None, "halt"]})
    out = assign_cost_type("railway_nodes", df)
    assert out[0] == "railway_station" and out[1:].isna().all()


def test_ports_default_to_general_cargo():
    df = pd.DataFrame({"type": ["Oil/Gas ", "bulk", None, "unknown"]})
    assert assign_cost_type("maritime_polygons", df).tolist() == ["refinery", "dry bulk", "general cargo", "general cargo"]


def test_layers_without_a_rule_are_exposure_only():
    df = pd.DataFrame(index=range(2))
    assert assign_cost_type("road_nodes", df).isna().all()
    assert assign_cost_type("airport_field_polygons", df).tolist() == ["airport_field"] * 2


def test_unique_ids():
    ids = pd.Series(["a", "b", "a", None, "a"])
    assert unique_ids(ids, "layer").tolist() == ["a_1", "b", "a_2", "layer_3", "a_3"]
    assert unique_ids(pd.Series(["x", "y"]), "layer").tolist() == ["x", "y"]


def test_apply_mapping():
    mapping = pd.DataFrame(
        {
            "layer": ["road_edges", "road_edges", "road_edges"],
            "cost_type": ["roads_paved", "roads_unpaved", "bridge"],
            "curve_id": ["F7.8", "F7.8", ""],
        }
    )
    cost_type = pd.Series(["roads_paved", "bridge", None])
    out = apply_mapping(cost_type, "road_edges", mapping)
    assert out[0] == "roads_paved" and out[1:].isna().all()
    with pytest.raises(ValueError, match="no row in the vulnerability mapping"):
        apply_mapping(pd.Series(["ferry"]), "road_edges", mapping)
