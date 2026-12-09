import duckdb
import numpy as np
import pandas as pd
import pytest

from jba_events.risk import annual_exceedance, exceedance, exceedance_ranks, expected_annual


def test_exceedance_ranks():
    ranks = exceedance_ranks([0.01, 0.001], 10_000)
    assert ranks == {0.01: 100, 0.001: 10}
    assert exceedance_ranks([0.0001], 100) == {0.0001: 1}  # rarer than the set resolves: largest event
    with pytest.raises(ValueError):
        exceedance_ranks([1.0], 100)


def test_expected_annual_and_exceedance_by_key():
    con = duckdb.connect()
    events = pd.DataFrame(
        {"region": ["a"] * 5 + ["b"], "event_id": range(6), "loss": [5.0, 1.0, 4.0, 2.0, 3.0, 10.0]}
    )
    con.register("events", events)
    ead = expected_annual(con, "events", ["region"], ["loss"], 10).set_index("region")
    assert ead.loc["a", "expected_annual_loss"] == pytest.approx(1.5)
    # 10 years: p = 1 - exp(-0.3) is the third largest; region b has only one event
    p = 1 - np.exp(-0.3)
    exc = exceedance(con, "events", ["region"], ["loss"], 10, [p]).set_index("region")
    assert exc.loc["a", "loss"] == 3.0
    assert exc.loc["b", "loss"] == 0.0


def test_annual_exceedance_sums_events_within_a_year_per_region():
    con = duckdb.connect()
    losses = pd.DataFrame(
        {"adm0": ["X"] * 5, "event_id": ["R1_a", "R1_b", "R1_c", "R2_a", "R2_b"], "loss": [5.0, 4.0, 2.0, 7.0, 1.0]}
    )
    years = pd.DataFrame(
        {"event_id": ["R1_a", "R1_b", "R1_c", "R2_a", "R2_b"], "region": ["R1", "R1", "R1", "R2", "R2"],
         "year": [1, 1, 2, 1, 1]}
    )
    con.register("losses", losses)
    con.register("event_years", years)
    assert exceedance_ranks([0.1, 0.2], 10, annual=True) == {0.1: 1, 0.2: 2}
    exc = annual_exceedance(con, "losses", ["adm0"], ["loss"], 10, [0.1, 0.2], "event_years")
    exc = exc.set_index(["region", "probability"])
    # R1: year 1 totals 9, year 2 totals 2; R2: year 1 totals 8 and no other year has a loss
    assert exc.loc[("R1", 0.1), "loss"] == 9.0
    assert exc.loc[("R1", 0.2), "loss"] == 2.0
    assert exc.loc[("R2", 0.1), "loss"] == 8.0
    assert exc.loc[("R2", 0.2), "loss"] == 0.0
    assert exc.loc[("R1", 0.1), "return_period"] == pytest.approx(10)


def test_annual_exceedance_needs_a_year_for_every_event():
    con = duckdb.connect()
    con.register("losses", pd.DataFrame({"event_id": ["a", "b"], "loss": [1.0, 2.0]}))
    con.register("event_years", pd.DataFrame({"event_id": ["a"], "region": ["R1"], "year": [1]}))
    with pytest.raises(ValueError, match="no year"):
        annual_exceedance(con, "losses", [], ["loss"], 10, [0.1], "event_years")
