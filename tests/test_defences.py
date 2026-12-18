import numpy as np
import pandas as pd
import pytest

from jba_events.damage import PieceCosting
from jba_events.defences import effective_rp

# JBA Global Flood Model 2020 technical report, Table 3: effective RP for
# (SoP, event flow RP)
TABLE_3 = {
    (20, 50): 5.4, (20, 100): 13.4, (20, 200): 32.3, (20, 500): 104.7,
    (50, 100): 4.7, (50, 200): 12.5, (50, 500): 46.0,
    (100, 200): 5.0, (100, 500): 21.1,
    (200, 500): 8.5,
}


@pytest.mark.parametrize("sop_rp, expected", TABLE_3.items())
def test_effective_rp_matches_jba_table_3(sop_rp, expected):
    sop, rp = sop_rp
    assert effective_rp(rp, sop) == pytest.approx(expected, rel=0.04)


def test_held_back_at_or_below_sop():
    assert effective_rp([50, 100, 200], 100).tolist()[:2] == [0.0, 0.0]


def test_undefended_and_low_sop_leave_rp_unchanged():
    out = effective_rp(np.array([[30.0, 300.0]]), np.array([[np.nan], [1.0]]))
    assert out == pytest.approx(np.array([[30.0, 300.0], [30.0, 300.0]]))


def test_effective_rp_increases_with_event_rp():
    rp = np.array([101, 150, 300, 1000, 5000], dtype=float)
    out = effective_rp(rp, 100.0)
    assert (np.diff(out) > 0).all() and (out < rp).all()


def test_defended_damage_uses_effective_rp():
    # two pieces wet from RP20, one behind a 50-year defence
    splits = pd.DataFrame(
        {
            "split_id": [0, 1], "id": ["a", "b"], "adm1": ["x", "x"], "cost_type": [None, None],
            "size": [1.0, 1.0], "sop": [np.nan, 50.0],
            "depth_rp20": [0.5, 0.5], "depth_rp200": [2.0, 2.0],
        }
    )
    costing = PieceCosting(splits, [20, 200], horp=11, kind="line", layer="road_edges")
    m = costing.matrices(np.array([40.0, 200.0]))
    # RP40 behind SoP 50 is held back; RP200 acts as about RP12.5, just above the onset at 11
    assert m.depth_defended[1, 0] == 0.0
    assert m.rp_defended[1, 1] == pytest.approx(12.3, abs=0.3)
    assert 0 < m.depth_defended[1, 1] < m.depth[1, 1]
    np.testing.assert_array_equal(m.depth_defended[0], m.depth[0])
