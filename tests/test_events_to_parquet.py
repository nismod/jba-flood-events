"""events_to_parquet.py: event years are required only with --require_years."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

SCRIPT = Path(__file__).parents[1] / "workflow" / "scripts" / "events_to_parquet.py"
spec = importlib.util.spec_from_file_location("events_to_parquet", SCRIPT)
events_to_parquet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(events_to_parquet)


@pytest.fixture
def files(tmp_path):
    rp = tmp_path / "rp.csv"
    rp.write_text(
        '"event.id","op.id","rp","peak.day.id","start.day.id","end.day.id"\n'
        '"R04_O_1","A",5,1,1,2\n"R04_O_2","B",20,1,1,2\n'
    )
    # Like R04's ObsEventInfo: no start.year column
    info = tmp_path / "info.csv"
    info.write_text('"event.id","day.id","dur"\n"R04_O_1",99,1\n"R04_O_2",120,1\n')
    return tmp_path, rp, info


def run(tmp_path, rp, info, *extra):
    args = ["--region", "R04", "--rp_csv", rp, "--info_csv", info,
            "--rp_output", tmp_path / "rp.parquet", "--years_output", tmp_path / "years.parquet", *extra]
    return CliRunner().invoke(events_to_parquet.main, [str(a) for a in args])


def test_missing_start_year_left_null(files):
    tmp_path, rp, info = files
    result = run(tmp_path, rp, info)
    assert result.exit_code == 0, result.output
    years = pd.read_parquet(tmp_path / "years.parquet")
    assert list(years["event.id"]) == ["R04_O_1", "R04_O_2"]
    assert years["year"].isna().all()
    assert len(pd.read_parquet(tmp_path / "rp.parquet")) == 2


def test_missing_start_year_fails_when_required(files):
    tmp_path, rp, info = files
    result = run(tmp_path, rp, info, "--require_years")
    assert result.exit_code != 0
    assert "2 events without start.year" in result.output
    assert not (tmp_path / "rp.parquet").exists()
