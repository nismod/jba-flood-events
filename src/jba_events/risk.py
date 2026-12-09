"""Expected annual values and exceedance values from an event set.

The simulated event set represents `n_years` years. With no event-to-year
mapping, each event is treated as occurring at a rate of 1 / n_years per
year, and events as independent (Poisson):

- Expected annual value (e.g. EAD) = sum of event values / n_years. This is
  exact however events are grouped into years.
- Exceedance: the k-th largest event value is exceeded or equalled k times in
  n_years, a frequency of k / n_years per year. The annual probability of at
  least one such event is 1 - exp(-k / n_years). This is an occurrence
  exceedance probability: it describes the largest single event in a year,
  not the sum of a year's events.

With an event-to-year mapping (`event_years`: event_id, region, year), values
are first summed over each simulated year, per region, and the k-th largest
annual total has an annual exceedance probability of k / n_years. This is an
aggregate exceedance probability. It is computed per region because the JBA
regions may not share one simulated timeline; years with no loss count as
zero.
"""

import math

import duckdb
import pandas as pd


def exceedance_ranks(probabilities, n_years: float, annual: bool = False) -> dict[float, int]:
    """Rank k (1 = largest) whose annual exceedance probability is each p.

    For event values (occurrence), k events in n_years is a Poisson rate, so
    p = 1 - exp(-k / n_years). For annual totals, p = k / n_years.
    """
    ranks = {}
    for p in probabilities:
        if not 0 < p < 1:
            raise ValueError(f"Exceedance probability must be in (0, 1): {p}")
        frequency = p if annual else -math.log(1 - p)
        ranks[p] = max(1, math.floor(frequency * n_years + 1e-9))
    return ranks


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def expected_annual(con: duckdb.DuckDBPyConnection, relation: str, keys, values, n_years: float) -> pd.DataFrame:
    """Sum of each value over events, divided by n_years, per key.

    `relation` is a table, view or subquery with one row per (key, event).
    """
    key_sql = ", ".join(_quote(k) for k in keys)
    value_sql = ", ".join(f"sum({_quote(v)}) / {float(n_years)} AS {_quote('expected_annual_' + v)}" for v in values)
    group = f"GROUP BY {key_sql} ORDER BY {key_sql}" if keys else ""
    select_keys = f"{key_sql}, " if keys else ""
    return con.sql(f"SELECT {select_keys}{value_sql} FROM {relation} {group}").df()


def exceedance(
    con: duckdb.DuckDBPyConnection, relation: str, keys, values, n_years: float, probabilities, annual: bool = False
) -> pd.DataFrame:
    """Value of each of `values` at each annual exceedance probability, per key.

    Returns one row per (key, probability) with `return_period` = 1 / p and a
    column per value. A value is 0 where fewer events than the rank have a
    positive value.
    """
    ranks = exceedance_ranks(probabilities, n_years, annual)
    rank_table = pd.DataFrame({"probability": list(ranks), "rn": list(ranks.values())})
    rank_table["return_period"] = 1 / rank_table.probability
    con.register("_exceedance_ranks", rank_table)
    key_sql = ", ".join(_quote(k) for k in keys)
    partition = f"PARTITION BY {key_sql}" if keys else ""
    select_keys = f"{key_sql}, " if keys else ""
    rank_list = ", ".join(str(k) for k in sorted(set(ranks.values())))

    # every key that appears, crossed with every probability
    if keys:
        out = con.sql(
            f"SELECT k.*, r.probability, r.return_period, r.rn FROM "
            f"(SELECT DISTINCT {key_sql} FROM {relation}) k CROSS JOIN _exceedance_ranks r"
        ).df()
    else:
        out = rank_table.copy()

    for value in values:
        v = _quote(value)
        ranked = con.sql(
            f"SELECT {select_keys}rn, {v} FROM ("
            f"  SELECT {select_keys}{v}, row_number() OVER ({partition} ORDER BY {v} DESC) AS rn"
            f"  FROM {relation} WHERE {v} > 0"
            f") WHERE rn IN ({rank_list})"
        ).df()
        out = out.merge(ranked, on=[*keys, "rn"], how="left")
        out[value] = out[value].fillna(0.0)
    con.unregister("_exceedance_ranks")
    return out.drop(columns="rn").sort_values([*keys, "probability"], ascending=[True] * len(keys) + [False]).reset_index(drop=True)


def annual_totals(con: duckdb.DuckDBPyConnection, relation: str, keys, values, event_years: str) -> str:
    """Create a temp table of each value summed per (key, region, year) and return its name.

    `event_years` is a table or view of (event_id, region, year). Events
    without a year are an error, since they would silently drop out.
    """
    (missing,) = con.execute(
        f"SELECT count(*) FROM (SELECT DISTINCT event_id FROM {relation}) ANTI JOIN {event_years} USING (event_id)"
    ).fetchone()
    if missing:
        raise ValueError(f"{missing} events have no year in the event-year table")
    key_sql = "".join(f"r.{_quote(k)}, " for k in keys)
    sums = ", ".join(f"sum(r.{_quote(v)}) AS {_quote(v)}" for v in values)
    name = "_annual_totals"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT {key_sql}y.region, y.year, {sums} "
        f"FROM {relation} r JOIN {event_years} y USING (event_id) "
        f"GROUP BY ALL"
    )
    return name


def annual_exceedance(
    con: duckdb.DuckDBPyConnection, relation: str, keys, values, n_years: float, probabilities, event_years: str
) -> pd.DataFrame:
    """Aggregate (annual total) exceedance values per key and JBA region.

    Returns one row per (key, region, probability) with `return_period` and a
    column per value.
    """
    totals = annual_totals(con, relation, keys, values, event_years)
    return exceedance(con, totals, [*keys, "region"], values, n_years, probabilities, annual=True)


def register_event_years(con: duckdb.DuckDBPyConnection, paths) -> str | None:
    """View `event_years` (event_id, region, year) over Parquet files from events_to_parquet.

    Returns the view name, or None if there are no files.
    """
    if not paths:
        return None
    files = ", ".join("'" + p.replace("'", "''") + "'" for p in paths)
    con.execute(
        f'CREATE OR REPLACE TEMP VIEW event_years AS SELECT "event.id" AS event_id, region, year '
        f"FROM read_parquet([{files}])"
    )
    return "event_years"


def exceedance_table(con, relation, keys, values, n_years, probabilities, event_years=None) -> pd.DataFrame:
    """Annual-aggregate exceedance per region if `event_years` is given, else occurrence exceedance."""
    if event_years:
        return annual_exceedance(con, relation, keys, values, n_years, probabilities, event_years)
    return exceedance(con, relation, keys, values, n_years, probabilities)
