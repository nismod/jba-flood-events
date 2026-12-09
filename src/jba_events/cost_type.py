"""Assign a `cost_type` to each asset, by layer.

The rules were ported from a hand-run script that rewrote the source files
in place (removed; see git history). Here they are applied while preparing
each layer.
A null cost_type means the asset is exposure-only: it is never costed.
`apply_mapping` also nulls the cost_types that have no damage curve in the
vulnerability mapping (workflow/vulnerability_mapping.csv); the original is
kept in `cost_type_source`.

    road_edges                  bridge | roads_paved | roads_unpaved
    railway_edges               mgr_track | mgr_bridge | sgr_track_{status}
    railway_nodes               railway_station (infra == station), else null
    airport_terminal_polygons   airport_terminal
    airport_field_polygons      airport_field
    iww_polygons                general cargo
    maritime_polygons           port category from `type` (PORT_CATEGORY_MAP)
    other node layers           null
"""

import numpy as np
import pandas as pd

# Railways with gauge at or below this (mm) are metre-gauge (MGR); the rest,
# including null and mixed gauges, are standard-gauge (SGR)
MGR_GAUGE_THRESHOLD = 1067
SGR_STATUSES = ["construction", "open", "planned", "proposed", "rehabilitation"]

PORT_CATEGORY_MAP = {
    "break": "other",
    "bulk": "dry bulk",
    "container": "storage",
    "industry": "other",
    "land": "other",
    "mixed": "general cargo",
    "oil/gas": "refinery",
    "other": "other",
    "passenger": "other",
    "raw": "other",
    "refinery": "refinery",
    "roro": "roro",
    "scrap": "other",
    "steel": "other",
    "storage": "storage",
    "vehicles": "other",
    "warehouse": "warehouse",
    "wood": "other",
}


def _select(conditions, choices, index) -> pd.Series:
    values = np.select(conditions, choices, default="")
    return pd.Series(values, index=index, dtype=object).replace("", None)


def road_edges(df: pd.DataFrame) -> pd.Series:
    is_bridge = df["bridge"].fillna(False).astype(bool)
    is_paved = df["paved"].fillna(False).astype(bool)
    return _select(
        [is_bridge, ~is_bridge & is_paved, ~is_bridge & ~is_paved],
        ["bridge", "roads_paved", "roads_unpaved"],
        df.index,
    )


def railway_edges(df: pd.DataFrame) -> pd.Series:
    gauge = pd.to_numeric(df["gauge"], errors="coerce")
    is_mgr = (gauge <= MGR_GAUGE_THRESHOLD).to_numpy()
    is_bridge = df["structure"].isin(["bridge", "viaduct"]).to_numpy()
    status = df["status"]
    # rehabilitation is costed as construction
    sgr_track = ("sgr_track_" + status.replace("rehabilitation", "construction").astype(str)).to_numpy()
    return _select(
        [
            is_mgr & ~is_bridge,
            is_mgr & is_bridge,
            ~is_mgr & ~is_bridge & status.isin(SGR_STATUSES).to_numpy(),
            # planned or proposed SGR bridges are left out: SGR track already overestimates
            ~is_mgr & is_bridge & (status == "open").to_numpy(),
        ],
        ["mgr_track", "mgr_bridge", sgr_track, "mgr_bridge"],
        df.index,
    )


def railway_nodes(df: pd.DataFrame) -> pd.Series:
    return _select([(df["infra"] == "station").to_numpy()], ["railway_station"], df.index)


def constant(value):
    def assign(df: pd.DataFrame) -> pd.Series:
        return pd.Series(value, index=df.index, dtype=object)

    return assign


def maritime_polygons(df: pd.DataFrame) -> pd.Series:
    category = df["type"].astype(str).str.strip().str.lower()
    # no or unknown category is general cargo
    return category.map(PORT_CATEGORY_MAP).fillna("general cargo").astype(object)


RULES = {
    "road_edges": road_edges,
    "railway_edges": railway_edges,
    "railway_nodes": railway_nodes,
    "airport_terminal_polygons": constant("airport_terminal"),
    "airport_field_polygons": constant("airport_field"),
    "iww_polygons": constant("general cargo"),
    "maritime_polygons": maritime_polygons,
}

# Source columns each rule reads
RULE_COLUMNS = {
    "road_edges": ["bridge", "paved"],
    "railway_edges": ["gauge", "structure", "status"],
    "railway_nodes": ["infra"],
    "maritime_polygons": ["type"],
}


def assign_cost_type(layer: str, df: pd.DataFrame) -> pd.Series:
    """cost_type for each row of `layer`; all null for layers with no rule."""
    rule = RULES.get(layer)
    if rule is None:
        return pd.Series(None, index=df.index, dtype=object)
    return rule(df)


def unique_ids(ids: pd.Series, layer: str) -> pd.Series:
    """Make IDs unique and not null.

    Several features can share their facility's ID (e.g. the terminal
    polygons of one airport). Each repeated ID gets a suffix _1, _2, ... in
    row order; a null ID becomes {layer}_{row}. Unique IDs are unchanged.
    """
    ids = ids.astype(object)
    null = ids.isna()
    out = ids.astype(str).where(~null, [f"{layer}_{i}" for i in range(len(ids))])
    repeated = out.duplicated(keep=False)
    if repeated.any():
        counter = out[repeated].groupby(out[repeated]).cumcount() + 1
        out[repeated] = out[repeated] + "_" + counter.astype(str)
    if out.duplicated().any():
        raise ValueError(f"{layer}: could not make IDs unique: {out[out.duplicated()].head().tolist()}")
    return out


def apply_mapping(cost_type: pd.Series, layer: str, mapping: pd.DataFrame) -> pd.Series:
    """Null the cost_types the vulnerability mapping marks exposure-only.

    `mapping` has columns layer, cost_type and curve_id; a row with no
    curve_id is exposure-only. A cost_type of the layer with no row in the
    mapping is an error, so new categories can't drop out unnoticed.
    """
    rows = mapping[mapping.layer == layer]
    present = set(cost_type.dropna().unique())
    unmapped = sorted(present - set(rows.cost_type))
    if unmapped:
        raise ValueError(f"{layer}: cost_types {unmapped} have no row in the vulnerability mapping")
    return cost_type.where(cost_type.isin(set(costed(rows).cost_type)), None)


MAPPING_COLUMNS = ["layer", "cost_type", "curve_id", "cost_id", "cost_statistic"]


def read_mapping(path) -> pd.DataFrame:
    """The vulnerability mapping CSV, as strings with blanks for empty cells, checked."""
    mapping = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(set(MAPPING_COLUMNS) - set(mapping.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if mapping.duplicated(["layer", "cost_type"]).any():
        raise ValueError(f"{path}: repeated (layer, cost_type) rows")
    return mapping


def costed(mapping: pd.DataFrame) -> pd.DataFrame:
    """Rows of the mapping with a damage curve; the rest are exposure-only."""
    return mapping[mapping.curve_id.fillna("").astype(str).str.strip() != ""]
