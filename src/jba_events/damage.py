"""Unit costs and damage curves per asset layer."""

import os
from glob import glob

from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import snail.damages as sndam

from jba_events.defences import GROWTH_CURVE_K, effective_rp
from jba_events.depth import event_depths, zero_depth_rp
from jba_events.exposure import depth_column

# cost table column holding the unit cost, by geometry kind
COST_COLUMNS = {
    "line": "mean_cost_usd_per_m",
    "polygon": "mean_cost_usd_per_sqm",
    "point": "mean_cost_usd",
}


def load_unit_costs(cost_table_path, kind: str) -> pd.Series:
    """Unit cost indexed by cost_type."""
    column = COST_COLUMNS[kind]
    cost = pd.read_csv(cost_table_path)
    missing = {"cost_type", column} - set(cost.columns)
    if missing:
        raise ValueError(f"{cost_table_path}: missing columns {sorted(missing)}")
    if cost.cost_type.duplicated().any():
        dupes = cost.cost_type[cost.cost_type.duplicated()].unique()
        raise ValueError(f"{cost_table_path}: duplicate cost_type rows {list(dupes)}")
    return cost.set_index("cost_type")[column]


def load_curves(curves_dir) -> dict:
    """Damage curve per cost_type, read from `{curves_dir}/{cost_type}.csv`."""
    curves = {}
    for path in sorted(glob(os.path.join(curves_dir, "*.csv"))):
        cost_type = os.path.splitext(os.path.basename(path))[0]
        curves[cost_type] = sndam.PiecewiseLinearDamageCurve.from_csv(
            path,
            intensity_col="flood_depth_m",
            damage_col="damage_fraction_mean",
            comment="#",
        )
    return curves


def check_costs_and_curves(cost_types, unit_costs: pd.Series, curves: dict, layer: str):
    """Raise if any costed asset has no unit cost or no damage curve."""
    needed = set(pd.Series(cost_types).dropna().unique())
    no_cost = sorted(needed - set(unit_costs.index))
    no_curve = sorted(needed - set(curves))
    if no_cost or no_curve:
        raise ValueError(
            f"{layer}: cost_types without a unit cost: {no_cost}; without a damage curve: {no_curve}"
        )


# Cap the size of the (pieces x events) arrays computed at once
MAX_CELLS_PER_CHUNK = 5_000_000


class EventMatrices(NamedTuple):
    """Per (piece, event) arrays. Damage is NaN for exposure-only pieces."""

    depth: np.ndarray
    fraction: np.ndarray
    damage: np.ndarray
    rp_defended: np.ndarray  # effective RP behind the piece's defence; 0 if held back
    depth_defended: np.ndarray
    fraction_defended: np.ndarray
    damage_defended: np.ndarray


class PieceCosting:
    """Per-piece inputs to the damage calculation, for one layer in one HAZ.

    `splits` is a piece table from `jba_events.exposure.split_layer`. Only
    pieces that are wet at some mapped RP are kept. `growth_curve_k` sets the
    defence growth curve (see `jba_events.defences`).
    """

    def __init__(self, splits: pd.DataFrame, rps, horp: float, kind: str, layer: str,
                 cost_table=None, curves_dir=None, growth_curve_k: float = GROWTH_CURVE_K):
        self.rps = np.array(sorted(rps), dtype=float)
        depths = splits[[depth_column(rp) for rp in self.rps]].to_numpy(dtype=np.float64)
        wet = (depths > 0).any(axis=1)
        self.splits = splits[wet].reset_index(drop=True)
        self.depths = depths[wet]
        self.first_wet, self.z = zero_depth_rp(self.depths, self.rps, horp)
        self.size = self.splits["size"].to_numpy(dtype=float)
        self.sop = self.splits["sop"].to_numpy(dtype=float)  # NaN if undefended
        self.defended_rows = np.flatnonzero(~np.isnan(self.sop))
        self.growth_curve_k = growth_curve_k
        self.cost_type = self.splits["cost_type"].to_numpy(dtype=object)
        self.costed = pd.notna(self.cost_type)
        self.unit_cost = np.full(len(self.splits), np.nan)
        self.curves = {}
        if self.costed.any():
            if cost_table is None or not os.path.exists(cost_table):
                raise ValueError(f"{layer}: pieces have a cost_type but there is no cost table ({cost_table})")
            unit_costs = load_unit_costs(cost_table, kind)
            self.curves = load_curves(curves_dir) if curves_dir and os.path.isdir(curves_dir) else {}
            check_costs_and_curves(self.cost_type, unit_costs, self.curves, layer)
            self.unit_cost = self.splits["cost_type"].map(unit_costs).to_numpy(dtype=float)

    def __len__(self):
        return len(self.splits)

    def event_chunks(self, events: pd.DataFrame):
        """Yield slices of `events` sized to bound memory use."""
        step = max(1, MAX_CELLS_PER_CHUNK // max(1, len(self)))
        for start in range(0, len(events), step):
            yield events.iloc[start : start + step]

    def _fraction(self, depth: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Damage fraction for `depth`, whose rows are the pieces `rows`; NaN if not costed."""
        frac = np.full(depth.shape, np.nan)
        cost_type = self.cost_type[rows]
        for ct in pd.unique(cost_type[self.costed[rows]]):
            sel = np.flatnonzero(cost_type == ct)
            frac[sel] = np.asarray(self.curves[ct].damage_fraction(depth[sel].ravel())).reshape(len(sel), -1)
        # no damage where dry, whatever the curve gives at 0 m
        return np.where((depth <= 0) & ~np.isnan(frac), 0.0, frac)

    def matrices(self, event_rp: np.ndarray) -> EventMatrices:
        """Undefended and defended depth, damage fraction and damage, each (pieces, events).

        Defended values use the effective RP behind each piece's defence: no
        flooding at or below the SoP, and a reduced RP above it.
        """
        event_rp = np.asarray(event_rp, dtype=float)
        all_rows = np.arange(len(self))
        d = event_depths(self.depths, self.rps, self.first_wet, self.z, event_rp)
        frac = self._fraction(d, all_rows)
        value = (self.size * self.unit_cost)[:, None]
        damage = value * frac

        rp_def = np.broadcast_to(event_rp[None, :], d.shape).copy()
        d_def, frac_def, damage_def = d.copy(), frac.copy(), damage.copy()
        rows = self.defended_rows
        if len(rows):
            rp_def[rows] = effective_rp(event_rp[None, :], self.sop[rows, None], self.growth_curve_k)
            d_def[rows] = event_depths(self.depths[rows], self.rps, self.first_wet[rows], self.z[rows], rp_def[rows])
            frac_def[rows] = self._fraction(d_def[rows], rows)
            damage_def[rows] = value[rows] * frac_def[rows]
        return EventMatrices(d, frac, damage, rp_def, d_def, frac_def, damage_def)


def piece_event_table(costing: PieceCosting, events: pd.DataFrame, event_id_col: str) -> pd.DataFrame:
    """One row per (piece, event) with depth > 0.

    This is the full-detail table. The workflow doesn't store it, because it
    is a function of the piece table and the event RPs; call this to rebuild
    it for a subset of events when piece-level detail is needed.
    """
    frames = []
    for ev in costing.event_chunks(events):
        event_rp = ev["rp"].to_numpy(dtype=float)
        m = costing.matrices(event_rp)
        p, e = np.nonzero(m.depth > 0)
        frames.append(
            pd.DataFrame(
                {
                    "split_id": costing.splits["split_id"].to_numpy()[p],
                    "id": costing.splits["id"].to_numpy()[p],
                    "event_id": ev[event_id_col].to_numpy()[e],
                    "rp": event_rp[e].astype(np.float32),
                    "depth_m": m.depth[p, e].astype(np.float32),
                    "damage_fraction": m.fraction[p, e].astype(np.float32),
                    "damage_undefended_usd": m.damage[p, e],
                    "rp_defended": m.rp_defended[p, e].astype(np.float32),
                    "depth_defended_m": m.depth_defended[p, e].astype(np.float32),
                    "damage_defended_usd": m.damage_defended[p, e],
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# Summed values in the (asset, adm1, event) table; aggregations and risk use these
ASSET_EVENT_VALUES = ["exposed_size", "exposed_size_defended", "damage_undefended_usd", "damage_defended_usd"]


def asset_event_schema(event_id_type: pa.DataType, id_type: pa.DataType) -> pa.Schema:
    """Arrow schema of the (asset, adm1, event) table from `asset_event_chunks`."""
    return pa.schema(
        [
            ("id", id_type),
            ("adm1", pa.string()),
            ("event_id", event_id_type),
            ("rp", pa.float32()),
            ("max_depth_m", pa.float32()),
            ("max_depth_defended_m", pa.float32()),
            ("exposed_size", pa.float64()),
            ("exposed_size_defended", pa.float64()),
            ("damage_undefended_usd", pa.float64()),
            ("damage_defended_usd", pa.float64()),
        ]
    )


def asset_event_chunks(costing: PieceCosting, events: pd.DataFrame, event_id_col: str):
    """Yield tables with one row per (asset, adm1, event) with depth > 0.

    Pieces are summed to the asset within each admin-1 region, so an asset
    that crosses a boundary has one row per region. "Defended" values use the
    effective RP behind each piece's defence (see `PieceCosting.matrices`).
    Damage is null for assets with no costed piece.
    """
    if len(costing) == 0 or len(events) == 0:
        return
    keys = costing.splits[["id", "adm1"]]
    group = keys.groupby(["id", "adm1"], dropna=False, sort=False).ngroup().to_numpy()
    order = np.argsort(group, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(group[order]) != 0])
    group_keys = keys.iloc[order[starts]].reset_index(drop=True)
    group_costed = np.add.reduceat(costing.costed[order].astype(int), starts) > 0
    size = costing.size[order][:, None]

    for ev in costing.event_chunks(events):
        event_rp = ev["rp"].to_numpy(dtype=float)
        m = costing.matrices(event_rp)
        d, d_def = m.depth[order], m.depth_defended[order]
        damage = np.nan_to_num(m.damage[order], nan=0.0)
        damage_def = np.nan_to_num(m.damage_defended[order], nan=0.0)

        max_d = np.maximum.reduceat(d, starts, axis=0)
        g, e = np.nonzero(max_d > 0)
        costed = group_costed[g]

        def pick(matrix, how):
            return how.reduceat(matrix, starts, axis=0)[g, e]

        yield pd.DataFrame(
            {
                "id": group_keys["id"].to_numpy()[g],
                "adm1": group_keys["adm1"].to_numpy()[g],
                "event_id": ev[event_id_col].to_numpy()[e],
                "rp": event_rp[e].astype(np.float32),
                "max_depth_m": max_d[g, e].astype(np.float32),
                "max_depth_defended_m": pick(d_def, np.maximum).astype(np.float32),
                "exposed_size": pick(size * (d > 0), np.add),
                "exposed_size_defended": pick(size * (d_def > 0), np.add),
                "damage_undefended_usd": np.where(costed, pick(damage, np.add), np.nan),
                "damage_defended_usd": np.where(costed, pick(damage_def, np.add), np.nan),
            }
        )
