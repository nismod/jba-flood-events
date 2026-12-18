"""Summary figures for an area run (area.adm0), read from the processed data.

Run by the plot_area rule, or by hand:

    python workflow/scripts/plot_area.py --data data/processed --out data/processed/figures

Countries are those of prepared/area/chunks.json. Writes to --out:

    ead_by_country.png       expected annual damage per country, by asset type
    defences_by_country.png  undefended and defended expected annual damage
    exceedance.png           annual damage by return period, one panel per country
    haz_ead_map.png          expected annual damage per HAZ, with country outlines
    top_assets.png           the assets with the highest expected annual damage
    disconnection.png        draft disconnection metrics per country (if disconnection was run)
    annual_ecdf.png          ECDF of each simulated year's total damage and people affected, per country
"""

import json
from pathlib import Path

import click
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ticker import FuncFormatter

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Categorical slots 1-3 (validated together); slot order follows the entity, not its rank
AIRPORT, RAIL, ROAD = "#257de0", "#f47230", "#00b894"
UNDEF, DEF = "#257de0", "#f47230"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
HALO = [patheffects.withStroke(linewidth=3, foreground="white")]

COUNTRY_NAMES = {"KEN": "Kenya", "TZA": "Tanzania", "UGA": "Uganda", "RWA": "Rwanda", "BDI": "Burundi"}
GROUPS = {  # asset layers shown, and the colour of each group
    "Airports": (["airport_field_polygons", "airport_terminal_polygons"], AIRPORT),
    "Railways": (["railway_edges", "railway_nodes"], RAIL),
    "Roads": (["road_edges"], ROAD),
}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "text.parse_math": False,
})


def usd(x, _=None):
    if x == 0:
        return "$0"
    if abs(x) >= 1e5:
        return f"${x / 1e6:,.1f}M"
    return f"${x / 1e3:,.0f}k" if abs(x) >= 1e3 else f"${x:,.0f}"


def title(ax, text, sub, y=1.02):
    ax.set_title(f"{text}\n", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.text(0, y, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def fig_title(fig, text, sub):
    fig.text(0.01, 1.0, text, fontsize=12, fontweight="bold", color=INK, va="bottom")
    fig.text(0.01, 0.985, sub, fontsize=9, color=INK2, va="top")


def read_layer_ead(data, layer):
    path = data / "risk" / layer / "adm0_expected_annual.parquet"
    return pd.read_parquet(path) if path.exists() else None


def event_years(data, event_type):
    """event_id -> (region, year) for the events of every converted region."""
    paths = sorted((data / "prepared" / "events" / event_type / "years").glob("*.parquet"))
    years = pd.concat(pd.read_parquet(p) for p in paths).rename(columns={"event.id": "event_id"})
    return years.set_index("event_id")[["region", "year"]]


def annual_totals(events, years, value_columns):
    """Sum per (adm0, region, year) of per-event values; years without any event value are absent."""
    events = events.join(years, on="event_id", how="inner")
    return events.groupby(["adm0", "region", "year"], as_index=False)[value_columns].sum()


def count(x, _=None):
    return f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k" if x >= 1e3 else f"{x:g}"


def ecdf_panel(ax, values, n_years, colour, label, **style):
    """Step ECDF over all n_years: years missing from `values` count as zero."""
    v = np.sort(values[values > 0])
    p0 = 1 - len(v) / n_years  # share of years with nothing
    if len(v) == 0:
        return p0
    f = p0 + np.arange(1, len(v) + 1) / n_years
    ax.step(np.r_[v[0], v], np.r_[p0, f], where="post", color=colour, label=label, **style)
    return p0


def annual_ecdf(data, out, event_type, countries, names, order, n_years):
    years = event_years(data, event_type)
    # Damage: every layer's per-event country totals
    frames = []
    for path in sorted((data / "event_losses" / event_type).glob("*/adm0.parquet")):
        frames.append(pd.read_parquet(path, columns=["adm0", "event_id", "damage_undefended_usd", "damage_defended_usd"]))
    damage = pd.concat(frames)
    damage = damage[damage.adm0.isin(countries)].fillna(0)
    damage = damage.groupby(["adm0", "event_id"], as_index=False).sum()
    damage = annual_totals(damage, years, ["damage_undefended_usd", "damage_defended_usd"])
    # People affected: cut off or detoured, per event (person-events)
    parts = sorted((data / "disconnection" / event_type / "events").glob("part-*.parquet"))
    people = None
    if parts:
        d = pd.concat(pd.read_parquet(p) for p in parts)
        d = d[d.adm0.isin(countries)]
        d["affected"] = d.population_disconnected + d.population_detoured
        d = d.pivot_table(index=["adm0", "event_id"], columns="protection", values="affected", aggfunc="sum").fillna(0)
        people = annual_totals(d.reset_index(), years, [c for c in ("undefended", "defended") if c in d.columns])

    rows = [("damage", "Annual damage", usd)] + ([("people", "Annual people affected", None)] if people is not None else [])
    ordered = list(order[::-1])
    fig, axes = plt.subplots(len(rows), len(ordered), figsize=(2.6 * len(ordered) + 1, 2.9 * len(rows)), squeeze=False)
    for r, (kind, ylabel, fmt) in enumerate(rows):
        for ax, c in zip(axes[r], ordered):
            if kind == "damage":
                d = damage[damage.adm0 == c]
                series = [("damage_defended_usd", DEF, "Defended"), ("damage_undefended_usd", UNDEF, "Undefended")]
            else:
                d = people[people.adm0 == c]
                series = [("defended", DEF, "Defended"), ("undefended", UNDEF, "Undefended")]
            regions = sorted(d.region.unique())
            p0s = []
            for col, colour, label in series:
                if col in d.columns:
                    # One ECDF per JBA region: regions are modelled independently, so their years don't align
                    for region in regions:
                        # Defended drawn first and wider, undefended on top and thinner, so both show
                        style = {"lw": 3.2, "alpha": 0.9} if colour == DEF else {"lw": 1.4}
                        p0s.append(ecdf_panel(ax, d.loc[d.region == region, col].to_numpy(), n_years, colour,
                                              label if region == regions[0] else None, **style))
            ax.set_xscale("log")
            ax.set_ylim(0, 1.0)
            for q, rp in [(0.9, 10), (0.99, 100)]:
                ax.axhline(q, color=AXIS, lw=0.8, ls="--", zorder=0)
                ax.text(0.03, q, f"1-in-{rp} year", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                        fontsize=7, color=INK2)
            if fmt:
                ax.xaxis.set_major_formatter(FuncFormatter(fmt))
            else:
                ax.xaxis.set_major_formatter(FuncFormatter(count))
            ax.tick_params(labelsize=7.5)
            if p0s:
                ax.text(0.03, 0.03, f"{p0s[0]:.0%} of years: none", transform=ax.transAxes, fontsize=7.5,
                        color=INK2, va="bottom")
            if r == 0:
                ax.set_title(names[c], loc="left", fontsize=10, fontweight="bold", pad=12)
            if c == ordered[0]:
                ax.set_ylabel(f"{ylabel}\nshare of years at or below", fontsize=8.5)
                if len(regions) > 1:
                    ax.text(0.03, 0.12, "one line per JBA region", transform=ax.transAxes, fontsize=7, color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles[::-1], labels[::-1], frameon=False, fontsize=7.5, loc="center left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig_title(fig, "How each simulated year turns out: ECDF of annual totals",
              f"{n_years:,} simulated years. Damage: all asset types. People affected: cut off or detoured "
              "(DRAFT, person-events). Log x scale; years with none start each line")
    fig.savefig(out / "annual_ecdf.png")
    plt.close(fig)


@click.command()
@click.option("--data", "data", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--out", required=True, type=click.Path(file_okay=False))
@click.option("--admin", default=None, help="Admin-1 layer for country outlines [default: {data}/admin/adm1.gpkg]")
@click.option("--type", "event_type", default="Sim", show_default=True, help="Event set the risk outputs use")
@click.option("--years", default=10000, show_default=True, help="Years the simulated event set represents")
def main(data, out, admin, event_type, years):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    area = json.loads((data / "prepared" / "area" / "chunks.json").read_text())
    countries = list(area["adm0"])
    if not countries:
        raise click.UsageError("No area.adm0 in prepared/area/chunks.json: these figures are per country")
    names = {c: COUNTRY_NAMES.get(c, c) for c in countries}
    sub_area = f"{', '.join(names.values())}. River flooding, JBA simulated events, {years:,} years"

    # Expected annual damage per (country, group)
    rows = []
    for group, (layers, _) in GROUPS.items():
        for layer in layers:
            d = read_layer_ead(data, layer)
            if d is None:
                continue
            d = d[d.adm0.isin(countries)]
            for r in d.itertuples():
                rows.append((r.adm0, group, r.expected_annual_damage_undefended_usd,
                             r.expected_annual_damage_defended_usd))
    ead = pd.DataFrame(rows, columns=["adm0", "group", "undefended", "defended"]).fillna(0)
    by = ead.pivot_table(index="adm0", columns="group", values="undefended", aggfunc="sum").reindex(
        index=countries, columns=list(GROUPS)).fillna(0)
    totals = pd.read_parquet(data / "risk" / "all" / "adm0_expected_annual.parquet").set_index("adm0").reindex(countries)
    order = totals.expected_annual_damage_undefended_usd.sort_values().index

    # 1. Stacked by asset type
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(countries) + 1.6))
    left = np.zeros(len(order))
    y = np.arange(len(order))
    for group, (_, colour) in GROUPS.items():
        vals = by.loc[order, group].to_numpy()
        ax.barh(y, vals, 0.6, left=left, color=colour, edgecolor="white", linewidth=1.5, label=group)
        for yi, v, l0 in zip(y, vals, left):
            if v > 0.06 * by.to_numpy().sum(axis=1).max():
                ax.text(l0 + v / 2, yi, usd(v), ha="center", va="center", fontsize=8, color="white" if colour != ROAD else INK)
        left += vals
    for yi, t in zip(y, totals.loc[order].expected_annual_damage_undefended_usd):
        ax.text(t, yi, f"  {usd(t)}", va="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_yticks(y, [names[c] for c in order])
    ax.xaxis.set_major_formatter(FuncFormatter(usd))
    ax.set_xlim(0, left.max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncols=3, loc="lower right")
    title(ax, "Expected annual damage to transport assets, by country",
          f"Undefended. {sub_area}. Ports have no damage curve and are left out")
    fig.savefig(out / "ead_by_country.png")
    plt.close(fig)

    # 2. Undefended and defended
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(countries) + 1.6))
    h = 0.36
    t = totals.loc[order]
    ax.barh(y + h / 2 + 0.01, t.expected_annual_damage_undefended_usd, h, color=UNDEF, label="Undefended")
    ax.barh(y - h / 2 - 0.01, t.expected_annual_damage_defended_usd, h, color=DEF, label="Defended")
    for yi, u, d in zip(y, t.expected_annual_damage_undefended_usd, t.expected_annual_damage_defended_usd):
        ax.text(u, yi + h / 2, f"  {usd(u)}", va="center", fontsize=8.5, color=INK)
        ax.text(d, yi - h / 2, f"  {usd(d)}  ({1 - d / u:.0%} less)", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [names[c] for c in order])
    ax.xaxis.set_major_formatter(FuncFormatter(usd))
    ax.set_xlim(0, t.expected_annual_damage_undefended_usd.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    title(ax, "Effect of flood defences on expected annual damage", sub_area)
    fig.savefig(out / "defences_by_country.png")
    plt.close(fig)

    # 3. Exceedance, one panel per country (own y scale)
    ex = pd.read_parquet(data / "risk" / "all" / "adm0_exceedance.parquet")
    ex = ex[ex.adm0.isin(countries)].groupby(["adm0", "return_period"], as_index=False)[
        ["damage_undefended_usd", "damage_defended_usd"]].sum()
    ordered = list(order[::-1])
    ncols = 3
    nrows = int(np.ceil(len(ordered) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3 * nrows), squeeze=False)
    for ax, c in zip(axes.flat, ordered):
        d = ex[ex.adm0 == c].sort_values("return_period")
        for col, colour, label in [("damage_undefended_usd", UNDEF, "Undefended"), ("damage_defended_usd", DEF, "Defended")]:
            ax.plot(d.return_period, d[col], color=colour, lw=2, marker="o", ms=4,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        ax.set_xscale("log")
        ax.set_xticks(d.return_period, [f"{r:g}" for r in d.return_period], fontsize=8)
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(FuncFormatter(usd))
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(names[c], loc="left", fontsize=10, fontweight="bold")
    for ax in axes.flat[len(ordered):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("Return period (years)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig_title(fig, "Annual damage to transport assets, by return period",
              "Total damage in a year, all asset types. Each panel has its own scale")
    fig.savefig(out / "exceedance.png")
    plt.close(fig)

    # 4. Map of expected annual damage per HAZ, with country outlines
    haz = gpd.read_parquet(data / "prepared" / "area" / "haz.parquet").dissolve("haz_id").reset_index()
    risk = pd.read_parquet(data / "risk" / "all" / "haz_expected_annual.parquet")
    haz = haz.merge(risk, left_on="haz_id", right_on="haz", how="left")
    v = haz.expected_annual_damage_undefended_usd
    fig, ax = plt.subplots(figsize=(8, 9))
    haz[~(v > 0)].plot(ax=ax, color="#efefef", edgecolor="white", linewidth=0.2)
    haz[v > 0].plot(ax=ax, column="expected_annual_damage_undefended_usd", cmap=ListedColormap(BLUES),
                    norm=LogNorm(vmin=100, vmax=v.max()), edgecolor="white", linewidth=0.2, legend=True,
                    legend_kwds={"label": "Expected annual damage, undefended (log scale)", "shrink": 0.5,
                                 "format": FuncFormatter(usd)})
    admin_path = Path(admin) if admin else data / "admin" / "adm1.gpkg"
    if admin_path.exists():
        adm = gpd.read_file(admin_path, bbox=tuple(area["extent"]), columns=["shapeGroup"])
        outline = adm[adm.shapeGroup.isin(countries)].dissolve("shapeGroup")
        outline.boundary.plot(ax=ax, color=INK, linewidth=0.8)
        x0, x1 = ax.get_xlim()
        for c, g in outline.iterrows():
            p = g.geometry.representative_point()
            if g.geometry.area > 5:  # square degrees: label inside large countries
                ax.text(p.x, p.y, names[c].upper(), fontsize=9, color=INK2, ha="center", fontweight="bold",
                        path_effects=HALO, alpha=0.8)
            else:  # small countries: label to the west, with a leader
                ax.annotate(names[c].upper(), (p.x, p.y), xytext=(x0 - 0.3, p.y), textcoords="data",
                            fontsize=8, color=INK2, ha="right", va="center", fontweight="bold",
                            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6})
    top = haz.nlargest(6, "expected_annual_damage_undefended_usd")
    for g in top.itertuples():
        p = g.geometry.representative_point()
        ax.annotate(usd(g.expected_annual_damage_undefended_usd), (p.x, p.y), xytext=(10, 6),
                    textcoords="offset points", fontsize=8, color=INK, path_effects=HALO,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.set_axis_off()
    title(ax, "Expected annual damage by hydrological zone (HAZ)",
          f"{len(haz):,} HAZs meeting the selected countries, analysed whole across borders; "
          "grey = no damage; six largest labelled", y=1.0)
    fig.savefig(out / "haz_ead_map.png")
    plt.close(fig)

    # 5. Top assets
    frames = []
    for group, (layers, colour) in GROUPS.items():
        for layer in layers:
            path = data / "risk" / layer / "asset_expected_annual.parquet"
            if path.exists():
                d = pd.read_parquet(path)[["id", "expected_annual_damage_undefended_usd"]]
                frames.append(d.assign(group=group, colour=colour))
    assets = pd.concat(frames).nlargest(15, "expected_annual_damage_undefended_usd")[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    yy = np.arange(len(assets))
    ax.barh(yy, assets.expected_annual_damage_undefended_usd, 0.6, color=assets.colour)
    for yi, val in zip(yy, assets.expected_annual_damage_undefended_usd):
        ax.text(val, yi, f"  {usd(val)}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy, assets.id, fontsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(usd))
    ax.set_xlim(0, assets.expected_annual_damage_undefended_usd.max() * 1.15)
    ax.grid(axis="y", visible=False)
    shown = [g for g in GROUPS if g in set(assets.group)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUPS[g][1]) for g in shown]
    ax.legend(handles, shown, frameon=False, loc="lower right")
    share = assets.expected_annual_damage_undefended_usd.sum() / totals.expected_annual_damage_undefended_usd.sum()
    title(ax, "The 15 assets with the highest expected annual damage",
          f"Undefended, whole HAZs. Together {share:.0%} of the selected countries' total")
    fig.savefig(out / "top_assets.png")
    plt.close(fig)

    # 6. Disconnection (draft)
    dpath = data / "disconnection" / event_type / "risk" / "adm0_expected_annual.parquet"
    if dpath.exists():
        dx = pd.read_parquet(dpath)
        dx = dx[(dx.protection == "undefended") & dx.adm0.isin(countries)].set_index("adm0").reindex(order)
        metrics = [("expected_annual_population_disconnected", "Cut off from all urban centres", 1e6, "M"),
                   ("expected_annual_population_detoured", "Longer route to an urban centre", 1e6, "M"),
                   ("expected_annual_detour_person_km", "Extra person-km", 1e6, "M")]
        fig, axes = plt.subplots(1, 3, figsize=(10, 0.55 * len(countries) + 1.8), sharey=True)
        for ax, (col, label, scale, unit) in zip(axes, metrics):
            vals = dx[col] / scale
            ax.barh(y, vals, 0.6, color=UNDEF)
            for yi, val in zip(y, vals):
                ax.text(val, yi, f" {val:,.2f}{unit}", va="center", fontsize=8, color=INK)
            ax.set_xlim(0, vals.max() * 1.35)
            ax.set_title(label, loc="left", fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="x", labelsize=8)
        axes[0].set_yticks(y, [names[c] for c in order])
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig_title(fig, "DRAFT: disruption to trips to urban centres, expected per year",
                  "Undefended. People are person-events (summed over a year's events). "
                  "Likely overstated: whole roads fail, one road per population cell")
        fig.savefig(out / "disconnection.png")
        plt.close(fig)

    # 7. ECDF of annual totals
    annual_ecdf(data, out, event_type, countries, names, order, years)

    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
