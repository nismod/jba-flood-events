"""HAZ x HAZ correlation of hazard and of loss over the simulated years (first attempt).

For the HAZs of an area run (prepared/area/haz.parquet), over every simulated year:

- hazard: the largest event return period of each HAZ in the year, as log10(RP);
  a year with no event at a HAZ counts as RP 1 (log 0)
- loss: the year's total undefended damage to all assets in each HAZ, as
  log(1 + USD); HAZs that never have damage have no loss row or column

Pearson correlation between every pair of HAZ columns gives two matrices.
Rows and columns are sorted along a Hilbert curve through the HAZ centroids,
so HAZs near each other on the map are mostly near each other in the order
and nearby blocks show along the diagonal.

Run by the plot_haz_correlation rule, or by hand:

    python workflow/scripts/plot_haz_correlation.py --data data/processed \
        --figure data/processed/figures/haz_correlation.png \
        --matrices data/processed/correlation/haz_correlation.npz

The matrices file holds HAZ IDs in order, centroid lon and lat, and the
hazard and loss matrices. Pairs of HAZs in different JBA regions are
correlated over independently simulated years, so expect them near zero.
"""

from pathlib import Path

import click
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from pyproj import Geod

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HAZARD_COLOUR, LOSS_COLOUR = "#257de0", "#f47230"  # categorical slots 1, 2
# Diverging blue (positive) <-> red (negative), neutral grey midpoint
DIVERGING = LinearSegmentedColormap.from_list(
    "corr", ["#a32a2b", "#ec4647", "#f6b0b0", "#efefef", "#9dc8f7", "#338ced", "#0e3d7e"])
DIVERGING.set_bad("#ffffff")
ORDER_RAMP = ListedColormap(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "text.parse_math": False,
})


def hilbert_index(x, y, order=16):
    """Position along a Hilbert curve of integer grid cells x, y in [0, 2**order)."""
    x, y = np.asarray(x, dtype=np.int64).copy(), np.asarray(y, dtype=np.int64).copy()
    d = np.zeros_like(x)
    s = 1 << (order - 1)
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += s * s * ((3 * rx) ^ ry)
        # rotate the quadrant
        flip = ~ry & rx
        x[flip] = s - 1 - x[flip]
        y[flip] = s - 1 - y[flip]
        swap = ~ry
        x[swap], y[swap] = y[swap], x[swap].copy()
        s >>= 1
    return d


def hilbert_order(lon, lat, order=16):
    n = (1 << order) - 1
    span = max(lon.max() - lon.min(), lat.max() - lat.min())  # equal scale on both axes
    gx = np.round((lon - lon.min()) / span * n).astype(np.int64)
    gy = np.round((lat - lat.min()) / span * n).astype(np.int64)
    return np.argsort(hilbert_index(gx, gy, order), kind="stable")


def event_years(data, event_type):
    paths = sorted((data / "prepared" / "events" / event_type / "years").glob("*.parquet"))
    years = pd.concat(pd.read_parquet(p) for p in paths).rename(columns={"event.id": "event_id"})
    return years.set_index("event_id")["year"]


def correlation(matrix):
    """Pearson correlation of the columns; constant columns give NaN rows and columns."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(matrix, rowvar=False)


def annual_matrix(values, haz_ids, years, fill):
    """years x HAZ array from a frame of (haz, year, value)."""
    table = values.pivot_table(index="year", columns="haz", values="value", aggfunc="first")
    table = table.reindex(index=years, columns=haz_ids)
    return table.fillna(fill).to_numpy(dtype=np.float64)


def distance_profile(corr, dist_km, bins):
    """Mean and quartiles of off-diagonal correlation in distance bins."""
    iu = np.triu_indices_from(corr, k=1)
    c, d = corr[iu], dist_km[iu]
    ok = np.isfinite(c)
    c, d = c[ok], d[ok]
    idx = np.digitize(d, bins) - 1
    rows = []
    for i in range(len(bins) - 1):
        v = c[idx == i]
        if len(v):
            rows.append((0.5 * (bins[i] + bins[i + 1]), v.mean(), *np.percentile(v, [25, 75]), len(v)))
    return pd.DataFrame(rows, columns=["km", "mean", "q25", "q75", "pairs"])


@click.command()
@click.option("--data", "data", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--figure", required=True, type=click.Path(dir_okay=False), help="PNG to write")
@click.option("--matrices", required=True, type=click.Path(dir_okay=False), help="NPZ of the matrices to write")
@click.option("--type", "event_type", default="Sim", show_default=True, help="Event set to correlate over")
@click.option("--years", "n_years", default=10000, show_default=True, help="Years the simulated event set represents")
def main(data, figure, matrices, event_type, n_years):
    data, figure, matrices = Path(data), Path(figure), Path(matrices)
    figure.parent.mkdir(parents=True, exist_ok=True)
    matrices.parent.mkdir(parents=True, exist_ok=True)

    haz = gpd.read_parquet(data / "prepared" / "area" / "haz.parquet").dissolve("haz_id").reset_index()
    centroids = haz.geometry.representative_point()
    lon, lat = centroids.x.to_numpy(), centroids.y.to_numpy()
    order = hilbert_order(lon, lat)
    haz, lon, lat = haz.iloc[order].reset_index(drop=True), lon[order], lat[order]
    haz_ids = haz.haz_id.astype(str).tolist()

    year_of = event_years(data, event_type)
    years = np.sort(year_of.unique())

    # Hazard: annual maximum HAZ return period
    rp = pq.read_table(data / "prepared" / "events" / f"{event_type}_haz_event_rp.parquet",
                       filters=[("haz_id", "in", haz_ids)]).to_pandas()
    rp = rp.rename(columns={"haz_id": "haz", "event.id": "event_id"})
    rp["year"] = rp.event_id.map(year_of)
    rp = rp.dropna(subset=["year"]).groupby(["haz", "year"], as_index=False).rp.max()
    rp["value"] = np.log10(rp.rp)
    hazard = correlation(annual_matrix(rp, haz_ids, years, fill=0.0))

    # Loss: annual total undefended damage over all layers
    frames = [pd.read_parquet(p, columns=["haz", "event_id", "damage_undefended_usd"])
              for p in sorted((data / "event_losses" / event_type).glob("*/haz.parquet"))]
    loss = pd.concat(frames).dropna()
    loss = loss[loss.haz.isin(haz_ids)]
    loss["year"] = loss.event_id.map(year_of)
    loss = loss.dropna(subset=["year"]).groupby(["haz", "year"], as_index=False).damage_undefended_usd.sum()
    loss["value"] = np.log1p(loss.damage_undefended_usd)
    loss_corr = correlation(annual_matrix(loss, haz_ids, years, fill=0.0))

    np.savez_compressed(matrices, haz=np.array(haz_ids), lon=lon, lat=lat,
                        hazard=hazard.astype(np.float32), loss=loss_corr.astype(np.float32))

    # Distance between HAZ centroids, for the fall-off with distance
    geod = Geod(ellps="WGS84")
    n = len(haz_ids)
    dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        _, _, d = geod.inv(np.full(n, lon[i]), np.full(n, lat[i]), lon, lat)
        dist[i] = d / 1000
    bins = np.r_[0, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1300, 1700, 2200]
    prof_h = distance_profile(hazard, dist, bins)
    prof_l = distance_profile(loss_corr, dist, bins)

    # Figure: key map, two matrices, fall-off with distance
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1, 1], height_ratios=[1, 0.5], hspace=0.22, wspace=0.25, top=0.93, bottom=0.07)
    ax_map = fig.add_subplot(gs[0, 0])
    haz.assign(position=np.arange(n)).plot(ax=ax_map, column="position", cmap=ORDER_RAMP, edgecolor="white",
                                           linewidth=0.1)
    ax_map.set_axis_off()
    ax_map.set_title("Key: position in the order", loc="left", fontsize=9.5, fontweight="bold")
    ax_map.text(0, -0.04, "Light = first rows/columns, dark = last.\nHilbert curve through HAZ centroids",
                transform=ax_map.transAxes, fontsize=8, color=INK2, va="top")

    n_loss = int(np.isfinite(np.diag(loss_corr)).sum())
    for k, (mat, label) in enumerate([(hazard, f"Hazard: annual max log10(RP), {n:,} HAZs"),
                                      (loss_corr, f"Loss: annual log(1 + damage), {n_loss:,} HAZs with damage")]):
        ax = fig.add_subplot(gs[0, 1 + k])
        im = ax.imshow(mat, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="antialiased")
        ax.set_title(label, loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xticks([0, n - 1], ["first", "last"], fontsize=7.5)
        ax.set_yticks([0, n - 1], ["first", "last"], fontsize=7.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([0.92, 0.45, 0.01, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"Pearson correlation over {n_years:,} years", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    ax = fig.add_subplot(gs[1, 1:])
    for prof, colour, label in [(prof_h, HAZARD_COLOUR, "Hazard"), (prof_l, LOSS_COLOUR, "Loss")]:
        ax.fill_between(prof.km, prof.q25, prof.q75, color=colour, alpha=0.15, lw=0)
        ax.plot(prof.km, prof["mean"], color=colour, lw=2, marker="o", ms=4, markeredgecolor="white", label=label)
        last = prof.iloc[-1]
        ax.text(last.km * 1.06, last["mean"], label, color=INK, fontsize=8.5,
                va="bottom" if label == "Hazard" else "top")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(10, 3000)
    ax.set_xticks([25, 50, 100, 200, 500, 1000, 2000], ["25", "50", "100", "200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=0.6)
    ax.set_xlabel("Distance between HAZ centroids (km)")
    ax.set_ylabel("Correlation (mean; band: middle 50%)")
    ax.set_title("How correlation falls off with distance", loc="left", fontsize=9.5, fontweight="bold")

    fig.text(0.01, 0.985, "Do HAZs flood, and lose, in the same years? HAZ x HAZ correlation (first attempt)",
             fontsize=12, fontweight="bold", va="bottom")
    fig.text(0.01, 0.975, "Simulated JBA events grouped by year. Rows and columns in the same Hilbert-curve order; "
             "blocks on the diagonal are groups of nearby HAZs that move together. White: no damage at that HAZ",
             fontsize=8.5, color=INK2, va="top")
    fig.savefig(figure)
    plt.close(fig)

    for name, prof in [("hazard", prof_h), ("loss", prof_l)]:
        print(name, prof.round(3).to_string(index=False))
    print("wrote", figure, matrices)


if __name__ == "__main__":
    main()
