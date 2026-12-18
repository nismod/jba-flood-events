"""Summarise exposure per layer and HAZ, as a check on the split step.

One row per (layer, HAZ): assets, pieces and total size over all pieces in
the HAZ (from the split summaries), and, from the wet pieces, the size in
defended areas and the size wet at each mapped RP. Compare the totals against
the source layers and look for HAZs with unexpectedly little or much exposure.

Example:

    python workflow/scripts/qa_summary.py --rp 20 --rp 50 \
        --output processed_data/qa/exposure_summary.csv \
        road_edges=processed_data/exposure/road_edges=processed_data/exposure_summary/road_edges
"""

import logging
import os

import click
import pandas as pd

from jba_events.exposure import depth_column
from jba_events.sql import connect, ident, literal


@click.command()
@click.option("--rp", "rps", required=True, multiple=True, type=float)
@click.option("--output", required=True, type=click.Path(dir_okay=False))
@click.argument("layers", nargs=-1, required=True)
def main(rps, output, layers):
    """LAYERS: layer=pieces_dir=summary_dir, for each layer."""
    wet = ", ".join(
        f"sum(CASE WHEN {ident(depth_column(rp))} > 0 THEN size ELSE 0 END) AS {ident(f'size_wet_rp{rp:g}')}"
        for rp in rps
    )
    con = connect()
    frames = []
    for item in layers:
        layer, pieces_dir, summary_dir = item.split("=", 2)
        pieces = literal(os.path.join(pieces_dir, "part-*.parquet"))
        summary = literal(os.path.join(summary_dir, "part-*.parquet"))
        frames.append(
            con.sql(
                f"""
                WITH totals AS (
                    SELECT CAST(haz AS VARCHAR) AS haz, count(DISTINCT id) AS assets, sum(pieces) AS pieces,
                        sum(size) AS size, sum(pieces_wet) AS pieces_wet, sum(size_wet) AS size_wet
                    FROM read_parquet({summary}, union_by_name = true) GROUP BY ALL
                ),
                wet AS (
                    SELECT CAST(haz AS VARCHAR) AS haz, any_value(size_unit) AS size_unit,
                        sum(CASE WHEN sop IS NOT NULL AND NOT isnan(sop) THEN size ELSE 0 END) AS size_wet_defended,
                        {wet}
                    FROM read_parquet({pieces}, union_by_name = true) GROUP BY ALL
                )
                SELECT {literal(layer)} AS layer, * FROM totals LEFT JOIN wet USING (haz) ORDER BY haz
                """
            ).df()
        )
    summary = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    summary.to_csv(output, index=False)
    logging.info("Wrote %d rows to %s", len(summary), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
