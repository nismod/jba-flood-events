"""List the HAZs that hold any wet asset piece, one ID per line.

Reads the piece tables written by `split_assets.py` for every layer and
chunk. Only these HAZs get per-HAZ damage jobs.

    python workflow/scripts/select_hazs.py --output processed_data/prepared/haz_ids.txt \
        processed_data/exposure/road_edges/part-0.parquet ...
"""

import logging
import os

import click

from jba_events.sql import connect, read_parquet


@click.command()
@click.option("--output", required=True, type=click.Path(dir_okay=False))
@click.argument("piece_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def main(output, piece_paths):
    ids = connect().sql(
        f"SELECT DISTINCT CAST(haz AS VARCHAR) AS haz FROM {read_parquet(piece_paths)} "
        "WHERE haz IS NOT NULL ORDER BY haz"
    ).df()["haz"].tolist()
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as fh:
        fh.write("".join(f"{haz}\n" for haz in ids))
    logging.info("Wrote %d HAZ IDs to %s", len(ids), output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
