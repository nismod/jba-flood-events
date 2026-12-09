"""Download a file, or download a zip archive and extract one member from it.

A plain file:

    python workflow/scripts/fetch.py \
        --url 'https://zenodo.org/records/13889558/files/Table_D3_Costs_V1.1.0.xlsx?download=1' \
        --output incoming_data/nirandjan-2024-vulnerability/Table_D3_Costs_V1.1.0.xlsx

One file from a zip (the zip is kept, so a rerun extracts without
downloading again):

    python workflow/scripts/fetch.py \
        --url https://.../GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.zip \
        --zip_path incoming_data/ghsl/GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.zip \
        --member GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.tif \
        --output processed_data/population/GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.tif
"""

import logging
import os
import shutil
import urllib.request
import zipfile

import click


def download(url, path):
    """Download to path, via a .part file so an interrupted download leaves nothing behind."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = path + ".part"
    with urllib.request.urlopen(url) as response, open(partial, "wb") as fh:
        shutil.copyfileobj(response, fh, length=1 << 20)
    os.replace(partial, path)


def extract(zip_path, member, output):
    """Extract the one member whose basename is `member` to `output`."""
    with zipfile.ZipFile(zip_path) as zf:
        matches = [n for n in zf.namelist() if os.path.basename(n) == member]
        if len(matches) != 1:
            raise click.ClickException(f"{member} found {len(matches)} times in {zip_path}: {zf.namelist()}")
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        partial = output + ".part"
        with zf.open(matches[0]) as src, open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        os.replace(partial, output)


@click.command()
@click.option("--url", required=True)
@click.option("--output", required=True)
@click.option("--zip_path", default=None, help="Where to keep the zip; needs --member")
@click.option("--member", default=None, help="File inside the zip, matched on its basename")
def main(url, output, zip_path, member):
    if bool(zip_path) != bool(member):
        raise click.UsageError("--zip_path and --member go together")
    if not member:
        logging.info("Downloading %s", url)
        download(url, output)
    else:
        if not os.path.exists(zip_path):
            logging.info("Downloading %s", url)
            download(url, zip_path)
        extract(zip_path, member, output)
    logging.info("Wrote %s", output)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    main()
