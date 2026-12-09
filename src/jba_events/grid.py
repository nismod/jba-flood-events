"""The continental hazard grid, windows of it, and sampling of its cells.

All return period (RP) maps must share one grid. Cell indices
(`raster_i` column, `raster_j` row) are always global indices on that grid,
so they are consistent across HAZs and can be joined directly.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict

import numpy as np
import rasterio
import rasterio.windows
from affine import Affine


@dataclass(frozen=True)
class HazardGrid:
    crs: str
    width: int
    height: int
    transform: tuple  # first six affine coefficients (a, b, c, d, e, f)

    @property
    def affine(self) -> Affine:
        return Affine(*self.transform)

    @classmethod
    def from_raster(cls, path) -> "HazardGrid":
        with rasterio.open(path) as src:
            return cls(
                crs=src.crs.to_string(),
                width=src.width,
                height=src.height,
                transform=tuple(src.transform)[:6],
            )

    @classmethod
    def from_rasters(cls, paths) -> "HazardGrid":
        """Grid shared by all `paths`; raises if any raster differs."""
        paths = list(paths)
        grid = cls.from_raster(paths[0])
        for path in paths[1:]:
            other = cls.from_raster(path)
            if other.crs != grid.crs or (other.width, other.height) != (
                grid.width,
                grid.height,
            ):
                raise ValueError(f"Raster grid mismatch: {path} {other} != {grid}")
            if not np.allclose(other.transform, grid.transform, rtol=0, atol=1e-9):
                raise ValueError(f"Raster transform mismatch: {path} {other} != {grid}")
        if grid.transform[1] != 0 or grid.transform[3] != 0:
            raise ValueError("Rotated or sheared rasters are not supported")
        return grid

    def to_json(self, path):
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def from_json(cls, path) -> "HazardGrid":
        with open(path) as fh:
            data = json.load(fh)
        data["transform"] = tuple(data["transform"])
        return cls(**data)

    def cell_centres(self, i, j):
        """x, y of the centres of global cells (column i, row j)."""
        a, _, c, _, e, f = self.transform
        return c + (np.asarray(i) + 0.5) * a, f + (np.asarray(j) + 0.5) * e

    def window_for_bounds(self, bounds) -> "GridWindow":
        """Smallest window of whole cells covering `bounds`, cut to the grid."""
        minx, miny, maxx, maxy = bounds
        inv = ~self.affine
        cols, rows = zip(*[inv @ (x, y) for x in (minx, maxx) for y in (miny, maxy)])
        col_off = max(0, math.floor(min(cols)))
        row_off = max(0, math.floor(min(rows)))
        col_end = min(self.width, math.ceil(max(cols)))
        row_end = min(self.height, math.ceil(max(rows)))
        return GridWindow(
            grid=self,
            col_off=col_off,
            row_off=row_off,
            width=max(0, col_end - col_off),
            height=max(0, row_end - row_off),
        )


@dataclass(frozen=True)
class GridWindow:
    grid: HazardGrid
    col_off: int
    row_off: int
    width: int
    height: int

    @property
    def is_empty(self) -> bool:
        return self.width == 0 or self.height == 0

    @property
    def affine(self) -> Affine:
        return self.grid.affine @ Affine.translation(self.col_off, self.row_off)

    @property
    def bounds(self):
        a = self.affine
        x0, y0 = a @ (0, 0)
        x1, y1 = a @ (self.width, self.height)
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def cell_indices(self, x, y):
        """Local (i, j) of the cells containing points x, y; -1 if outside."""
        a, _, c, _, e, f = tuple(self.affine)[:6]
        i = np.floor((np.asarray(x) - c) / a).astype(np.int64)
        j = np.floor((np.asarray(y) - f) / e).astype(np.int64)
        outside = (i < 0) | (i >= self.width) | (j < 0) | (j >= self.height)
        i[outside] = -1
        j[outside] = -1
        return i, j


def clean_depths(data: np.ndarray, nodata) -> np.ndarray:
    """Band values as float32 depths, with nodata, non-finite and negative values as 0."""
    data = data.astype(np.float32)
    if nodata is not None and not np.isnan(nodata):
        data[data == nodata] = 0
    data[~np.isfinite(data) | (data < 0)] = 0
    return data


def sample_cells(path, i: np.ndarray, j: np.ndarray, threads: int = 8) -> np.ndarray:
    """Band 1 at global cells (column i, row j), as cleaned depths.

    Reads only the raster's internal tiles that hold a requested cell, so
    sparse cells across a continental raster are cheap. Tiles are read and
    decompressed in `threads` threads (GDAL releases the GIL), each with its
    own open dataset.
    """
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    out = np.zeros(len(i), dtype=np.float32)
    if len(i) == 0:
        return out
    with rasterio.open(path) as src:
        bh, bw = src.block_shapes[0]
        width, height = src.width, src.height
    n_block_cols = -(-width // bw)
    block = (j // bh) * n_block_cols + (i // bw)
    order = np.argsort(block, kind="stable")
    edges = np.flatnonzero(np.r_[True, np.diff(block[order]) != 0, True])
    groups = [order[start:end] for start, end in zip(edges[:-1], edges[1:])]

    def read_blocks(part):
        with rasterio.open(path) as src:
            for idx in part:
                b = block[idx[0]]
                col0, row0 = (b % n_block_cols) * bw, (b // n_block_cols) * bh
                window = rasterio.windows.Window(col0, row0, min(bw, width - col0), min(bh, height - row0))
                data = clean_depths(src.read(1, window=window), src.nodata)
                out[idx] = data[j[idx] - row0, i[idx] - col0]

    threads = max(1, min(threads, len(groups)))
    parts = [groups[k::threads] for k in range(threads)]
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(read_blocks, parts))
    return out
