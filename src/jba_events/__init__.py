"""Flood event exposure, damage and risk for transport assets from JBA event sets.

Modules:

- layers: asset layer names and their geometry kinds
- grid: the continental hazard grid and per-HAZ windows of it
- split: split asset geometries on a grid window
- exposure: asset pieces within one HAZ, with mapped depths, SoP and admin region
- events: link observation points to HAZs, return period per (HAZ, event)
- depth: interpolate event depth from mapped return period depths
- defences: effective return period behind a flood defence (JBA growth curve)
- damage: unit costs, damage curves, and piece or asset tables per event
- risk: expected annual values and exceedance values from an event set
- cost_type: cost types from OSM attributes, and the vulnerability mapping
- io: GeoPackage writes that work on the network filestore
- sql: DuckDB quoting, readers and connection helpers for the scripts
- disconnection: draft population-disconnected metric

The command-line scripts in `workflow/scripts/` and the `Snakefile` use this package.
"""
