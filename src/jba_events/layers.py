"""Asset layer names: `{asset_type}_{edges|nodes|polygons}`, e.g. `road_edges`.

Kept free of heavy imports so the Snakefile can use it.
"""

# geometry kind by layer name suffix
GEOMETRY_KINDS = {
    "edges": "line",
    "nodes": "point",
    "polygons": "polygon",
}


def is_layer_name(layer: str) -> bool:
    return layer.rsplit("_", 1)[-1] in GEOMETRY_KINDS


def layer_kind(layer: str) -> str:
    """Geometry kind from a layer name such as `road_edges` or `airport_field_polygons`."""
    suffix = layer.rsplit("_", 1)[-1]
    try:
        return GEOMETRY_KINDS[suffix]
    except KeyError:
        raise ValueError(f"Layer '{layer}' must end in one of {sorted(GEOMETRY_KINDS)}") from None


def layer_asset_type(layer: str) -> str:
    """Asset type, used to find damage curves, e.g. `road_edges` -> `road`."""
    return layer.rsplit("_", 1)[0]
