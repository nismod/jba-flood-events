"""Flood event exposure, damage and risk for transport assets.

Assets are split once on the continental hazard grid, in chunks; per-HAZ jobs
then compute event depths and damages for the wet pieces of their HAZ. See
workflow-design.md.

    download_*, prepare_admin, prepare_centres, build_vulnerability
                         once              fetch and prepare population, urban centres, admin
                                           boundaries, damage curves and unit costs
    validate_inputs      once              check inputs, fail early with every problem found
    hazard_grid          once              check RP maps share one grid
    prepare_assets       per layer         unique IDs, cost_type, reproject, explode, sort,
                                           write bbox-indexed GeoParquet
    prepare_haz          once              HAZ polygons to a small sorted GeoParquet
    select_area          once (checkpoint) HAZs in area.adm0 (whole, across borders), and the asset
                                           chunks with features in their extent
    split_assets         per layer, chunk  split on the global grid; HAZ by cell centre, mapped depths,
                                           SoP and admin-1 per piece; keep wet pieces
    select_hazs          once (checkpoint) selected HAZs with any wet piece; only these get per-HAZ jobs
    events_to_parquet    per set, region   JBA regional event CSVs to Parquet, checked; event years
    link_haz_op          once              HAZ -> OP links (within, else nearest within limit)
    haz_event_rp         per event set     (HAZ, event) -> RP, geometric mean over OPs
    event_damages        per HAZ           depth and damage per (asset, adm1, event), all layers and event sets,
                                           to one intermediate file in the scratch directory
    gather_damages       per set, layer    the per-HAZ files to one table, sorted by HAZ
    aggregate_losses     per set, layer    event losses by HAZ, adm1, adm0
    risk_metrics         per layer + all   expected annual and exceedance values (annual totals per region)
    qa_summary           once              exposure per layer and HAZ
    disconnection_*      draft             population disconnected and detoured per event, and its risk
    network_criticality  draft, static     per asset: population disconnected or detoured if it alone fails
    plot_*               once              figures for an area run (target: plots)

Run everything:

    snakemake --profile profiles/local all     # one machine
    snakemake --profile profiles/slurm all     # SLURM

and then the figures, for an area run (area.adm0):

    snakemake --profile profiles/local plots
"""

import json
import os
from glob import glob

from jba_events.cost_type import costed, read_mapping
from jba_events.layers import is_layer_name, layer_asset_type

configfile: "workflow/config.yaml"

# Shared data paths; override the file with `--config paths_file=...`
PATHS_FILE = config.get("paths_file", "config.json")
if os.path.exists(PATHS_FILE):
    with open(PATHS_FILE) as fh:
        config["paths"] = json.load(fh)["paths"]

DATA = config["paths"]["data"]
# Intermediate files; local disk is fastest for a single machine, a shared
# directory for a cluster
SCRATCH = config["paths"].get("scratch") or os.path.join(DATA, "scratch")
INCOMING = config["paths"]["incoming_data"]
DAMAGE = config["damage"]
DISCONNECTION = config["disconnection"]


def data_path(*parts):
    return os.path.join(DATA, *parts)


def optional_path(relative):
    return data_path(relative) if relative else None


RPS = config["hazard"]["return_periods"]
RP_PATHS = [data_path(config["hazard"]["rp_path"].format(RP=rp)) for rp in RPS]
HAZ_PATH = data_path(config["haz"]["path"])
HAZ_ID_COLUMN = config["haz"]["id_column"]
TYPES = config["events"]["types"]
EVENTS_DIR = os.path.join(INCOMING, config["events"]["source_dir"])
REGIONS = list(config["events"]["regions"]) or sorted(
    r for r in glob_wildcards(os.path.join(EVENTS_DIR, "{region}", "SimEventInfo_{date}.csv")).region if "/" not in r
)
DEFENDED_PATH = optional_path(config["defended"]["path"])
ADMIN_PATH = optional_path(config["admin"]["path"])
AREA_ADM0 = list(config.get("area", {}).get("adm0") or [])
if AREA_ADM0 and not ADMIN_PATH:
    raise ValueError("area.adm0 needs admin.path")
RISK_TYPE = config["risk"]["event_type"]

if config["assets"]["layers"]:
    LAYERS = list(config["assets"]["layers"])
else:
    LAYERS = sorted(
        layer
        for layer in glob_wildcards(data_path(config["assets"]["source_path"])).layer
        if is_layer_name(layer)
    )

# Run on the submitting host, not as cluster jobs: targets, and downloads
# (compute nodes often can't reach the internet)
localrules:
    all,
    all_splits,
    plots,
    download_vulnerability,
    download_population,
    download_centres,


wildcard_constraints:
    HAZ=r"[^/]+",
    TYPE="|".join(TYPES),
    layer="|".join(LAYERS) if LAYERS else r"[^/]+",
    chunk=r"\d+",
    region=r"R\d+",

# Path templates; wildcards are filled by Snakemake.
SOURCE_ASSETS = data_path(config["assets"]["source_path"])
PREPARED_ASSETS = data_path("prepared", "assets", "{layer}.parquet")
# Wet asset pieces per (layer, chunk), sorted by HAZ, and a per-(HAZ, asset) summary of all pieces
PIECES_DIR = data_path("exposure", "{layer}")
PIECES = os.path.join(PIECES_DIR, "part-{chunk}.parquet")
PIECE_SUMMARY = data_path("exposure_summary", "{layer}", "part-{chunk}.parquet")
PREPARED_HAZ = data_path("prepared", "haz.parquet")
# The HAZs analysed (area.adm0) and the asset chunks that reach them, from select_area
AREA_HAZ = data_path("prepared", "area", "haz.parquet")
AREA_CHUNKS = data_path("prepared", "area", "chunks.json")
HAZ_EVENT_RP = data_path("prepared", "events", "{TYPE}_haz_event_rp.parquet")
EVENT_RP_PARQUET = data_path("prepared", "events", "{TYPE}", "rp", "{region}.parquet")
EVENT_YEARS = data_path("prepared", "events", "{TYPE}", "years", "{region}.parquet")
# Hive-partitioned: one directory per (TYPE, layer), read whole by the aggregation rules
# Per-HAZ damage files (all layers and event sets) are intermediate: written
# to the scratch directory and removed once gathered into one table per
# (event set, layer)
HAZ_DAMAGES = os.path.join(SCRATCH, "asset_event_damages", "haz={HAZ}.parquet")
ASSET_EVENTS = data_path("asset_event_damages", "{TYPE}", "{layer}.parquet")
EVENT_LOSSES = data_path("event_losses", "{TYPE}", "{layer}")
COST_TABLE = data_path(DAMAGE["cost_path"])
CURVES_DIR = data_path(DAMAGE["curves_dir"])
LEVELS = ["haz", "adm1", "adm0"]
RISK_FILES = ["{level}_expected_annual.parquet", "{level}_exceedance.parquet"]
# Values summed over layers in risk/all (damage only)
ALL_LAYER_VALUES = ["damage_undefended_usd", "damage_defended_usd"]

MAPPING_PATH = DAMAGE.get("vulnerability_mapping")
if MAPPING_PATH:
    # Built by build_vulnerability
    _costed = costed(read_mapping(MAPPING_PATH))
    _costed = _costed[_costed.layer.isin(LAYERS)]
    COST_FILES = sorted(COST_TABLE.format(layer=layer) for layer in _costed.layer.unique())
    CURVE_FILES = sorted(
        os.path.join(CURVES_DIR.format(asset_type=layer_asset_type(row.layer)), f"{row.cost_type}.csv")
        for row in _costed.itertuples()
    )
else:
    # Supplied by hand
    COST_FILES = [p for p in expand(COST_TABLE, layer=LAYERS) if os.path.exists(p)]
    CURVE_FILES = [
        f
        for layer in LAYERS
        for f in sorted(glob(os.path.join(CURVES_DIR.format(asset_type=layer_asset_type(layer)), "*.csv")))
    ]
MAPPING_FLAG = f"--vulnerability_mapping {MAPPING_PATH}" if MAPPING_PATH else ""


def flags(name, values):
    return " ".join(f"--{name} {value}" for value in values)


def admin_flags(adm0=True):
    if not ADMIN_PATH:
        return ""
    out = f"--admin_path {ADMIN_PATH} --adm1_column {config['admin']['adm1_column']}"
    return out + (f" --adm0_column {config['admin']['adm0_column']}" if adm0 else "")


DEFENDED_FLAGS = (
    f"--defended_path {DEFENDED_PATH} --sop_column {config['defended']['sop_column']}" if DEFENDED_PATH else ""
)
PROBABILITY_FLAGS = flags("probability", config["risk"]["exceedance_probabilities"])
# Event years for annual-aggregate exceedance; empty for occurrence exceedance
RISK_EVENT_YEARS = (
    expand(EVENT_YEARS, TYPE=RISK_TYPE, region=REGIONS) if config["risk"]["exceedance_basis"] == "annual" else []
)
YEARS_FLAGS = flags("event_years", RISK_EVENT_YEARS)


def split_chunks(layer):
    """Number of split_assets jobs for a layer (split.chunks, by layer, else split.default_chunks)."""
    return int(config["split"]["chunks"].get(layer, config["split"]["default_chunks"]))


def all_pieces(template=PIECES):
    """Piece tables of the chunks chosen by select_area; makes the calling input function wait for it."""
    with open(checkpoints.select_area.get().output.chunks) as fh:
        chunks = json.load(fh)["chunks"]
    return [template.format(layer=layer, chunk=chunk) for layer in LAYERS for chunk in chunks[layer]]


def duckdb_memory(wildcards, resources):
    """DuckDB memory limit: three quarters of the job's memory, leaving room for Python."""
    return f"{int(resources.mem_mb * 0.75)}MB"


def risk_outputs(directory, levels):
    return expand(os.path.join(directory, "{file}"), file=expand(RISK_FILES, level=levels), allow_missing=True)


def disconnection_targets():
    if not DISCONNECTION["enabled"]:
        return []
    return [
        *risk_outputs(data_path("disconnection", RISK_TYPE, "risk"), ["adm1", "adm0", "total"]),
        data_path("disconnection", "criticality.parquet"),
    ]


rule prepare_haz:
    """HAZ polygons as a small sorted GeoParquet, so the large GeoPackage is read once."""
    input:
        script="workflow/scripts/prepare_haz.py",
        haz=HAZ_PATH,
        grid=data_path("prepared", "hazard_grid.json"),
    output:
        PREPARED_HAZ,
    params:
        types=(
            f"--haz_type_column {config['haz']['type_column']} " + flags("exclude_type", config["haz"]["exclude_types"])
            if config["haz"].get("type_column") and config["haz"].get("exclude_types")
            else ""
        ),
    resources:
        mem_mb=16000,
    shell:
        """
        python {input.script} --haz_path {input.haz} --haz_id_column {HAZ_ID_COLUMN} {params.types} \
            --grid {input.grid} --output {output}
        """


checkpoint select_area:
    """HAZs to analyse (area.adm0, else all) and the asset chunks to split for them."""
    input:
        script="workflow/scripts/select_area.py",
        haz=PREPARED_HAZ,
        assets=expand(PREPARED_ASSETS, layer=LAYERS),
        admin=[ADMIN_PATH] if AREA_ADM0 else [],
    output:
        haz=AREA_HAZ,
        chunks=AREA_CHUNKS,
    resources:
        # 9.4 GB measured for Kenya
        mem_mb=12000,
    params:
        area=(
            f"--admin_path {ADMIN_PATH} --adm0_column {config['admin']['adm0_column']} " + flags("adm0", AREA_ADM0)
            if AREA_ADM0
            else ""
        ),
        assets=" ".join(
            f"--asset {layer} {PREPARED_ASSETS.format(layer=layer)} {split_chunks(layer)}" for layer in LAYERS
        ),
    shell:
        """
        python {input.script} --haz_path {input.haz} {params.area} {params.assets}             --haz_output {output.haz} --chunks_output {output.chunks}
        """


checkpoint select_hazs:
    """Selected HAZs with any wet asset piece; per-HAZ damage jobs are only made for these."""
    input:
        script="workflow/scripts/select_hazs.py",
        pieces=lambda wc: all_pieces(),
    output:
        data_path("prepared", "haz_ids.txt"),
    shell:
        "python {input.script} --output {output} {input.pieces}"


def hazs():
    """HAZ IDs from select_hazs; makes the calling input function wait for it."""
    with open(checkpoints.select_hazs.get().output[0]) as fh:
        return [line.strip() for line in fh if line.strip()]


rule all:
    default_target: True
    input:
        expand(ASSET_EVENTS, TYPE=TYPES, layer=LAYERS),
        expand(os.path.join(EVENT_LOSSES, "{level}.parquet"), TYPE=TYPES, layer=LAYERS, level=LEVELS),
        [risk_outputs(data_path("risk", layer), ["asset", *LEVELS]) for layer in LAYERS],
        risk_outputs(data_path("risk", "all"), LEVELS),
        data_path("qa", "exposure_summary.csv"),
        disconnection_targets(),


rule all_splits:
    """Piece tables only, for every layer: to check exposure before running damages."""
    input:
        lambda wc: all_pieces(),
        lambda wc: all_pieces(PIECE_SUMMARY),


rule validate_inputs:
    input:
        script="workflow/scripts/validate_inputs.py",
        haz=HAZ_PATH,
        ops=data_path(config["events"]["op_path"]),
        assets=expand(SOURCE_ASSETS, layer=LAYERS),
        costs=COST_FILES,
        curves=CURVE_FILES,
        mapping=[MAPPING_PATH] if MAPPING_PATH else [],
        defended=[DEFENDED_PATH] if DEFENDED_PATH else [],
        admin=[ADMIN_PATH] if ADMIN_PATH else [],
    output:
        data_path("prepared", "validation.json"),
    params:
        layers=flags("layer", LAYERS),
        admin=admin_flags(),
    resources:
        mem_mb=16000,
    shell:
        """
        python {input.script} --haz_path {input.haz} --haz_id_column {HAZ_ID_COLUMN} \
            --op_path {input.ops} {params.layers} \
            --asset_template '{SOURCE_ASSETS}' --id_column {config[assets][id_column]} \
            --cost_template '{COST_TABLE}' --curves_template '{CURVES_DIR}' \
            {DEFENDED_FLAGS} {params.admin} {MAPPING_FLAG} --output {output}
        """


rule hazard_grid:
    input:
        script="workflow/scripts/hazard_grid.py",
        rps=RP_PATHS,
    output:
        data_path("prepared", "hazard_grid.json"),
    shell:
        "python {input.script} --output {output} {input.rps}"


rule prepare_assets:
    input:
        script="workflow/scripts/prepare_assets.py",
        assets=SOURCE_ASSETS,
        grid=rules.hazard_grid.output,
        valid=rules.validate_inputs.output,
        mapping=[MAPPING_PATH] if MAPPING_PATH else [],
    output:
        PREPARED_ASSETS,
    resources:
        mem_mb=32000,
    shell:
        """
        python {input.script} --layer {wildcards.layer} --asset_path {input.assets} \
            --grid {input.grid} --id_column {config[assets][id_column]} {MAPPING_FLAG} --output {output}
        """


rule link_haz_op:
    input:
        script="workflow/scripts/link_haz_op.py",
        haz=AREA_HAZ,
        ops=data_path(config["events"]["op_path"]),
        valid=rules.validate_inputs.output,
    output:
        data_path("prepared", "events", "haz_op_links.parquet"),
    resources:
        mem_mb=16000,
    shell:
        """
        python {input.script} --haz_path {input.haz} --haz_id_column haz_id \
            --op_path {input.ops} --max_distance_m {config[events][nearest_op_max_distance_m]} \
            --distance_crs '{config[events][distance_crs]}' --output {output}
        """


def regional_event_file(kind):
    """The one {TYPE}{kind}_<date>.csv in a region's folder."""

    def find(wc):
        matches = glob(os.path.join(EVENTS_DIR, wc.region, f"{wc.TYPE}{kind}_*.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {wc.TYPE}{kind}_*.csv in {EVENTS_DIR}/{wc.region}, found {matches}")
        return matches[0]

    return find


rule events_to_parquet:
    """One region's event RPs and event years as Parquet, checked."""
    input:
        script="workflow/scripts/events_to_parquet.py",
        rp=regional_event_file("EventRp"),
        info=regional_event_file("EventInfo"),
    output:
        rp=EVENT_RP_PARQUET,
        years=EVENT_YEARS,
    params:
        memory_limit=duckdb_memory,
        # Only the risk event set's years are used (annual exceedance)
        require_years=lambda wc: "--require_years" if wc.TYPE == RISK_TYPE else "",
    resources:
        mem_mb=12000,
    shell:
        """
        python {input.script} --region {wildcards.region} --rp_csv {input.rp} --info_csv {input.info} \
            --rp_output {output.rp} --years_output {output.years} --memory_limit {params.memory_limit} {params.require_years}
        """


rule haz_event_rp:
    input:
        script="workflow/scripts/haz_event_rp.py",
        events=expand(EVENT_RP_PARQUET, region=REGIONS, allow_missing=True),
        links=rules.link_haz_op.output,
    output:
        HAZ_EVENT_RP,
    params:
        memory_limit=duckdb_memory,
    resources:
        mem_mb=16000,
    shell:
        """
        python {input.script} --links_path {input.links} --output {output} \
            --memory_limit {params.memory_limit} {input.events}
        """


rule split_assets:
    """One chunk of a layer's row groups, split on the continental grid."""
    input:
        script="workflow/scripts/split_assets.py",
        assets=PREPARED_ASSETS,
        haz=AREA_HAZ,
        grid=rules.hazard_grid.output,
        rps=RP_PATHS,
        defended=[DEFENDED_PATH] if DEFENDED_PATH else [],
        admin=[ADMIN_PATH] if ADMIN_PATH else [],
    output:
        pieces=PIECES,
        summary=PIECE_SUMMARY,
    params:
        rps=" ".join(f"--rp {rp} --rp_path {path}" for rp, path in zip(RPS, RP_PATHS)),
        n_chunks=lambda wc: split_chunks(wc.layer),
        admin=admin_flags(adm0=False),
    threads: config["resources"]["split_assets_threads"]
    resources:
        mem_mb=config["resources"]["split_assets_mem_mb"],
    shell:
        """
        python {input.script} --layer {wildcards.layer} --chunk {wildcards.chunk} --n_chunks {params.n_chunks} \
            --threads {threads} \
            --asset_path {input.assets} --haz_path {input.haz} --grid {input.grid} {params.rps} \
            {DEFENDED_FLAGS} {params.admin} --output {output.pieces} --summary_output {output.summary}
        """


rule event_damages:
    input:
        script="workflow/scripts/event_damages.py",
        haz_ids=rules.select_hazs.output,
        pieces=lambda wc: all_pieces(),
        haz_event_rp=expand(HAZ_EVENT_RP, TYPE=TYPES),
        costs=rules.validate_inputs.input.costs,
        curves=rules.validate_inputs.input.curves,
    output:
        temp(HAZ_DAMAGES),
    params:
        layers=flags("layer", LAYERS),
        types=flags("type", TYPES),
        rps=flags("rp", RPS),
    resources:
        mem_mb=config["resources"]["event_damages_mem_mb"],
    shell:
        """
        python {input.script} --haz_id {wildcards.HAZ} {params.layers} {params.types} \
            --pieces_template '{PIECES_DIR}' --haz_event_rp_template '{HAZ_EVENT_RP}' \
            {params.rps} --horp {config[hazard][horp]} \
            --growth_curve_k {config[defended][growth_curve_k]} --cost_template '{COST_TABLE}' \
            --curves_template '{CURVES_DIR}' --output {output}
        """


rule gather_damages:
    """One event set and layer from every per-HAZ damage file, sorted by HAZ."""
    input:
        script="workflow/scripts/gather_damages.py",
        hazs=lambda wc: expand(HAZ_DAMAGES, HAZ=hazs()),
    output:
        ASSET_EVENTS,
    resources:
        mem_mb=config["resources"]["risk_mem_mb"],
    params:
        memory=duckdb_memory,
    shell:
        """
        python {input.script} --type {wildcards.TYPE} --layer {wildcards.layer}             --memory_limit {params.memory} --temp_directory {SCRATCH}/duckdb             --output {output} {input.hazs}
        """


rule aggregate_losses:
    input:
        script="workflow/scripts/aggregate_losses.py",
        asset_events=ASSET_EVENTS,
        admin=[ADMIN_PATH] if ADMIN_PATH else [],
    output:
        expand(os.path.join(EVENT_LOSSES, "{level}.parquet"), level=LEVELS, allow_missing=True),
    params:
        admin=admin_flags(),
        output_dir=EVENT_LOSSES,
    resources:
        mem_mb=config["resources"]["risk_mem_mb"],
    shell:
        """
        python {input.script} --asset_events {input.asset_events} {params.admin} \
            --output_dir {params.output_dir}
        """


rule risk_metrics:
    input:
        script="workflow/scripts/risk_metrics.py",
        asset_events=expand(ASSET_EVENTS, TYPE=RISK_TYPE, allow_missing=True),
        losses=expand(os.path.join(EVENT_LOSSES, "{level}.parquet"), TYPE=RISK_TYPE, level=LEVELS, allow_missing=True),
        event_years=RISK_EVENT_YEARS,
    output:
        risk_outputs(data_path("risk", "{layer}"), ["asset", *LEVELS]),
    params:
        losses_dir=lambda wc: EVENT_LOSSES.format(TYPE=RISK_TYPE, layer=wc.layer),
        output_dir=lambda wc: data_path("risk", wc.layer),
    resources:
        mem_mb=config["resources"]["risk_mem_mb"],
    shell:
        """
        python {input.script} --years {config[risk][years]} {PROBABILITY_FLAGS} \
            --asset_events {input.asset_events} --event_losses_dir {params.losses_dir} \
            {YEARS_FLAGS} --output_dir {params.output_dir}
        """


rule risk_metrics_all_layers:
    input:
        script="workflow/scripts/risk_metrics.py",
        losses=expand(os.path.join(EVENT_LOSSES, "{level}.parquet"), TYPE=RISK_TYPE, layer=LAYERS, level=LEVELS),
        event_years=RISK_EVENT_YEARS,
    output:
        risk_outputs(data_path("risk", "all"), LEVELS),
    params:
        losses_dirs=flags("event_losses_dir", expand(EVENT_LOSSES, TYPE=RISK_TYPE, layer=LAYERS)),
        values=flags("value", ALL_LAYER_VALUES),
        output_dir=data_path("risk", "all"),
    shell:
        """
        python {input.script} --years {config[risk][years]} {PROBABILITY_FLAGS} {params.values} \
            {params.losses_dirs} {YEARS_FLAGS} --output_dir {params.output_dir}
        """


rule qa_summary:
    input:
        script="workflow/scripts/qa_summary.py",
        pieces=lambda wc: all_pieces(),
        summaries=lambda wc: all_pieces(PIECE_SUMMARY),
    output:
        data_path("qa", "exposure_summary.csv"),
    params:
        rps=flags("rp", RPS),
        layers=" ".join(
            f"{layer}={PIECES_DIR.format(layer=layer)}={os.path.dirname(PIECE_SUMMARY.format(layer=layer, chunk=0))}"
            for layer in LAYERS
        ),
    shell:
        "python {input.script} {params.rps} --output {output} {params.layers}"


# Draft population-disconnected and detour metrics, and static criticality

DISCONNECTION_BASELINE = data_path("disconnection", "baseline")
DISCONNECTION_EVENTS = data_path("disconnection", "{TYPE}", "events", "part-{chunk}.parquet")
CRITICALITY_PARTS = data_path("disconnection", "criticality", "part-{chunk}.parquet")
NETWORK_LAYER = DISCONNECTION["network_layer"]


if ADMIN_PATH:

    rule prepare_admin:
        """geoBoundaries CGAZ ADM1 to GeoPackage, keeping the admin-1 ID, admin-0 code and name."""
        input:
            script="workflow/scripts/prepare_admin.py",
            source=os.path.join(INCOMING, config["admin"]["source_path"]),
        output:
            ADMIN_PATH,
        shell:
            """
            python {input.script} --source {input.source} --adm1_column {config[admin][adm1_column]} \
                --adm0_column {config[admin][adm0_column]} --output {output}
            """


# Downloads go to paths.incoming_data
VULNERABILITY_URLS = {os.path.basename(url.split("?")[0]): url for url in DAMAGE["vulnerability_urls"].values()}
VULNERABILITY_XLSX = {
    name: os.path.join(INCOMING, DAMAGE["vulnerability_dir"], os.path.basename(url.split("?")[0]))
    for name, url in DAMAGE["vulnerability_urls"].items()
}
POPULATION_ZIP = os.path.join(INCOMING, "ghsl", os.path.basename(DISCONNECTION["population_url"]))
CENTRES_ZIP = os.path.join(INCOMING, "ghsl", os.path.basename(DISCONNECTION["centres_url"]))
CENTRES_GPKG = os.path.join(INCOMING, "ghsl", DISCONNECTION["centres_member"])


rule download_vulnerability:
    """One table of the Nirandjan et al. (2024) database, from Zenodo."""
    input:
        script="workflow/scripts/fetch.py",
    output:
        os.path.join(INCOMING, DAMAGE["vulnerability_dir"], "{filename}"),
    wildcard_constraints:
        filename="|".join(VULNERABILITY_URLS),
    params:
        url=lambda wc: VULNERABILITY_URLS[wc.filename],
    shell:
        "python {input.script} --url '{params.url}' --output {output}"


if MAPPING_PATH:

    rule build_vulnerability:
        """Damage curves and unit costs from the database, as chosen in the mapping CSV."""
        input:
            script="workflow/scripts/build_vulnerability.py",
            mapping=MAPPING_PATH,
            curves=VULNERABILITY_XLSX["curves"],
            costs=VULNERABILITY_XLSX["costs"],
        output:
            COST_FILES + CURVE_FILES,
        params:
            layers=flags("layer", LAYERS),
            curves_dir=data_path(os.path.dirname(DAMAGE["curves_dir"])),
            costs_dir=data_path(os.path.dirname(DAMAGE["cost_path"])),
        shell:
            """
            python {input.script} --mapping {input.mapping} --curves_xlsx {input.curves} \
                --costs_xlsx {input.costs} --eur_to_usd {DAMAGE[eur_to_usd]} {params.layers} \
                --curves_dir {params.curves_dir} --costs_dir {params.costs_dir}
            """


rule download_population:
    """JRC GHS-POP grid: download the zip, extract the GeoTIFF."""
    input:
        script="workflow/scripts/fetch.py",
    output:
        data_path(DISCONNECTION["population_path"]),
    params:
        url=DISCONNECTION["population_url"],
        zip_path=POPULATION_ZIP,
        member=os.path.basename(DISCONNECTION["population_path"]),
    shell:
        """
        python {input.script} --url '{params.url}' --zip_path '{params.zip_path}' \
            --member '{params.member}' --output {output}
        """


rule download_centres:
    """GHSL Urban Centre Database: download the zip, extract the GeoPackage."""
    input:
        script="workflow/scripts/fetch.py",
    output:
        CENTRES_GPKG,
    params:
        url=DISCONNECTION["centres_url"],
        zip_path=CENTRES_ZIP,
        member=DISCONNECTION["centres_member"],
    shell:
        """
        python {input.script} --url '{params.url}' --zip_path '{params.zip_path}' \
            --member '{params.member}' --output {output}
        """


rule prepare_centres:
    input:
        script="workflow/scripts/prepare_centres.py",
        ucdb=rules.download_centres.output,
    output:
        data_path(DISCONNECTION["centres_path"]),
    shell:
        "python {input.script} --ucdb {input.ucdb} --layer {DISCONNECTION[centres_layer]} --output {output}"


rule disconnection_baseline:
    input:
        script="workflow/scripts/disconnection_baseline.py",
        network=PREPARED_ASSETS.format(layer=NETWORK_LAYER),
        population=data_path(DISCONNECTION["population_path"]),
        centres=data_path(DISCONNECTION["centres_path"]),
        admin=[ADMIN_PATH] if ADMIN_PATH else [],
    output:
        expand(
            os.path.join(DISCONNECTION_BASELINE, "{file}"),
            file=["nodes.parquet", "edges.parquet", "sources.parquet", "summary.json"],
        ),
    params:
        admin=admin_flags(),
        # clipped to area.adm0 and a buffer around it, if set
        area=(flags("adm0", AREA_ADM0) + f" --area_buffer_m {DISCONNECTION['area_buffer_m']}") if AREA_ADM0 else "",
    resources:
        mem_mb=config["resources"]["disconnection_mem_mb"],
    shell:
        """
        python {input.script} --network {input.network} --population {input.population} \
            --centres {input.centres} --centre_id_column {DISCONNECTION[centre_id_column]} \
            {params.admin} {params.area} --network_crs '{DISCONNECTION[network_crs]}' \
            --max_snap_m {DISCONNECTION[max_snap_m]} --node_tolerance_m {DISCONNECTION[node_tolerance_m]} \
            --output_dir {DISCONNECTION_BASELINE}
        """


rule disconnection_events:
    input:
        script="workflow/scripts/disconnection_events.py",
        baseline=rules.disconnection_baseline.output,
        asset_events=lambda wc: ASSET_EVENTS.format(TYPE=wc.TYPE, layer=NETWORK_LAYER),
    output:
        DISCONNECTION_EVENTS,
    resources:
        mem_mb=config["resources"]["disconnection_mem_mb"],
    shell:
        """
        python {input.script} --baseline_dir {DISCONNECTION_BASELINE} --asset_events {input.asset_events} \
            --threshold_m {DISCONNECTION[depth_threshold_m]} --chunk {wildcards.chunk} \
            --n_chunks {DISCONNECTION[chunks]} --output {output}
        """


rule disconnection_risk:
    input:
        script="workflow/scripts/disconnection_risk.py",
        events=expand(DISCONNECTION_EVENTS, TYPE=RISK_TYPE, chunk=range(DISCONNECTION["chunks"])),
        event_years=RISK_EVENT_YEARS,
    output:
        risk_outputs(data_path("disconnection", RISK_TYPE, "risk"), ["adm1", "adm0", "total"]),
    params:
        output_dir=data_path("disconnection", RISK_TYPE, "risk"),
    shell:
        """
        python {input.script} --years {config[risk][years]} {PROBABILITY_FLAGS} \
            {YEARS_FLAGS} --output_dir {params.output_dir} {input.events}
        """


rule network_criticality:
    """Static: needs only the baseline network, not the flood events."""
    input:
        script="workflow/scripts/network_criticality.py",
        baseline=rules.disconnection_baseline.output,
    output:
        CRITICALITY_PARTS,
    resources:
        mem_mb=config["resources"]["disconnection_mem_mb"],
    shell:
        """
        python {input.script} --baseline_dir {DISCONNECTION_BASELINE} --chunk {wildcards.chunk} \
            --n_chunks {DISCONNECTION[criticality_chunks]} --output {output}
        """


rule network_criticality_summary:
    input:
        script="workflow/scripts/network_criticality_summary.py",
        parts=expand(CRITICALITY_PARTS, chunk=range(DISCONNECTION["criticality_chunks"])),
        asset_events=ASSET_EVENTS.format(TYPE=RISK_TYPE, layer=NETWORK_LAYER),
    output:
        data_path("disconnection", "criticality.parquet"),
    shell:
        """
        python {input.script} --asset_events {input.asset_events} \
            --threshold_m {DISCONNECTION[depth_threshold_m]} --years {config[risk][years]} \
            --output {output} {input.parts}
        """


# Figures for an area run, from the risk outputs. Not part of `all`; run the
# `plots` target once the run is done. They summarise per country, so need
# area.adm0.

FIGURES = data_path("figures")
AREA_FIGURES = [
    "ead_by_country.png",
    "defences_by_country.png",
    "exceedance.png",
    "haz_ead_map.png",
    "top_assets.png",
    "annual_ecdf.png",
] + (["disconnection.png"] if DISCONNECTION["enabled"] else [])
RISK_TYPE_YEARS = expand(EVENT_YEARS, TYPE=RISK_TYPE, region=REGIONS)


rule plots:
    input:
        expand(os.path.join(FIGURES, "{figure}"), figure=AREA_FIGURES),
        os.path.join(FIGURES, "haz_correlation.png"),


rule plot_area:
    """Per-country damage, exceedance, ECDF of annual totals, HAZ map, top assets and draft disconnection."""
    input:
        script="workflow/scripts/plot_area.py",
        area=AREA_CHUNKS,
        haz=AREA_HAZ,
        layer_risk=[
            data_path("risk", layer, f"{level}_expected_annual.parquet") for layer in LAYERS for level in ["asset", "adm0"]
        ],
        all_risk=risk_outputs(data_path("risk", "all"), ["haz", "adm0"]),
        losses=expand(os.path.join(EVENT_LOSSES, "adm0.parquet"), TYPE=RISK_TYPE, layer=LAYERS),
        event_years=RISK_TYPE_YEARS,
        disconnection=(
            [
                *expand(DISCONNECTION_EVENTS, TYPE=RISK_TYPE, chunk=range(DISCONNECTION["chunks"])),
                *rules.disconnection_risk.output,
            ]
            if DISCONNECTION["enabled"]
            else []
        ),
        admin=[ADMIN_PATH] if ADMIN_PATH else [],
    output:
        expand(os.path.join(FIGURES, "{figure}"), figure=AREA_FIGURES),
    params:
        admin=f"--admin {ADMIN_PATH}" if ADMIN_PATH else "",
    resources:
        mem_mb=8000,
    shell:
        """
        python {input.script} --data {DATA} --out {FIGURES} {params.admin} \
            --type {RISK_TYPE} --years {config[risk][years]}
        """


rule plot_haz_correlation:
    """HAZ x HAZ correlation of annual hazard and loss, in Hilbert-curve order (first attempt)."""
    input:
        script="workflow/scripts/plot_haz_correlation.py",
        haz=AREA_HAZ,
        haz_event_rp=expand(HAZ_EVENT_RP, TYPE=RISK_TYPE),
        losses=expand(os.path.join(EVENT_LOSSES, "haz.parquet"), TYPE=RISK_TYPE, layer=LAYERS),
        event_years=RISK_TYPE_YEARS,
    output:
        figure=os.path.join(FIGURES, "haz_correlation.png"),
        matrices=data_path("correlation", "haz_correlation.npz"),
    resources:
        # 4.6 GB measured for 2,221 HAZs; grows with the square of the HAZ count
        mem_mb=8000,
    shell:
        """
        python {input.script} --data {DATA} --figure {output.figure} --matrices {output.matrices} \
            --type {RISK_TYPE} --years {config[risk][years]}
        """
