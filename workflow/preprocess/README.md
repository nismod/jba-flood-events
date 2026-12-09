# Hand-run preprocessing

These scripts made the inputs that the Snakefile reads from `paths.data`.
No rule runs them: run them by hand, from the repository root, before the
workflow. Each reads data paths from `config.json` at the repository root.

| Script | Reads (under `paths.incoming_data`) | Writes (under `paths.data`) |
|---|---|---|
| `preprocess.py` | `global_2021/GlobalDefendedAreas/**/*.shp`, `global_2021/GlobalEventSet/**/RiverOpInfo_*.csv` | `defended_areas/defended_areas.gpkg`, `events/RiverOpInfo.gpkg` |
| `osm_extract_v2.py` | `osm/africa-*.osm.pbf` | `infrastructure/africa_osm_airports_terminals.parquet` (in incoming) |
| `airports_preprocess.py` | `infrastructure/africa_airports_*` | `infrastructure/africa_airport_{terminal,field}_polygons_network.parquet` |
| `iww_preprocess.py` | `infrastructure/*terminals*` | `infrastructure/africa_iww_inland_airports_footprints_joined_modified.geoparquet` (in incoming) |
| `roads_preprocess.py` | `infrastructure/{edges,nodes}_with_topology.geoparquet`, `infrastructure/africa_roads_network.gpkg` | `infrastructure/africa_roads_{edges,nodes}_complete.geoparquet` (how these became `africa_road_{edges,nodes}_network.parquet` is not recorded here) |

Known problems:

- `roads_preprocess.py` imports `utils_new`, which isn't in this repository.
- The scripts need packages the workflow doesn't declare: `fsspec`,
  `igraph` (`python-igraph`), `pyrosm`, `quackosm`, `tqdm`.
- Cost types are no longer added here: `prepare_assets` assigns them (see
  `src/jba_events/cost_type.py`).
