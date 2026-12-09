import sys
import os
import json
import pandas as pd
import geopandas as gpd
from shapely.geometry import shape, mapping, LineString
import numpy as np
import glob
import fsspec

def load_config():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    config_path = os.path.join(script_dir, '..', '..', 'config.json')

    with open(config_path, 'r') as config_fh:
        config = json.load(config_fh)
    return config

def main(config):
    # Merge all defended areas shp in one .gpkg file
    incoming = config['paths']['incoming_data']
    incoming_defended = os.path.join(incoming, "global_2021", "GlobalDefendedAreas")
    incoming_eventset = os.path.join(incoming, "global_2021","GlobalEventSet")

    output = config['paths']['data']
    output_defended = os.path.join(output, "defended_areas")
    output_events = os.path.join(output, "events")
   
    target_crs = "EPSG:4326" # WGS 84

    defended_files = glob.glob(
        os.path.join(incoming_defended, "**", "*.shp"),
        recursive=True
    )
    if not defended_files:
            return pd.Series([np.nan, np.nan, np.nan, np.nan])
    print("Found", len(defended_files), "files")
    dfs_defended = [gpd.read_file(f).to_crs(target_crs) for f in defended_files]
    data_defended = pd.concat(dfs_defended, ignore_index=True)
    data_defended = data_defended.drop(columns=["fid","SHAPE_Leng", "SHAPE_Area","Rel_date"], errors="ignore")

    data_defended.to_file(os.path.join(output_defended, "defended_areas.gpkg"), driver="GPKG")
    
    # Merge the regional OP info files into one .gpkg with point geometry. The
    # event files themselves are converted per region by the Snakefile
    # (events_to_parquet).
    event_files_info = glob.glob(
        os.path.join(incoming_eventset, "**", "RiverOpInfo_*.csv"),
        recursive=True
    )
    if not event_files_info:
            return pd.Series([np.nan, np.nan, np.nan, np.nan])
    dfs_info = [pd.read_csv(f) for f in event_files_info]
    data_info = pd.concat(dfs_info, ignore_index=True)
    data_info_with_geom = gpd.GeoDataFrame(
        data_info, 
        geometry=gpd.points_from_xy(data_info["op.lon"], data_info["op.lat"]),
        crs= "EPSG:4326" # Sets coordinate reference system to WGS 84 
    )
    data_info_with_geom.to_file(os.path.join(output_events, "RiverOpInfo.gpkg"), driver="GPKG")
   

if __name__ == '__main__':
    CONFIG = load_config()
    main(CONFIG)
