# src/data_prep.py
import os
import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree
from datetime import datetime, timedelta
from joblib import Parallel, delayed

def read_shapefile(census_folder):
    shp_path = os.path.join(census_folder, "census_tracts.shp")
    return gpd.read_file(shp_path)

def load_air_csvs(no2_path, o3_path, pm25_path):
    # rename columns to standard names: station_id, latitude, longitude, date, value
    no2 = pd.read_csv(no2_path, parse_dates=["Date"])
    no2 = no2.rename(columns={
        "Site ID": "station_id",
        "Site Latitude": "latitude",
        "Site Longitude": "longitude",
        "Daily Max 1-hour NO2 Concentration": "value",
        "Date": "date"
    })
    no2["pollutant"] = "NO2"

    o3 = pd.read_csv(o3_path, parse_dates=["Date"])
    o3 = o3.rename(columns={
        "Site ID": "station_id",
        "Site Latitude": "latitude",
        "Site Longitude": "longitude",
        "Daily Max 8-hour Ozone Concentration": "value",
        "Date": "date"
    })
    o3["pollutant"] = "O3"

    pm = pd.read_csv(pm25_path, parse_dates=["Date"])
    pm = pm.rename(columns={
        "Site ID": "station_id",
        "Site Latitude": "latitude",
        "Site Longitude": "longitude",
        "Daily Mean PM2.5 Concentration": "value",
        "Date": "date"
    })
    pm["pollutant"] = "PM25"

    return pd.concat([no2, o3, pm], ignore_index=True)

def pivot_pollutants(df):
    pivot = df.pivot_table(
        index=["station_id","latitude","longitude","date"],
        columns="pollutant",
        values="value",
        aggfunc="mean"
    ).reset_index()
    return pivot

# IDW interpolation code remains unchanged
def idw_interpolate_to_centroids(station_df, census_gdf, power=2, k=8):
    census = census_gdf.copy()
    census["centroid"] = census.geometry.centroid
    census["cx"] = census.centroid.x
    census["cy"] = census.centroid.y
    tracts = census[['tract_id','cx','cy']].copy()

    station_coords = station_df[['station_id','latitude','longitude']].drop_duplicates()
    station_xy = station_coords[['longitude','latitude']].values

    dates = np.sort(station_df['date'].unique())
    tract_xy = tracts[['cx','cy']].values

    def process_date(d):
        day_df = station_df[station_df['date']==d].dropna(subset=['latitude','longitude'])
        if day_df.empty:
            return None
        coords = day_df[['longitude','latitude']].values
        t = cKDTree(coords)
        dists, idxs = t.query(tract_xy, k=min(k,len(coords)))
        if dists.ndim == 1:
            dists = dists[:,None]; idxs = idxs[:,None]
        with np.errstate(divide='ignore'):
            weights = 1.0 / (dists**power)
        weights[dists==0] = 1e12
        wnorm = weights / weights.sum(axis=1, keepdims=True)
        pollutant_array = []
        for pol in ['NO2','O3','PM25']:
            vals = day_df[pol].values
            vals_k = vals[idxs]
            weighted = np.nansum(wnorm * vals_k, axis=1)
            pollutant_array.append(weighted)
        df_day = pd.DataFrame(np.vstack(pollutant_array).T, columns=['NO2','O3','PM25'])
        df_day['tract_id'] = tracts['tract_id'].values
        df_day['date'] = d
        return df_day

    processed = Parallel(n_jobs=6)(delayed(process_date)(d) for d in dates)
    processed = [p for p in processed if p is not None]
    if not processed:
        return pd.DataFrame(columns=['tract_id','date','NO2','O3','PM25'])
    return pd.concat(processed, ignore_index=True)

def build_spatio_temporal_panel(census_folder, no2_path,o3_path,pm25_path, sdoh_csv, admissions_csv=None):
    census_gdf = read_shapefile(census_folder)

    # ensure tract_id column exists
    if 'TRACTCE' in census_gdf.columns:
        census_gdf = census_gdf.rename(columns={'TRACTCE':'tract_id'})
    elif 'GEOID' in census_gdf.columns:
        census_gdf = census_gdf.rename(columns={'GEOID':'tract_id'})
    else:
        census_gdf['tract_id'] = census_gdf.index.astype(str)

    air = load_air_csvs(no2_path,o3_path,pm25_path)
    pivot = pivot_pollutants(air)
    pivot = pivot.dropna(subset=['latitude','longitude'])

    daily_by_tract = idw_interpolate_to_centroids(pivot, census_gdf)

    panel = daily_by_tract

    if admissions_csv is not None:
        adm = pd.read_csv(admissions_csv)
        adm.rename(columns=lambda x: x.strip(), inplace=True) 
        adm['Date'] = pd.to_datetime(adm['Date'], dayfirst=True)
        adm.rename(columns={'hospital_admissions':'admissions_count'}, inplace=True)
        panel = panel.merge(adm[['Date','admissions_count']], left_on='date', right_on='Date', how='left')

        panel['admissions_count'] = panel['admissions_count'].fillna(0)
    else:
        panel['admissions_count'] = np.nan



    # merge sdoh if needed (assuming same as original)
    # sdoh = pd.read_excel(sdoh_csv)  # if xlsx
    # panel = panel.merge(sdoh, on='tract_id', how='left')

    panel = panel.sort_values(['tract_id','date']).reset_index(drop=True)
    return panel, census_gdf

# sequence builder remains unchanged
def make_sequences(panel_df, seq_len=14, stride=1, static_cols=None, dynamic_cols=None, target_col='admissions_count'):
    seqs_dyn, seqs_static, ys, meta = [], [], [], []
    if dynamic_cols is None:
        dynamic_cols = ['NO2','O3','PM25']
    if static_cols is None:
        static_cols = [c for c in panel_df.columns if c not in ['tract_id','date']+dynamic_cols+[target_col]]
    grouped = panel_df.groupby('tract_id')
    for tract, g in grouped:
        g = g.sort_values('date').reset_index(drop=True)
        values_dyn = g[dynamic_cols].values
        values_static = g[static_cols].iloc[0].values
        values_target = g[target_col].values
        n = len(g)
        for start in range(0, n - seq_len, stride):
            end = start + seq_len
            if end >= n: break
            x_dyn = values_dyn[start:end]
            y = values_target[end]
            if np.isnan(y): continue
            seqs_dyn.append(x_dyn)
            seqs_static.append(values_static)
            ys.append(y)
            meta.append((tract, g.loc[end,'date']))
    return np.array(seqs_dyn), np.array(seqs_static), np.array(ys).astype(np.float32), meta

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--census_zip", required=True)
    parser.add_argument("--no2", required=True)
    parser.add_argument("--o3", required=True)
    parser.add_argument("--pm25", required=True)
    parser.add_argument("--sdoh", required=False)
    parser.add_argument("--admissions", required=False)
    parser.add_argument("--out_panel", default="data/panel.parquet")
    args = parser.parse_args()

    panel, census_gdf = build_spatio_temporal_panel(
        args.census_zip, args.no2, args.o3, args.pm25, args.sdoh, args.admissions
    )
    panel.to_parquet(args.out_panel)
    print("Saved panel to", args.out_panel)
