"""S02-F.1 (D-20): export ERA5-Land daily 2 m air temperature (daily mean, daily max) from Google Earth Engine on the native
0.1 deg grid for the study area buffered by 15 km, and build the 1 km grid -> ERA5-Land cell lookup (cell containing the grid centre).

Collection ECMWF/ERA5_LAND/DAILY_AGGR, bands temperature_2m, temperature_2m_max (K -> degC). Native projection EPSG:4326,
transform [0.1, 0, -180.05, 0, -0.1, 90.05] (cell centres on multiples of 0.1 deg); exported with that exact grid.
Dates: 2018-2022, May-Sep (analysis window) plus Apr 15-30 and Oct 1-15 of each year, so that the DOY +-15 day climatology
used in F.3 is complete at the window edges (the extra days are used only for that climatology).
ERA5 is background air temperature only, never a predictor (D-04 not affected). Output read later through read_unrestricted().
Outputs: data/S02_era5land_daily.parquet (cell_id, lon, lat, date, t2m_mean_c, t2m_max_c);
         data/S02_era5land_grid_lookup.parquet (grid_id, cell_id, lon, lat, centre_in_masked_cell).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s02")
BANDS = ["temperature_2m", "temperature_2m_max"]


def main():
    import ee
    import geopandas as gpd
    t0 = time.time()
    res = da.results_dir()
    ck = res / "data" / "_ckpt" / "era5"
    ck.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=da.PATHS["gee_project"])

    grid = gpd.read_file(da.path_of("shared.grid_gpkg"), columns=["grid_id"])
    x0, y0, x1, y1 = grid.to_crs(6933).buffer(15000).to_crs(4326).total_bounds
    # snap to the native 0.1 deg cell edges (edges at k*0.1 + 0.05)
    e = lambda v, f: (f((v - 0.05) / 0.1) * 0.1 + 0.05)
    W, S, E, N = e(x0, np.floor), e(y0, np.floor), e(x1, np.ceil), e(y1, np.ceil)
    ncol, nrow = int(round((E - W) / 0.1)), int(round((N - S) / 0.1))
    region = ee.Geometry.Rectangle([W, S, E, N], "EPSG:4326", False)
    col = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(BANDS)
    frames = []
    for yr in range(2018, 2023):
        for (a, b) in [(f"{yr}-04-15", f"{yr}-07-01"), (f"{yr}-07-01", f"{yr}-10-16")]:
            path = ck / f"era5_{a}.parquet"
            if path.exists():
                frames.append(pd.read_parquet(path)); continue
            sub = col.filterDate(a, b)
            dates = sub.aggregate_array("system:index").getInfo()
            img = sub.toBands()  # bands '<index>_<band>'
            px = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY",
                                        "grid": {"dimensions": {"width": ncol, "height": nrow}, "crsCode": "EPSG:4326",
                                                 "affineTransform": {"scaleX": 0.1, "shearX": 0, "translateX": W,
                                                                     "shearY": 0, "scaleY": -0.1, "translateY": N}}})
            names = list(px.dtype.names)
            arr = np.stack([px[n].astype("float64") for n in names])
            nodata = None
            assert arr.shape[1:] == (nrow, ncol), (arr.shape, nrow, ncol)
            rr, cc = np.meshgrid(np.arange(nrow), np.arange(ncol), indexing="ij")
            lon = (W + 0.05 + 0.1 * cc).ravel().round(2); lat = (N - 0.05 - 0.1 * rr).ravel().round(2)
            out = []
            for d in dates:
                bm = arr[names.index(f"{d}_temperature_2m")].ravel(); bx = arr[names.index(f"{d}_temperature_2m_max")].ravel()
                bm = np.where(np.isfinite(bm) & (bm > 100), bm, np.nan); bx = np.where(np.isfinite(bx) & (bx > 100), bx, np.nan)  # masked -> 0/NaN
                out.append(pd.DataFrame({"lon": lon, "lat": lat, "date": pd.Timestamp(d[:8]), "t2m_mean_c": bm - 273.15, "t2m_max_c": bx - 273.15}))
            df = pd.concat(out, ignore_index=True)
            df.to_parquet(path, index=False)
            frames.append(df)
            print(f"  {a}..{b}: {len(dates)} days, {len(df)} rows", flush=True)
    era = pd.concat(frames, ignore_index=True).sort_values(["date", "lat", "lon"])
    era["cell_id"] = (era.lon * 10).round().astype(int).astype(str) + "_" + (era.lat * 10).round().astype(int).astype(str)
    valid_cell = era.groupby("cell_id").t2m_max_c.apply(lambda s: s.notna().mean() > 0.99)
    era = era[era.cell_id.isin(valid_cell.index[valid_cell])]
    era = era[["cell_id", "lon", "lat", "date", "t2m_mean_c", "t2m_max_c"]].reset_index(drop=True)
    assert era.duplicated(["cell_id", "date"]).sum() == 0
    era.to_parquet(res / "data" / "S02_era5land_daily.parquet", index=False)

    # lookup: cell containing the grid centre; masked (sea) cells -> nearest valid cell, flagged
    cen = grid.to_crs(6933).geometry.centroid.to_crs(4326)
    glon, glat = cen.x.to_numpy(), cen.y.to_numpy()
    clon, clat = np.round(np.round(glon / 0.1) * 0.1, 2), np.round(np.round(glat / 0.1) * 0.1, 2)
    cid = pd.Series((clon * 10).round().astype(int).astype(str)) + "_" + pd.Series((clat * 10).round().astype(int).astype(str))
    cells = era.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]].reset_index(drop=True)
    masked = ~cid.isin(cells.cell_id).to_numpy()
    if masked.any():
        from scipy.spatial import cKDTree
        tree = cKDTree(np.c_[cells.lon, cells.lat])
        _, j = tree.query(np.c_[glon[masked], glat[masked]])
        cid[masked] = cells.cell_id.to_numpy()[j]
    lk = pd.DataFrame({"grid_id": grid.grid_id, "cell_id": cid, "centre_in_masked_cell": masked}).merge(cells, on="cell_id", how="left")
    assert lk.lon.notna().all() and len(lk) == 58202
    lk.to_parquet(res / "data" / "S02_era5land_grid_lookup.parquet", index=False)
    da.log_run("S02-F1", Path(__file__).name, t0, time.time(),
               f"ERA5-Land daily {era.date.nunique()} days x {era.cell_id.nunique()} cells; region [{W:.2f},{S:.2f},{E:.2f},{N:.2f}]; "
               f"grids whose centre falls in a masked cell (nearest valid used): {int(masked.sum())}",
               ["GEE ECMWF/ERA5_LAND/DAILY_AGGR"])
    print(era.date.nunique(), era.cell_id.nunique(), int(masked.sum()))


if __name__ == "__main__":
    main()
