"""S02-G (D-21, D-02 validation only): Landsat 90 m LST -> 1 km for all 11 cities; anomaly and ranking agreement with MODIS.

Read-only on the Landsat archive of a separate, unpublished study (config external.*); that data is not public.
G.1 method check on the S01 Guangzhou pilot scene (L9_122_20220725): 3 x 3 sub-cell approximation vs exact polygon-area
    weighting (90 m pixel squares in EPSG:32649 intersected with the 1 km cells reprojected to EPSG:32649, densified edges).
    Pre-set rule: max |difference| < 0.1 degC over cells kept by both -> approximation for the full run, otherwise exact.
G.2 full run (exact method computed by agg_exact_fast, verified equal to agg_exact on the pilot): every good scene 2018-2022 May-Sep (72), whole study area, pixels with valid >= 0.8, cells kept when
    coverage >= 50% -> data/S02_landsat_1km.parquet (grid_id, band_key, date, lst_c, coverage).
G.3 anomalies with the DayHeat definition: per city x scene, reference = median LST of grids with WorldCover built share >= 0.10;
    the city-scene is dropped when its valid built grids < min(30, 50% of the city's built grids) (S01 E0 rule).
    MODIS: same-day Terra Q2 daytime LST (native daily), same definition on its own valid grids.
G.4 per scene x city: Pearson, Spearman, MAE of anomalies, top-10% Jaccard (common grids); cross-section: per-grid mean Landsat
    anomaly over all available scenes vs dayheat_q2_c (Pearson, Spearman, top-10% Jaccard) by city and GBA.
    Absolute LST bias (Landsat - Terra) is recorded only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s02")
PILOT = "L9_122_20220725"
MIN_N = 30  # minimum common grids for a scene x city comparison to be reported with metrics


def read_scene(tif: Path, band_key: str, bounds_6933):
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds
    with rasterio.open(tif) as r:
        desc = list(r.descriptions)
        bl, bv = desc.index(f"lst_{band_key}") + 1, desc.index(f"valid_{band_key}") + 1
        x0, y0, x1, y1 = bounds_6933
        tx, ty = Transformer.from_crs(6933, r.crs, always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
        win = from_bounds(min(tx), min(ty), max(tx), max(ty), transform=r.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, r.width, r.height))
        lst = r.read(bl, window=win).astype("float64"); val = r.read(bv, window=win).astype("float64")
        tr = r.window_transform(win); crs = r.crs
    nod = (lst == -32768) | (val == -32768)
    lst = lst / 100.0; val = val / 10000.0
    ok = ~nod & (val >= 0.8)
    return lst, ok, tr, crs


def agg_approx(lst, ok, tr, lattice):
    from pyproj import Transformer
    rows, cols = np.nonzero(ok)
    if len(rows) == 0:
        return pd.DataFrame(columns=["grid_id", "lst_c", "coverage"])
    sub = (np.arange(3) + 0.5) / 3.0
    xs, ys, vs = [], [], []
    for dr in sub:
        for dc in sub:
            x, y = tr * (cols + dc, rows + dr)
            xs.append(np.asarray(x)); ys.append(np.asarray(y)); vs.append(lst[rows, cols])
    X, Y = Transformer.from_crs(32649, 6933, always_xy=True).transform(np.concatenate(xs), np.concatenate(ys))
    key = np.floor(X / 1000).astype(np.int64) * 100000 + np.floor(Y / 1000).astype(np.int64)
    a = pd.DataFrame({"k": key, "v": np.concatenate(vs)}).groupby("k").v.agg(["mean", "size"])
    a["coverage"] = a["size"] * 900.0 / 1e6
    a = a.join(lattice, how="inner")
    return pd.DataFrame({"grid_id": a.grid_id.values, "lst_c": a["mean"].values, "coverage": a.coverage.values})


def agg_exact_fast(lst, ok, tr, lattice):
    """Exact polygon-area weighting computed in EPSG:6933 (equal-area): each 90 m pixel square is mapped to 6933 by its four
    corners; a pixel whose four corners fall in one 1 km cell contributes its full (shoelace) area to that cell; pixels crossing
    cell edges are intersected with each candidate cell box (shapely). Same quantity as agg_exact, organised for speed."""
    import shapely
    from pyproj import Transformer
    rows, cols = np.nonzero(ok)
    if len(rows) == 0:
        return pd.DataFrame(columns=["grid_id", "lst_c", "coverage"])
    v = lst[rows, cols]
    T = Transformer.from_crs(32649, 6933, always_xy=True)
    cx, cy = [], []
    for dc, dr in [(0, 0), (1, 0), (1, 1), (0, 1)]:
        x, y = tr * (cols + dc, rows + dr)
        X, Y = T.transform(np.asarray(x), np.asarray(y)); cx.append(X); cy.append(Y)
    cx, cy = np.stack(cx, 1), np.stack(cy, 1)
    ix, iy = np.floor(cx / 1000).astype(np.int64), np.floor(cy / 1000).astype(np.int64)
    inner = (ix.min(1) == ix.max(1)) & (iy.min(1) == iy.max(1))
    area_full = 0.5 * np.abs((cx * np.roll(cy, -1, 1) - np.roll(cx, -1, 1) * cy).sum(1))
    keys = [ix[inner, 0] * 100000 + iy[inner, 0]]; areas = [area_full[inner]]; vals = [v[inner]]
    b = np.where(~inner)[0]
    if len(b):
        quads = shapely.polygons(np.stack([cx[b], cy[b]], 2))
        for ox in (0, 1):
            for oy in (0, 1):
                kx, ky = ix[b].min(1) + ox, iy[b].min(1) + oy
                use = (kx <= ix[b].max(1)) & (ky <= iy[b].max(1))
                boxes = shapely.box(kx[use] * 1000.0, ky[use] * 1000.0, kx[use] * 1000.0 + 1000, ky[use] * 1000.0 + 1000)
                a = shapely.area(shapely.intersection(quads[use], boxes))
                keys.append(kx[use] * 100000 + ky[use]); areas.append(a); vals.append(v[b][use])
    k, a, vv = np.concatenate(keys), np.concatenate(areas), np.concatenate(vals)
    d = pd.DataFrame({"k": k, "a": a, "av": a * vv}).groupby("k").sum()
    d = d[d.a > 0].join(lattice, how="inner")
    return pd.DataFrame({"grid_id": d.grid_id.values, "lst_c": (d.av / d.a).values, "coverage": (d.a / 1e6).values})


def agg_exact(lst, ok, tr, cells_32649):
    """cells_32649: GeoDataFrame (grid_id, geometry) in EPSG:32649 with densified edges."""
    import shapely
    rows, cols = np.nonzero(ok)
    x0, y0 = tr * (cols, rows); x1, y1 = tr * (cols + 1, rows + 1)
    pix = shapely.box(np.minimum(x0, x1), np.minimum(y0, y1), np.maximum(x0, x1), np.maximum(y0, y1))
    tree = shapely.STRtree(pix)
    ci, pi = tree.query(cells_32649.geometry.values, predicate="intersects")
    area = shapely.area(shapely.intersection(cells_32649.geometry.values[ci], pix[pi]))
    d = pd.DataFrame({"c": ci, "a": area, "av": area * lst[rows, cols][pi]}).groupby("c").sum()
    cell_area = shapely.area(cells_32649.geometry.values[d.index])
    return pd.DataFrame({"grid_id": cells_32649.grid_id.values[d.index], "lst_c": (d.av / d.a).values, "coverage": (d.a / cell_area).values})


def anomalies(df, value, key_cols, t, nbuilt):
    """DayHeat definition: per city x key, ref = median of built (>= 0.10) grids; drop rule as S01 E0."""
    d = df.merge(t[["grid_id", "city_code", "built"]], on="grid_id")
    ref = d[d.built].groupby(["city_code"] + key_cols)[value].agg(["median", "size"]).reset_index()
    ref = ref.merge(nbuilt, on="city_code")
    ref = ref[ref["size"] >= ref.min_required]
    d = d.merge(ref[["city_code"] + key_cols + ["median"]], on=["city_code"] + key_cols)
    d["anom"] = d[value] - d["median"]
    return d.drop(columns=["median"])


def jac_top(a: pd.Series, b: pd.Series, q=0.10):
    A = set(a.index[a >= a.quantile(1 - q)]); Bs = set(b.index[b >= b.quantile(1 - q)])
    return len(A & Bs) / len(A | Bs) if A | Bs else np.nan


def main():
    import geopandas as gpd
    t0 = time.time()
    res = da.results_dir()
    proc, raw = da.path_of("external.eb_landsat_processed_dir"), da.path_of("external.eb_landsat_raw_dir")
    inv = pd.read_csv(proc / da.PATHS["external"]["eb_landsat_inventory_file"], dtype={"band_key": str})  # S07
    inv["date"] = pd.to_datetime(inv.date)
    good = inv[inv.year.between(2018, 2022) & inv.date.dt.month.between(5, 9) & (inv.use == "good")].reset_index(drop=True)
    assert len(good) == 72, len(good)
    grid = gpd.read_file(da.path_of("shared.grid_gpkg"), columns=["grid_id"])
    t = da.load_analysis_table(["grid_id", "city_code", "built_cover_share", da.target("day")])
    t["built"] = t.built_cover_share >= 0.10
    nbuilt = t.groupby("city_code").built.sum().rename("n_built").reset_index()
    nbuilt["min_required"] = np.minimum(30, 0.5 * nbuilt.n_built)
    grid = grid.merge(t[["grid_id", "city_code"]], on="grid_id")
    cen = grid.geometry.centroid
    lattice = pd.DataFrame({"grid_id": grid.grid_id.values},
                           index=(np.floor(cen.x / 1000).astype(np.int64) * 100000 + np.floor(cen.y / 1000).astype(np.int64)).values)

    # ---------------- G.1 method check (Guangzhou pilot)
    pk = good[good.band_key == PILOT].iloc[0]
    gz = grid[grid.city_code == "guangzhou"]
    lst, ok, tr, crs = read_scene(raw / da.PATHS["external"]["eb_landsat_raw_pattern"].format(year=pk.year), PILOT, gz.total_bounds)
    ta = time.time(); ap = agg_approx(lst, ok, tr, lattice); ap = ap[ap.grid_id.isin(gz.grid_id)]; sec_a = time.time() - ta
    gz32 = gz[["grid_id", "geometry"]].copy(); gz32["geometry"] = gz32.geometry.segmentize(50).to_crs(crs)
    te = time.time(); ex = agg_exact(lst, ok, tr, gz32); sec_e = time.time() - te
    tf = time.time(); exf = agg_exact_fast(lst, ok, tr, lattice); exf = exf[exf.grid_id.isin(gz.grid_id)]; sec_f = time.time() - tf
    mf = ex.merge(exf, on="grid_id", suffixes=("_ref", "_fast"))
    fast_eq = {"exact_fast_vs_reference_max_abs_lst_diff_degC": float((mf.lst_c_ref - mf.lst_c_fast).abs().max()),
               "exact_fast_vs_reference_max_abs_coverage_diff": float((mf.coverage_ref - mf.coverage_fast).abs().max()),
               "exact_fast_cells": len(exf), "exact_reference_cells": len(ex), "seconds_exact_fast": sec_f}
    m = ap[ap.coverage >= 0.5].merge(ex[ex.coverage >= 0.5], on="grid_id", suffixes=("_approx", "_exact"))
    dif = (m.lst_c_approx - m.lst_c_exact).abs()
    use_exact = bool(dif.max() >= 0.1)
    chk = pd.DataFrame([{"scene": PILOT, "city": "guangzhou", "cells_both_kept": len(m),
                         "cells_kept_approx": int((ap.coverage >= 0.5).sum()), "cells_kept_exact": int((ex.coverage >= 0.5).sum()),
                         "pearson_r": float(m.lst_c_approx.corr(m.lst_c_exact)), "max_abs_diff_degC": float(dif.max()),
                         "mean_abs_diff_degC": float(dif.mean()), "p99_abs_diff_degC": float(dif.quantile(0.99)),
                         "max_abs_coverage_diff": float((m.coverage_approx - m.coverage_exact).abs().max()),
                         "seconds_approx": sec_a, "seconds_exact": sec_e,
                         "rule": "max diff < 0.1 degC -> approximation", "method_used_full_run": "exact" if use_exact else "approximation", **fast_eq}])
    assert fast_eq["exact_fast_vs_reference_max_abs_lst_diff_degC"] < 0.01 and fast_eq["exact_fast_vs_reference_max_abs_coverage_diff"] < 0.01, fast_eq
    chk.to_csv(res / "tables" / "S02_G_method_check.csv", index=False, encoding="utf-8-sig")
    print(chk.T.to_string(), flush=True)

    # ---------------- G.2 full run
    ck = res / "data" / "_ckpt" / "landsat"; ck.mkdir(parents=True, exist_ok=True)
    parts = []
    for s in good.itertuples():
        p = ck / f"{s.band_key}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p)); continue
        tt = time.time()
        lst, ok, tr, crs = read_scene(raw / da.PATHS["external"]["eb_landsat_raw_pattern"].format(year=s.year), s.band_key, grid.total_bounds)
        if use_exact:
            a = agg_exact_fast(lst, ok, tr, lattice)
        else:
            a = agg_approx(lst, ok, tr, lattice)
        a = a[a.coverage >= 0.5].assign(band_key=s.band_key, date=s.date)
        a.to_parquet(p, index=False); parts.append(a)
        print(f"  {s.band_key}: {len(a)} cells, {time.time() - tt:.0f}s", flush=True)
    ls = pd.concat(parts, ignore_index=True)[["grid_id", "band_key", "date", "lst_c", "coverage"]]
    assert not ls.duplicated(["grid_id", "date"]).any()
    ls.to_parquet(res / "data" / "S02_landsat_1km.parquet", index=False)

    # ---------------- G.3 anomalies
    la = anomalies(ls, "lst_c", ["band_key"], t, nbuilt)
    dates = sorted(ls.date.dt.strftime("%Y-%m-%d").unique())
    con = duckdb.connect()
    daily = (da.path_of("registry.native_daily_dir") / "area_weighted_native_daily_*.parquet").as_posix()
    lookup = da.path_of("shared.grid_lookup_native").as_posix()
    terra = con.execute(f"""SELECT l.grid_id, d.date, d.Q2_day FROM read_parquet('{daily}') d JOIN read_parquet('{lookup}') l USING(grid_index)
        WHERE d.date IN ({",".join(f"DATE '{x}'" for x in dates)}) AND d.Q2_day IS NOT NULL""").fetch_df()
    con.close()
    terra["date"] = pd.to_datetime(terra.date)
    ma = anomalies(terra, "Q2_day", ["date"], t, nbuilt)

    # ---------------- G.4 comparisons
    j = la.merge(ma[["grid_id", "date", "Q2_day", "anom"]], on=["grid_id", "date"], suffixes=("_landsat", "_modis"))
    rows = []
    for (bk, c_), g in j.groupby(["band_key", "city_code"]):
        r = {"band_key": bk, "date": g.date.iloc[0].date(), "city_code": c_, "n_common": len(g),
             "landsat_cells_city": int(((la.band_key == bk) & (la.city_code == c_)).sum()),
             "bias_abs_lst_landsat_minus_terra_degC": float((g.lst_c - g.Q2_day).mean())}
        if len(g) >= MIN_N:
            s_ = g.set_index("grid_id")
            r.update({"pearson": float(g.anom_landsat.corr(g.anom_modis)), "spearman": float(spearmanr(g.anom_landsat, g.anom_modis).correlation),
                      "MAE_anom_degC": float((g.anom_landsat - g.anom_modis).abs().mean()),
                      "top10_jaccard": jac_top(s_.anom_landsat, s_.anom_modis)})
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(res / "tables" / "S02_G_scene_city_agreement.csv", index=False, encoding="utf-8-sig")
    ok_ = per.dropna(subset=["pearson"])
    scene_summ = [{"level": "scene x city (n_common >= 30)", "city_code": c_, "n_scene_city": len(g),
                   "median_pearson": g.pearson.median(), "median_spearman": g.spearman.median(), "median_MAE_anom_degC": g.MAE_anom_degC.median(),
                   "median_top10_jaccard": g.top10_jaccard.median(), "p25_pearson": g.pearson.quantile(.25), "p75_pearson": g.pearson.quantile(.75),
                   "mean_abs_lst_bias_degC": g.bias_abs_lst_landsat_minus_terra_degC.mean()}
                  for c_, g in list(ok_.groupby("city_code")) + [("GBA total", ok_)]]
    cs = la.groupby(["grid_id", "city_code"]).agg(landsat_anom_mean=("anom", "mean"), n_scenes=("anom", "size")).reset_index()
    cs = cs.merge(t[["grid_id", da.target("day")]], on="grid_id").dropna(subset=[da.target("day")])
    cross = []
    for c_, g in list(cs.groupby("city_code")) + [("GBA total", cs)]:
        s_ = g.set_index("grid_id")
        cross.append({"level": "cross-section (per-grid mean Landsat anomaly vs dayheat_q2_c)", "city_code": c_, "n_grids": len(g),
                      "median_scenes_per_grid": g.n_scenes.median(), "pearson": float(g.landsat_anom_mean.corr(g[da.target("day")])),
                      "spearman": float(spearmanr(g.landsat_anom_mean, g[da.target("day")]).correlation),
                      "top10_jaccard": jac_top(s_.landsat_anom_mean, s_[da.target("day")])})
    pd.DataFrame(scene_summ).to_csv(res / "tables" / "S02_G_scene_agreement_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cross).to_csv(res / "tables" / "S02_G_cross_section_agreement.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(scene_summ).to_string()); print(pd.DataFrame(cross).to_string())
    da.log_run("S02-G", Path(__file__).name, t0, time.time(),
               f"method {'exact' if use_exact else 'approximation'} (max diff {dif.max():.3f}); {len(ls)} grid-scene rows; read-only external project",
               [str(proc / da.PATHS["external"]["eb_landsat_inventory_file"]), str(raw)])


if __name__ == "__main__":
    main()
