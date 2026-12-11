"""S01-E1 (D-12): does OSM category overlap double-count the 884.05 km2 capacity? Three capacity tiers by city.

Original method (Supplementary_Analysis/scripts/osm/02_process_osm_land_constraints.py):
  soft_open_share = sum of polygon-grid intersection areas of SOFT_OPEN polygons / grid area (clip 0-1)
  hard_share      = (building + road buffer 12 m + hard landuse + water) summed intersection areas / grid area (clip 0-1)
  convertible     = soft_open_share * (1 - hard_share)
Sums of intersection areas count overlapping polygons twice. Here, within every grid that has any soft-open polygon
(convertible = 0 everywhere else), each category is clipped to the grid, dissolved (geometric union), and
  convertible_dedup = area(union(soft) - union(hard)) / grid area.
Read-only on the OSM geopackage; nothing is written outside 03_Results/S01_foundation_scoping/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

# class lists copied verbatim from 02_process_osm_land_constraints.py
GREEN = {"forest", "grass", "grassland", "meadow", "park", "recreation_ground", "village_green", "allotments", "orchard",
         "vineyard", "cemetery", "nature_reserve"}
SOFT = {"brownfield", "greenfield", "farmland", "farmyard", "scrub", "heath", "bare_rock", "sand"}
HARD = {"industrial", "commercial", "retail", "railway", "military", "quarry", "landfill", "construction", "port"}
WATER = {"water", "wetland", "reservoir", "river", "basin", "dock", "canal"}
ROAD_EXCLUDE = {"footway", "path", "cycleway", "steps", "pedestrian", "track", "bridleway"}
KEYS = ["build", "road", "traffic", "transport", "landuse", "natural", "water", "railway"]
CATS = ["green", "soft", "hard_landuse", "water", "building", "road_buffer"]
CKPT = None


def load_osm(grid: gpd.GeoDataFrame):
    gpkg = da.path_of("registry.osm_geofabrik_gpkg")
    tr = Transformer.from_crs(6933, 4326, always_xy=True)
    x0, y0, x1, y1 = grid.total_bounds
    xs, ys = tr.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    bbox = (min(xs), min(ys), max(xs), max(ys))
    parts = {c: [] for c in CATS}
    layer_rows = []
    for name, gtype in pyogrio.list_layers(gpkg):
        if not any(k in name.lower() for k in KEYS):
            continue
        g = gpd.read_file(gpkg, layer=name, bbox=bbox, columns=["fclass"], engine="pyogrio")
        if g.empty:
            continue
        g = g.to_crs(6933)
        cls = g["fclass"].astype(str).str.lower().str.strip()
        is_poly = g.geom_type.str.contains("Polygon")
        is_line = g.geom_type.str.contains("LineString")
        used = []
        if "building" in name.lower() and is_poly.any():
            parts["building"].append(g.loc[is_poly, ["geometry"]]); used.append("building")
        if "road" in name.lower() and is_line.any():
            r = g.loc[is_line & ~cls.isin(ROAD_EXCLUDE), ["geometry"]].copy()
            r["geometry"] = r.geometry.buffer(12.0)
            parts["road_buffer"].append(r); used.append("road_buffer")
        for cat, s in [("green", GREEN), ("soft", SOFT), ("hard_landuse", HARD), ("water", WATER)]:
            sel = is_poly & cls.isin(s)
            if sel.any():
                parts[cat].append(g.loc[sel, ["geometry"]]); used.append(cat)
        layer_rows.append({"layer": name, "features_in_bbox": len(g), "used_as": ",".join(used)})
    out = {c: (gpd.GeoDataFrame(pd.concat(v, ignore_index=True), crs=6933) if v else gpd.GeoDataFrame(geometry=[], crs=6933)) for c, v in parts.items()}
    return out, pd.DataFrame(layer_rows)


def clip(polys: gpd.GeoDataFrame, grid_sel: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Polygon pieces clipped to grid cells: columns grid_id, geometry (one row per polygon x grid)."""
    if polys.empty:
        return gpd.GeoDataFrame({"grid_id": []}, geometry=[], crs=6933)
    polys = polys[polys.geometry.notna() & ~polys.geometry.is_empty].reset_index(drop=True)
    polys["geometry"] = shapely.make_valid(polys.geometry.values)
    j = gpd.sjoin(polys, grid_sel[["grid_id", "geometry"]], how="inner", predicate="intersects")
    gi = grid_sel.set_index("grid_id").geometry
    inter = shapely.intersection(polys.geometry.values[j.index.values], gi.loc[j.grid_id.values].values)
    keep = ~shapely.is_empty(inter) & np.isin(shapely.get_type_id(inter), [3, 6, 7])  # Polygon, MultiPolygon, Collection
    out = gpd.GeoDataFrame({"grid_id": j.grid_id.values[keep]}, geometry=inter[keep], crs=6933)
    return out


def per_grid(pieces: gpd.GeoDataFrame):
    """sum of piece areas (original method) and dissolved union geometry per grid."""
    if pieces.empty:
        return pd.Series(dtype=float), gpd.GeoSeries(dtype="geometry", crs=6933)
    s = pieces.assign(a=pieces.geometry.area).groupby("grid_id").a.sum()
    u = pieces.groupby("grid_id").geometry.apply(lambda x: shapely.union_all(x.values))
    u = gpd.GeoSeries(shapely.make_valid(u.values), index=u.index, crs=6933)
    return s, u


def main():
    t0 = time.time()
    res = da.results_dir()
    ckpt = res / "data" / "_ckpt"
    ckpt.mkdir(exist_ok=True)
    t = da.load_analysis_table(["grid_id", "city_code", "area_m2", "built_cover_share", "bare_share", "cap_osm_share", "cap_min_share",
                                "tree_share", "vegetation_share", "water_share", "blue_green_share"])
    grid = gpd.read_file(da.path_of("shared.grid_gpkg"))[["grid_id", "geometry"]]
    osm = da.read_table("shared.osm_constraints", None, table="osm")
    soft_grids = osm.loc[osm.osm_soft_open_area_m2 > 0, "grid_id"]
    gsel = grid[grid.grid_id.isin(soft_grids)].reset_index(drop=True)
    print("grids with soft-open polygons:", len(gsel), flush=True)

    layers, layer_rows = load_osm(grid)
    layer_rows.to_csv(res / "tables" / "S01_E1_osm_layers_used.csv", index=False, encoding="utf-8-sig")
    sums, unions = {}, {}
    for c in CATS:
        f = ckpt / f"E1_union_{c}.parquet"
        if f.exists():
            d = gpd.read_parquet(f)
            sums[c] = d.set_index("grid_id")["sum_area"]
            unions[c] = gpd.GeoSeries(d.geometry.values, index=d.grid_id.values, crs=6933)
            continue
        tt = time.time()
        pieces = clip(layers[c], gsel)
        s, u = per_grid(pieces)
        gpd.GeoDataFrame({"grid_id": u.index, "sum_area": s.reindex(u.index).values}, geometry=u.values, crs=6933).to_parquet(f)
        sums[c], unions[c] = s, u
        print(f"{c}: {len(layers[c])} features, {len(pieces)} pieces, {len(u)} grids, {time.time() - tt:.0f}s", flush=True)

    A = 1_000_000.0
    ids = gsel.grid_id.values
    g = pd.DataFrame({"grid_id": ids})
    for c in CATS:
        g[f"{c}_sum_m2"] = sums[c].reindex(ids).fillna(0).values
        g[f"{c}_union_m2"] = unions[c].reindex(ids).area.fillna(0).values if len(unions[c]) else 0.0
    # reproduce the original per-grid values
    o = osm.set_index("grid_id").loc[ids]
    repro = pd.DataFrame([
        {"quantity": "soft-open area (sum method) vs osm_soft_open_area_m2", "max_abs_diff_m2": float(np.abs(g.soft_sum_m2.values - o.osm_soft_open_area_m2.values).max())},
        {"quantity": "building area vs osm_building_area_m2", "max_abs_diff_m2": float(np.abs(g.building_sum_m2.values - o.osm_building_area_m2.values).max())},
        {"quantity": "road buffer area vs osm_road_buffer_area_m2", "max_abs_diff_m2": float(np.abs(g.road_buffer_sum_m2.values - o.osm_road_buffer_area_m2.values).max())},
        {"quantity": "hard landuse area vs osm_hard_landuse_area_m2", "max_abs_diff_m2": float(np.abs(g.hard_landuse_sum_m2.values - o.osm_hard_landuse_area_m2.values).max())},
        {"quantity": "water area vs osm_water_area_m2", "max_abs_diff_m2": float(np.abs(g.water_sum_m2.values - o.osm_water_area_m2.values).max())},
        {"quantity": "green area vs osm_green_area_m2", "max_abs_diff_m2": float(np.abs(g.green_sum_m2.values - o.osm_green_area_m2.values).max())},
    ])
    soft_share_orig = np.clip(g.soft_sum_m2 / A, 0, 1)
    hard_sum = g.building_sum_m2 + g.road_buffer_sum_m2 + g.hard_landuse_sum_m2 + g.water_sum_m2
    hard_share_orig = np.clip(hard_sum / A, 0, 1)
    g["conv_orig_recomputed"] = np.clip(soft_share_orig * (1 - hard_share_orig), 0, 1)
    g["conv_orig_file"] = o.osm_realistic_convertible_share.values
    repro.loc[len(repro)] = {"quantity": "convertible share recomputed vs file", "max_abs_diff_m2": float(np.abs(g.conv_orig_recomputed - g.conv_orig_file).max() * A)}
    repro.to_csv(res / "tables" / "S01_E1_reproduction_check.csv", index=False, encoding="utf-8-sig")

    # dedup: union(soft) - union(hard)
    hard_parts = [unions[c] for c in ["building", "road_buffer", "hard_landuse", "water"]]
    soft_u = unions["soft"].reindex(ids)
    hard_u = []
    for gid in ids:
        geoms = [h.get(gid) for h in hard_parts if gid in h.index]
        hard_u.append(shapely.union_all([x for x in geoms if x is not None]) if geoms else shapely.Polygon())
    hard_u = np.array(hard_u, dtype=object)
    g["hard_union_m2"] = shapely.area(hard_u)
    conv = shapely.difference(shapely.make_valid(soft_u.values), shapely.make_valid(hard_u))
    g["conv_dedup_m2"] = shapely.area(conv)
    g["conv_dedup_share"] = g.conv_dedup_m2 / A
    g["soft_self_overlap_m2"] = g.soft_sum_m2 - g.soft_union_m2
    g["hard_overlap_m2"] = hard_sum - g.hard_union_m2

    # pairwise overlaps between category unions
    pair_rows = []
    for i, a in enumerate(CATS):
        for b in CATS[i + 1:]:
            ua, ub = unions[a].reindex(ids), unions[b].reindex(ids)
            ok = ua.notna().values & ub.notna().values
            inter = np.zeros(len(ids))
            if ok.any():
                inter[ok] = shapely.area(shapely.intersection(shapely.make_valid(ua.values[ok]), shapely.make_valid(ub.values[ok])))
            pair_rows.append({"category_a": a, "category_b": b, "grids_with_overlap": int((inter > 1).sum()),
                              "overlap_area_km2": float(inter.sum() / 1e6),
                              "enters_convertible_formula": "yes" if {a, b} & {"soft"} and ({a, b} - {"soft"}) <= {"building", "road_buffer", "hard_landuse", "water"}
                              else ("yes (inflates hard share)" if {a, b} <= {"building", "road_buffer", "hard_landuse", "water"} else "no")})
    for c in CATS:
        pair_rows.append({"category_a": c, "category_b": c + " (self overlap)", "grids_with_overlap": int((g[f"{c}_sum_m2"] - g[f"{c}_union_m2"] > 1).sum()),
                          "overlap_area_km2": float((g[f"{c}_sum_m2"] - g[f"{c}_union_m2"]).sum() / 1e6),
                          "enters_convertible_formula": "yes" if c in ("soft", "building", "road_buffer", "hard_landuse", "water") else "no"})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(res / "tables" / "S01_E1_osm_category_overlaps.csv", index=False, encoding="utf-8-sig")

    g = g.merge(t[["grid_id", "city_code"]], on="grid_id")
    g[["grid_id", "city_code", "soft_sum_m2", "soft_union_m2", "hard_union_m2", "conv_orig_file", "conv_dedup_share", "soft_self_overlap_m2",
       "hard_overlap_m2"]].to_parquet(res / "data" / "S01_osm_capacity_dedup.parquet", index=False)

    # ---------------- capacity tiers by city
    dw = da.load_dw_probabilities(["grid_id", "year", "DwGreen", "DwTrees"])
    dw24 = dw[dw.year == 2024].set_index("grid_id")
    full = t.merge(g[["grid_id", "conv_dedup_share"]], on="grid_id", how="left").fillna({"conv_dedup_share": 0.0})
    raw24 = da.read_table("registry.dw_landcover", ["grid_id", "year", "DwGreen"], table="dw_landcover")
    raw24 = raw24[raw24.year == 2024].set_index("grid_id").DwGreen
    full["env_dw2024_original"] = 1 - full.grid_id.map(raw24)                 # reproduces 26,137.6 (missing DW counted as 0 green)
    full["env_dw2024_missing"] = full.grid_id.map(dw24.DwGreen).isna()
    full["cap_min_dedup"] = np.minimum(full.conv_dedup_share, full.built_cover_share + full.bare_share)
    km2 = full.area_m2 / 1e6
    rows = []
    for city, d in list(full.groupby("city_code")) + [("GBA total", full)]:
        k = d.area_m2 / 1e6
        rows.append({"city": city, "grids": len(d),
                     "tier0_theoretical_envelope_km2": float((k * d.env_dw2024_original).sum()),
                     "tier0_grids_dw2024_missing": int(d.env_dw2024_missing.sum()),
                     "tier1_osm_proxy_original_km2": float((k * d.cap_osm_share).sum()),
                     "tier1_osm_proxy_dedup_km2": float((k * d.conv_dedup_share).sum()),
                     "tier2_min_osm_builtbare_km2": float((k * d.cap_min_share).sum()),
                     "tier2_min_dedup_builtbare_km2": float((k * d.cap_min_dedup).sum())})
    tiers = pd.DataFrame(rows)
    tiers.to_csv(res / "tables" / "S01_capacity_tiers.csv", index=False, encoding="utf-8-sig")
    print(tiers.round(2).to_string())

    # ---------------- conflict grids: OSM > built+bare; WorldCover composition of the excess
    wc_cols = ["tree_share", "shrub_share", "grass_share", "cropland_share", "water_share", "herbaceous_wetland_share", "mangrove_share", "moss_lichen_share"]
    wc = da.read_table("shared.model_table", ["grid_id"] + wc_cols + ["built_cover_share", "bare_share"], table="model_table")
    c = full.merge(wc.drop(columns=["tree_share", "water_share", "built_cover_share", "bare_share"]), on="grid_id")
    c = c.merge(wc[["grid_id", "tree_share", "water_share"]].rename(columns={"tree_share": "t2", "water_share": "w2"}), on="grid_id")
    conflict = c[c.cap_osm_share > c.built_cover_share + c.bare_share + 1e-9].copy()
    conflict["excess_share"] = conflict.cap_osm_share - (conflict.built_cover_share + conflict.bare_share)
    other = conflict[["t2", "shrub_share", "grass_share", "cropland_share", "w2", "herbaceous_wetland_share", "mangrove_share", "moss_lichen_share"]]
    other.columns = wc_cols
    denom = other.sum(axis=1).replace(0, np.nan)
    alloc = other.div(denom, axis=0).mul(conflict.excess_share * conflict.area_m2 / 1e6, axis=0)
    comp = pd.DataFrame({"worldcover_class": wc_cols, "excess_km2_proportional": alloc.sum().values,
                         "share_of_excess": (alloc.sum() / alloc.sum().sum()).values,
                         "mean_class_share_in_conflict_grids": other.mean().values})
    comp.loc[len(comp)] = {"worldcover_class": "TOTAL (conflict grids)", "excess_km2_proportional": float(alloc.sum().sum()),
                           "share_of_excess": 1.0, "mean_class_share_in_conflict_grids": np.nan}
    comp.to_csv(res / "tables" / "S01_E1_conflict_excess_composition.csv", index=False, encoding="utf-8-sig")
    city_conf = conflict.groupby("city_code").agg(conflict_grids=("grid_id", "size"),
                                                  excess_km2=("excess_share", lambda s: float((s * conflict.loc[s.index, "area_m2"]).sum() / 1e6))).reset_index()
    city_conf.to_csv(res / "tables" / "S01_E1_conflict_by_city.csv", index=False, encoding="utf-8-sig")
    print(len(conflict), comp.round(3).to_string())
    da.log_run("S01-E1", Path(__file__).name, t0, time.time(),
               f"conflict grids {len(conflict)}; dedup total {tiers.iloc[-1].tier1_osm_proxy_dedup_km2:.2f} km2",
               [str(da.path_of("registry.osm_geofabrik_gpkg")), str(da.path_of("shared.osm_constraints"))])


if __name__ == "__main__":
    main()
