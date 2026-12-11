from __future__ import annotations

import argparse
import math
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07

from supplementary_common import logged, main_path, md_table, read_table, supp_path, write_md, write_table


TARGET_CRS = "EPSG:6933"
OSM_ZIP = supp_path("data", "raw", "land_constraints", "osm", "guangdong-latest-free.gpkg.zip")
EXTRACT_DIR = supp_path("data", "raw", "land_constraints", "osm", "geofabrik_gpkg")


GREEN_LANDUSE = {
    "forest",
    "grass",
    "grassland",
    "meadow",
    "park",
    "recreation_ground",
    "village_green",
    "allotments",
    "orchard",
    "vineyard",
    "cemetery",
    "nature_reserve",
}
SOFT_OPEN_LANDUSE = {
    "brownfield",
    "greenfield",
    "farmland",
    "farmyard",
    "scrub",
    "heath",
    "bare_rock",
    "sand",
}
HARD_LANDUSE = {
    "industrial",
    "commercial",
    "retail",
    "railway",
    "military",
    "quarry",
    "landfill",
    "construction",
    "port",
}
WATER_CLASSES = {"water", "wetland", "reservoir", "river", "basin", "dock", "canal"}
ROAD_EXCLUDE = {"footway", "path", "cycleway", "steps", "pedestrian", "track", "bridleway"}


def find_gpkg() -> Path:
    candidates = sorted(EXTRACT_DIR.rglob("*.gpkg"))
    if candidates:
        return candidates[0]
    if not OSM_ZIP.exists():
        raise FileNotFoundError(
            f"Missing {OSM_ZIP}. Run scripts/osm/01_download_geofabrik_gba_osm.py first."
        )
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OSM_ZIP) as z:
        z.extractall(EXTRACT_DIR)
    candidates = sorted(EXTRACT_DIR.rglob("*.gpkg"))
    if not candidates:
        raise FileNotFoundError(f"No .gpkg found after extracting {OSM_ZIP}")
    return candidates[0]


def load_grid():
    import geopandas as gpd

    grid_path = main_path("data", "intermediate", "gba_grid_1km.gpkg")
    if not grid_path.exists():
        grid_path = main_path("data", "intermediate", "gba_grid_1km_shp", "gba_grid_1km.shp")
    if not grid_path.exists():
        raise FileNotFoundError("Cannot find main GBA 1km grid.")
    grid = gpd.read_file(grid_path).to_crs(TARGET_CRS)
    if "city_code" not in grid.columns:
        city_map = {
            "广州": "guangzhou",
            "深圳": "shenzhen",
            "珠海": "zhuhai",
            "佛山": "foshan",
            "惠州": "huizhou",
            "东莞": "dongguan",
            "中山": "zhongshan",
            "江门": "jiangmen",
            "肇庆": "zhaoqing",
            "香港": "hongkong",
            "澳门": "macau",
        }
        grid["city_code"] = grid.get("city_name", "").map(city_map)
    grid["grid_area_m2"] = grid.geometry.area
    return grid[["grid_id", "city_name", "city_code", "grid_area_m2", "geometry"]].copy()


def list_layers(gpkg: Path):
    import pyogrio

    layers = pyogrio.list_layers(gpkg)
    return [row[0] for row in layers]


def read_layer(gpkg: Path, layer: str, bbox4326):
    import geopandas as gpd

    try:
        g = gpd.read_file(gpkg, layer=layer, bbox=bbox4326)
    except TypeError:
        g = gpd.read_file(gpkg, layer=layer)
    if g.empty:
        return g
    if g.crs is None:
        g = g.set_crs(4326)
    return g.to_crs(TARGET_CRS)


def first_existing_col(df, names: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def normalize_class(df):
    cls_col = first_existing_col(df, ["fclass", "class", "type", "landuse", "natural", "amenity", "leisure", "waterway", "highway"])
    if cls_col is None:
        return df.assign(_class="")
    return df.assign(_class=df[cls_col].astype(str).str.lower().str.strip())


def polygon_area_by_grid(grid, polygons, value_col: str, output_col: str):
    import geopandas as gpd
    import pandas as pd

    if polygons.empty:
        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    polygons = polygons[~polygons.geometry.is_empty & polygons.geometry.notna()].copy()
    if polygons.empty:
        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    polygons = polygons[[value_col, "geometry"]].copy()
    polygons["_src_id"] = range(len(polygons))
    joined = gpd.sjoin(polygons, grid[["grid_id", "geometry"]], how="inner", predicate="intersects")
    if joined.empty:
        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    left = polygons.loc[joined.index, [value_col, "_src_id", "geometry"]].reset_index(drop=True)
    right = grid.set_index("grid_id").loc[joined["grid_id"].values, ["geometry"]].reset_index()
    inter_geom = left.geometry.intersection(right.geometry)
    area = inter_geom.area
    out = (
        pd.DataFrame({"grid_id": right["grid_id"], value_col: left[value_col].values, "_area_m2": area})
        .groupby(["grid_id", value_col], as_index=False)["_area_m2"]
        .sum()
    )
    out = out[out[value_col]]
    out = out.groupby("grid_id", as_index=False)["_area_m2"].sum().rename(columns={"_area_m2": output_col})
    return grid[["grid_id"]].merge(out, on="grid_id", how="left").fillna({output_col: 0.0})


def line_length_by_grid(grid, lines, output_col: str):
    import geopandas as gpd
    import pandas as pd

    if lines.empty:
        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    lines = lines[~lines.geometry.is_empty & lines.geometry.notna()].copy()
    if lines.empty:
        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    joined = gpd.sjoin(lines[["geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="intersects")
    if joined.empty:
        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    left = lines.loc[joined.index, ["geometry"]].reset_index(drop=True)
    right = grid.set_index("grid_id").loc[joined["grid_id"].values, ["geometry"]].reset_index()
    length = left.geometry.intersection(right.geometry).length / 1000.0
    out = pd.DataFrame({"grid_id": right["grid_id"], output_col: length}).groupby("grid_id", as_index=False)[output_col].sum()
    return grid[["grid_id"]].merge(out, on="grid_id", how="left").fillna({output_col: 0.0})


def road_buffer_area_by_grid(grid, roads, output_col: str, buffer_m: float):
    if roads.empty:
        import pandas as pd

        return pd.DataFrame({"grid_id": grid["grid_id"], output_col: 0.0})
    buf = roads.copy()
    buf["geometry"] = buf.geometry.buffer(buffer_m)
    buf["_include"] = True
    return polygon_area_by_grid(grid, buf[["_include", "geometry"]], "_include", output_col)


def summarize_layers(gpkg: Path, grid, bbox4326):
    import pandas as pd

    layers = list_layers(gpkg)
    layer_rows = []
    metrics = grid[["grid_id", "city_name", "city_code", "grid_area_m2"]].copy()

    for layer in layers:
        lname = layer.lower()
        if not any(key in lname for key in ["build", "road", "traffic", "transport", "landuse", "natural", "water", "railway"]):
            continue
        print(f"reading OSM layer: {layer}", flush=True)
        g = read_layer(gpkg, layer, bbox4326)
        if g.empty:
            layer_rows.append({"layer": layer, "features": 0, "used_as": ""})
            continue
        g = normalize_class(g)
        used = []

        if "building" in lname and g.geom_type.str.contains("Polygon|MultiPolygon", regex=True).any():
            g["_include"] = True
            area = polygon_area_by_grid(grid, g[g.geom_type.str.contains("Polygon|MultiPolygon", regex=True)][["_include", "geometry"]], "_include", "osm_building_area_m2")
            metrics = metrics.merge(area, on="grid_id", how="left")
            used.append("building_area")

        if "road" in lname and g.geom_type.str.contains("LineString|MultiLineString", regex=True).any():
            roads = g[g.geom_type.str.contains("LineString|MultiLineString", regex=True)].copy()
            roads = roads[~roads["_class"].isin(ROAD_EXCLUDE)].copy()
            length = line_length_by_grid(grid, roads, "osm_road_length_km")
            buf = road_buffer_area_by_grid(grid, roads, "osm_road_buffer_area_m2", 12.0)
            metrics = metrics.merge(length, on="grid_id", how="left").merge(buf, on="grid_id", how="left")
            used.append("road_length_buffer")

        if g.geom_type.str.contains("Polygon|MultiPolygon", regex=True).any():
            poly = g[g.geom_type.str.contains("Polygon|MultiPolygon", regex=True)].copy()
            poly["_green"] = poly["_class"].isin(GREEN_LANDUSE)
            poly["_soft_open"] = poly["_class"].isin(SOFT_OPEN_LANDUSE)
            poly["_hard"] = poly["_class"].isin(HARD_LANDUSE)
            poly["_water"] = poly["_class"].isin(WATER_CLASSES)
            if poly["_green"].any():
                metrics = metrics.merge(polygon_area_by_grid(grid, poly[["_green", "geometry"]], "_green", f"osm_green_area_m2_{layer}"), on="grid_id", how="left")
                used.append("green")
            if poly["_soft_open"].any():
                metrics = metrics.merge(polygon_area_by_grid(grid, poly[["_soft_open", "geometry"]], "_soft_open", f"osm_soft_open_area_m2_{layer}"), on="grid_id", how="left")
                used.append("soft_open")
            if poly["_hard"].any():
                metrics = metrics.merge(polygon_area_by_grid(grid, poly[["_hard", "geometry"]], "_hard", f"osm_hard_area_m2_{layer}"), on="grid_id", how="left")
                used.append("hard")
            if poly["_water"].any():
                metrics = metrics.merge(polygon_area_by_grid(grid, poly[["_water", "geometry"]], "_water", f"osm_water_area_m2_{layer}"), on="grid_id", how="left")
                used.append("water")

        layer_rows.append({"layer": layer, "features": len(g), "used_as": ",".join(sorted(set(used)))})

    metrics = metrics.fillna(0)
    for prefix, out_col in [
        ("osm_green_area_m2_", "osm_green_area_m2"),
        ("osm_soft_open_area_m2_", "osm_soft_open_area_m2"),
        ("osm_hard_area_m2_", "osm_hard_landuse_area_m2"),
        ("osm_water_area_m2_", "osm_water_area_m2"),
    ]:
        cols = [c for c in metrics.columns if c.startswith(prefix)]
        metrics[out_col] = metrics[cols].sum(axis=1) if cols else 0.0
        metrics = metrics.drop(columns=cols)

    for col in ["osm_building_area_m2", "osm_road_buffer_area_m2", "osm_road_length_km"]:
        if col not in metrics.columns:
            metrics[col] = 0.0
    metrics["osm_hard_constraint_area_m2"] = (
        metrics["osm_building_area_m2"] + metrics["osm_road_buffer_area_m2"] + metrics["osm_hard_landuse_area_m2"] + metrics["osm_water_area_m2"]
    ).clip(lower=0)
    metrics["osm_existing_green_share"] = (metrics["osm_green_area_m2"] / metrics["grid_area_m2"]).clip(0, 1)
    metrics["osm_soft_open_share"] = (metrics["osm_soft_open_area_m2"] / metrics["grid_area_m2"]).clip(0, 1)
    metrics["osm_hard_constraint_share"] = (metrics["osm_hard_constraint_area_m2"] / metrics["grid_area_m2"]).clip(0, 1)
    metrics["osm_road_length_km_per_km2"] = metrics["osm_road_length_km"] / (metrics["grid_area_m2"] / 1_000_000.0)
    metrics["osm_realistic_convertible_share"] = (metrics["osm_soft_open_share"] * (1 - metrics["osm_hard_constraint_share"])).clip(0, 1)
    metrics["osm_constraint_class"] = "limited"
    metrics.loc[metrics["osm_realistic_convertible_share"] >= 0.15, "osm_constraint_class"] = "high_convertible"
    metrics.loc[metrics["osm_hard_constraint_share"] >= 0.60, "osm_constraint_class"] = "hard_constrained"
    metrics.loc[metrics["osm_existing_green_share"] >= 0.50, "osm_constraint_class"] = "already_green"
    return metrics, pd.DataFrame(layer_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Process Geofabrik OSM GPKG into GBA 1 km land-conversion constraints.")
    parser.parse_args()
    with logged("osm", "02_process_osm_land_constraints.py"):
        import pandas as pd

        gpkg = find_gpkg()
        grid = load_grid()
        bbox4326 = tuple(grid.to_crs(4326).total_bounds)
        metrics, layer_summary = summarize_layers(gpkg, grid, bbox4326)
        out = write_table(metrics, supp_path("data", "processed", "land_constraints", "osm_grid_constraints.parquet"))
        out_csv = write_table(metrics.drop(columns=[]), supp_path("outputs", "tables", "T_New06_OSM_Grid_Constraints.csv"))
        layer_out = write_table(layer_summary, supp_path("outputs", "tables", "T_New06B_OSM_Layer_Use.csv"))
        city = (
            metrics.groupby("city_code", as_index=False)
            .agg(
                grids=("grid_id", "count"),
                mean_existing_green_share=("osm_existing_green_share", "mean"),
                mean_soft_open_share=("osm_soft_open_share", "mean"),
                mean_hard_constraint_share=("osm_hard_constraint_share", "mean"),
                mean_realistic_convertible_share=("osm_realistic_convertible_share", "mean"),
                high_convertible_grids=("osm_constraint_class", lambda s: int((s == "high_convertible").sum())),
                hard_constrained_grids=("osm_constraint_class", lambda s: int((s == "hard_constrained").sum())),
            )
            .sort_values("city_code")
        )
        city_out = write_table(city, supp_path("outputs", "tables", "T_New06C_OSM_City_Constraint_Summary.csv"))
        write_md(
            supp_path("outputs", "reports", "osm_land_constraints.md"),
            "OSM Land Constraint Processing",
            [
                ("Status", "Geofabrik Guangdong (with Hong Kong and Macau) OSM GPKG was processed into 1 km grid-level land-conversion constraints."),
                ("Input", f"- GPKG: `{gpkg}`\n- Grid cells: `{len(grid)}`"),
                ("Layer Use", md_table(layer_summary, 80)),
                ("City Summary", md_table(city, 80)),
                ("Outputs", "\n".join([f"- `{p}`" for p in [out, out_csv, layer_out, city_out]])),
            ],
        )


if __name__ == "__main__":
    main()
