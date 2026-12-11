from __future__ import annotations

import argparse
import time

import ee


GBA_CITIES = [
    "广州",
    "深圳",
    "珠海",
    "佛山",
    "惠州",
    "东莞",
    "中山",
    "江门",
    "肇庆",
    "香港",
    "澳门",
]

CITY_CODE = {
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


def parse_cities(value: str) -> list[str]:
    if value.lower() == "all":
        return GBA_CITIES
    return [x.strip() for x in value.split(",") if x.strip()]


def initialize_ee(project: str | None) -> None:
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
    except Exception:
        raise SystemExit(
            "Earth Engine is not initialized. Run `earthengine authenticate --auth_mode=notebook` first, "
            "then retry with `--project your-project-id`."
        )


def dem_image() -> ee.Image:
    elevation = ee.Image("CGIAR/SRTM90_V4").select("elevation").rename("elevation_m")
    slope = ee.Terrain.slope(elevation).rename("slope_degree")
    aspect = ee.Terrain.aspect(elevation).rename("aspect_degree")
    pixel_area = ee.Image.pixelArea().rename("grid_area_m2")
    return ee.Image.cat([elevation, slope, aspect, pixel_area])


def build_city_table(grid: ee.FeatureCollection, city: str) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    image = dem_image()
    reducers = (
        ee.Reducer.mean()
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.minMax(), sharedInputs=True)
        .combine(ee.Reducer.percentile([10, 50, 90]), sharedInputs=True)
    )
    reduced_stats = image.select(["elevation_m", "slope_degree", "aspect_degree"]).reduceRegions(
        collection=city_grid,
        reducer=reducers,
        scale=90,
        tileScale=8,
    )
    reduced_area = image.select("grid_area_m2").reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.sum(),
        scale=90,
        tileScale=8,
    )
    joined = ee.Join.inner().apply(
        reduced_stats,
        reduced_area,
        ee.Filter.equals(leftField="grid_id", rightField="grid_id"),
    )

    def merge_pair(pair: ee.Feature) -> ee.Feature:
        left = ee.Feature(pair.get("primary"))
        right = ee.Feature(pair.get("secondary"))
        return left.copyProperties(right, ["sum"])

    merged = ee.FeatureCollection(joined.map(merge_pair))

    def clean_feature(f: ee.Feature) -> ee.Feature:
        def prop(name: str, fallback: float = 0) -> ee.Number:
            value = f.get(name)
            return ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(value, None), fallback, value))

        return ee.Feature(
            None,
            {
                "grid_id": f.get("grid_id"),
                "city_name": f.get("city_name"),
                "elevation_mean": prop("elevation_m_mean"),
                "elevation_sd": prop("elevation_m_stdDev"),
                "elevation_min": prop("elevation_m_min"),
                "elevation_max": prop("elevation_m_max"),
                "elevation_p10": prop("elevation_m_p10"),
                "elevation_p50": prop("elevation_m_p50"),
                "elevation_p90": prop("elevation_m_p90"),
                "slope_mean": prop("slope_degree_mean"),
                "slope_sd": prop("slope_degree_stdDev"),
                "slope_p50": prop("slope_degree_p50"),
                "slope_p90": prop("slope_degree_p90"),
                "aspect_mean": prop("aspect_degree_mean"),
                "grid_area_m2": prop("sum", 1),
            },
        )

    return merged.map(clean_feature)


def task_exists(description: str) -> bool:
    tasks = ee.batch.Task.list()
    return any(t.config.get("description") == description for t in tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SRTM DEM elevation and slope statistics by 1 km grid.")
    parser.add_argument("--grid-asset", required=True, help="GEE asset ID of the 1 km grid FeatureCollection.")
    parser.add_argument("--project", default=None, help="Optional Google Cloud project for ee.Initialize(project=...).")
    parser.add_argument("--cities", default="all", help="all or comma-separated city names.")
    parser.add_argument("--drive-folder", default="GBA_Compound_Heat_Risk/static_exports")
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    initialize_ee(args.project)
    grid = ee.FeatureCollection(args.grid_asset)
    cities = parse_cities(args.cities)
    selectors = [
        "grid_id",
        "city_name",
        "elevation_mean",
        "elevation_sd",
        "elevation_min",
        "elevation_max",
        "elevation_p10",
        "elevation_p50",
        "elevation_p90",
        "slope_mean",
        "slope_sd",
        "slope_p50",
        "slope_p90",
        "aspect_mean",
        "grid_area_m2",
    ]

    print(f"Planned export tasks: {len(cities)}")
    print(f"Drive folder: {args.drive_folder}")
    for city in cities:
        description = f"static_dem_{CITY_CODE.get(city, city)}"
        print(description)
        if args.dry_run:
            continue
        if args.skip_existing and task_exists(description):
            print("  skipped: task already exists")
            continue
        task = ee.batch.Export.table.toDrive(
            collection=build_city_table(grid, city),
            description=description,
            folder=args.drive_folder,
            fileNamePrefix=description,
            fileFormat="CSV",
            selectors=selectors,
        )
        task.start()
        print(f"  started: {task.id}")
        time.sleep(args.sleep_seconds)

    if not args.dry_run:
        print("All requested DEM tasks have been submitted.")


if __name__ == "__main__":
    main()

