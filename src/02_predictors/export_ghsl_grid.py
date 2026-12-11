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


def parse_years(value: str) -> list[int]:
    if "-" in value:
        start, end = value.split("-", 1)
        allowed = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025, 2030]
        return [y for y in allowed if int(start) <= y <= int(end)]
    return [int(x.strip()) for x in value.split(",") if x.strip()]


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


def get_band_or_first(image: ee.Image, preferred: str) -> ee.Image:
    names = image.bandNames()
    first = ee.String(names.get(0))
    selected = ee.String(ee.Algorithms.If(names.contains(preferred), preferred, first))
    return image.select(selected)


def ghsl_image(year: int) -> ee.Image:
    built_s = ee.Image(f"JRC/GHSL/P2023A/GHS_BUILT_S/{year}")
    built_surface = get_band_or_first(built_s, "built_surface").rename("built_surface_m2_100m")

    built_h = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_H/2018")
    built_height = get_band_or_first(built_h, "built_height").rename("built_height_m")

    # Official volume product is useful as an enhanced morphology variable. If the
    # collection is unavailable in an account, remove this band and rerun.
    built_volume = ee.Image(f"JRC/GHSL/P2023A/GHS_BUILT_V/{year}")
    built_volume_band = get_band_or_first(built_volume, "built_volume_total").rename("built_volume_m3_100m")

    pixel_area = ee.Image.pixelArea().rename("grid_area_m2")
    built_mask = built_surface.gt(0)
    height_built_only = built_height.updateMask(built_mask).rename("built_height_built_only_m")

    return ee.Image.cat([
        built_surface,
        built_height,
        height_built_only,
        built_volume_band,
        pixel_area,
    ])


def build_city_table(grid: ee.FeatureCollection, city: str, year: int) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    image = ghsl_image(year)

    reducers = (
        ee.Reducer.sum()
        .combine(ee.Reducer.mean(), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.percentile([90]), sharedInputs=True)
    )

    reduced = image.reduceRegions(
        collection=city_grid,
        reducer=reducers,
        scale=100,
        tileScale=8,
    )

    def clean_feature(f: ee.Feature) -> ee.Feature:
        def safe_number(prop: str, fallback: float = 0) -> ee.Number:
            value = f.get(prop)
            return ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(value, None), fallback, value))

        grid_area = safe_number("grid_area_m2_sum", 1).max(1)
        built_surface_sum = safe_number("built_surface_m2_100m_sum", 0)
        height_mean = safe_number("built_height_built_only_m_mean", 0)
        height_sd = safe_number("built_height_built_only_m_stdDev", 0)
        height_p90 = safe_number("built_height_built_only_m_p90", 0)
        height_all_mean = safe_number("built_height_m_mean", 0)
        volume_sum = safe_number("built_volume_m3_100m_sum", 0)
        built_share = built_surface_sum.divide(grid_area).min(1)
        return ee.Feature(
            None,
            {
                "grid_id": f.get("grid_id"),
                "city_name": f.get("city_name"),
                "ghsl_built_surface_year": year,
                "ghsl_building_height_year": 2018,
                "built_surface_sum_m2": built_surface_sum,
                "built_surface_share": built_share,
                "building_height_mean": height_mean,
                "building_height_sd": height_sd,
                "building_height_p90": height_p90,
                "building_height_all_cells_mean": height_all_mean,
                "building_volume_sum_m3": volume_sum,
                "building_volume_density": ee.Number(volume_sum).divide(grid_area),
                "building_volume_proxy": ee.Number(height_mean).multiply(built_share),
                "grid_area_m2": grid_area,
            },
        )

    return reduced.map(clean_feature)


def task_exists(description: str) -> bool:
    tasks = ee.batch.Task.list()
    return any(t.config.get("description") == description for t in tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GHSL built surface, building height, and volume by 1 km grid.")
    parser.add_argument("--grid-asset", required=True, help="GEE asset ID of the 1 km grid FeatureCollection.")
    parser.add_argument("--project", default=None, help="Optional Google Cloud project for ee.Initialize(project=...).")
    parser.add_argument("--cities", default="all", help="all or comma-separated city names.")
    parser.add_argument(
        "--built-surface-years",
        default="2000,2005,2010,2015,2020",
        help="Comma list or range over GHSL epochs, e.g. 2000,2005,2010,2015,2020 or 1975-2020.",
    )
    parser.add_argument("--drive-folder", default="GBA_Compound_Heat_Risk/static_exports")
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    initialize_ee(args.project)
    grid = ee.FeatureCollection(args.grid_asset)
    cities = parse_cities(args.cities)
    years = parse_years(args.built_surface_years)
    selectors = [
        "grid_id",
        "city_name",
        "ghsl_built_surface_year",
        "ghsl_building_height_year",
        "built_surface_sum_m2",
        "built_surface_share",
        "building_height_mean",
        "building_height_sd",
        "building_height_p90",
        "building_height_all_cells_mean",
        "building_volume_sum_m3",
        "building_volume_density",
        "building_volume_proxy",
        "grid_area_m2",
    ]

    print(f"Planned export tasks: {len(cities) * len(years)}")
    print(f"Drive folder: {args.drive_folder}")
    print(f"Built surface years: {years}; building height year: 2018")

    for city in cities:
        for year in years:
            description = f"static_ghsl_{CITY_CODE.get(city, city)}_{year}"
            print(description)
            if args.dry_run:
                continue
            if args.skip_existing and task_exists(description):
                print("  skipped: task already exists")
                continue
            task = ee.batch.Export.table.toDrive(
                collection=build_city_table(grid, city, year),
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
        print("All requested GHSL tasks have been submitted.")


if __name__ == "__main__":
    main()
