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
        return list(range(int(start), int(end) + 1))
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


def viirs_image(year: int) -> ee.Image:
    start = ee.Date.fromYMD(year, 1, 1)
    end = ee.Date.fromYMD(year + 1, 1, 1)
    collection_id = "NOAA/VIIRS/DNB/ANNUAL_V21" if year <= 2021 else "NOAA/VIIRS/DNB/ANNUAL_V22"
    img = ee.ImageCollection(collection_id).filterDate(start, end).first()
    return ee.Image(img).select(
        ["average", "average_masked", "median", "median_masked", "maximum", "minimum", "cf_cvg", "cvg"],
        [
            "viirs_average",
            "viirs_average_masked",
            "viirs_median",
            "viirs_median_masked",
            "viirs_maximum",
            "viirs_minimum",
            "viirs_cf_cvg",
            "viirs_cvg",
        ],
    )


def build_city_year_table(grid: ee.FeatureCollection, city: str, year: int) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    image = viirs_image(year).addBands(ee.Image.pixelArea().rename("grid_area_m2"))
    reducers = ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True)
    reduced_stats = image.select(
        [
            "viirs_average",
            "viirs_average_masked",
            "viirs_median",
            "viirs_median_masked",
            "viirs_maximum",
            "viirs_minimum",
            "viirs_cf_cvg",
            "viirs_cvg",
        ]
    ).reduceRegions(
        collection=city_grid,
        reducer=reducers,
        scale=464,
        tileScale=8,
    )
    reduced_area = image.select("grid_area_m2").reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.sum(),
        scale=464,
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
        def safe(prop: str, fallback: float = 0) -> ee.Number:
            value = f.get(prop)
            return ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(value, None), fallback, value))

        return ee.Feature(
            None,
            {
                "grid_id": f.get("grid_id"),
                "city_name": f.get("city_name"),
                "year": year,
                "nightlight_average_mean": safe("viirs_average_mean"),
                "nightlight_average_masked_mean": safe("viirs_average_masked_mean"),
                "nightlight_median_mean": safe("viirs_median_mean"),
                "nightlight_median_masked_mean": safe("viirs_median_masked_mean"),
                "nightlight_maximum_mean": safe("viirs_maximum_mean"),
                "nightlight_minimum_mean": safe("viirs_minimum_mean"),
                "nightlight_cf_cvg_mean": safe("viirs_cf_cvg_mean"),
                "nightlight_cvg_mean": safe("viirs_cvg_mean"),
                "nightlight_average_median": safe("viirs_average_median"),
                "nightlight_average_masked_median": safe("viirs_average_masked_median"),
                "grid_area_m2": safe("sum", 1),
                "viirs_note": "annual VIIRS DNB radiance; human activity proxy, not anthropogenic heat flux",
            },
        )

    return merged.map(clean_feature)


def build_city_table(grid: ee.FeatureCollection, city: str, years: list[int]) -> ee.FeatureCollection:
    tables = [build_city_year_table(grid, city, year) for year in years]
    out = ee.FeatureCollection([])
    for table in tables:
        out = out.merge(table)
    return out


def task_exists(description: str) -> bool:
    tasks = ee.batch.Task.list()
    return any(t.config.get("description") == description for t in tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export annual VIIRS nighttime light grid-year table by city.")
    parser.add_argument("--grid-asset", required=True, help="GEE asset ID of the 1 km grid FeatureCollection.")
    parser.add_argument("--project", default=None, help="Optional Google Cloud project for ee.Initialize(project=...).")
    parser.add_argument("--cities", default="all", help="all or comma-separated city names.")
    parser.add_argument("--years", default="2013-2024", help="Year range or comma list. Recommended: 2013-2024.")
    parser.add_argument("--drive-folder", default="GBA_Compound_Heat_Risk/static_exports")
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    initialize_ee(args.project)
    grid = ee.FeatureCollection(args.grid_asset)
    cities = parse_cities(args.cities)
    years = parse_years(args.years)
    selectors = [
        "grid_id",
        "city_name",
        "year",
        "nightlight_average_mean",
        "nightlight_average_masked_mean",
        "nightlight_median_mean",
        "nightlight_median_masked_mean",
        "nightlight_maximum_mean",
        "nightlight_minimum_mean",
        "nightlight_cf_cvg_mean",
        "nightlight_cvg_mean",
        "nightlight_average_median",
        "nightlight_average_masked_median",
        "grid_area_m2",
        "viirs_note",
    ]

    print(f"Planned export tasks: {len(cities)}")
    print(f"Years inside each city CSV: {years}")
    print(f"Drive folder: {args.drive_folder}")
    for city in cities:
        description = f"static_viirs_{CITY_CODE.get(city, city)}_{years[0]}_{years[-1]}"
        print(description)
        if args.dry_run:
            continue
        if args.skip_existing and task_exists(description):
            print("  skipped: task already exists")
            continue
        task = ee.batch.Export.table.toDrive(
            collection=build_city_table(grid, city, years),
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
        print("All requested VIIRS tasks have been submitted.")


if __name__ == "__main__":
    main()
