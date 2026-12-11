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


AGE_CHILD_BANDS = ["M_0", "M_1", "F_0", "F_1"]
AGE_ELDERLY_BANDS = ["M_65", "M_70", "M_75", "M_80", "F_65", "F_70", "F_75", "F_80"]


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


def worldpop_total_image(year: int, region: ee.Geometry) -> ee.Image:
    collection = (
        ee.ImageCollection("WorldPop/GP/100m/pop")
        .filter(ee.Filter.eq("year", year))
        .filterBounds(region)
    )
    return collection.select("population").mosaic().rename("total_population")


def worldpop_age_image(year: int, region: ee.Geometry) -> ee.Image:
    collection = (
        ee.ImageCollection("WorldPop/GP/100m/pop_age_sex")
        .filter(ee.Filter.eq("year", year))
        .filterBounds(region)
    )
    img = collection.mosaic()
    population = img.select("population").rename("age_total_population")
    children = img.select(AGE_CHILD_BANDS).reduce(ee.Reducer.sum()).rename("children_0_5")
    elderly = img.select(AGE_ELDERLY_BANDS).reduce(ee.Reducer.sum()).rename("elderly_65_plus")
    sensitive = children.add(elderly).rename("sensitive_population")
    return ee.Image.cat([population, children, elderly, sensitive])


def add_density_fields(f: ee.Feature, pop_prop: str, area_prop: str = "grid_area_m2") -> dict:
    area = ee.Number(f.get(area_prop)).max(1)
    pop = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(f.get(pop_prop), None), 0, f.get(pop_prop)))
    return {
        pop_prop: pop,
        "population_density": pop.divide(area.divide(1_000_000)),
    }


def export_total_table(grid: ee.FeatureCollection, city: str, year: int) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    region = city_grid.geometry()
    image = worldpop_total_image(year, region).addBands(ee.Image.pixelArea().rename("grid_area_m2"))
    reduced = image.reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.sum(),
        scale=100,
        tileScale=8,
    )

    def clean_feature(f: ee.Feature) -> ee.Feature:
        area = ee.Number(f.get("grid_area_m2")).max(1)
        total = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(f.get("total_population"), None), 0, f.get("total_population")))
        return ee.Feature(
            None,
            {
                "grid_id": f.get("grid_id"),
                "city_name": f.get("city_name"),
                "worldpop_year": year,
                "total_population": total,
                "population_density": total.divide(area.divide(1_000_000)),
                "grid_area_m2": area,
            },
        )

    return reduced.map(clean_feature)


def export_age_table(grid: ee.FeatureCollection, city: str, year: int) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    region = city_grid.geometry()
    image = worldpop_age_image(year, region).addBands(ee.Image.pixelArea().rename("grid_area_m2"))
    reduced = image.reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.sum(),
        scale=100,
        tileScale=8,
    )

    def clean_feature(f: ee.Feature) -> ee.Feature:
        area = ee.Number(f.get("grid_area_m2")).max(1)
        total = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(f.get("age_total_population"), None), 0, f.get("age_total_population")))
        children = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(f.get("children_0_5"), None), 0, f.get("children_0_5")))
        elderly = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(f.get("elderly_65_plus"), None), 0, f.get("elderly_65_plus")))
        sensitive = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(f.get("sensitive_population"), None), 0, f.get("sensitive_population")))
        return ee.Feature(
            None,
            {
                "grid_id": f.get("grid_id"),
                "city_name": f.get("city_name"),
                "worldpop_year": year,
                "age_total_population": total,
                "children_0_5": children,
                "elderly_65_plus": elderly,
                "sensitive_population": sensitive,
                "sensitive_share": sensitive.divide(total.max(1)),
                "grid_area_m2": area,
            },
        )

    return reduced.map(clean_feature)


def task_exists(description: str) -> bool:
    tasks = ee.batch.Task.list()
    return any(t.config.get("description") == description for t in tasks)


def submit_task(collection: ee.FeatureCollection, description: str, folder: str, selectors: list[str]) -> None:
    task = ee.batch.Export.table.toDrive(
        collection=collection,
        description=description,
        folder=folder,
        fileNamePrefix=description,
        fileFormat="CSV",
        selectors=selectors,
    )
    task.start()
    print(f"  started: {task.id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export WorldPop total population and age-sex variables by 1 km grid.")
    parser.add_argument("--grid-asset", required=True, help="GEE asset ID of the 1 km grid FeatureCollection.")
    parser.add_argument("--project", default=None, help="Optional Google Cloud project for ee.Initialize(project=...).")
    parser.add_argument("--cities", default="all", help="all or comma-separated city names.")
    parser.add_argument("--total-years", default="2000-2020", help="Total population years, e.g. 2000-2020 or 2010,2015,2020.")
    parser.add_argument("--age-years", default="2020", help="Age-sex years. GEE catalog is primarily 2020.")
    parser.add_argument("--mode", choices=["total", "age", "both"], default="both")
    parser.add_argument("--drive-folder", default="GBA_Compound_Heat_Risk/static_exports")
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    initialize_ee(args.project)
    grid = ee.FeatureCollection(args.grid_asset)
    cities = parse_cities(args.cities)
    total_years = parse_years(args.total_years)
    age_years = parse_years(args.age_years)

    total_selectors = [
        "grid_id",
        "city_name",
        "worldpop_year",
        "total_population",
        "population_density",
        "grid_area_m2",
    ]
    age_selectors = [
        "grid_id",
        "city_name",
        "worldpop_year",
        "age_total_population",
        "children_0_5",
        "elderly_65_plus",
        "sensitive_population",
        "sensitive_share",
        "grid_area_m2",
    ]

    total_tasks = len(cities) * len(total_years) if args.mode in {"total", "both"} else 0
    age_tasks = len(cities) * len(age_years) if args.mode in {"age", "both"} else 0
    print(f"Planned total-population tasks: {total_tasks}")
    print(f"Planned age-sex tasks: {age_tasks}")
    print(f"Drive folder: {args.drive_folder}")

    for city in cities:
        city_code = CITY_CODE.get(city, city)
        if args.mode in {"total", "both"}:
            for year in total_years:
                description = f"worldpop_total_{city_code}_{year}"
                print(description)
                if args.dry_run:
                    continue
                if args.skip_existing and task_exists(description):
                    print("  skipped: task already exists")
                    continue
                submit_task(export_total_table(grid, city, year), description, args.drive_folder, total_selectors)
                time.sleep(args.sleep_seconds)

        if args.mode in {"age", "both"}:
            for year in age_years:
                description = f"worldpop_age_sex_{city_code}_{year}"
                print(description)
                if args.dry_run:
                    continue
                if args.skip_existing and task_exists(description):
                    print("  skipped: task already exists")
                    continue
                submit_task(export_age_table(grid, city, year), description, args.drive_folder, age_selectors)
                time.sleep(args.sleep_seconds)

    if not args.dry_run:
        print("All requested WorldPop tasks have been submitted.")


if __name__ == "__main__":
    main()

