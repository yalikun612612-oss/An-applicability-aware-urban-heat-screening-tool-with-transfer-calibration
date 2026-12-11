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


def worldcover_fraction_image() -> ee.Image:
    lc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    pixel_area = ee.Image.pixelArea()

    tree = lc.eq(10).multiply(pixel_area).rename("tree_area_m2")
    shrub = lc.eq(20).multiply(pixel_area).rename("shrub_area_m2")
    grass = lc.eq(30).multiply(pixel_area).rename("grass_area_m2")
    cropland = lc.eq(40).multiply(pixel_area).rename("cropland_area_m2")
    built = lc.eq(50).multiply(pixel_area).rename("built_cover_area_m2")
    bare = lc.eq(60).multiply(pixel_area).rename("bare_area_m2")
    water = lc.eq(80).multiply(pixel_area).rename("water_area_m2")
    herb_wetland = lc.eq(90).multiply(pixel_area).rename("herbaceous_wetland_area_m2")
    mangrove = lc.eq(95).multiply(pixel_area).rename("mangrove_area_m2")
    moss = lc.eq(100).multiply(pixel_area).rename("moss_lichen_area_m2")
    valid = lc.neq(0).multiply(pixel_area).rename("valid_wc_area_m2")
    total = pixel_area.rename("grid_area_m2")

    vegetation = tree.add(shrub).add(grass).add(cropland).add(herb_wetland).add(mangrove).add(moss).rename("vegetation_area_m2")
    blue_green = vegetation.add(water).rename("blue_green_area_m2")

    return ee.Image.cat([
        tree,
        shrub,
        grass,
        cropland,
        built,
        bare,
        water,
        herb_wetland,
        mangrove,
        moss,
        vegetation,
        blue_green,
        valid,
        total,
    ])


def build_city_table(grid: ee.FeatureCollection, city: str) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    image = worldcover_fraction_image()
    reduced = image.reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.sum(),
        scale=10,
        tileScale=8,
    )

    def clean_feature(f: ee.Feature) -> ee.Feature:
        area = ee.Number(f.get("grid_area_m2")).max(1)
        valid = ee.Number(f.get("valid_wc_area_m2")).max(1)
        tree_area = ee.Number(f.get("tree_area_m2"))
        shrub_area = ee.Number(f.get("shrub_area_m2"))
        grass_area = ee.Number(f.get("grass_area_m2"))
        cropland_area = ee.Number(f.get("cropland_area_m2"))
        built_area = ee.Number(f.get("built_cover_area_m2"))
        bare_area = ee.Number(f.get("bare_area_m2"))
        water_area = ee.Number(f.get("water_area_m2"))
        herb_wetland_area = ee.Number(f.get("herbaceous_wetland_area_m2"))
        mangrove_area = ee.Number(f.get("mangrove_area_m2"))
        moss_area = ee.Number(f.get("moss_lichen_area_m2"))
        vegetation_area = ee.Number(f.get("vegetation_area_m2"))
        blue_green_area = ee.Number(f.get("blue_green_area_m2"))
        return ee.Feature(
            None,
            {
                "grid_id": f.get("grid_id"),
                "city_name": f.get("city_name"),
                "tree_share": tree_area.divide(valid),
                "shrub_share": shrub_area.divide(valid),
                "grass_share": grass_area.divide(valid),
                "cropland_share": cropland_area.divide(valid),
                "built_cover_share": built_area.divide(valid),
                "bare_share": bare_area.divide(valid),
                "water_share": water_area.divide(valid),
                "herbaceous_wetland_share": herb_wetland_area.divide(valid),
                "mangrove_share": mangrove_area.divide(valid),
                "moss_lichen_share": moss_area.divide(valid),
                "vegetation_share": vegetation_area.divide(valid),
                "blue_green_share": blue_green_area.divide(valid),
                "valid_worldcover_area_m2": valid,
                "grid_area_m2": area,
                "worldcover_valid_ratio": valid.divide(area),
            },
        )

    return reduced.map(clean_feature)


def task_exists(description: str) -> bool:
    tasks = ee.batch.Task.list()
    return any(t.config.get("description") == description for t in tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ESA WorldCover 2021 grid-level fractions by city.")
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
        "tree_share",
        "shrub_share",
        "grass_share",
        "cropland_share",
        "built_cover_share",
        "bare_share",
        "water_share",
        "herbaceous_wetland_share",
        "mangrove_share",
        "moss_lichen_share",
        "vegetation_share",
        "blue_green_share",
        "valid_worldcover_area_m2",
        "grid_area_m2",
        "worldcover_valid_ratio",
    ]

    print(f"Planned export tasks: {len(cities)}")
    print(f"Drive folder: {args.drive_folder}")
    for city in cities:
        description = f"static_worldcover_{CITY_CODE.get(city, city)}"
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
        print("All requested WorldCover tasks have been submitted.")


if __name__ == "__main__":
    main()

