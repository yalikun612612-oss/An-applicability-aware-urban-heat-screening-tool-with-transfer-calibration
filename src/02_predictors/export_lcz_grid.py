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


def lcz_fraction_image() -> ee.Image:
    lcz = ee.ImageCollection("RUB/RUBCLIM/LCZ/global_lcz_map/latest").mosaic()
    lcz_filter = lcz.select("LCZ_Filter").rename("lcz_filter")
    lcz_prob = lcz.select("LCZ_Probability").rename("lcz_probability")
    pixel_area = ee.Image.pixelArea()

    bands = [lcz_filter, lcz_prob]
    for cls in range(1, 18):
        bands.append(lcz_filter.eq(cls).multiply(pixel_area).rename(f"lcz_{cls}_area_m2"))
    bands.append(lcz_filter.gte(1).And(lcz_filter.lte(17)).multiply(pixel_area).rename("valid_lcz_area_m2"))
    bands.append(pixel_area.rename("grid_area_m2"))
    return ee.Image.cat(bands)


def build_city_table(grid: ee.FeatureCollection, city: str) -> ee.FeatureCollection:
    city_grid = grid.filter(ee.Filter.eq("city_name", city))
    image = lcz_fraction_image()

    area_bands = [f"lcz_{i}_area_m2" for i in range(1, 18)] + ["valid_lcz_area_m2", "grid_area_m2"]
    area_image = image.select(area_bands)
    mode_image = image.select("lcz_filter")
    prob_image = image.select("lcz_probability")

    area_reduced = area_image.reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.sum(),
        scale=100,
        tileScale=8,
    )
    mode_reduced = mode_image.reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.mode(),
        scale=100,
        tileScale=8,
    )
    prob_reduced = prob_image.reduceRegions(
        collection=city_grid,
        reducer=ee.Reducer.mean(),
        scale=100,
        tileScale=8,
    )

    joined_1 = ee.Join.inner().apply(
        area_reduced,
        mode_reduced,
        ee.Filter.equals(leftField="grid_id", rightField="grid_id"),
    )

    def merge_pair_1(pair: ee.Feature) -> ee.Feature:
        left = ee.Feature(pair.get("primary"))
        right = ee.Feature(pair.get("secondary"))
        return left.copyProperties(right, ["mode"])

    merged_1 = ee.FeatureCollection(joined_1.map(merge_pair_1))

    joined_2 = ee.Join.inner().apply(
        merged_1,
        prob_reduced,
        ee.Filter.equals(leftField="grid_id", rightField="grid_id"),
    )

    def merge_pair_2(pair: ee.Feature) -> ee.Feature:
        left = ee.Feature(pair.get("primary"))
        right = ee.Feature(pair.get("secondary"))
        return left.copyProperties(right, ["mean"])

    merged = ee.FeatureCollection(joined_2.map(merge_pair_2))

    def clean_feature(f: ee.Feature) -> ee.Feature:
        def safe_number(prop: str, fallback: float = 0) -> ee.Number:
            value = f.get(prop)
            return ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(value, None), fallback, value))

        valid = safe_number("valid_lcz_area_m2", 0).max(1)
        grid_area = safe_number("grid_area_m2", 1).max(1)
        mode = safe_number("mode", 0)
        prob = safe_number("mean", 0)
        shares = {}
        for cls in range(1, 18):
            shares[f"lcz_{cls}_share"] = safe_number(f"lcz_{cls}_area_m2", 0).divide(valid)
        lcz_purity = ee.Number(
            ee.List([shares[f"lcz_{cls}_share"] for cls in range(1, 18)]).reduce(ee.Reducer.max())
        )
        compact_high = shares["lcz_1_share"]
        compact_mid = shares["lcz_2_share"]
        open_high = shares["lcz_4_share"]
        large_lowrise = shares["lcz_8_share"]
        natural = (
            shares["lcz_11_share"]
            .add(shares["lcz_12_share"])
            .add(shares["lcz_13_share"])
            .add(shares["lcz_14_share"])
            .add(shares["lcz_15_share"])
            .add(shares["lcz_16_share"])
            .add(shares["lcz_17_share"])
        )
        out = {
            "grid_id": f.get("grid_id"),
            "city_name": f.get("city_name"),
            "lcz_year": 2018,
            "lcz_mode": mode,
            "lcz_purity": lcz_purity,
            "lcz_probability_mean": prob,
            "lcz_built_type": mode.gte(1).And(mode.lte(10)),
            "lcz_compact_high_share": compact_high,
            "lcz_compact_mid_share": compact_mid,
            "lcz_open_high_share": open_high,
            "lcz_large_lowrise_share": large_lowrise,
            "lcz_natural_share": natural,
            "valid_lcz_area_m2": valid,
            "grid_area_m2": grid_area,
            "lcz_valid_ratio": valid.divide(grid_area),
        }
        out.update(shares)
        return ee.Feature(None, out)

    return merged.map(clean_feature)


def task_exists(description: str) -> bool:
    tasks = ee.batch.Task.list()
    return any(t.config.get("description") == description for t in tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export global LCZ 2018 grid-level mode, purity, and class shares.")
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
        "lcz_year",
        "lcz_mode",
        "lcz_purity",
        "lcz_probability_mean",
        "lcz_built_type",
        "lcz_compact_high_share",
        "lcz_compact_mid_share",
        "lcz_open_high_share",
        "lcz_large_lowrise_share",
        "lcz_natural_share",
        *[f"lcz_{i}_share" for i in range(1, 18)],
        "valid_lcz_area_m2",
        "grid_area_m2",
        "lcz_valid_ratio",
    ]

    print(f"Planned export tasks: {len(cities)}")
    print(f"Drive folder: {args.drive_folder}")
    for city in cities:
        description = f"static_lcz_{CITY_CODE.get(city, city)}"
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
        print("All requested LCZ tasks have been submitted.")


if __name__ == "__main__":
    main()

