from __future__ import annotations


CITIES_CN = ["广州", "深圳", "珠海", "佛山", "惠州", "东莞", "中山", "江门", "肇庆", "香港", "澳门"]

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

CODE_CITY = {v: k for k, v in CITY_CODE.items()}

MAIN_YEARS = list(range(2003, 2025))
ANALYSIS_YEARS = list(range(2013, 2025))
BASELINE_YEARS = list(range(2003, 2013))
MECHANISM_YEARS = list(range(2018, 2023))
SUMMER_MONTHS = [5, 6, 7, 8, 9]

EXPECTED_GRID_COUNTS = {
    "dongguan": 2524,
    "foshan": 3910,
    "guangzhou": 7560,
    "hongkong": 1386,
    "huizhou": 11668,
    "jiangmen": 9879,
    "macau": 60,
    "shenzhen": 2219,
    "zhaoqing": 15074,
    "zhongshan": 1860,
    "zhuhai": 2062,
}

FORBIDDEN_HEAT_MODEL_FEATURES = {
    "total_population",
    "population_density",
    "children_0_5",
    "elderly_65_plus",
    "sensitive_population",
    "sensitive_share",
    "risk_demand",
    "cooling_service",
    "mismatch",
}

