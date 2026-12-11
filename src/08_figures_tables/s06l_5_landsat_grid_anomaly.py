"""S06L supplement (author authorisation 2026-12-08: "允许计算逐格 Landsat 异常值，补上 F4 面板 b").

Computes the per-grid mean Landsat DayHeat anomaly needed for the F4 panel b hexbin. The definition is copied verbatim
from 02_Code/S02_foundation_update/s02_g_landsat_validation.py (G.3 anomalies(), G.4 cross-section): per city x scene,
reference = median LST of grids with WorldCover built share >= 0.10; a city-scene is dropped when its valid built grids
< min(30, 50% of the city's built grids); per-grid mean of the anomaly over all retained scenes, joined to dayheat_q2_c.
Input: 03_Results/S02_foundation_update/data/S02_landsat_1km.parquet (S02 MANIFEST, G.2) + analysis_table_r2 via data_access.
Check: the GBA and per-city n_grids and Pearson r must reproduce S02_G_cross_section_agreement.csv (abs diff < 1e-9);
otherwise the script stops and nothing is written. No model is fitted.
Output: data/S06L_landsat_grid_anomaly.csv (grid_id, city_code, landsat_anom_mean, n_scenes, dayheat_q2_c).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from s06l_common import DAT, S02, Registry, log_run, read_csv, rel
import data_access as da

SRC = S02 / "data/S02_landsat_1km.parquet"
CHECK = S02 / "tables/S02_G_cross_section_agreement.csv"
OUTF = DAT / "S06L_landsat_grid_anomaly.csv"


def anomalies(df, value, key_cols, t, nbuilt):
    """Verbatim copy of S02-G anomalies(): DayHeat definition, drop rule as S01 E0."""
    d = df.merge(t[["grid_id", "city_code", "built"]], on="grid_id")
    ref = d[d.built].groupby(["city_code"] + key_cols)[value].agg(["median", "size"]).reset_index()
    ref = ref.merge(nbuilt, on="city_code")
    ref = ref[ref["size"] >= ref.min_required]
    d = d.merge(ref[["city_code"] + key_cols + ["median"]], on=["city_code"] + key_cols)
    d["anom"] = d[value] - d["median"]
    return d.drop(columns=["median"])


def main():
    t0 = time.time()
    day = da.target("day")
    t = da.load_analysis_table(["grid_id", "city_code", "built_cover_share", day])
    t["built"] = t.built_cover_share >= 0.10
    nbuilt = t.groupby("city_code").built.sum().rename("n_built").reset_index()
    nbuilt["min_required"] = np.minimum(30, 0.5 * nbuilt.n_built)
    ls = pd.read_parquet(SRC, columns=["grid_id", "band_key", "date", "lst_c"])
    la = anomalies(ls, "lst_c", ["band_key"], t, nbuilt)
    cs = la.groupby(["grid_id", "city_code"]).agg(landsat_anom_mean=("anom", "mean"), n_scenes=("anom", "size")).reset_index()
    cs = cs.merge(t[["grid_id", day]], on="grid_id").dropna(subset=[day])

    ref = read_csv(CHECK).set_index("city_code")
    for c, g in list(cs.groupby("city_code")) + [("GBA total", cs)]:
        n, r = len(g), float(g.landsat_anom_mean.corr(g[day]))
        assert n == ref.loc[c, "n_grids"] and abs(r - ref.loc[c, "pearson"]) < 1e-9, (c, n, r, ref.loc[c].to_dict())
    print("reproduces S02_G_cross_section_agreement.csv for all", cs.city_code.nunique(), "cities + GBA")

    cs.sort_values("grid_id").to_csv(OUTF, index=False, encoding="utf-8-sig")
    R = Registry("landsat")
    R.v(len(cs), "格", "逐格 Landsat 平均异常值的网格数（与 S02-G 横截面 n_grids 一致）", OUTF, "行数", "F4b", "汇总")
    R.v(float(cs.landsat_anom_mean.corr(cs[day])), "—", "逐格 Landsat 平均异常值与 dayheat_q2_c 的 Pearson r（复现 S02-G）",
        OUTF, "landsat_anom_mean vs dayheat_q2_c", "F4b", "汇总")
    R.v(int(cs.n_scenes.median()), "景", "每格参与平均的景数中位数", OUTF, "n_scenes 中位数", "F4b", "汇总")
    R.save()
    log_run("S06L-F4b landsat grid anomaly", "s06l_5_landsat_grid_anomaly.py", t0,
            f"{len(cs)} grids; S02-G cross-section reproduced; author authorisation 2026-12-08", [rel(SRC), "analysis_table_r2"])


if __name__ == "__main__":
    main()
