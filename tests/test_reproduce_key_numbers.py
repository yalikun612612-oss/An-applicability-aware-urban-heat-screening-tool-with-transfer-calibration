"""Reproduce the key numbers of the paper from the files in data/ only (no model is retrained, no configuration needed).

Expected values are the full-precision entries of the project's number registry (S06L_numbers_registry.csv, ids in brackets).
Tolerance: |difference| < 1e-6 (counts must be equal).

Run:  python -m pytest tests -q      or      python tests/test_reproduce_key_numbers.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 20260719
TOL = 1e-6

EXPECTED = {
    "reason_codes": {"N": 45984, "G": 3804, "O": 22, "X": 7175, "U": 64, "A": 1153},  # N1968-N1973
    "stable_A": 718,                                                                 # N0014
    "p3_k5_city_median_r2": {"DayHeat": 0.7777861748130002,                          # N0093
                             "NightHeat": 0.766194291886958},                        # N0105
    "share_cap0_W1": 0.90633130962706,                                               # N0015
    "share_cap0_W2": 0.8959236773633998,                                             # N0016
    "jaccard_W3_W4": 0.7931570762052877,                                             # N0017
    "capacity_km2": {"envelope_worldcover_built_bare": 8538.7678270095,              # N0147
                     "osm_dedup_upper": 977.7759386642392,                           # N0159
                     "main_min_osm_dedup_built_bare": 328.73784693889513},          # N0171
    "annotation_K1": {"M1": 0.96875, "M2": 0.9583333333333334},                     # N0023, N0024 (descriptive only)
}


def _codes() -> pd.DataFrame:
    return pd.read_csv(DATA / "grid_1km_reason_codes.csv")


def _table(cols) -> pd.DataFrame:
    return pd.read_parquet(DATA / "grid_1km_analysis_table.parquet", columns=cols)


def test_reason_codes():
    g = _codes()
    counts = g.code_main.value_counts().to_dict()
    assert counts == EXPECTED["reason_codes"], counts
    assert int(((g.code_main == "A") & (g.stability >= 0.8)).sum()) == EXPECTED["stable_A"]


def _r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def p3_city_median_r2(outcome: str, k: int = 5, reps: int = 5) -> float:
    """P3 (shrunken offset) exactly as src/04_transfer/s03_a_transfer_protocols.py, from the stored LOCO predictions."""
    d = pd.read_parquet(DATA / "loco_oof_predictions.parquet")
    loco = d[(d.outcome == outcome) & (d.scheme == "LOCO")].copy()
    loco["res"] = loco.pred - loco.y
    cities = sorted(loco.city_code.unique())
    city_mean_res = loco.groupby("city_code").res.mean()
    block_var = loco.groupby(["city_code", "block10_id"]).res.mean().groupby("city_code").var(ddof=1)
    per_city = {}
    for c in cities:
        if c == "macau":  # too few 10 km blocks; N/A in the paper
            continue
        lc = loco[loco.city_code == c].set_index("grid_id")
        blocks = np.array(sorted(lc.block10_id.unique())); nb = len(blocks)
        others = [x for x in city_mean_res.index if x != c]
        tau2 = float(city_mean_res[others].var(ddof=1))
        s2_fallback = float(block_var[[x for x in others if x in block_var.index]].median())
        m = min(max(1, math.ceil(k / 100 * nb)), nb // 2)
        r2 = []
        for rep in range(reps):
            rng = np.random.default_rng(SEED + 7919 * k + rep + 104729 * cities.index(c))
            cal = set(rng.choice(blocks, size=m, replace=False))
            is_cal = lc.block10_id.isin(cal)
            rc, test = lc[is_cal], lc[~is_cal]
            off1 = float(rc.res.mean())
            bm = rc.groupby("block10_id").res.mean()
            s2 = float(bm.var(ddof=1)) if len(bm) >= 2 else s2_fallback
            off3 = off1 * tau2 / (tau2 + s2 / len(bm))
            r2.append(_r2(test.y, test.pred - off3))
        per_city[c] = float(np.mean(r2))
    return float(np.median(list(per_city.values())))


def test_p3_transfer():
    for outcome, exp in EXPECTED["p3_k5_city_median_r2"].items():
        got = p3_city_median_r2(outcome)
        assert abs(got - exp) < TOL, (outcome, got, exp)


def _topn(d, col, n):
    return set(d.sort_values([col, "grid_id"], ascending=[False, True]).grid_id.iloc[:n])


def test_workflows():
    """W1-W4 exactly as src/06_screening/s03_d_workflows.py."""
    g = _codes()
    n = int((g.code_main == "A").sum())
    g["mismatch"] = g.demand_main - g.bluegreen_index
    g["w3"] = pd.concat([g.demand_main.rank(pct=True), (1 - g.bluegreen_index).rank(pct=True), g.cap_main_share.rank(pct=True)],
                        axis=1).mean(axis=1)
    W1, W2, W3 = _topn(g, "demand_main", n), _topn(g, "mismatch", n), _topn(g, "w3", n)
    W4 = set(g.grid_id[g.code_main == "A"])
    gi = g.set_index("grid_id")
    share0 = lambda s: float((gi.loc[sorted(s)].cap_main_share <= 0).mean())
    assert abs(share0(W1) - EXPECTED["share_cap0_W1"]) < TOL
    assert abs(share0(W2) - EXPECTED["share_cap0_W2"]) < TOL
    assert abs(len(W3 & W4) / len(W3 | W4) - EXPECTED["jaccard_W3_W4"]) < TOL


def test_capacity_tiers():
    """Three capacity tiers as src/06_screening/s02_c_capacity_priority.py (area x share, summed, km2)."""
    t = _table(["area_m2", "wc_nongreen_share", "cap_osm_dedup_share", "cap_main_share"])
    km2 = lambda c: float((t.area_m2 * t[c].fillna(0)).sum() / 1e6)
    got = {"envelope_worldcover_built_bare": km2("wc_nongreen_share"), "osm_dedup_upper": km2("cap_osm_dedup_share"),
           "main_min_osm_dedup_built_bare": km2("cap_main_share")}
    for k, exp in EXPECTED["capacity_km2"].items():
        assert abs(got[k] - exp) < TOL, (k, got[k], exp)



def test_annotation_k1():
    """K1 as src/07_checks/s04r_5_brief_summary.py: share of formal L0 cells with V grade <= 1, per rater (descriptive only)."""
    a = pd.read_csv(DATA / "annotation_S04R_anonymized.csv")
    f = a[a.sample_type == "formal"]
    assert f.groupby("item_id").rater.nunique().eq(2).all() and f.item_id.nunique() == 393  # one shared numbering
    wide = f.pivot_table(index=["item_id", "stratum"], columns="rater", values="class_V").reset_index()
    l0 = wide[wide.stratum == "L0"]
    for r, exp in EXPECTED["annotation_K1"].items():
        got = float((l0[r] <= 1).mean())
        assert abs(got - exp) < TOL, (r, got, exp)


if __name__ == "__main__":
    import time
    t0 = time.time()
    for fn in (test_reason_codes, test_p3_transfer, test_workflows, test_capacity_tiers, test_annotation_k1):
        fn()
        print(f"passed  {fn.__name__}")
    print(f"all key numbers reproduced in {time.time() - t0:.1f} s")
