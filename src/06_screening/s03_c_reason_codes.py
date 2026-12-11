"""S03-C (D-27): reason-code screening, multiple reasons, stability over 27 settings, comparison with S02 priority grids.

BLIND DISCIPLINE: only aggregate tables are written to tables/; the grid-level file data/S03_reason_codes_grid.parquet must not be
viewed before the manual annotation is complete. No maps or images.

Inputs (C.1)
  demand  : within-city percentiles of DayHeat (Q2 observed), NightHeat (Q2 observed), CmpFreq (observed on P20 grids; Step1 20 km
            main-fold OOF prediction on non-P20 grids, flagged 'model-imputed'), population; D-main = equal-weight mean (as S02 C.2);
            D-nopop = three heat terms; D-gba = GBA-wide percentiles of the four terms.
  support : day_support_flag & night_support_flag & p20_flag.   blue-green index: as S02.   capacity: cap_main_share.
  response support (provisional): each grid filled at once to a = cap_main_share with the D-05 main rule, tree type
            (built -= a*b/(b+r), bare -= a*r/(b+r); tree, vegetation, blue_green += a), then scored with the Step1 A5 domain model
            of the grid's city (checkpoints/appdomain_models.pkl). Core/Edge = credible, Out = not. For cap = 0 the state is the baseline.
Codes (C.2), first match:  N demand < thr | G index > bthr | O any support false | X cap = 0 | U response Out | A otherwise.
Stability (C.3): 3 demand versions x thresholds {0.70, 0.75, 0.80} x index thresholds {0.20, 0.25, 0.30}; share of settings with A.
"""
from __future__ import annotations

import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s03")
RES = da.results_dir()
BG_COLS = ["tree_share", "vegetation_share", "blue_green_share", "water_share"]
MAIN = ("main", 0.75, 0.25)
CODES = ["N", "G", "O", "X", "U", "A"]


class DomainModel:
    """Copy of Step1 r1_common.DomainModel (needed to unpickle the A5 models without importing the frozen module)."""

    def __init__(self, imputer, scaler, pca, x_train, ref_sorted, p95, p99):
        self.imputer, self.scaler, self.pca = imputer, scaler, pca
        self.x_train, self.ref_sorted, self.p95, self.p99 = x_train, ref_sorted, p95, p99
        self._nn = None

    def transform(self, X):
        return self.pca.transform(self.scaler.transform(self.imputer.transform(X)))

    def score(self, X):
        from sklearn.neighbors import NearestNeighbors
        if self._nn is None:
            self._nn = NearestNeighbors(n_neighbors=1).fit(self.x_train)
        dist = self._nn.kneighbors(self.transform(X), return_distance=True)[0].ravel()
        pct = np.searchsorted(self.ref_sorted, dist, side="right") / len(self.ref_sorted) * 100.0
        cls = np.where(dist <= self.p95, "Core", np.where(dist <= self.p99, "Edge", "Out"))
        return dist, pct, cls


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "r1_common" and name == "DomainModel":
            return DomainModel
        return super().find_class(module, name)


def response_support(t: pd.DataFrame) -> pd.DataFrame:
    with open(da.path_of("registry.r1_appdomain_models"), "rb") as fh:
        dm = _Unpickler(fh).load()
    feats = dm["features"]
    assert list(feats) == list(da.FEATURES28)
    a = t.cap_main_share.fillna(0).to_numpy(float)
    b, r = t.built_cover_share.to_numpy(float), t.bare_share.to_numpy(float)
    tot = b + r
    with np.errstate(invalid="ignore", divide="ignore"):
        db = np.where(tot > 0, a * b / tot, 0.0)
    p = t[feats].copy()
    p["built_cover_share"] = b - db
    p["bare_share"] = r - (a - db)
    for c in ["tree_share", "vegetation_share", "blue_green_share"]:
        p[c] = t[c].to_numpy(float) + a
    chk = p[["built_cover_share", "bare_share", "tree_share", "vegetation_share", "blue_green_share"]]
    n_out = int(((chk < -1e-9) | (chk > 1 + 1e-9)).any(axis=1).sum())
    for c in chk.columns:
        p[c] = p[c].clip(0, 1)
    base_cls = pd.Series(index=t.index, dtype=object); pert_cls = pd.Series(index=t.index, dtype=object)
    for city, idx in t.groupby("city_code").groups.items():
        m = dm["models"][city]
        base_cls.loc[idx] = m.score(t.loc[idx, feats])[2]
        pert_cls.loc[idx] = m.score(p.loc[idx, feats])[2]
    return pd.DataFrame({"base_domain": base_cls, "response_class": pert_cls}), n_out


def main():
    t0 = time.time()
    t = da.load_analysis_table()
    oof = da.read_table("registry.r1_oof_mainfold", ["grid_id", "outcome", "pred"], table="r1_oof")
    t = t.merge(oof[oof.outcome == "CmpFreq"][["grid_id", "pred"]].rename(columns={"pred": "cmp_oof"}), on="grid_id", validate="one_to_one")
    dom = da.read_table("registry.r1_appdomain", ["GridID", "DomainClass"], table="r1_appdomain").rename(columns={"GridID": "grid_id"})
    t = t.merge(dom, on="grid_id", validate="one_to_one")
    cmpc = da.target("cmp")
    t["cmp_imputed"] = t[cmpc].isna()
    t["cmp_demand"] = t[cmpc].where(~t.cmp_imputed, t.cmp_oof)
    z = pd.DataFrame({c: (t[c] - t[c].median()) / (t[c].quantile(0.75) - t[c].quantile(0.25) + 1e-9) for c in BG_COLS})
    t["bluegreen_index"] = z.mean(axis=1).groupby(t.city_code).rank(pct=True)
    terms = {"day": da.target("day"), "night": da.target("night"), "cmp": "cmp_demand", "pop": "population_total"}
    pc = pd.DataFrame({k: t.groupby("city_code")[v].rank(pct=True) for k, v in terms.items()})
    pg = pd.DataFrame({k: t[v].rank(pct=True) for k, v in terms.items()})
    dem = {"main": pc.mean(axis=1), "nopop": pc[["day", "night", "cmp"]].mean(axis=1), "gba": pg.mean(axis=1)}
    t["support"] = t.day_support_flag & t.night_support_flag & t.p20_flag
    rs, n_out = response_support(t)
    t = pd.concat([t, rs], axis=1)
    base_ok = float((t.base_domain == t.DomainClass).mean())
    assert base_ok == 1.0, f"baseline rescoring does not reproduce A5 classes ({base_ok})"
    t["response_ok"] = t.response_class.isin(["Core", "Edge"])

    def codes(version, dthr, bthr):
        d = dem[version]
        c = pd.Series("A", index=t.index, dtype=object)
        c[~t.response_ok] = "U"
        c[t.cap_main_share <= 0] = "X"
        c[~t.support] = "O"
        c[t.bluegreen_index > bthr] = "G"
        c[d < dthr] = "N"
        return c

    settings = list(itertools.product(["main", "nopop", "gba"], [0.70, 0.75, 0.80], [0.20, 0.25, 0.30]))
    allc = {s: codes(*s) for s in settings}
    t["code_main"] = allc[MAIN]
    t["stability"] = pd.concat([(allc[s] == "A") for s in settings], axis=1).mean(axis=1)
    # all failing conditions (main setting)
    t["fail_demand"] = dem["main"] < 0.75
    t["fail_bluegreen"] = t.bluegreen_index > 0.25
    t["fail_support"] = ~t.support
    t["fail_capacity"] = t.cap_main_share <= 0
    t["fail_response"] = (~t.response_ok) & (t.cap_main_share > 0)
    flags = ["fail_demand", "fail_bluegreen", "fail_support", "fail_capacity", "fail_response"]
    lab = {"fail_demand": "demand", "fail_bluegreen": "bluegreen", "fail_support": "support", "fail_capacity": "capacity", "fail_response": "response"}
    t["reasons"] = t[flags].apply(lambda r: "+".join(lab[f] for f in flags if r[f]) or "none (A)", axis=1)
    tab = RES / "tables"
    # C.4 tables
    rows = []
    for city, g in list(t.groupby("city_code")) + [("GBA total", t)]:
        vc = g.code_main.value_counts()
        rows.append({"city": city, "grids": len(g), **{f"n_{c}": int(vc.get(c, 0)) for c in CODES},
                     **{f"share_{c}": float(vc.get(c, 0) / len(g)) for c in CODES},
                     "n_A_cmp_model_imputed": int((g.cmp_imputed & (g.code_main == "A")).sum())})
    pd.DataFrame(rows).to_csv(tab / "S03_C_reason_codes_by_city.csv", index=False, encoding="utf-8-sig")
    mr = pd.concat([t.reasons.value_counts().rename("GBA total"), pd.crosstab(t.reasons, t.city_code)], axis=1).fillna(0).astype(int)
    mr.index.name = "failing_conditions"
    mr = mr.reset_index().sort_values("GBA total", ascending=False)
    mr["n_conditions_failed"] = mr.failing_conditions.map(lambda s: 0 if s == "none (A)" else s.count("+") + 1)
    mr.to_csv(tab / "S03_C_multi_reason.csv", index=False, encoding="utf-8-sig")
    A = t[t.code_main == "A"]
    st = []
    for city, g in list(A.groupby("city_code")) + [("GBA total", A)]:
        st.append({"level": "stability of main-setting A grids", "city": city, "n_A_main": len(g),
                   "stable_ge_0.8": int((g.stability >= 0.8).sum()), "marginal_0.2_0.8": int(((g.stability >= 0.2) & (g.stability < 0.8)).sum()),
                   "rare_lt_0.2": int((g.stability < 0.2).sum()), "median_stability": float(g.stability.median()) if len(g) else np.nan})
    cnt = pd.Series({s: int((allc[s] == "A").sum()) for s in settings})
    st.append({"level": "A count over 27 settings", "city": "GBA total", "n_A_main": int(cnt[MAIN]), "min_A": int(cnt.min()), "max_A": int(cnt.max()),
               "median_A": float(cnt.median()), "setting_min": "/".join(map(str, cnt.idxmin())), "setting_max": "/".join(map(str, cnt.idxmax()))})
    for s, v in cnt.items():
        st.append({"level": "A count by setting", "city": "GBA total", "demand_version": s[0], "demand_thr": s[1], "bluegreen_thr": s[2], "n_A": int(v)})
    pd.DataFrame(st).to_csv(tab / "S03_C_stability.csv", index=False, encoding="utf-8-sig")
    # vs S02 priority
    s02 = da.read_table("s02.priority_grid", ["grid_id", "priority_main", "demand_main", "DomainClass"], table="s02_priority").rename(
        columns={"demand_main": "s02_demand", "DomainClass": "s02_domain"})
    t = t.merge(s02, on="grid_id", validate="one_to_one")
    inA, inS = t.code_main == "A", t.priority_main
    vs = [{"comparison": "A (S03 main) and S02 D-main priority", "category": "intersection", "grids": int((inA & inS).sum())},
          {"comparison": "A (S03 main) and S02 D-main priority", "category": "A only", "grids": int((inA & ~inS).sum())},
          {"comparison": "A (S03 main) and S02 D-main priority", "category": "S02 only", "grids": int((~inA & inS).sum())}]
    a_only = t[inA & ~inS]
    why = np.select([a_only.s02_demand < 0.75, a_only.bluegreen_index > 0.25, ~a_only.support, a_only.s02_domain == "Out", a_only.cap_main_share <= 0],
                    ["S02 demand < 0.75 (CmpFreq term: S02 OOF vs S03 observed on P20)", "S02 blue-green > 0.25", "S02 support",
                     "S02 AppDomain Out (gate removed by D-27)", "S02 capacity 0"], "other")
    for k_, v in pd.Series(why).value_counts().items():
        vs.append({"comparison": "A only: first failing S02 condition", "category": k_, "grids": int(v)})
    s_only = t[~inA & inS]
    for k_, v in s_only.code_main.value_counts().items():
        name = {"N": "N demand < 0.75 (CmpFreq term: observed on P20 in S03)", "U": "U response support Out (new in S03)", "G": "G", "O": "O", "X": "X"}[k_]
        vs.append({"comparison": "S02 only: S03 reason code", "category": name, "grids": int(v)})
    pd.DataFrame(vs).to_csv(tab / "S03_C_vs_S02_priority.csv", index=False, encoding="utf-8-sig")
    # grid-level (NOT to be viewed before annotation is complete)
    keep = ["grid_id", "city_code", "code_main", "stability", "reasons"] + flags + ["cmp_imputed", "response_class", "base_domain", "bluegreen_index", "cap_main_share"]
    g = t[keep].copy()
    for s in ["main", "nopop", "gba"]:
        g[f"demand_{s}"] = dem[s].to_numpy()  # same row order (one-to-one merges keep the left order)
    g.to_parquet(RES / "data" / "S03_reason_codes_grid.parquet", index=False)
    print(pd.DataFrame(rows).iloc[-1].to_string()); print(pd.DataFrame(st).head(12).to_string()); print(pd.DataFrame(vs).to_string())
    da.log_run("S03-C", Path(__file__).name, t0, time.time(),
               f"A main {len(A)}; A over 27 settings {cnt.min()}-{cnt.max()}; baseline A5 rescoring identical; perturbed shares outside [0,1] before clip: {n_out}",
               [str(da.path_of(k)) for k in ["shared.analysis_table_r2", "registry.r1_oof_mainfold", "registry.r1_appdomain", "registry.r1_appdomain_models", "s02.priority_grid"]])


if __name__ == "__main__":
    main()
