"""A1: 10 km / 20 km block folds, fold diagnostics, Moran's I correlogram, main-fold rule.

Correlogram: random 5-fold OOF residuals of the 28-predictor model with the manuscript algorithms
(Day HGB, Night RF, CmpFreq HGB) -- 补充答复 ②. Moran's I per 2 km distance band (0-50 km), binary weights
within each band, computed exactly on the 1 km lattice via FFT autocorrelation.
r = upper edge of the first band whose I < 0.05. Main fold: max r over outcomes -> <=10 km: 10 km, else 20 km
(补充答复 ①; >20 km still 20 km, actual r reported).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from r1_common import *

BAND_KM = 2.0
MAX_KM = 50.0
THRESH = 0.05


def lattice(data: pd.DataFrame):
    ix = ((data["x_6933"] - data["x_6933"].min()) / 1000).round().astype(int).to_numpy()
    iy = ((data["y_6933"] - data["y_6933"].min()) / 1000).round().astype(int).to_numpy()
    return ix, iy, ix.max() + 1, iy.max() + 1


def morans_correlogram(data: pd.DataFrame, resid: pd.Series) -> pd.DataFrame:
    ix, iy, W, H = lattice(data)
    ok = resid.notna().to_numpy()
    z = resid.to_numpy(float)
    z = z - np.nanmean(z[ok])
    Z = np.zeros((W, H)); M = np.zeros((W, H))
    Z[ix[ok], iy[ok]] = z[ok]; M[ix[ok], iy[ok]] = 1.0
    shape = (2 * W, 2 * H)
    FZ = np.fft.rfft2(Z, shape); FM = np.fft.rfft2(M, shape)
    S = np.fft.irfft2(FZ * np.conj(FZ), shape)
    C = np.fft.irfft2(FM * np.conj(FM), shape)
    dx = np.fft.fftfreq(shape[0], 1 / shape[0])[:, None]
    dy = np.fft.fftfreq(shape[1], 1 / shape[1])[None, :]
    dist = np.sqrt(dx ** 2 + dy ** 2)
    n = ok.sum(); denom = float(np.sum(z[ok] ** 2))
    rows = []
    edges = np.arange(0, MAX_KM + BAND_KM, BAND_KM)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (dist > lo + 1e-9) & (dist <= hi + 1e-9)
        w = float(np.round(C[mask].sum()))
        s = float(S[mask].sum())
        rows.append({"band_low_km": lo, "band_high_km": hi, "pairs": w, "MoransI": (n / w) * s / denom if w > 0 else np.nan})
    return pd.DataFrame(rows)


def neighbour_same_fold(data: pd.DataFrame, fold: pd.Series) -> dict:
    ix, iy, W, H = lattice(data)
    F = np.full((W, H), -1); F[ix, iy] = fold.to_numpy()
    pairs = same = 0
    for a, b in [(F[1:, :], F[:-1, :]), (F[:, 1:], F[:, :-1])]:
        m = (a >= 0) & (b >= 0)
        pairs += int(m.sum()); same += int((a[m] == b[m]).sum())
    return {"rook_pairs": pairs, "same_fold_share": same / pairs}


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    data = load_frame()
    f28 = features28(data)

    # ---- folds
    summary_rows, city_rows, diag = [], [], {}
    for km in [10, 20]:
        gb = pd.DataFrame({"grid_id": data.grid_id, "city_code": data.city_code, "block_id": block_ids(data, km)})
        gb["fold"], owner = assign_block_folds(gb, 5, SEED + km)
        out = gb.rename(columns={"city_code": "city"})[["grid_id", "city", "block_id", "fold"]]
        out.to_parquet(OUT / f"folds_block{km}km.parquet", index=False)
        nb = neighbour_same_fold(data, gb["fold"])
        nblocks_city = owner.value_counts().reindex(sorted(data.city_code.unique())).fillna(0).astype(int)
        diag[f"{km}km"] = {**nb, "n_blocks": int(owner.size), "blocks_per_owner_city": nblocks_city.to_dict(),
                           "cities_with_lt5_blocks": [c for c, v in nblocks_city.items() if v < 5],
                           "cities_missing_from_some_fold": sorted(set(c for c in data.city_code.unique()
                                                                     if gb.loc[gb.city_code == c, "fold"].nunique() < 5))}
        for f, g in gb.groupby("fold"):
            summary_rows.append({"block_km": km, "fold": int(f), "grids": len(g), "blocks": g.block_id.nunique(),
                                 "cities_present": g.city_code.nunique()})
        ct = pd.crosstab(gb.city_code, gb.fold, normalize="index")
        for city, r in ct.iterrows():
            city_rows.append({"block_km": km, "city": city, **{f"fold{int(k)}_share": float(v) for k, v in r.items()},
                              "grids": int((gb.city_code == city).sum()), "owned_blocks": int(nblocks_city.get(city, 0))})
    save(pd.DataFrame(summary_rows), "A1_fold_sizes")
    save(pd.DataFrame(city_rows).fillna(0.0), "A1_city_fold_shares")

    # ---- correlogram from random-fold 28-predictor OOF residuals
    corr_rows, r_by_outcome = [], {}
    for outcome in OUTCOMES:
        algo = MANUSCRIPT_ALGORITHM[outcome]
        oof = cv_oof(data, outcome, f28, algo, "random", None, "ladder_random_28")
        resid = data[["grid_id"]].merge(oof.assign(res=oof.y - oof.pred)[["grid_id", "res"]], on="grid_id", how="left")["res"]
        cg = morans_correlogram(data, resid)
        cg.insert(0, "outcome", outcome); cg.insert(1, "algorithm", ALGO_SHORT[algo])
        corr_rows.append(cg)
        below = cg[cg.MoransI < THRESH]
        r_by_outcome[outcome] = float(below.band_high_km.iloc[0]) if len(below) else float("inf")
        print(f"{outcome}: r = {r_by_outcome[outcome]} km", flush=True)
    cg_all = pd.concat(corr_rows, ignore_index=True)
    save(cg_all, "A1_morans_correlogram")
    r_max = max(r_by_outcome.values())
    main_km = 10 if r_max <= 10 else 20
    selection = {"r_km_by_outcome": r_by_outcome, "r_max_km": r_max, "main_fold_km": main_km,
                 "rule": "r = upper edge of first 2-km band with Moran's I < 0.05; max over outcomes; <=10 -> 10 km else 20 km (>20 km still 20 km)",
                 "r_exceeds_20km": bool(r_max > 20), "fold_diagnostics": diag}
    write_json(selection, OUT / "A1_main_fold_selection.json")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for outcome, g in cg_all.groupby("outcome"):
        ax.plot((g.band_low_km + g.band_high_km) / 2, g.MoransI, marker="o", ms=3, label=f"{outcome} (r={r_by_outcome[outcome]:g} km)")
    ax.axhline(THRESH, color="grey", ls="--", lw=0.8); ax.axvline(10, color="grey", ls=":", lw=0.8); ax.axvline(20, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Distance band midpoint (km)"); ax.set_ylabel("Moran's I of OOF residuals"); ax.legend(frameon=False)
    ax.set_title("Random 5-fold, 28 predictors")
    fig.tight_layout(); fig.savefig(FIG / "A1_morans_correlogram.png", dpi=200); plt.close(fig)
    print(json.dumps(selection, indent=1, default=str))
    log_run("a1_block_folds.py", t0, time.time(), f"main fold = {main_km} km; r = {r_by_outcome}")


if __name__ == "__main__":
    main()
