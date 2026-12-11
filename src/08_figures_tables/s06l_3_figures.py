"""S06L D: figures F1–F6 and S-F1–S-F3.

Unified format (task book D): PDF (vector) + PNG (600 dpi); width 90 mm or 190 mm; Arial; smallest text 7 pt;
colour-blind-safe palettes (Okabe-Ito based, checked with the dataviz validator); maps with scale bar, north arrow and
EPSG:6933; one .txt per figure with sources, script and panel contents. No conclusion text inside figures.
Plots only registered outputs; no recomputation. Writes data/S06L_registry_part_figures.csv.
"""
from __future__ import annotations

import time

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from s06l_common import (CITY_EN, CITY_ORDER, DAT, FIG, PROJECT, ROOT, S02, S03, S04R, Registry, log_run, read_csv, rel)
import data_access as da  # noqa: E402

R = Registry("figures")
MM = 1 / 25.4
W1, W2 = 90 * MM, 190 * MM
mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.facecolor": "white"})
C_OUT = {"DayHeat": "#D55E00", "NightHeat": "#0072B2", "CmpFreq": "#CC79A7"}
C_P = {"P0": "#8C8C8C", "P1": "#E69F00", "P2": "#009E73", "P3": "#0072B2", "P4": "#CC79A7"}
C_CODE = {"N": "#DDDDDD", "G": "#009E73", "O": "#882255", "X": "#E69F00", "U": "#CC79A7", "A": "#0072B2"}
GRAY_LOW = "#9E9E9E"
ZH_EN = {"东莞": "Dongguan", "中山": "Zhongshan", "佛山": "Foshan", "广州": "Guangzhou", "惠州": "Huizhou", "江门": "Jiangmen",
         "深圳": "Shenzhen", "澳门": "Macao", "珠海": "Zhuhai", "肇庆": "Zhaoqing", "香港": "Hong Kong"}
LABEL_OFFSET_KM = {"澳门": (22, -22), "珠海": (-8, -4), "香港": (18, -14), "深圳": (4, 3)}  # label placement only
SCRIPT = "02_Code/S06L/s06l_3_figures.py"
GRID = ROOT / da.PATHS["shared"]["grid_gpkg"]
BOUND = PROJECT / "Submission_Package/0_Raw_Data/Boundary_Grid/gba_11city_boundary.gpkg"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name: str, sources: list, panels: list[str], extra: list[str] | None = None):
    fig.savefig(FIG / f"S06L_{name}.pdf")
    fig.savefig(FIG / f"S06L_{name}.png", dpi=600)
    plt.close(fig)
    w = fig.get_size_inches()[0] / MM
    txt = [f"图：S06L_{name}", f"宽度：{w:.0f} mm；格式：PDF（矢量）+ PNG（600 dpi）；字体 Arial，最小 7 pt", "",
           "数据来源文件："] + [f"- {rel(s)}" for s in sources] + ["", f"绘图脚本：{SCRIPT}", "", "面板内容："] + \
          [f"- {p}" for p in panels]
    if extra:
        txt += ["", "说明："] + [f"- {e}" for e in extra]
    (FIG / f"S06L_{name}.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")


def map_furniture(ax, length_km=50):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx, sy = x0 + 0.05 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    # EPSG:6933 (cylindrical equal-area, standard parallel 30°): E-W scale factor at the study-area mean latitude 22.8°N
    L = length_km * 1000 * np.cos(np.radians(22.8)) / np.cos(np.radians(30.0))
    ax.add_patch(Rectangle((sx, sy), L / 2, 0.008 * (y1 - y0), fc="black", ec="black", lw=0.4))
    ax.add_patch(Rectangle((sx + L / 2, sy), L / 2, 0.008 * (y1 - y0), fc="white", ec="black", lw=0.4))
    for xx, lab in [(sx, "0"), (sx + L, f"{length_km} km")]:
        ax.text(xx, sy + 0.02 * (y1 - y0), lab, ha="center", va="bottom", fontsize=7)
    nx, ny = x1 - 0.06 * (x1 - x0), y1 - 0.16 * (y1 - y0)
    ax.annotate("", xy=(nx, ny + 0.09 * (y1 - y0)), xytext=(nx, ny),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=8))
    ax.text(nx, ny + 0.10 * (y1 - y0), "N", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(x1 - 0.01 * (x1 - x0), y0 + 0.01 * (y1 - y0), "EPSG:6933; scale bar true at 22.8°N", ha="right", va="bottom", fontsize=7, color="#555555")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


_GEO = {}


def geo():
    if not _GEO:
        g = gpd.read_file(GRID)[["grid_id", "geometry"]]
        b = gpd.read_file(BOUND).to_crs(6933)
        _GEO["grid"], _GEO["bound"] = g, b
    return _GEO["grid"], _GEO["bound"]


# ============================================================================= F1
def f1():
    grid, bound = geo()
    fig = plt.figure(figsize=(W2, 95 * MM))
    ax = fig.add_axes([0.0, 0.02, 0.45, 0.92])
    grid.plot(ax=ax, color="#D9E6F2", lw=0)
    bound.boundary.plot(ax=ax, color="#333333", lw=0.5)
    for _, r in bound.iterrows():
        p = r.geometry.representative_point()
        dx, dy = LABEL_OFFSET_KM.get(r.city_name, (0, 0))
        ax.text(p.x + dx * 1000, p.y + dy * 1000, ZH_EN.get(r.city_name, str(r.city_name)), fontsize=7, ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
    ax.set_title("a", loc="left", fontweight="bold")
    map_furniture(ax)
    ax.legend(handles=[Patch(fc="#D9E6F2", label="1-km grid (58,202 cells)"), Patch(fc="none", ec="#333333", lw=0.5, label="City boundary")],
              loc="lower right", bbox_to_anchor=(1.0, 0.06), frameon=False)
    R.v(len(grid), "格", "F1 图例中的网格数", GRID, "gba_grid_1km 图层要素数", "F1a", "汇总")
    # panel b: schematic
    bx = fig.add_axes([0.48, 0.02, 0.51, 0.92])
    bx.set_xlim(0, 100), bx.set_ylim(0, 100), bx.axis("off")
    bx.text(0, 98, "b", fontsize=8, fontweight="bold", va="top")
    layers = [("Demand layer", "observed DayHeat, NightHeat, CmpFreq"),
              ("Feasibility layer", "capacity\n(map proxy; field verification needed)"),
              ("Response layer", "model (HGB, 28 predictors)"),
              ("Transfer layer", "offset calibration (P3)")]
    ys = [84, 63, 42, 21]
    for (t, s), y in zip(layers, ys):
        bx.add_patch(FancyBboxPatch((2, y - 7), 50, 14, boxstyle="square,pad=0", fc="white", ec="#333333", lw=0.6))
        bx.text(27, y + 2.2, t, ha="center", va="center", fontsize=7.5, fontweight="bold")
        bx.text(27, y - 3.2, s, ha="center", va="center", fontsize=7, linespacing=1.0)
    for y in ys[:-1]:
        bx.add_patch(FancyArrowPatch((27, y - 7), (27, y - 14), arrowstyle="-|>", mutation_scale=7, lw=0.6, color="#333333"))
    codes = [("N", "demand < threshold"), ("G", "blue-green index\n> threshold"), ("O", "observation\nsupport missing"),
             ("X", "capacity = 0"), ("U", "response support\nOut"), ("A", "all conditions met")]
    yy = np.linspace(88, 12, len(codes))
    bx.text(80, 96, "Reason-code order", ha="center", fontsize=7.5, fontweight="bold")
    for (c, s), y in zip(codes, yy):
        bx.add_patch(FancyBboxPatch((60, y - 5), 40, 10, boxstyle="square,pad=0", fc="white", ec=C_CODE[c] if c != "N" else "#777777", lw=0.9))
        bx.text(63, y, c, ha="left", va="center", fontsize=8, fontweight="bold")
        bx.text(68, y, s, ha="left", va="center", fontsize=7, linespacing=1.0)
    for y0, y1 in zip(yy[:-1], yy[1:]):
        bx.add_patch(FancyArrowPatch((80, y0 - 5), (80, y1 + 5), arrowstyle="-|>", mutation_scale=6, lw=0.6, color="#333333"))
    save(fig, "F1_study_area_framework", [GRID, BOUND, ROOT / "02_Code/S03_transfer_screening/s03_c_reason_codes.py"],
         ["a：大湾区 11 城边界（GRID-BOUNDARY，重投影到 EPSG:6933）与 1 km 网格范围（GRID-1KM，58,202 格）；带比例尺与指北针。",
          "b：四层结构示意：需求层（观测）→ 可行性层（容量，标注“地图代理，需现场核实”）→ 响应层（模型）→ 迁移层（偏移校准）；右侧为理由代码判定顺序 N → G → O → X → U → A（按 s03_c_reason_codes.py 的赋值优先级：先判需求，再蓝绿、观测支持、容量、响应支持，全部满足为 A）。"],
         ["城市边界文件 Submission_Package/0_Raw_Data/Boundary_Grid/gba_11city_boundary.gpkg 登记于 ASSET_REGISTRY（GRID-BOUNDARY，CONDITIONAL），不在 S01–S04R 的 MANIFEST 中。",
          "比例尺为 22.8°N 处的东西向实际距离（EPSG:6933 标准纬线 30°，按 cos22.8°/cos30° 换算到投影坐标）。",
          "U 只在容量 > 0 时判断（S03 C）。"])


# ============================================================================= F2
def f2():
    base = PROJECT / "Submission_Package/6_Orginazed_and_Optimized_Results/Manual_Optimized"
    fin = base / "Figures_Data/Figure_02_spatiotemporal_patterns/Figure_041_BE01_SurfaceTrend_Data.xlsx"
    fq2 = PROJECT / "Submission_Package/3_Anaylysis_Results/compfreq_final_rescue_redefinition/03_temporal_city_year_compfreq.parquet"
    df = pd.read_excel(fin).rename(columns={"year": "Year", "day_hot_frequency": "DayHot", "night_hot_frequency": "NightHot",
                                            "compound_hot_frequency": "CompFreq", "DayHotFr": "DayHot", "Compound": "CompFreq"})
    q2 = pd.read_parquet(fq2)
    q2 = q2.loc[q2.specification.eq("Q2"), ["city_code", "year", "compound_frequency"]].rename(columns={"year": "Year", "compound_frequency": "CompFreq_final"})
    assert len(q2) == 132
    df = df.drop(columns=["CompFreq"], errors="ignore").merge(q2, on=["city_code", "Year"], how="left", validate="one_to_one")
    assert df.CompFreq_final.notna().all()
    df = df.rename(columns={"CompFreq_final": "CompFreq"})
    for c in ["DayHot", "NightHot", "CompFreq"]:
        df[c] = df[c] * 100
    fig, axes = plt.subplots(1, 3, figsize=(W2, 62 * MM))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.88, wspace=0.32)
    cols = {"DayHot": C_OUT["DayHeat"], "NightHot": C_OUT["NightHeat"], "CompFreq": C_OUT["CmpFreq"]}
    titles = {"DayHot": "a  DayHot", "NightHot": "b  NightHot", "CompFreq": "c  Compound hot-event frequency"}
    for ax, m in zip(axes, ["DayHot", "NightHot", "CompFreq"]):
        g = df.groupby("Year")[m]
        s = pd.DataFrame({"Min": g.min(), "Q25": g.quantile(.25), "Median": g.median(), "Mean": g.mean(), "Q75": g.quantile(.75), "Max": g.max()})
        center = "Mean" if m == "CompFreq" else "Median"
        src = fq2 if m == "CompFreq" else fin
        for y, r in s.iterrows():
            for k in ["Min", "Q25", center, "Q75", "Max"]:
                R.v(r[k], "%", f"F2 {m} {y} 年 11 城 {k}（原稿口径，未重算）", src, f"{m}，Year = {y}，11 城的 {k}", "F2", "汇总")
        ax.vlines(s.index, s.Min, s.Max, color="#C9CDD2", lw=0.9)
        ax.vlines(s.index, s.Q25, s.Q75, color=cols[m], lw=3.5, alpha=0.4)
        ax.plot(s.index, s[center], color=cols[m], lw=1.2, marker="o", ms=3, mec="white", mew=0.5)
        ax.set_title(titles[m], loc="left", fontweight="bold")
        ax.set_xticks([2013, 2015, 2017, 2019, 2021, 2023])
        ax.set_xlabel("Year")
        tidy(ax)
    axes[0].set_ylabel("Hot-event frequency (%)")
    axes[2].set_ylabel("Clear-sky compound frequency (%)")
    save(fig, "F2_annual_trend_reexport", [fin, fq2],
         ["a：DayHot 年度 11 城分布：灰线为最小–最大，色带为四分位距，折线为城市中位数。",
          "b：NightHot，同上。", "c：复合热事件频率（Q2，城市-年），折线为城市均值，其余同上。"],
         ["只按统一格式重新导出原稿图 1（Figure_01_SurfaceTrend），数据与原图脚本（Manual_Optimized/Codes/Fig01_SurfaceTrend.py）相同，未重算任何指标；原图标注峰值年份的文字已去掉（不在图中写文字结论）。",
          "口径区别：DayHot、NightHot 是固定 5–9 月分母的热事件频率（白天/夜间 LST 超过城市 × 日序阈值的日数占全季日数），不是正文的 Q2 DayHeat、NightHeat（2018–2022 年地表热异常，°C）；也未做 Q2 原生 QA 位筛选。",
          "c 的复合频率来自 compfreq_final_rescue_redefinition 的 Q2 城市-年表，是城市尺度的逐年值，分母为晴空配对日；正文 CmpFreq 为 2018–2022 年网格尺度的 Q2-P20 合并值。",
          "两份数据文件都不在 S01–S04R 的 MANIFEST 中（原稿冻结结果，只读）。"])


# ============================================================================= F3
def f3():
    grid, bound = geo()
    t = da.load_analysis_table(["grid_id", "dayheat_q2_c", "nightheat_q2_c", "cmpfreq_q2_frac", "day_support_flag",
                                "night_support_flag", "p20_flag"])
    g = grid.merge(t, on="grid_id", validate="one_to_one")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 78 * MM))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.15, top=0.93, wspace=0.03)
    spec = [("dayheat_q2_c", "day_support_flag", "a  DayHeat (°C)", "RdBu_r", True, 1),
            ("nightheat_q2_c", "night_support_flag", "b  NightHeat (°C)", "RdBu_r", True, 1),
            ("cmpfreq_q2_frac", "p20_flag", "c  CmpFreq (%)", "Purples", False, 100)]
    at = ROOT / da.PATHS["shared"]["analysis_table_r2"]
    for ax, (col, flag, title, cmap, div, mult) in zip(axes, spec):
        v = g[col] * mult
        lo, hi = np.nanpercentile(v, 2), np.nanpercentile(v, 98)
        if div:
            m = max(abs(lo), abs(hi))
            norm = mpl.colors.TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m)
        else:
            norm = mpl.colors.Normalize(vmin=0, vmax=hi)
        ok = g[flag].astype(bool) & v.notna()
        g[~ok].plot(ax=ax, color=GRAY_LOW, lw=0)
        g[ok].assign(val=v[ok]).plot(ax=ax, column="val", cmap=cmap, norm=norm, lw=0)
        bound.boundary.plot(ax=ax, color="#333333", lw=0.3)
        ax.set_title(title, loc="left", fontweight="bold")
        map_furniture(ax)
        cax = ax.inset_axes([0.15, -0.09, 0.7, 0.035])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend="both")
        cb.ax.tick_params(labelsize=7, width=0.5, length=2)
        cb.outline.set_linewidth(0.4)
        R.v(int((~ok).sum()), "格", f"F3 {col} 低支持（灰色）网格数", at, f"{flag} 为假或 {col} 缺失的行数", "F3", "汇总")
    fig.legend(handles=[Patch(fc=GRAY_LOW, label="Low support (DayHeat/NightHeat < 20 valid days; CmpFreq < 20 valid pairs)")],
               loc="upper center", bbox_to_anchor=(0.5, 0.06), frameon=False)
    save(fig, "F3_demand_maps", [at, GRID, BOUND],
         ["a：Q2 DayHeat（dayheat_q2_c，°C），发散色标以 0 为中点。", "b：Q2 NightHeat（nightheat_q2_c，°C），同上。",
          "c：Q2-P20 CmpFreq（cmpfreq_q2_frac × 100，%），单色顺序色标。", "三幅图中低支持网格（有效日 < 20 或有效配对 < 20）为灰色。"],
         ["色标范围取各变量第 2 与第 98 百分位（发散色标取两者绝对值的较大者对称），超出部分归入两端（extend）。",
          "读数经 data_access.load_analysis_table（analysis_table_r2）。"])


# ============================================================================= F4
def f4():
    f = ROOT / "03_Results/S06L_final_assets/tables/S06L_T2_validation_ladder.csv"
    fb = DAT / "S06L_landsat_grid_anomaly.csv"
    t = read_csv(f)
    fig = plt.figure(figsize=(W2, 68 * MM))
    ax = fig.add_axes([0.065, 0.17, 0.43, 0.68])
    tiers = ["Random 5-fold", "10 km block 5-fold", "20 km block 5-fold", "Leave-one-city-out"]
    lab = ["Random", "10-km block", "20-km block", "LOCO"]
    w = 0.26
    for i, o in enumerate(["DayHeat", "NightHeat", "CmpFreq"]):
        d = t[t.Outcome == o].set_index("Validation").loc[tiers]
        x = np.arange(4) + (i - 1) * w
        ax.bar(x, d.R2, width=w - 0.03, color=C_OUT[o], label=o)
        for v, tier in zip(d.R2, tiers):
            R.v(v, "R²", f"F4a {o} {tier} R²", f, f"Outcome = {o}, Validation = {tier} / R2", "F4a")
    ax.set_xticks(range(4), lab)
    ax.set_ylabel("R²")
    ax.set_ylim(0, 1)
    ax.set_title("a", loc="left", fontweight="bold", x=-0.1)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=1)
    tidy(ax)
    g = read_csv(fb)
    bx = fig.add_axes([0.6, 0.17, 0.3, 0.68])
    lim = np.nanpercentile(np.r_[g.dayheat_q2_c, g.landsat_anom_mean], [0.1, 99.9])
    hb = bx.hexbin(g.dayheat_q2_c, g.landsat_anom_mean, gridsize=60, bins="log", mincnt=1, cmap="Blues",
                   extent=(lim[0], lim[1], lim[0], lim[1]), linewidths=0)
    bx.plot(lim, lim, color="#555555", lw=0.6, ls="--")
    bx.set_xlim(lim), bx.set_ylim(lim), bx.set_aspect("equal")
    bx.set_xlabel("MODIS DayHeat, Q2 (°C)")
    bx.set_ylabel("Landsat mean anomaly (°C)")
    bx.set_title("b", loc="left", fontweight="bold", x=-0.25)
    bx.spines[["top", "right"]].set_visible(False)
    cax = fig.add_axes([0.915, 0.17, 0.012, 0.68])
    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("Grid cells (log scale)")
    cb.outline.set_linewidth(0.4)
    cb.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    inside = g.dayheat_q2_c.between(*lim) & g.landsat_anom_mean.between(*lim)
    R.v(int((~inside).sum()), "格", "F4b 坐标范围外未显示的网格数", fb, "两变量合并第 0.1–99.9 百分位以外", "F4b", "汇总")
    R.v(len(g), "格", "F4b hexbin 网格数", fb, "行数", "F4b", "汇总")
    R.v(float(g.landsat_anom_mean.corr(g.dayheat_q2_c)), "—", "F4b 横截面 Pearson r（与 S02_G_cross_section_agreement GBA total 一致）", fb,
        "landsat_anom_mean vs dayheat_q2_c", "F4b", "汇总")
    save(fig, "F4_validation", [f, fb, S02 / "data/S02_landsat_1km.parquet", S02 / "tables/S02_G_cross_section_agreement.csv"],
         ["a：验证阶梯，三个结果变量在随机、10 km、20 km、LOCO 四档下的 R²（HGB，28 变量；数据同 T2）。",
          f"b：横截面 hexbin，x = dayheat_q2_c（MODIS Q2），y = 逐格 Landsat 平均异常值（2018–2022 年 5–9 月 72 景），"
          f"n = {len(g):,} 格；颜色为每个六边形内网格数（对数）；虚线为 1:1 参考线；坐标范围取两变量合并的第 0.1–99.9 百分位，范围外 {int((~inside).sum()):,} 格未显示。"],
         ["T2 中 DayHeat、NightHeat 来自 S02 B1，CmpFreq 来自 Step1 A2。",
          "b 的逐格异常值由 02_Code/S06L/s06l_5_landsat_grid_anomaly.py 按 S02-G 定义计算（作者 2026-12-08 授权）；"
          "其 n 与 Pearson r 已逐城复现 S02_G_cross_section_agreement.csv（GBA total r = 0.889）。只比较异常值，不比较绝对温度（D-21）。"])


# ============================================================================= F5
def f5():
    f = S03 / "tables/S03_A_protocol_by_city.csv"
    a = read_csv(f).query("k == 5 and City != 'macau'")
    cities = [c for c in CITY_ORDER if c != "macau"]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 115 * MM), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.1, top=0.9, wspace=0.12, hspace=0.32)
    y = np.arange(len(cities))[::-1]
    for j, o in enumerate(["DayHeat", "NightHeat", "CmpFreq"]):
        prots = ["P0", "P3"] if o != "CmpFreq" else ["P0", "P1", "P2", "P3", "P4"]
        off = np.linspace(-0.28, 0.28, len(prots)) if len(prots) > 2 else np.array([-0.12, 0.12])
        for i, (met, xl) in enumerate([("R2_mean", "R²"), ("Bias_mean", "Bias (predicted − observed, " + ("pp" if o == "CmpFreq" else "°C") + ")")]):
            ax = axes[i, j]
            for p, dy in zip(prots, off):
                d = a[(a.Outcome == o) & (a.Protocol == p)].set_index("City").loc[cities]
                ax.scatter(d[met], y + dy, s=12, color=C_P[p], label=p, zorder=3, edgecolor="white", linewidth=0.3)
                for c, v in zip(cities, d[met]):
                    R.v(v, "R²" if met == "R2_mean" else ("pp" if o == "CmpFreq" else "°C"), f"F5 {o} {p} {CITY_EN[c]} {xl}（k = 5%）",
                        f, f"Outcome = {o}, Protocol = {p}, k = 5, City = {c} / {met}", "F5")
            if met == "Bias_mean":
                ax.axvline(0, color="#777777", lw=0.5)
            ax.set_xlabel(xl)
            ax.grid(axis="x", color="#E6E6E6", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{'abcdef'[i * 3 + j]}  {o}", loc="left", fontweight="bold")
            if j == 0:
                ax.set_yticks(y, [CITY_EN[c] for c in cities])
    fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=4, color=C_P[p], label=p) for p in C_P], loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, handletextpad=0.2)
    save(fig, "F5_transfer_by_city", [f],
         ["a、d：DayHeat 逐城 R² 与偏差，P0（不校准）与 P3（收缩偏移校正）对比，k = 5%，5 次重复均值。",
          "b、e：NightHeat，同上。", "c、f：CmpFreq 逐城 R² 与偏差，五种协议 P0–P4 全部显示。"],
         ["澳门块数不足，不适用，未显示（LOCO 值见 T3、S-T2）。偏差 = 预测 − 观测。"])


# ============================================================================= F6
def f6():
    grid, bound = geo()
    fr = S03 / "data/S03_reason_codes_grid.parquet"
    rc = pd.read_parquet(fr, columns=["grid_id", "code_main"])
    g = grid.merge(rc, on="grid_id", validate="one_to_one")
    fig = plt.figure(figsize=(W2, 85 * MM))
    ax = fig.add_axes([0.0, 0.04, 0.5, 0.9])
    for c in ["N", "G", "O", "X", "U", "A"]:
        sub = g[g.code_main == c]
        if len(sub):
            sub.plot(ax=ax, color=C_CODE[c], lw=0)
    bound.boundary.plot(ax=ax, color="#333333", lw=0.3)
    names = {"N": "N  demand not high", "G": "G  already green", "O": "O  observation needed", "X": "X  no ground opportunity",
             "U": "U  response uncertain", "A": "A  actionable"}
    ax.legend(handles=[Patch(fc=C_CODE[c], label=names[c]) for c in names], loc="center left", frameon=False, bbox_to_anchor=(0.98, 0.55))
    ax.set_title("a", loc="left", fontweight="bold")
    map_furniture(ax)
    for c in names:
        R.v(int((g.code_main == c).sum()), "格", f"F6a 理由代码 {c} 网格数", fr, f"code_main = {c} 的行数", "F6a", "汇总")
    bx = fig.add_axes([0.78, 0.2, 0.21, 0.7])
    fw = S03 / "tables/S03_D_workflow_comparison.csv"
    w = read_csv(fw)
    wf = [("W1 hotspots", "W1"), ("W2 demand-supply mismatch", "W2"), ("W3 demand-feasibility composite", "W3"), ("W4 reason codes (A)", "W4")]
    for i, (k, lab) in enumerate(wf):
        s0 = w[(w.section == "selected-set profile") & (w.workflow == k) & (w.key == "share cap_main_share = 0")].value.iloc[0]
        R.v(s0, "比例", f"F6b {lab} 选中网格容量为 0 的比例", fw, f"workflow = {k}, key = share cap_main_share = 0", "F6b")
        bx.bar(i, s0 * 100, color="#E69F00", width=0.6, label="Capacity = 0" if i == 0 else None)
        bx.bar(i, (1 - s0) * 100, bottom=s0 * 100, color="#0072B2", width=0.6, label="Capacity > 0" if i == 0 else None,
               edgecolor="white", linewidth=0.8)
    bx.set_xticks(range(4), [x[1] for x in wf])
    bx.set_ylabel("Share of selected grids (%)")
    bx.set_ylim(0, 100)
    bx.set_title("b", loc="left", fontweight="bold")
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=2, handlelength=1, columnspacing=0.8)
    tidy(bx)
    save(fig, "F6_screening", [fr, fw, GRID, BOUND],
         ["a：主设定（D-main / 0.75 / 0.25）理由代码地图，N/G/O/X/U/A 六类。",
          "b：W1–W4 四种流程各选 1,153 格中容量主口径为 0 与大于 0 的构成（大于 0 的比例 = 1 − 为 0 的比例）。"],
         ["颜色：Okabe-Ito 色系，N 为浅灰；O、U 网格很少（22、64 格），各类网格数见 T4。", "S03 盲审纪律下的“判读完成前不得查看网格级结果”已随 D-44/D-45 结束。"])


# ============================================================================= S-F1
def sf1():
    f = S03 / "tables/S03_E_ipw_truncation.csv"
    e = read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 70 * MM), gridspec_kw={"width_ratios": [2, 1]})
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.86, wspace=0.3)
    ax = axes[0]
    order = CITY_ORDER + ["GBA total"]
    x = np.arange(len(order))
    tp_c = {95.0: "#E69F00", 99.0: "#0072B2", 99.5: "#009E73"}
    base = e[e.truncation_percentile == 99.0].set_index("city_code").loc[order]
    ax.scatter(x, base.mean_original_pct, marker="s", s=14, color="#8C8C8C", label="Unweighted", zorder=3)
    for c, v in zip(order, base.mean_original_pct):
        R.v(v, "%", f"S-F1 {CITY_EN[c]} CmpFreq 原版均值", f, f"truncation_percentile = 99, city_code = {c} / mean_original_pct", "S-F1a")
    for k, (tp, col) in enumerate(tp_c.items()):
        d = e[e.truncation_percentile == tp].set_index("city_code").loc[order]
        ax.scatter(x + (k - 1) * 0.18, d.mean_ipw_pct, s=12, color=col, label=f"IPW, {tp:g}% truncation", zorder=3)
        for c, v in zip(order, d.mean_ipw_pct):
            R.v(v, "%", f"S-F1 {CITY_EN[c]} CmpFreq IPW 均值（{tp:g}%）", f, f"truncation_percentile = {tp}, city_code = {c} / mean_ipw_pct", "S-F1a")
    ax.set_xticks(x, [CITY_EN[c] for c in order], rotation=45, ha="right")
    ax.set_ylabel("Mean CmpFreq (%)")
    ax.set_title("a", loc="left", fontweight="bold", x=-0.06)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.2, columnspacing=0.8)
    tidy(ax)
    bx = axes[1]
    g = e[e.city_code == "GBA total"].sort_values("truncation_percentile")
    lab = [f"{v:g}%" for v in g.truncation_percentile]
    bx.plot(lab, g.spearman_vs_original, marker="o", ms=4, color="#0072B2", lw=1, label="Rank ρ vs unweighted")
    bx.plot(lab, g.top10_jaccard_vs_original, marker="s", ms=4, color="#D55E00", lw=1, label="Top-10% Jaccard vs unweighted")
    bx.plot(lab, g.HGB20km_R2, marker="^", ms=4, color="#009E73", lw=1, label="20-km block HGB R²")
    for _, r in g.iterrows():
        for c, u in [("spearman_vs_original", "ρ"), ("top10_jaccard_vs_original", "Jaccard"), ("HGB20km_R2", "R²")]:
            R.v(r[c], u, f"S-F1b 全区 {c}（{r.truncation_percentile:g}%）", f, f"truncation_percentile = {r.truncation_percentile}, city_code = GBA total / {c}", "S-F1b")
    bx.set_ylim(0.5, 1.02)
    bx.set_xlabel("Weight truncation percentile")
    bx.set_title("b", loc="left", fontweight="bold")
    bx.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.45))
    tidy(bx)
    save(fig, "SF1_clearsky_ipw_truncation", [f],
         ["a：各城市与全区的 CmpFreq 均值：未加权（灰方块）与 IPW 在 95%、99%、99.5% 截断下的值。",
          "b：全区 IPW 版与未加权版的逐格 Spearman ρ、前 10% Jaccard，以及 IPW 版 20 km 块 HGB R²，按截断点。"],
         ["99% 为基准，95% 与 99.5% 为敏感性（D-33）。"])


# ============================================================================= S-F2
def sf2():
    f = S03 / "tables/S03_B_conformal_coverage.csv"
    b = read_csv(f).query("Method == 'absolute'")
    cities = [c for c in CITY_ORDER if c != "macau"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 72 * MM), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.14, top=0.88, wspace=0.1)
    y = np.arange(len(cities))[::-1]
    kc = {5: "#0072B2", 10: "#E69F00", 20: "#009E73"}
    for ax, o, t in zip(axes, ["DayHeat", "NightHeat", "CmpFreq"], "abc"):
        for j, (k, col) in enumerate(kc.items()):
            d = b[(b.Outcome == o) & (b.k == k)].set_index("City")
            dc = d.loc[cities]
            ax.scatter(dc.coverage_mean * 100, y + (j - 1) * 0.2, s=10, color=col, label=f"k = {k}%", zorder=3)
            for c, v in zip(cities, dc.coverage_mean):
                R.v(v, "比例", f"S-F2 {o} {CITY_EN[c]} 覆盖率（k = {k}%）", f, f"Outcome = {o}, Method = absolute, k = {k}, City = {c} / coverage_mean", "S-F2")
            pooled = d.loc["ALL (pooled)", "coverage_mean"]
            R.v(pooled, "比例", f"S-F2 {o} 合并覆盖率（k = {k}%）", f, f"Outcome = {o}, Method = absolute, k = {k}, City = ALL (pooled) / coverage_mean", "S-F2")
        ax.axvline(90, color="#555555", lw=0.6, ls="--")
        ax.set_title(f"{t}  {o}", loc="left", fontweight="bold")
        ax.set_xlabel("Coverage of 90% interval (%)")
        ax.grid(axis="x", color="#E6E6E6", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, [CITY_EN[c] for c in cities])
    axes[0].legend(frameon=False, loc="lower left")
    save(fig, "SF2_interval_coverage_by_city", [f],
         ["a–c：DayHeat、NightHeat、CmpFreq 的 90% 预测区间（绝对半宽版）逐城覆盖率，k = 5%、10%、20%；虚线为名义值 90%。"],
         ["协议：DayHeat、NightHeat 为 P3，CmpFreq 为 P4。澳门块数不足，不适用。合并覆盖率见 S-T3。"])


# ============================================================================= S-F3
def sf3():
    f = S04R / "tables/S04R_brief_grade_distribution.csv"
    d = read_csv(f)
    fig, axes = plt.subplots(1, 4, figsize=(W2, 72 * MM), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.25, top=0.8, wspace=0.12)
    gc = ["#F2F0F7", "#CBC9E2", "#9E9AC8", "#756BB1", "#54278F"]
    cls = {"class_V": "V  idle land", "class_C": "C  construction clearing", "class_N": "N  natural bare", "class_S": "S  hard open"}
    for ax, (c, lab) in zip(axes, cls.items()):
        bottom = np.zeros(2)
        for gi in range(5):
            vals = np.array([d[(d.rater == r) & (d.Class == c)][str(gi)].iloc[0] for r in ["M1", "M2"]], dtype=float)
            for r, v in zip(["M1", "M2"], vals):
                R.v(int(v), "格", f"S-F3 {r} {c} 等级 {gi} 格数（顺序违规计算，只作描述，D-45③）", f, f"rater = {r}, Class = {c} / {gi}", "S-F3")
            ax.bar([0, 1], vals, bottom=bottom, color=gc[gi], width=0.6, edgecolor="white", linewidth=0.6, label=f"Grade {gi}")
            bottom += vals
        ax.set_xticks([0, 1], ["Rater M1", "Rater M2"])
        ax.set_title(lab, loc="left", fontweight="bold", fontsize=7.5)
        tidy(ax)
    axes[0].set_ylabel("Formal sample cells (n = 393)")
    axes[0].legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.suptitle("Exploratory annotation: did not pass the pre-registered quality criteria; descriptive only",
                 x=0.01, ha="left", fontsize=7.5)
    save(fig, "SF3_annotation_grade_distribution", [f],
         ["四个面板：V（闲置未利用地）、C（施工清场地）、N（自然裸露地面）、S（硬化开放地面）在正式样本 393 格中的等级 0–4 分布，两位判读员分开显示。"],
         ["图题：未通过预设质量标准，只作描述（D-45）。", "源表在 S04R_MANIFEST 中标注为“顺序违规计算，只作描述（D-45③）：各类等级分布”；本图没有对判读数据做任何新计算。"])


def main() -> None:
    t0 = time.time()
    for fn in (f1, f2, f3, f4, f5, f6, sf1, sf2, sf3):
        fn()
        print("done", fn.__name__)
    p = R.save()
    log_run("S06L-D figures", "s06l_3_figures.py", t0, f"{len(R.rows)} registry records -> {p.name}")


if __name__ == "__main__":
    main()
