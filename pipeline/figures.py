"""第3段階の静的な図を figures/ に出力する。

1. scatter.png  単純平均距離（言語の数で数える）× 話者数重み付き平均距離（人の数で数える）
2. reach.png    その言語から距離 r 以内にいる人が人類（話者数の分かっている人）の何%か
3. radial_<code>.png  中心言語からの距離を半径にした放射図（角度は語族でまとめる）
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PROCESSED, ROOT

FIG = ROOT / "figures"
INTERIM = ROOT / "data" / "interim"

plt.rcParams["font.family"] = ["Hiragino Sans", "Noto Sans CJK JP", "IPAGothic", "WenQuanYi Zen Hei", "sans-serif"]
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#b3b3b3"
# 系列色（固定順。参照パレットの1〜5番）
SERIES = {
    "nucl1643": "#257de0",  # 日本語
    "stan1293": "#f47230",  # 英語
    "mand1415": "#00b894",  # 北京官話
    "kore1280": "#f2a600",  # 韓国語
    "stan1288": "#ee7fac",  # スペイン語
}
VIEW_JA = {"lexical": "語彙距離（ASJP）", "grammar": "文法距離（Grambank）"}
LABEL_LEX = ["nucl1643", "stan1293", "stan1288", "hind1269", "beng1280", "russ1263", "indo1316", "basq1248"]
LABEL = ["nucl1643", "stan1293", "mand1415", "kore1280", "stan1288", "hind1269", "stan1318", "basq1248",
         "nucl1301", "beng1280", "russ1263", "indo1316", "viet1252", "ainu1240", "swah1253", "halh1238"]


# Wikidataの日本語ラベルのうち、図では一般的な呼び名にしたいもの
JA_OVERRIDE = {
    "mand1415": "中国語（北京官話）", "kore1280": "韓国語", "ainu1240": "アイヌ語", "stan1318": "標準アラビア語",
    "swah1253": "スワヒリ語", "halh1238": "モンゴル語", "west2369": "ペルシア語", "yuec1235": "広東語",
}


def ja(code: str, m: pd.DataFrame) -> str:
    if code in JA_OVERRIDE:
        return JA_OVERRIDE[code]
    r = m.loc[code]
    return r["name_ja"] if isinstance(r["name_ja"], str) else r["name"]


def bubble(s):
    return 6 + 900 * np.sqrt(np.nan_to_num(s) / 9.2e8)


def scatter(m: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    main = m[m["is_main"]]
    names = m.set_index("glottocode")
    for ax, view in zip(axes, ("lexical", "grammar")):
        x, y = f"{view}_simple_mean", f"{view}_weighted_mean_l1"
        bg = m[~m["is_main"]]
        ax.scatter(bg[x], bg[y], s=3, color=GRID, lw=0, zorder=1)
        d = main.dropna(subset=[x, y])
        colors = [SERIES.get(c, NEUTRAL) if c in ("nucl1643", "stan1293") else NEUTRAL for c in d["glottocode"]]
        order = np.argsort(-d["speakers_l1"].fillna(0).to_numpy())
        ax.scatter(d[x].iloc[order], d[y].iloc[order], s=bubble(d["speakers_l1"].iloc[order]), c=np.array(colors)[order],
                   alpha=0.85, edgecolor="white", lw=1, zorder=2)
        lo = min(d[x].min(), d[y].min()); hi = max(d[x].max(), d[y].max())
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color=TEXT2, zorder=0)
        for _, r in d[d["glottocode"].isin(LABEL_LEX if view == "lexical" else LABEL)].iterrows():
            ax.annotate(ja(r["glottocode"], names), (r[x], r[y]), xytext=(5, 3), textcoords="offset points", fontsize=9, color=TEXT)
        ax.set_title(VIEW_JA[view], loc="left", fontsize=12, color=TEXT)
        ax.set_xlabel("単純平均距離（他の全言語との平均 ＝ 言語の数で数える）", color=TEXT2)
        ax.set_ylabel("話者数重み付き平均距離（母語話者 ＝ 人の数で数える）", color=TEXT2)
        ax.grid(color=GRID, lw=0.6)
        ax.text(0.02, 0.97, "点線より上: 人の数で数えると遠い\n点線より下: 人の数で数えると近い",
                transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT2)
    fig.suptitle("言語の数で数えた距離と、人の数で数えた距離（円の面積 ＝ 母語話者数、青 ＝ 日本語、橙 ＝ 英語）",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, "メイン142言語を円、背景の約2,300言語を灰色の点で表示。出典: ASJP v21.1, Grambank v1.0.3, WALS, Glottolog v5.4, Wikidata",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(FIG / "scatter.png", dpi=150)
    plt.close(fig)


def reach(m: pd.DataFrame, rc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    names = m.set_index("glottocode")
    for ax, view in zip(axes, ("lexical", "grammar")):
        sub = rc[(rc["view"] == view) & (rc["weight"] == "l1")]
        xmax = 110 if view == "lexical" else 60
        for code, color in SERIES.items():
            s = sub[sub["glottocode"] == code]
            s = s[s["r"] <= xmax]
            ax.plot(s["r"], 100 * s["share"], color=color, lw=2, label=ja(code, names))
        ax.set_xlim(0, xmax)
        ax.set_title(VIEW_JA[view], loc="left", fontsize=12, color=TEXT)
        ax.set_xlabel("距離 r", color=TEXT2)
        ax.grid(color=GRID, lw=0.6)
    axes[0].set_ylabel("距離 r 以内にいる人の割合（%、母語話者）", color=TEXT2)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("その言語から距離 r 以内に、人類の何%がいるか", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, "分母は話者数が分かっている言語の母語話者の合計。語彙距離は無関係な言語どうしで約90〜100に集まるため、曲線はそこで急に立ち上がる。",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "reach.png", dpi=150)
    plt.close(fig)


def radial(m: pd.DataFrame, center: str) -> None:
    z = np.load(INTERIM / "distances.npz", allow_pickle=True)
    codes = list(z["codes"])
    ci = codes.index(center)
    t = m.set_index("glottocode").reindex(codes)
    # 角度: 語族ごとに区切る。語族の並びは母語話者数の合計順、区画の幅は言語数に比例
    fam = t["family_name"].fillna("?")
    fam_order = t.groupby(fam)["speakers_l1"].sum().sort_values(ascending=False).index
    counts = fam.value_counts().reindex(fam_order)
    edges = np.concatenate([[0], np.cumsum(counts.to_numpy())]) / counts.sum() * 2 * np.pi
    start = dict(zip(fam_order, edges[:-1])); width = dict(zip(fam_order, np.diff(edges)))
    theta = np.zeros(len(codes))
    for f in fam_order:
        idx = np.where(fam.to_numpy() == f)[0]
        theta[idx] = start[f] + width[f] * (np.arange(len(idx)) + 0.5) / len(idx)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.4), subplot_kw={"projection": "polar"})
    for ax, view in zip(axes, ("lexical", "grammar")):
        r = z[view][ci].astype(float)
        main = t["is_main"].to_numpy().astype(bool)
        ok = ~np.isnan(r)
        ax.scatter(theta[ok & ~main], r[ok & ~main], s=2, color=NEUTRAL, alpha=0.5, lw=0)
        sel = ok & main
        cols = [SERIES[c] if c in SERIES else "#6b6b6b" for c in np.array(codes)[sel]]
        ax.scatter(theta[sel], r[sel], s=bubble(t["speakers_l1"].to_numpy()[sel]) * 0.6, c=cols, alpha=0.8,
                   edgecolor="white", lw=0.8)
        for code in LABEL:
            if code == center or code not in codes:
                continue
            i = codes.index(code)
            if not np.isnan(r[i]):
                ax.annotate(ja(code, t), (theta[i], r[i]), xytext=(4, 2), textcoords="offset points", fontsize=8.5, color=TEXT)
        # 大きな語族の名前を外周に
        rmax = np.nanmax(r) * 1.05
        for f in fam_order[:8]:
            ax.text(start[f] + width[f] / 2, rmax * 1.12, f, fontsize=7.5, color=TEXT2, ha="center", va="center")
        ax.set_ylim(0, rmax)
        ax.set_xticks([])
        ax.tick_params(labelsize=8, colors=TEXT2)
        ax.grid(color=GRID, lw=0.6)
        ax.set_title(VIEW_JA[view], fontsize=12, color=TEXT, pad=28)
    name = ja(center, t)
    fig.suptitle(f"{name}から見た世界の言語（中心からの距離 ＝ 実際の距離、円の面積 ＝ 母語話者数）",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.01, "角度は語族ごとにまとめた位置で、意味はない（母語話者の多い語族から時計回り）。灰色の点は背景の約2,300言語。",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(FIG / f"radial_{center}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    m = pd.read_csv(PROCESSED / "metrics.csv")
    rc = pd.read_csv(PROCESSED / "reach.csv")
    scatter(m)
    reach(m, rc)
    for center in ("nucl1643", "stan1293"):
        radial(m, center)
    print(f"{FIG} に出力")


if __name__ == "__main__":
    main()
