"""言語ごとの指標を計算する。

- simple_mean: 他の全言語との距離の単純平均（言語の数で数える）
- weighted_mean_l1: 他の言語との距離を母語話者数で重み付けした平均（人の数で数える）
- weighted_mean_l12: 同じく母語＋第二言語話者数で重み付け
- reach_*: その言語から距離 r 以内にいる人が、話者数の分かっている人全体の何%か（累積曲線の元データ）

語彙（lexical）と文法（grammar）それぞれで計算する。
出力: data/processed/metrics.csv, data/processed/reach.csv
"""
import numpy as np
import pandas as pd

from .config import PROCESSED, ROOT

INTERIM = ROOT / "data" / "interim"
VIEWS = ("lexical", "grammar")
REACH_STEPS = np.arange(0, 121, 1)


def load():
    z = np.load(INTERIM / "distances.npz", allow_pickle=True)
    codes = z["codes"]
    langs = pd.read_csv(PROCESSED / "languages.csv").set_index("glottocode").reindex(codes)
    sp = pd.read_csv(PROCESSED / "speakers.csv").set_index("glottocode").reindex(codes)
    l1 = sp["speakers_l1"].to_numpy(dtype=float)
    l2 = sp["speakers_l2"].to_numpy(dtype=float)
    l12 = np.where(np.isnan(l1), np.nan, l1 + np.nan_to_num(l2))
    return z, codes, langs, sp, l1, l12


def weighted_mean(D: np.ndarray, w: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(D) & ~np.isnan(w)[None, :]
    np.fill_diagonal(ok, False)
    W = np.where(ok, w[None, :], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(ok, D, 0.0) * W).sum(1) / W.sum(1)


def main() -> None:
    z, codes, langs, sp, l1, l12 = load()
    main_set = set(pd.read_csv(PROCESSED / "main_languages.csv")["glottocode"])
    out = pd.DataFrame({"glottocode": codes, "name": langs["name"].values, "name_ja": sp["name_ja"].values,
                        "family_name": langs["family_name"].values,
                        "speakers_l1": l1, "speakers_l12": l12, "is_main": np.isin(codes, list(main_set))})
    reach_rows = []
    for view in VIEWS:
        D = z[view].astype(float)
        off = D.copy()
        np.fill_diagonal(off, np.nan)
        out[f"{view}_simple_mean"] = np.nanmean(off, axis=1)
        out[f"{view}_weighted_mean_l1"] = weighted_mean(D, l1)
        out[f"{view}_weighted_mean_l12"] = weighted_mean(D, l12)
        if view == "grammar":
            out["grammar_source"] = np.where(np.diag(z["grammar_source"]) == -1, "none",
                                    np.select([np.diag(z["grammar_source"]) == 2, np.diag(z["grammar_source"]) == 1], ["proxy", "wals"], "grambank"))
        # 累積: メイン言語のみ出力（ファイルを小さくするため）
        for i in np.where(out["is_main"])[0]:
            for wname, w in (("l1", l1), ("l12", l12)):
                ok = ~np.isnan(D[i]) & ~np.isnan(w)
                total = w[ok].sum()
                d, ww = D[i][ok], w[ok]
                share = [(ww[d <= r].sum() / total) for r in REACH_STEPS]
                reach_rows.append(pd.DataFrame({"glottocode": codes[i], "view": view, "weight": wname,
                                                "r": REACH_STEPS, "share": share}))
    # 単純平均は「外れ値か」を見るため、メイン言語内での順位（%）も付ける
    for view in VIEWS:
        col = f"{view}_simple_mean"
        out[f"{view}_simple_mean_pct"] = out[col].rank(pct=True)
    out.to_csv(PROCESSED / "metrics.csv", index=False, float_format="%.4g")
    pd.concat(reach_rows).to_csv(PROCESSED / "reach.csv", index=False, float_format="%.4g")
    m = out[out["is_main"]].set_index("glottocode")
    for code in ("nucl1643", "stan1293", "mand1415", "kore1280", "stan1288"):
        r = m.loc[code]
        print(f"{r['name']:<16} 語彙 単純{r.lexical_simple_mean:6.1f} 重み{r.lexical_weighted_mean_l1:6.1f} | "
              f"文法 単純{r.grammar_simple_mean:5.1f}({r.grammar_simple_mean_pct:.0%}) 重み{r.grammar_weighted_mean_l1:5.1f} 重みL2込{r.grammar_weighted_mean_l12:5.1f}")


if __name__ == "__main__":
    main()
