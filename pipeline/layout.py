"""距離行列から全体マップ用の2次元座標を計算する（t-SNE）。

計画では MDS を予定していたが、語彙距離は無関係な言語どうしでほぼ一定（約100）に
張り付くため、MDS（重みなし・1/距離²の重み付きとも）では日本語と琉球諸語のような
近縁の言語が遠くに置かれてしまった。そこで近い言語のまとまりを保つ t-SNE を使う。
t-SNE の配置では、まとまりどうしの離れ具合には意味がない。正確な距離は中心言語ビューで見る。

- 欠損した距離は、その2言語それぞれの平均距離の平均で埋める。
- 文法の配置は、語彙の配置に回転・反転・拡大縮小（Procrustes）で合わせ、
  切り替えたときの動きが配置の違いだけを表すようにする。
- 配置の良さとして trustworthiness（近傍が保たれている度合い、1が最良）を記録する。

出力: data/interim/layout.npz（codes, lexical, grammar, trust_lexical, trust_grammar）
"""
import warnings

import numpy as np
from sklearn.manifold import TSNE, trustworthiness

from .config import ROOT

INTERIM = ROOT / "data" / "interim"
PERPLEXITY = 30
SEED = 0


def fill_missing(D: np.ndarray) -> np.ndarray:
    D = D.astype(float).copy()
    off = D.copy()
    np.fill_diagonal(off, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row = np.nanmean(off, axis=1)
    row = np.where(np.isnan(row), np.nanmean(off), row)
    fill = (row[:, None] + row[None, :]) / 2
    D = np.where(np.isnan(D), fill, D)
    np.fill_diagonal(D, 0)
    return (D + D.T) / 2


def procrustes(target: np.ndarray, X: np.ndarray) -> np.ndarray:
    """X を回転・反転・平行移動して target の向きに合わせる（大きさは変えない）。"""
    A, B = target - target.mean(0), X - X.mean(0)
    U, _, Vt = np.linalg.svd(B.T @ A)
    return B @ (U @ Vt)


def main() -> None:
    z = np.load(INTERIM / "distances.npz", allow_pickle=True)
    out = {"codes": z["codes"]}
    for view in ("lexical", "grammar"):
        D = fill_missing(z[view])
        X = TSNE(n_components=2, metric="precomputed", init="random", perplexity=PERPLEXITY, random_state=SEED).fit_transform(D)
        out[view] = X - X.mean(0)
        out[f"trust_{view}"] = float(trustworthiness(D, X, n_neighbors=10, metric="precomputed"))
        print(f"{view}: trustworthiness = {out[f'trust_{view}']:.3f}")
    out["grammar"] = procrustes(out["lexical"], out["grammar"])
    np.savez_compressed(INTERIM / "layout.npz", **out)


if __name__ == "__main__":
    main()
