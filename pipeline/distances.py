"""語彙距離（ASJP, LDND）と文法距離（Grambank）の距離行列を計算する。

対象: ASJPとGrambankの両方にある言語 ＋ メイン表示の言語（main_languages.csv）

語彙距離 LDND（Wichmann et al. 2010）
  LDN(a, b)  = 各意味項目の語形の正規化Levenshtein距離（距離 / 長い方の長さ）の平均
  LDND(a, b) = LDN(a, b) / 意味の異なる語どうしの正規化距離の平均   （×100で表示）
  - ASJPの40語のみを使う。借用と記された語は使わない。
  - 語形は音素の区切り（Segments）を1文字に置き換えて比較する。
  - 同じ意味に複数の語形がある場合は最初の1つを使う（簡略化）。
  - 分母（意味の異なる語どうし）は 40×39 通りすべての組で計算する。

文法距離（Grambank）
  両言語で値がある特徴のうち、値が異なる特徴の割合（×100）。
  共通特徴が MIN_SHARED_FEATURES 未満のペアは欠損とする。

出力（data/interim/、git管理外）:
  distances.npz  codes, lexical, grammar, lexical_shared, grammar_shared
"""
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from .config import PROCESSED, RAW, ROOT

INTERIM = ROOT / "data" / "interim"
MIN_SHARED_CONCEPTS = 20
MIN_SHARED_FEATURES = 50


def target_languages() -> pd.DataFrame:
    langs = pd.read_csv(PROCESSED / "languages.csv")
    main = set(pd.read_csv(PROCESSED / "main_languages.csv")["glottocode"])
    sel = langs[(langs["in_both"] | langs["glottocode"].isin(main)) & langs["in_asjp"]]
    return sel.sort_values("glottocode").reset_index(drop=True)


def asjp_word_table(langs: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    """言語×40語の語形（1音素=1文字に符号化した文字列。欠損は空文字）。"""
    params = pd.read_csv(RAW / "asjp/cldf/parameters.csv")
    concepts = sorted(params.loc[params["Name"].str.startswith("*"), "ID"].tolist())
    forms = pd.read_csv(RAW / "asjp/cldf/forms.csv", usecols=["ID", "Language_ID", "Parameter_ID", "Segments", "Loan"], low_memory=False)
    forms = forms[forms["Language_ID"].isin(set(langs["asjp_doculect"])) & forms["Parameter_ID"].isin(concepts)]
    forms = forms[(forms["Loan"].astype(str).str.lower() != "true") & forms["Segments"].notna()]
    forms = forms.drop_duplicates(["Language_ID", "Parameter_ID"])  # 最初の語形

    alphabet: dict[str, str] = {}

    def encode(segments: str) -> str:
        out = []
        for seg in segments.split():
            if seg not in alphabet:
                alphabet[seg] = chr(0xE000 + len(alphabet))
            out.append(alphabet[seg])
        return "".join(out)

    forms["code"] = forms["Segments"].map(encode)
    lookup = forms.set_index(["Language_ID", "Parameter_ID"])["code"]
    table = [[lookup.get((d, c), "") for d in langs["asjp_doculect"]] for c in concepts]
    return concepts, table


def ldnd(table: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(table[0])
    present = np.array([[w != "" for w in col] for col in table])  # 概念×言語
    num = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for c, words in enumerate(table):
        d = cdist(words, words, scorer=Levenshtein.normalized_distance, workers=-1, dtype=np.float32)
        mask = np.outer(present[c], present[c])
        num += np.where(mask, d, 0)
        cnt += mask
    with np.errstate(invalid="ignore", divide="ignore"):
        ldn = num / cnt

    k = len(table)
    dnum = np.zeros((n, n))
    dcnt = np.zeros((n, n))
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            d = cdist(table[a], table[b], scorer=Levenshtein.normalized_distance, workers=-1, dtype=np.float32)
            mask = np.outer(present[a], present[b])
            dnum += np.where(mask, d, 0)
            dcnt += mask
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = dnum / dcnt
        out = 100 * ldn / denom
    out[cnt < MIN_SHARED_CONCEPTS] = np.nan
    np.fill_diagonal(out, 0)
    return out, cnt


def grambank_distance(langs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = pd.read_csv(RAW / "grambank/cldf/values.csv", usecols=["Language_ID", "Parameter_ID", "Value"], low_memory=False)
    values = values[values["Value"].astype(str) != "?"]
    wide = values.pivot(index="Language_ID", columns="Parameter_ID", values="Value")
    wide = wide.reindex(langs["grambank_id"])
    v = wide.to_numpy(dtype=object)
    n = len(langs)
    diff = np.zeros((n, n))
    shared = np.zeros((n, n))
    for j in range(v.shape[1]):
        col = pd.Series(v[:, j])
        ok = col.notna().to_numpy()
        codes = pd.factorize(col)[0]
        both = np.outer(ok, ok)
        neq = codes[:, None] != codes[None, :]
        diff += both & neq
        shared += both
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 100 * diff / shared
    out[shared < MIN_SHARED_FEATURES] = np.nan
    np.fill_diagonal(out, np.where(langs["in_grambank"], 0, np.nan))
    return out, shared


def main() -> None:
    langs = target_languages()
    print(f"対象 {len(langs)} 言語")
    _, table = asjp_word_table(langs)
    lex, lex_shared = ldnd(table)
    print("語彙距離: 完了")
    gram, gram_shared = grambank_distance(langs)
    print("文法距離: 完了")
    INTERIM.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        INTERIM / "distances.npz",
        codes=langs["glottocode"].to_numpy(),
        lexical=lex.astype(np.float32), grammar=gram.astype(np.float32),
        lexical_shared=lex_shared.astype(np.int16), grammar_shared=gram_shared.astype(np.int16),
    )
    print(f"{INTERIM / 'distances.npz'} に保存")


if __name__ == "__main__":
    main()
