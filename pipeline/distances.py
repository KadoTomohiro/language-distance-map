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

文法距離の補完（WALS）
  Grambankにない言語（スペイン語・ドイツ語など）は、同じ語族のGrambankの言語の中から
  WALSの特徴が最も似ている言語を最大 WALS_K 個探し、そのGrambankの値の多数決で
  Grambankの特徴を推定する。推定した特徴で、他の言語と同じ方法で距離を計算する。
  語族で候補を絞るのは、WALSの特徴数が少ない言語では語族の違う言語が偶然似て見えるため。
  WALSの特徴が MIN_WALS_FEATURES 未満の言語、WALSにない言語は欠損のままにする。
  メイン表示の言語でGrambankの記録が LOW_COVERAGE 特徴未満のもの（ズールー語など）も、
  欠けている特徴だけを同じ方法で埋める。
  （WALS距離をそのまま一次式でGrambankに換算する方法は相関が r≈0.2 と弱く採らなかった）

文法距離の代用（WALSにもない言語）
  中国語やアラビア語の変種など、WALSにもない言語は、同じ語族のGrambankの言語のうち
  語彙距離（LDND）が最も近い言語のGrambankの値をそのまま使う（記録が少ない言語は欠けた特徴だけ）。
  grammar_source: 0=Grambank, 1=WALSで推定した言語を含む, 2=代用した言語を含む, -1=欠損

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
WALS_K = 5
LOW_COVERAGE = 100
MIN_WALS_FEATURES = 10
MIN_SHARED_WALS = 8  # 近傍探しで比べるのに必要な共通WALS特徴数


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


def mismatch_distance(wide: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """言語×特徴の表から、共通特徴のうち値が異なる割合(×100)と共通特徴数を返す。"""
    v = wide.to_numpy(dtype=object)
    n = v.shape[0]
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
    return out, shared


def grambank_table() -> pd.DataFrame:
    values = pd.read_csv(RAW / "grambank/cldf/values.csv", usecols=["Language_ID", "Parameter_ID", "Value"], low_memory=False)
    values = values[values["Value"].astype(str) != "?"]
    return values.pivot(index="Language_ID", columns="Parameter_ID", values="Value")


def wals_table() -> pd.DataFrame:
    """言語レベルのGlottocode × WALS特徴。1言語に複数の記録があれば値が最も多いもの。"""
    wl = pd.read_csv(RAW / "wals/cldf/languages.csv")
    values = pd.read_csv(RAW / "wals/cldf/values.csv", usecols=["Language_ID", "Parameter_ID", "Value"])
    g = pd.read_csv(RAW / "glottolog/cldf/languages.csv", low_memory=False).set_index("ID")
    code = wl["Glottocode"]
    wl["glottocode"] = code.map(g["Language_ID"]).where(code.map(g["Level"]) == "dialect", code)
    wl["n"] = wl["ID"].map(values.groupby("Language_ID").size()).fillna(0)
    rep = wl.dropna(subset=["glottocode"]).sort_values("n", ascending=False).drop_duplicates("glottocode")
    wide = values.pivot(index="Language_ID", columns="Parameter_ID", values="Value")
    wide = wide.reindex(rep["ID"])
    wide.index = rep["glottocode"].values
    return wide


def needs_fill(langs: pd.DataFrame) -> pd.Series:
    """文法の特徴を補う対象: Grambankにない言語、またはメイン言語で記録が少ない言語。"""
    main = set(pd.read_csv(PROCESSED / "main_languages.csv")["glottocode"])
    low = langs["glottocode"].isin(main) & (langs["grambank_n_coded"].fillna(0) < LOW_COVERAGE)
    return ~langs["in_grambank"] | low


def impute_grambank(langs: pd.DataFrame, gb: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Grambankにない対象言語のGrambank特徴を、WALSで似ている言語の多数決で推定する。"""
    wals = wals_table()
    gb_langs = langs[langs["in_grambank"]]
    gb_codes = [c for c in gb_langs["glottocode"] if c in wals.index]
    ref = wals.loc[gb_codes]
    family = langs.set_index("glottocode")["family_id"]
    ref_family = family.reindex(gb_codes).to_numpy()
    ref_gb = gb.reindex(gb_langs.set_index("glottocode").loc[gb_codes, "grambank_id"])
    ref_gb.index = gb_codes
    imputed, neighbors = {}, {}
    for code in langs.loc[needs_fill(langs), "glottocode"]:
        if code not in wals.index:
            continue
        x = wals.loc[code]
        if x.notna().sum() < MIN_WALS_FEATURES:
            continue
        both = ref.notna() & x.notna().to_numpy()[None, :]
        shared = both.sum(axis=1)
        diff = (both & (ref != x.to_numpy()[None, :])).sum(axis=1)
        dist = (diff / shared).where((shared >= MIN_SHARED_WALS) & (ref_family == family[code]))
        dist = dist.drop(code, errors="ignore")  # 自分自身は除く
        nn = dist.dropna().nsmallest(WALS_K).index
        if len(nn) == 0:
            continue
        # 多数決。同数のときは最もWALSが近い言語の値を採る
        votes = ref_gb.loc[nn]
        mode = votes.mode(axis=0, dropna=True)
        tie = mode.notna().sum(axis=0) > 1
        val = mode.iloc[0].where(~tie, votes.iloc[0])
        imputed[code] = val
        neighbors[code] = list(nn)
    rows = pd.DataFrame(imputed).T
    return rows, pd.Series(neighbors, dtype=object), {"k": WALS_K}


def proxy_by_lexicon(langs: pd.DataFrame, lex: np.ndarray, has: np.ndarray) -> dict[str, str]:
    """文法データがない言語ごとに、同語族でGrambankにあり語彙距離が最も近い言語を返す。"""
    fam = langs["family_id"].to_numpy()
    in_gb = langs["in_grambank"].to_numpy()
    codes = langs["glottocode"].to_numpy()
    proxies = {}
    for i in np.where(~has)[0]:
        cand = np.where(in_gb & (fam == fam[i]) & ~np.isnan(lex[i]))[0]
        cand = cand[cand != i]
        if len(cand):
            proxies[codes[i]] = codes[cand[np.argmin(lex[i, cand])]]
    return proxies


def grammar_distance(langs: pd.DataFrame, lex: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    gb = grambank_table()
    rows, neighbors, _ = impute_grambank(langs, gb)
    table = gb.reindex(langs["grambank_id"])
    table.index = langs["glottocode"].values
    table = table.astype(object)
    # 欠けている特徴だけを埋める（Grambankにない言語はすべて欠けているので全体が入る）
    for code in rows.index:
        table.loc[code] = table.loc[code].where(table.loc[code].notna(), rows.loc[code].reindex(table.columns))
    imputed = langs["glottocode"].isin(rows.index).to_numpy()
    fill = needs_fill(langs).to_numpy()
    has = ~fill | imputed
    original = table.copy()
    proxies = proxy_by_lexicon(langs, lex, has)
    for code, proxy in proxies.items():
        table.loc[code] = table.loc[code].where(table.loc[code].notna(), original.loc[proxy])
    proxied = langs["glottocode"].isin(list(proxies)).to_numpy()
    has = has | proxied
    out, shared = mismatch_distance(table)
    out[shared < MIN_SHARED_FEATURES] = np.nan
    np.fill_diagonal(out, np.where(langs["in_grambank"].to_numpy() | has, 0, np.nan))
    source = np.zeros(out.shape, dtype=np.int8)
    source[imputed[:, None] | imputed[None, :]] = 1
    source[proxied[:, None] | proxied[None, :]] = 2
    source[np.isnan(out)] = -1
    names = langs.set_index("glottocode")["name"]
    report = pd.concat([
        pd.DataFrame({"glottocode": neighbors.index, "method": "wals",
                      "basis": [" ".join(v) for v in neighbors],
                      "basis_names": [" / ".join(names.reindex(v).fillna("?")) for v in neighbors]}),
        pd.DataFrame({"glottocode": list(proxies), "method": "lexical_proxy",
                      "basis": list(proxies.values()),
                      "basis_names": names.reindex(list(proxies.values())).values}),
    ])
    report.insert(1, "name", names.reindex(report["glottocode"]).values)
    return out, shared, source, report


def main() -> None:
    langs = target_languages()
    print(f"対象 {len(langs)} 言語")
    _, table = asjp_word_table(langs)
    lex, lex_shared = ldnd(table)
    print("語彙距離: 完了")
    gram, gram_shared, gram_source, report = grammar_distance(langs, lex)
    counts = report["method"].value_counts()
    print(f"文法距離: 完了（WALSで推定 {counts.get('wals', 0)} 言語、語彙で代用 {counts.get('lexical_proxy', 0)} 言語）")
    report.to_csv(PROCESSED / "grammar_imputed.csv", index=False)
    INTERIM.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        INTERIM / "distances.npz",
        codes=langs["glottocode"].to_numpy(),
        lexical=lex.astype(np.float32), grammar=gram.astype(np.float32),
        lexical_shared=lex_shared.astype(np.int16), grammar_shared=gram_shared.astype(np.int16),
        grammar_source=gram_source,
    )
    print(f"{INTERIM / 'distances.npz'} に保存")


if __name__ == "__main__":
    main()
