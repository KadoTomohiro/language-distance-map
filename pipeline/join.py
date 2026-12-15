"""Glottocode（言語レベル）をキーに ASJP・Grambank・Glottolog を突き合わせる。

出力: data/processed/languages.csv（ASJPかGrambankのどちらかにある言語すべて）

- ASJPは1言語に複数のリスト（方言・別資料）があるので、基礎語彙の埋まり具合が
  最も多いリストを代表に選ぶ。
- Grambankも方言単位の記録があるので、値が付いた特徴が最も多い記録を代表に選ぶ。
- 方言のGlottocodeは、Glottologの親言語のGlottocodeに寄せる。
"""
import pandas as pd

from .config import PROCESSED, RAW


def load_glottolog() -> pd.DataFrame:
    g = pd.read_csv(RAW / "glottolog/cldf/languages.csv", low_memory=False)
    return g


def to_language_level(codes: pd.Series, glottolog: pd.DataFrame) -> pd.Series:
    """方言のGlottocodeを親言語のGlottocodeに置き換える。言語・不明はそのまま。"""
    g = glottolog.set_index("ID")
    level = codes.map(g["Level"])
    parent = codes.map(g["Language_ID"])
    return parent.where(level == "dialect", codes)


def asjp_representatives(glottolog: pd.DataFrame) -> pd.DataFrame:
    langs = pd.read_csv(RAW / "asjp/cldf/languages.csv", low_memory=False)
    forms = pd.read_csv(RAW / "asjp/cldf/forms.csv", usecols=["Language_ID", "Parameter_ID", "Loan"], low_memory=False)
    params = pd.read_csv(RAW / "asjp/cldf/parameters.csv")
    core = set(params.loc[params["Name"].str.startswith("*"), "ID"])  # ASJPの40語（名前に*が付く）
    # 40語のうち、借用でない語形がある意味項目の数
    native = forms[(forms["Loan"].astype(str).str.lower() != "true") & forms["Parameter_ID"].isin(core)]
    coverage = native.groupby("Language_ID")["Parameter_ID"].nunique().rename("asjp_n_concepts")
    langs = langs.join(coverage, on="ID")
    langs = langs[langs["Glottocode"].notna()].copy()
    langs["glottocode"] = to_language_level(langs["Glottocode"], glottolog)
    langs = langs[langs["glottocode"].notna()]
    extinct = langs["long_extinct"].astype(str).eq("True") | langs["recently_extinct"].astype(str).eq("True")
    langs["_extinct"] = extinct
    # 現存・語彙の埋まり具合・名前の一致・言語レベルのコードかどうか・名前の短さ の順で代表を選ぶ
    langs["_exact"] = langs["Glottocode"] == langs["glottocode"]
    langs["_namelen"] = langs["ID"].str.len()
    # リスト名がGlottologの言語名と一致するもの（例: RUSSIAN）を方言名のリストより優先する
    gname = langs["glottocode"].map(glottolog.set_index("ID")["Name"]).fillna("")
    norm = gname.str.upper().str.replace(r"[^A-Z]+", "_", regex=True).str.strip("_")
    base = langs["ID"].str.replace(r"_\d+$", "", regex=True)
    langs["_namematch"] = (base == norm) | (base == norm.str.split("_").str[-1])
    langs = langs.sort_values(
        ["glottocode", "_extinct", "asjp_n_concepts", "_namematch", "_exact", "_namelen"],
        ascending=[True, True, False, False, False, True],
    )
    n = langs.groupby("glottocode").size().rename("asjp_n_doculects")
    best = langs.drop_duplicates("glottocode")[["glottocode", "ID", "asjp_n_concepts", "_extinct"]]
    best = best.rename(columns={"ID": "asjp_doculect", "_extinct": "asjp_extinct"})
    return best.join(n, on="glottocode")


def grambank_representatives(glottolog: pd.DataFrame) -> pd.DataFrame:
    langs = pd.read_csv(RAW / "grambank/cldf/languages.csv")
    values = pd.read_csv(RAW / "grambank/cldf/values.csv", usecols=["Language_ID", "Value"], low_memory=False)
    coded = values[values["Value"].astype(str) != "?"].groupby("Language_ID").size().rename("grambank_n_coded")
    langs = langs.join(coded, on="ID")
    langs["glottocode"] = langs["Language_level_ID"].fillna(langs["ID"])
    langs = langs.sort_values(["glottocode", "grambank_n_coded"], ascending=[True, False])
    best = langs.drop_duplicates("glottocode")[["glottocode", "ID", "grambank_n_coded"]]
    return best.rename(columns={"ID": "grambank_id"})


def main() -> None:
    glottolog = load_glottolog()
    asjp = asjp_representatives(glottolog)
    gb = grambank_representatives(glottolog)
    table = asjp.merge(gb, on="glottocode", how="outer")

    g = glottolog.set_index("ID")
    names = g["Name"]
    meta = g.reindex(table["glottocode"])
    table["name"] = meta["Name"].values
    table["iso639_3"] = meta["ISO639P3code"].values
    table["macroarea"] = meta["Macroarea"].values
    table["latitude"] = meta["Latitude"].values
    table["longitude"] = meta["Longitude"].values
    family = meta["Family_ID"]
    is_isolate = family.isna().values
    table["family_id"] = family.fillna(pd.Series(table["glottocode"].values, index=family.index)).values
    table["family_name"] = table["family_id"].map(names)
    table["is_isolate"] = is_isolate
    table["in_asjp"] = table["asjp_doculect"].notna()
    table["in_grambank"] = table["grambank_id"].notna()
    table["in_both"] = table["in_asjp"] & table["in_grambank"]

    cols = [
        "glottocode", "name", "iso639_3", "family_id", "family_name", "is_isolate",
        "macroarea", "latitude", "longitude",
        "in_asjp", "in_grambank", "in_both",
        "asjp_doculect", "asjp_n_concepts", "asjp_n_doculects", "asjp_extinct",
        "grambank_id", "grambank_n_coded",
    ]
    table = table[cols].sort_values("glottocode")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "languages.csv"
    table.to_csv(out, index=False)
    print(f"{out}: {len(table)} 言語（ASJP {table.in_asjp.sum()}, Grambank {table.in_grambank.sum()}, 両方 {table.in_both.sum()}）")
    unmatched = table["name"].isna().sum()
    if unmatched:
        print(f"警告: Glottologに見つからないコードが {unmatched} 件")


if __name__ == "__main__":
    main()
