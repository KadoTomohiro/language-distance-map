"""Wikidataから話者数（P1098）を取得し、Glottocode（P1394）で言語表に結び付ける。

出力:
- data/raw/wikidata_speakers.csv  取得したままの値（1行=1つのP1098の値）
- data/processed/speakers.csv     言語ごとに母語話者数・第二言語話者数を1行にまとめたもの

P1098 の値には「適用対象」(P518) の修飾子で母語(Q36870)・第二言語(Q125421)が
付いているものと付いていないものがある。修飾子なしの値は母語話者数とみなす。
同じ区分に複数の値がある場合は、時点(P585)が新しいもの、次に値が大きいものを採る。
"""
from datetime import date

import pandas as pd
import requests

from .config import PROCESSED, RAW, WIKIDATA_SPARQL

QUERY = """
SELECT ?item ?itemLabel ?glottocode ?speakers ?appliesTo ?pointInTime WHERE {
  ?item wdt:P1394 ?glottocode ;
        p:P1098 ?st .
  ?st ps:P1098 ?speakers .
  FILTER NOT EXISTS { ?st wikibase:rank wikibase:DeprecatedRank }
  OPTIONAL { ?st pq:P518 ?appliesTo . }
  OPTIONAL { ?st pq:P585 ?pointInTime . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""

FIRST_LANGUAGE = "http://www.wikidata.org/entity/Q36870"
SECOND_LANGUAGE = "http://www.wikidata.org/entity/Q125421"
USER_AGENT = "lang-distance-pipeline/0.1 (python-requests)"


def fetch() -> pd.DataFrame:
    r = requests.get(
        WIKIDATA_SPARQL,
        params={"query": QUERY, "format": "json"},
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
        timeout=300,
    )
    r.raise_for_status()
    rows = []
    for b in r.json()["results"]["bindings"]:
        rows.append({k: v["value"] for k, v in b.items()})
    df = pd.DataFrame(rows)
    df["retrieved"] = date.today().isoformat()
    return df


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["speakers"] = pd.to_numeric(df["speakers"], errors="coerce")
    applies = df.get("appliesTo", pd.Series(index=df.index, dtype=object))
    df["kind"] = "L1"
    df.loc[applies == SECOND_LANGUAGE, "kind"] = "L2"
    # 母語・第二言語以外の修飾子（地域別など）は合計値ではないので除く
    df = df[applies.isna() | applies.isin([FIRST_LANGUAGE, SECOND_LANGUAGE])]
    df["year"] = pd.to_datetime(df.get("pointInTime"), errors="coerce", utc=True).dt.year
    # 修飾子つきの母語値があれば、修飾子なしより優先する
    df["explicit"] = applies.reindex(df.index).notna()
    df = df.sort_values(["glottocode", "kind", "explicit", "year", "speakers"], ascending=[True, True, False, False, False])
    best = df.drop_duplicates(["glottocode", "kind"])
    out = best.pivot(index="glottocode", columns="kind", values="speakers")
    years = best.pivot(index="glottocode", columns="kind", values="year")
    out = out.rename(columns={"L1": "speakers_l1", "L2": "speakers_l2"})
    for col in ("speakers_l1", "speakers_l2"):
        if col not in out:
            out[col] = pd.NA
    out["speakers_l1_year"] = years.get("L1")
    out["speakers_l2_year"] = years.get("L2")
    items = best.drop_duplicates("glottocode").set_index("glottocode")
    out["wikidata"] = items["item"].str.rsplit("/", n=1).str[-1]
    out["wikidata_label"] = items["itemLabel"]
    return out.reset_index()


def main() -> None:
    raw = fetch()
    RAW.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW / "wikidata_speakers.csv", index=False)
    summary = summarize(raw)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summary.to_csv(PROCESSED / "speakers.csv", index=False)
    print(f"Wikidata: {len(raw)} 件の値, {len(summary)} 言語")


if __name__ == "__main__":
    main()
