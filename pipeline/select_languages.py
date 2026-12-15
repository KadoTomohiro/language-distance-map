"""メイン表示の対象言語（約150）を選ぶ。

選び方（作成計画どおり）:
1. 母語話者数の上位 TOP_N 言語（ASJPに語彙リストがあるもの）
2. 比較の論点になる言語（MUST_INCLUDE）
3. 語族の多様性のため、言語数が FAMILY_MIN_SIZE 以上の語族から代表1言語
   （ASJPとGrambankの両方にあり、話者数が最大のもの。話者数不明ならGrambankの記録が多いもの）

出力: data/processed/main_languages.csv（理由つき）
"""
import pandas as pd

from .config import PROCESSED

TOP_N = 100
FAMILY_MIN_SIZE = 15
MIN_CONCEPTS = 20  # distances.MIN_SHARED_CONCEPTS と合わせる

MUST_INCLUDE = {
    "nucl1643": "日本語",
    "kore1280": "韓国語",
    "ainu1240": "アイヌ語（北海道）",
    "cent2126": "沖縄語（琉球諸語）",
    "miya1259": "宮古語（琉球諸語）",
    "yaey1239": "八重山語（琉球諸語）",
    "basq1248": "バスク語",
    "nucl1301": "トルコ語",
    "halh1238": "モンゴル語（ハルハ）",
    "tami1289": "タミル語",
    "cusc1236": "クスコ・ケチュア語",
    "java1254": "ジャワ語",
    "thai1261": "タイ語",
    "viet1252": "ベトナム語",
    "indo1316": "インドネシア語",
    "stan1293": "英語",
    "mand1415": "北京官話",
    "yuec1235": "広東語（粤語）",
    "finn1318": "フィンランド語",
    "hung1274": "ハンガリー語",
    "nucl1302": "ジョージア語",
    "buru1296": "ブルシャスキー語",
    "gily1242": "ニヴフ語",
    "kett1243": "ケット語",
    "nava1243": "ナバホ語",
    "maor1246": "マオリ語",
}


def main() -> None:
    langs = pd.read_csv(PROCESSED / "languages.csv")
    speakers = pd.read_csv(PROCESSED / "speakers.csv")
    t = langs.merge(speakers, on="glottocode", how="left")
    # 40語のうち語形がそろっている数が少ない言語は語彙距離が出せないので除く
    t = t[t["in_asjp"] & ~t["asjp_extinct"].fillna(False).astype(bool) & (t["asjp_n_concepts"] >= MIN_CONCEPTS)]

    reasons: dict[str, list[str]] = {}

    def add(code: str, reason: str) -> None:
        reasons.setdefault(code, []).append(reason)

    top = t.dropna(subset=["speakers_l1"]).nlargest(TOP_N, "speakers_l1")
    for rank, code in enumerate(top["glottocode"], 1):
        add(code, f"話者数{rank}位")

    for code, label in MUST_INCLUDE.items():
        if code not in set(t["glottocode"]):
            print(f"警告: {code} ({label}) はASJPにないため除外")
            continue
        add(code, "論点")

    both = t[t["in_both"]].copy()
    sizes = t.groupby("family_id").size()
    big_families = sizes[sizes >= FAMILY_MIN_SIZE].index
    both = both[both["family_id"].isin(big_families)]
    both = both.sort_values(["family_id", "speakers_l1", "grambank_n_coded"], ascending=[True, False, False])
    for _, row in both.drop_duplicates("family_id").iterrows():
        add(row["glottocode"], f"語族代表:{row['family_name']}")

    main_ = t[t["glottocode"].isin(reasons)].copy()
    main_["reason"] = main_["glottocode"].map(lambda c: " / ".join(reasons[c]))
    main_ = main_.sort_values("speakers_l1", ascending=False)
    cols = ["glottocode", "name", "family_name", "macroarea", "speakers_l1", "speakers_l2", "in_grambank", "reason"]
    out = PROCESSED / "main_languages.csv"
    main_[cols].to_csv(out, index=False)
    print(f"{out}: {len(main_)} 言語（うちGrambankなし {(~main_['in_grambank']).sum()}）, 語族 {main_['family_name'].nunique()}")
    covered = main_["speakers_l1"].sum() / t["speakers_l1"].sum()
    print(f"母語話者数のカバー率（Wikidataに値がある言語の合計比）: {covered:.1%}")


if __name__ == "__main__":
    main()
