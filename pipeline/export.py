"""Web表示用のデータを web/data/ に出力する。

- languages.json: 言語ごとの属性・座標・指標
- dist.json: メイン言語（中心に選べる言語）から全言語への距離。{"lexical": base64, "grammar": base64}
  1バイト = round(距離×2)、255は欠損。行はメイン言語の並び、列は languages.json の並び。
"""
import base64
import json

import numpy as np
import pandas as pd

from .config import PROCESSED, ROOT

INTERIM = ROOT / "data" / "interim"
WEB = ROOT / "web" / "data"

# 図での呼び名（Wikidataの日本語ラベルより一般的なもの）
JA_OVERRIDE = {
    "mand1415": "中国語（北京官話）", "kore1280": "韓国語", "ainu1240": "アイヌ語", "stan1318": "標準アラビア語",
    "swah1253": "スワヒリ語", "halh1238": "モンゴル語", "west2369": "ペルシア語", "yuec1235": "広東語",
}


def num(x, nd=2):
    return None if pd.isna(x) else round(float(x), nd)


def main() -> None:
    z = np.load(INTERIM / "distances.npz", allow_pickle=True)
    lay = np.load(INTERIM / "layout.npz", allow_pickle=True)
    codes = list(z["codes"])
    assert codes == list(lay["codes"])
    m = pd.read_csv(PROCESSED / "metrics.csv").set_index("glottocode").reindex(codes)
    langs = pd.read_csv(PROCESSED / "languages.csv").set_index("glottocode").reindex(codes)
    imputed = pd.read_csv(PROCESSED / "grammar_imputed.csv").set_index("glottocode")
    main_codes = [c for c in codes if m.loc[c, "is_main"]]

    nodes = []
    for i, c in enumerate(codes):
        r = m.loc[c]
        name_ja = JA_OVERRIDE.get(c, r["name_ja"] if isinstance(r["name_ja"], str) else None)
        src = r["grammar_source"]
        node = {
            "id": c, "name": r["name"], "ja": name_ja, "family": r["family_name"],
            "area": langs.loc[c, "macroarea"] if isinstance(langs.loc[c, "macroarea"], str) else None,
            "l1": num(r["speakers_l1"], 0), "l12": num(r["speakers_l12"], 0),
            "main": bool(r["is_main"]),
            "gsrc": src,
            "xy": {v: [round(float(lay[v][i, 0]), 2), round(float(lay[v][i, 1]), 2)] for v in ("lexical", "grammar")},
            "mean": {v: num(r[f"{v}_simple_mean"]) for v in ("lexical", "grammar")},
            "wmean": {v: {"l1": num(r[f"{v}_weighted_mean_l1"]), "l12": num(r[f"{v}_weighted_mean_l12"])} for v in ("lexical", "grammar")},
        }
        if c in imputed.index:
            node["gbasis"] = imputed.loc[c, "basis_names"]
        nodes.append(node)

    WEB.mkdir(parents=True, exist_ok=True)
    meta = {
        "versions": {"asjp": "v21.1", "grambank": "v1.0.3", "glottolog": "v5.4", "wals": "v2020.6", "wikidata": "2026-12-15"},
        "trust": {v: round(float(lay[f"trust_{v}"]), 3) for v in ("lexical", "grammar")},
        "main": main_codes,
    }
    (WEB / "languages.json").write_text(json.dumps({"meta": meta, "nodes": nodes}, ensure_ascii=False, separators=(",", ":")))
    rows = [codes.index(c) for c in main_codes]
    dist = {}
    for view in ("lexical", "grammar"):
        D = z[view][rows].astype(float)
        q = np.where(np.isnan(D), 255, np.clip(np.round(D * 2), 0, 254)).astype(np.uint8)
        dist[view] = base64.b64encode(q.tobytes()).decode()
    (WEB / "dist.json").write_text(json.dumps(dist))
    sizes = {p.name: p.stat().st_size // 1024 for p in WEB.iterdir()}
    print(f"{WEB}: {sizes} KB")


if __name__ == "__main__":
    main()
