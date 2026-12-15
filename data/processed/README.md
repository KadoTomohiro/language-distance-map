# 生成データ

`make fetch speakers join select` で再生成できます。

| ファイル | 内容 |
|---|---|
| `languages.csv` | ASJPかGrambankにある全言語（Glottologの言語レベル）。代表に選んだASJPリスト・Grambank記録、語族、地域 |
| `speakers.csv` | Wikidataの話者数。母語（`speakers_l1`）と第二言語（`speakers_l2`）、値の時点 |
| `main_languages.csv` | メイン表示の対象言語と選んだ理由 |

## データの版

- ASJP v21.1（lexibank/asjp）
- Grambank v1.0.3（grambank/grambank）
- Glottolog v5.4（glottolog/glottolog-cldf）
- Wikidata: 2026-12-15 取得（`data/raw/wikidata_speakers.csv` の `retrieved` 列）

## 第2・3段階の出力

| ファイル | 内容 |
|---|---|
| `grammar_imputed.csv` | 文法の特徴を補った言語と、その根拠（`wals`: WALSで似た同語族言語の多数決、`lexical_proxy`: 語彙が最も近い同語族言語で代用） |
| `metrics.csv` | 言語ごとの単純平均距離・話者数重み付き平均距離（母語／第二言語込み）。語彙と文法 |
| `reach.csv` | メイン言語から距離 r 以内にいる人の割合（累積曲線） |

距離行列そのもの（約2,300×2,300）は大きいので `data/interim/distances.npz` に出力し、gitには入れていません。
