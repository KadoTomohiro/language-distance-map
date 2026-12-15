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
