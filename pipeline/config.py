"""データの版とパスの設定。版を変えたらここを更新する。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# GitHub上のCLDFリポジトリと、固定するタグ
SOURCES = {
    "asjp": ("https://github.com/lexibank/asjp", "v21.1"),
    "grambank": ("https://github.com/grambank/grambank", "v1.0.3"),
    "glottolog": ("https://github.com/glottolog/glottolog-cldf", "v5.4"),
    "wals": ("https://github.com/cldf-datasets/wals", "v2020.6"),
}

WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
