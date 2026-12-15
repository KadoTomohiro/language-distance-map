# データ取得からJSON生成までを順に実行する
PY ?= python

.PHONY: all fetch join distances layout export clean

all: fetch join distances layout export

fetch:      ## ASJP / Grambank / Glottolog / Wikidata を data/raw に取得
	$(PY) -m pipeline.fetch

join:       ## Glottocodeで突合し言語表を作る
	$(PY) -m pipeline.join

distances:  ## 語彙距離(LDND)と文法距離を計算
	$(PY) -m pipeline.distances

layout:     ## MDS座標と指標を計算
	$(PY) -m pipeline.layout

export:     ## web用JSONを data/processed に出力
	$(PY) -m pipeline.export

clean:
	rm -rf data/processed/*.json
