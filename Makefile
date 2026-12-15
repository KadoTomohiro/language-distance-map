# データ取得からJSON生成までを順に実行する
PY ?= python

.PHONY: all fetch speakers join select distances layout export clean

all: fetch speakers join select distances layout export

fetch:      ## ASJP / Grambank / Glottolog / WALS を data/raw に取得
	$(PY) -m pipeline.fetch

speakers:   ## Wikidataから話者数を取得
	$(PY) -m pipeline.speakers

join:       ## Glottocodeで突合し言語表を作る
	$(PY) -m pipeline.join

select:     ## メイン表示の対象言語（約150）を選ぶ
	$(PY) -m pipeline.select_languages

distances:  ## 語彙距離(LDND)と文法距離を計算
	$(PY) -m pipeline.distances

layout:     ## MDS座標と指標を計算
	$(PY) -m pipeline.layout

export:     ## web用JSONを data/processed に出力
	$(PY) -m pipeline.export

clean:
	rm -rf data/processed/*.json
