#!/bin/sh
set -eu
mkdir -p data
base=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023
fetch() {
    curl -fL --retry 3 "$base/$1" -o "data/$2.part"
    gzip -t "data/$2.part"
    mv "data/$2.part" "data/$2.gz"
}
fetch benchmark/5core/rating_only/Video_Games.csv.gz ratings
fetch raw/meta_categories/meta_Video_Games.jsonl.gz meta
