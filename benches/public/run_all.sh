#!/usr/bin/env bash
# Public 1M benchmarks of rzn_cluster (story S18): downloads, converts and runs everything in
# docs/BENCHMARKS.md on a clean Linux box. Needs about 45 GB of disk, 16 GB of RAM, curl, a C toolchain
# and network access. Run it from the repository root:
#
#   benches/public/run_all.sh [stage ...]     # no stage: all of them, in order
#
# Stages: setup fetch prepare build dbpedia dbpedia-compare dbpedia-python arxiv arxiv-python
# Paths (override with the environment): WORK=/work (data, venv, runs), CARGO_TARGET_DIR (default
# $WORK/target). `setup` writes ~/env.sh with the PATH and both paths, for jobs started later.
# Each stage appends to $WORK/logs/<stage>.log; the numbers in docs/BENCHMARKS.md are read from these logs
# and from the summary.json / *.json files under $WORK/runs. Run one heavy stage at a time: the input
# alone is 6 GB.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${WORK:-/work}
DATA=$WORK/data          # Hugging Face snapshots
PUB=$WORK/pub            # converted raw files
RUNS=$WORK/runs          # outputs of every run
VENV=$WORK/venv
PY="$VENV/bin/python -I"
S=$REPO/benches/public/score.py
B=$WORK/bin/public
mkdir -p "$WORK/logs" "$RUNS" "$WORK/bin"
# Tools that `setup` installs, for the stages after it in the same call.
export PATH=$HOME/.cargo/bin:$HOME/.local/bin:$PATH
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$WORK/target}

setup() {
  # Python 3.12 and the versions measured in docs/BENCHMARKS.md.
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=$HOME/.local/bin:$PATH
  uv venv -q "$VENV" --python 3.12
  VIRTUAL_ENV=$VENV uv pip install -q numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 umap-learn==0.6.0 \
    pynndescent==0.8.0 hdbscan==0.8.44 fast-hdbscan==0.3.4 numba==0.68.1 pyarrow==26.0.1 "huggingface_hub[cli]"
  command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.100.0
  # The environment of later jobs (for example one `systemd-run` unit per stage): `source ~/env.sh`.
  cat > "$HOME/env.sh" <<EOF
export PATH=\$HOME/.cargo/bin:\$HOME/.local/bin:\$PATH
export CARGO_TARGET_DIR=$CARGO_TARGET_DIR
export WORK=$WORK
EOF
}

fetch() {
  local hf=$VENV/bin/hf
  mkdir -p "$DATA"
  $hf download Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M --repo-type dataset --local-dir "$DATA/dbpedia"
  $hf download Qdrant/arxiv-abstracts-instructorxl-embeddings --repo-type dataset --local-dir "$DATA/arxiv-instructorxl"
  # Only the id and categories columns are read from this set (prepare.py).
  $hf download nomadicsynth/arxiv-dataset-abstract-embeddings --repo-type dataset --include "data/*" --local-dir "$DATA/arxiv-meta"
}

prepare() {
  $PY "$REPO/benches/public/prepare.py" dbpedia "$DATA" "$PUB"
  $PY "$REPO/benches/public/prepare.py" arxiv "$DATA" "$PUB"
}

build() {
  (cd "$REPO" && cargo bench --bench public --no-run)
  # Copy the executable so a later build cannot change a running job.
  cp "$(cd "$REPO" && cargo bench --bench public --no-run --message-format=json 2>/dev/null \
        | sed -n 's/.*"executable":"\([^"]*public[^"]*\)".*/\1/p' | tail -1)" "$B"
}

dbpedia() {
  $PY "$S" truth "$PUB/dbpedia.f32" "$RUNS/dbpedia_truth.npz" 1536,512,256
  # Full dimension, seed 1: topic_map, then the same kNN graph and a 5-D layout for the Python steps.
  $B map "$PUB/dbpedia.f32" "$RUNS/dbp_full_s1" --terms "$PUB/dbpedia"
  $B graph "$PUB/dbpedia.f32" "$RUNS/dbp_full_s1" --layout5
  $PY "$S" topics "$RUNS/dbp_full_s1" "$PUB/dbpedia" 10
  # Seed floor: the same at seed 2.
  $B map "$PUB/dbpedia.f32" "$RUNS/dbp_full_s2" --seed 2
  $B graph "$PUB/dbpedia.f32" "$RUNS/dbp_full_s2" --seed 2
  # Matryoshka truncation to 512 and 256 (renormalised), seed 1.
  for m in 512 256; do
    $B map "$PUB/dbpedia.f32" "$RUNS/dbp_${m}_s1" --reduce $m --terms "$PUB/dbpedia"
    $B graph "$PUB/dbpedia.f32" "$RUNS/dbp_${m}_s1" --reduce $m
  done
  # The int8 working copy (ruling R9), seed 1.
  $B map "$PUB/dbpedia.f32" "$RUNS/dbp_int8_s1" --reduce int8 --terms "$PUB/dbpedia"
  $B graph "$PUB/dbpedia.f32" "$RUNS/dbp_int8_s1" --reduce int8
  # The pre-R12 default (min_cluster_size 10, min_samples 10), for the cluster count.
  $B map "$PUB/dbpedia.f32" "$RUNS/dbp_full_mcs10" --mcs 10 --min-samples 10
}

dbpedia_compare() {
  for r in dbp_full_s1 dbp_full_s2; do $PY "$S" recall "$RUNS/dbpedia_truth.npz" 1536 "$RUNS/$r/knn.u32"; done
  $PY "$S" recall "$RUNS/dbpedia_truth.npz" 512 "$RUNS/dbp_512_s1/knn.u32"
  $PY "$S" recall "$RUNS/dbpedia_truth.npz" 256 "$RUNS/dbp_256_s1/knn.u32"
  $PY "$S" recall "$RUNS/dbpedia_truth.npz" 1536 "$RUNS/dbp_int8_s1/knn.u32"
  for r in dbp_full_s2 dbp_int8_s1 dbp_512_s1 dbp_256_s1; do
    $B compare "$RUNS/dbp_full_s1/labels.i32" "$RUNS/$r/labels.i32"
    $PY "$S" overlap "$RUNS/dbp_full_s1/knn.u32" "$RUNS/$r/knn.u32"
  done
  for r in dbp_int8_s1 dbp_512_s1 dbp_256_s1; do $PY "$S" topics "$RUNS/$r" "$PUB/dbpedia" 10; done
}

dbpedia_python() {
  # Our kNN at fewer probes, for the equal-recall comparison with pynndescent.
  for pr in 16:1 4:1 2:1 2:0; do
    $B graph "$PUB/dbpedia.f32" "$RUNS/dbp_knn_p${pr/:/r}" --probes "${pr%:*}" --refine "${pr#*:}"
    $PY "$S" recall "$RUNS/dbpedia_truth.npz" 1536 "$RUNS/dbp_knn_p${pr/:/r}/knn.u32"
    rm -f "$RUNS/dbp_knn_p${pr/:/r}/knn.u32"
  done
  $PY "$S" pynndescent "$PUB/dbpedia.f32" "$RUNS/dbpedia_truth.npz" 16,32,48
  $PY "$S" hdbscan "$RUNS/dbp_full_s1/layout5.f32" 100 10 "$RUNS/dbp_full_s1/labels5.i32"
}

arxiv() {
  $B plan 2254000 768 --fit-cap 2254000
  $B map "$PUB/arxiv.f32" "$RUNS/arx_full" --fit-cap 2254000
  $PY "$S" arxiv "$RUNS/arx_full" "$PUB/arxiv.meta.tsv"
  # Tree cuts at the number of first categories (171) and archives (37).
  $B tree "$PUB/arxiv.f32" "$RUNS/arx_full" 171,37
  $PY "$S" arxiv "$RUNS/arx_full" "$PUB/arxiv.meta.tsv" - tree_171_37.i32
}

arxiv_python() {
  $PY "$S" sample "$PUB/arxiv.f32" 200000 "$PUB/arx200k"
  $B map "$PUB/arx200k.f32" "$RUNS/arx200k"
  $PY "$S" arxiv "$RUNS/arx200k" "$PUB/arxiv.meta.tsv" "$PUB/arx200k.rows.npy"
  $PY "$S" pyarxiv "$PUB/arx200k.f32" "$PUB/arxiv.meta.tsv" "$PUB/arx200k.rows.npy" "$RUNS/arx200k_py"
  $B compare "$RUNS/arx200k/labels.i32" "$RUNS/arx200k_py/py_labels.i32"
  # Seeded umap-learn (one thread), the equal-quality comparison of spec 5.4.
  $PY "$S" pyarxiv "$PUB/arx200k.f32" "$PUB/arxiv.meta.tsv" "$PUB/arx200k.rows.npy" "$RUNS/arx200k_pys" --seeded
  $B compare "$RUNS/arx200k/labels.i32" "$RUNS/arx200k_pys/py_labels.i32"
}

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(setup fetch prepare build dbpedia dbpedia-compare dbpedia-python arxiv arxiv-python)
for s in "${stages[@]}"; do
  echo "=== $s $(date -u) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$WORK/logs/$s.log"
  ${s//-/_} 2>&1 | tee -a "$WORK/logs/$s.log"
done
