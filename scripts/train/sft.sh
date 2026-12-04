#!/usr/bin/env bash
# SFT using configs/sft.json. Activate the training environment first.
# Run on each learner node; export variables or assign them inline:
# NODE_RANK=0 MASTER_ADDR=learner-0 bash scripts/train/sft.sh
# Set NODE_RANK uniquely on every node. Defaults: NNODES=6, NPROC_PER_NODE=8
# (48 learner GPUs), MASTER_PORT=29500; all nodes share MASTER_ADDR and paths.
# Trains U/G/E jointly; each task's global batch must divide evenly across learners.
# DATA_DIR defaults to ../IRIS-OPD-data/train/reference. Select teacher-written
# targets with DATA_DIR=../IRIS-OPD-data/train/teacher; only the input data changes.
# Both sources use understanding.jsonl, generation.jsonl, and editing.jsonl,
# with answers/target images. No teacher services or teacher arguments are needed.
# OUTPUT_DIR defaults to outputs/sft; choose separate outputs/sft-reference and
# outputs/sft-teacher directories when comparing the two supervision sources.
# Use a new OUTPUT_DIR for each run.
# Paths are relative to the repository root, regardless of the calling directory.
# Extra arguments go to train.py, e.g. --model /path/to/BAGEL or --steps 800.
set -euo pipefail

# Respect the activated virtual environment if shell startup reset PATH.
if [[ -n ${VIRTUAL_ENV:-} ]]; then
  export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

: "${NODE_RANK:?Set NODE_RANK to the rank of this learner node (0-5 for six nodes)}"
: "${MASTER_ADDR:?Set MASTER_ADDR to the address of learner node 0}"
DATA_DIR=${DATA_DIR:-"$REPO_ROOT/../IRIS-OPD-data/train/reference"}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/sft}

exec torchrun \
  --nnodes="${NNODES:-6}" --nproc_per_node="${NPROC_PER_NODE:-8}" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}" \
  train.py --config configs/sft.json --output "$OUTPUT_DIR" \
  --understanding "$DATA_DIR/understanding.jsonl" \
  --generation "$DATA_DIR/generation.jsonl" \
  --editing "$DATA_DIR/editing.jsonl" \
  "$@"
