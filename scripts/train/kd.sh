#!/usr/bin/env bash
# Fixed-state KD using configs/kd.json. Activate the training environment first.
# Run on each learner node; export variables or assign them inline:
# NODE_RANK=0 MASTER_ADDR=learner-0 TEACHER_0=teacher-0 TEACHER_1=teacher-1 \
#   STATE_SOURCE=student bash scripts/train/kd.sh
# Set NODE_RANK uniquely on every node. Defaults: NNODES=6, NPROC_PER_NODE=8
# (48 learner GPUs), MASTER_PORT=29500; all nodes share MASTER_ADDR and paths.
# Trains U/G/E jointly; each task's global batch must divide evenly across learners.
# STATE_SOURCE=student samples states from the frozen initial student (default).
# STATE_SOURCE=target uses supplied answers/target images to construct states.
# DATA_DIR defaults to ../IRIS-OPD-data/train/reference (one JSONL per task).
# OUTPUT_DIR defaults to outputs/kd-student or outputs/kd-target, respectively.
# Use a new OUTPUT_DIR for each run.
# Start the same teacher services as OPD (see README.md). Each of two teacher
# nodes uses six GPUs for three U replicas and one GPU each for G/E.
# Override comma-separated U_TEACHERS/G_TEACHERS/E_TEACHERS URLs if needed.
# Paths are relative to the repository root, regardless of the calling directory.
# Extra arguments go to train.py, e.g. --model /path/to/BAGEL or --steps 800.
# --understanding-teacher /path/to/Qwen must match the U service checkpoint.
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
STATE_SOURCE=${STATE_SOURCE:-student}
case "$STATE_SOURCE" in
  student|target) ;;
  *) echo "STATE_SOURCE must be student or target" >&2; exit 2 ;;
esac
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/kd-$STATE_SOURCE"}

# Two teacher nodes: three U replicas, one G replica, and one E replica per node.
if [[ -z ${U_TEACHERS:-} || -z ${G_TEACHERS:-} || -z ${E_TEACHERS:-} ]]; then
  : "${TEACHER_0:?Set TEACHER_0 to the address of the first teacher node}"
  : "${TEACHER_1:?Set TEACHER_1 to the address of the second teacher node}"
fi
if [[ -z ${U_TEACHERS:-} ]]; then
  U_TEACHERS="http://${TEACHER_0}:29805,http://${TEACHER_0}:29815,http://${TEACHER_0}:29825"
  U_TEACHERS+=",http://${TEACHER_1}:29805,http://${TEACHER_1}:29815,http://${TEACHER_1}:29825"
fi
G_TEACHERS=${G_TEACHERS:-"http://${TEACHER_0}:29806,http://${TEACHER_1}:29806"}
E_TEACHERS=${E_TEACHERS:-"http://${TEACHER_0}:29807,http://${TEACHER_1}:29807"}

exec torchrun \
  --nnodes="${NNODES:-6}" --nproc_per_node="${NPROC_PER_NODE:-8}" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}" \
  train.py --config configs/kd.json --output "$OUTPUT_DIR" \
  --state-source "$STATE_SOURCE" \
  --understanding "$DATA_DIR/understanding.jsonl" \
  --generation "$DATA_DIR/generation.jsonl" \
  --editing "$DATA_DIR/editing.jsonl" \
  --understanding-teacher downloads/models/Qwen/Qwen2.5-VL-72B-Instruct \
  --teacher "U=$U_TEACHERS" "G=$G_TEACHERS" "E=$E_TEACHERS" \
  "$@"
