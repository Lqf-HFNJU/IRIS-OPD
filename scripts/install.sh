#!/usr/bin/env bash
# Create an isolated environment: train|teachers|evaluation /path/to/env.
set -euo pipefail
ROLE=${1:?usage: install.sh train|teachers|evaluation /path/to/env}
PREFIX=${2:?provide a new virtual-environment directory}
REPO=$(cd "$(dirname "$0")/.." && pwd)
case "$ROLE" in
  train|teachers) BASE_PYTHON=${IRIS_BASE_PYTHON:-python3.10} ;;
  evaluation) BASE_PYTHON=${IRIS_BASE_PYTHON:-python3.11} ;;
  *) echo "unknown environment: $ROLE" >&2; exit 2 ;;
esac
if [ -e "$PREFIX" ]; then
  echo "Refusing to overwrite existing environment: $PREFIX" >&2
  exit 2
fi
"$BASE_PYTHON" -m venv "$PREFIX"
"$PREFIX/bin/python" -m pip install --upgrade pip
"$PREFIX/bin/python" -m pip install -r "$REPO/requirements/$ROLE.txt"
if [ "$ROLE" = train ]; then
  "$PREFIX/bin/python" - <<'PY'
import pathlib
import platform
import subprocess
import sys
import tempfile
import urllib.request

if sys.version_info[:2] != (3, 10) or platform.machine() != "x86_64" or sys.platform != "linux":
    raise SystemExit("The pinned FlashAttention wheel requires Linux x86_64 / Python 3.10")
name = "flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
url = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/" + name
with tempfile.TemporaryDirectory(prefix="iris-flash-attn-") as temporary:
    wheel = pathlib.Path(temporary) / name
    urllib.request.urlretrieve(url, wheel)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", str(wheel)], check=True)
PY
fi
if [ "$ROLE" = teachers ]; then
  "$PREFIX/bin/python" "$REPO/scripts/install_apex.py" --install-toolkit
fi
if [ "$ROLE" = evaluation ]; then
  # Build against the installed Torch and headless OpenCV, including its metadata.
  MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-4} \
    "$PREFIX/bin/python" -m pip install --no-build-isolation \
    --no-binary=mmcv-full --no-cache-dir \
    -c "$REPO/requirements/evaluation.txt" 'mmcv-full==1.7.2'
  "$PREFIX/bin/python" - <<'PYTHON'
import cv2, mmcv.ops, mmdet, open_clip
import latex2sympy2, pyarrow
from modelscope.models.multi_modal.mplug_for_all_tasks import MPlugForAllTasks
from modelscope.fileio import load
from transformers import Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
PYTHON
fi
"$PREFIX/bin/python" -m pip check
echo "Environment ready: $PREFIX"
