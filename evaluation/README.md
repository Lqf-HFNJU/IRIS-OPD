# Evaluation

All 22 benchmarks share the `python -m evaluation` entry point for preparation,
inference and scoring.
Run commands from the repository root.

[Environment](#environment) · [Data preparation](#data-preparation) · [Inference](#inference) · [Scoring](#scoring)

## Environment

All data preparation and scoring use one Python 3.11 environment. BAGEL inference uses the existing
training environment. Create each environment once:

```bash
bash scripts/install.sh train .venv-train
bash scripts/install.sh evaluation .venv-evaluation
```

Reuse `.venv-train` if it is already installed. The evaluation installer builds
MMCV's CUDA extensions and requires a CUDA toolkit and C++ compiler.

<details>
<summary>Optional: host the WISE and T2I-ReasonBench API judges locally</summary>

These judges run as separate API services with their own PyTorch/Transformers
requirements. Prepare a serving environment using
[vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/); Qwen3.5
requires a supported build as described in its
[model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B#usage).

```bash
python3.11 -m venv .venv-model-server
source .venv-model-server/bin/activate
python -m pip install uv
uv pip install vllm --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly
```

</details>

## Data preparation

```bash
source .venv-evaluation/bin/activate
```

Preparation writes `evaluation/data/NAME/records.jsonl` and any decoded images.
Keep the downloaded files and extracted image directories. `prepare --out` names
a directory.

### Understanding

| Benchmark / CLI name | Source files | Evaluation setting |
| :--- | :--- | :--- |
| [MMBench](https://github.com/open-compass/MMBench) / `mmbench` | [MMBench_DEV_EN.tsv](http://opencompass.openxlab.space/utils/VLMEval/MMBench_DEV_EN.tsv) | DEV English V1 |
| [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) / `mmstar` | [MMStar.tsv](http://opencompass.openxlab.space/utils/VLMEval/MMStar.tsv) | Validation |
| [SEED-Bench](https://huggingface.co/datasets/AILab-CVC/SEED-Bench) / `seedbench` | [SEEDBench_IMG.tsv](http://opencompass.openxlab.space/utils/VLMEval/SEEDBench_IMG.tsv) | Image questions |
| [OCRBench](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench) / `ocrbench` | [OCRBench.tsv](http://opencompass.openxlab.space/utils/VLMEval/OCRBench.tsv) | v1 |
| [BLINK](https://huggingface.co/datasets/BLINK-Benchmark/BLINK) / `blink` | [BLINK.tsv](http://opencompass.openxlab.space/utils/VLMEval/BLINK.tsv) | Validation |
| [MMMU](https://huggingface.co/datasets/MMMU/MMMU) / `mmmu` | All `*/validation-*.parquet` files and BAGEL's `answer_dict_val.json` | Validation, CoT |
| [MMMU-Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro) / `mmmu_pro` | [MMMU_Pro_10c.tsv](http://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_10c.tsv), [MMMU_Pro_V.tsv](http://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_V.tsv) | Standard and Vision |
| [MathVision](https://github.com/mathllm/MATH-V) / `mathvision` | [MathVision.tsv](http://opencompass.openxlab.space/utils/VLMEval/MathVision.tsv) and official `data/test.jsonl` | Test |
| [MathVerse](https://huggingface.co/datasets/AI4Math/MathVerse) / `mathverse` | [MathVerse_MINIV.tsv](http://opencompass.openxlab.space/utils/benchmarks/MathVerse/MathVerse_MINIV.tsv), saved as `MathVerse_MINI.tsv`, and official `testmini.json` | Image-containing testmini |
| [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic) / `visulogic` | `data.jsonl` and `images.zip` | English |
| [MM-Vet](https://github.com/yuweihao/MM-Vet) / `mmvet` | [MMVet.tsv](http://opencompass.openxlab.space/utils/VLMEval/MMVet.tsv) | v1 |
| [MM-Vet v2](https://github.com/yuweihao/MM-Vet/tree/main/v2) / `mmvet_v2` | [mm-vet-v2.zip](https://github.com/yuweihao/MM-Vet/releases/download/v2/mm-vet-v2.zip) | v2 |

<details>
<summary>Download and prepare</summary>

```bash
# MMBench / MMStar / SEED-Bench / OCRBench / BLINK / MM-Vet: choose the CLI name and TSV filename above.
benchmark=mmstar
tsv=MMStar.tsv
mkdir -p "evaluation/data/$benchmark/raw"
curl -fL "http://opencompass.openxlab.space/utils/VLMEval/$tsv" -o "evaluation/data/$benchmark/raw/$tsv"
python -m evaluation prepare --benchmark "$benchmark" \
  --source "evaluation/data/$benchmark/raw/$tsv" --out "evaluation/data/$benchmark"

# MMMU
hf download MMMU/MMMU --repo-type dataset --include '*/validation-*.parquet' --local-dir evaluation/data/mmmu/raw
curl -fL https://raw.githubusercontent.com/ByteDance-Seed/Bagel/main/eval/vlm/eval/mmmu/answer_dict_val.json -o evaluation/data/mmmu/raw/answer_dict_val.json
python -m evaluation prepare --benchmark mmmu \
  --source evaluation/data/mmmu/raw --answers evaluation/data/mmmu/raw/answer_dict_val.json --out evaluation/data/mmmu

# MathVision and MathVerse
mkdir -p evaluation/data/mathvision/raw evaluation/data/mathverse/raw
curl -fL http://opencompass.openxlab.space/utils/VLMEval/MathVision.tsv -o evaluation/data/mathvision/raw/MathVision.tsv
curl -fL https://raw.githubusercontent.com/mathllm/MATH-V/main/data/test.jsonl -o evaluation/data/mathvision/raw/test.jsonl
python -m evaluation prepare --benchmark mathvision \
  --source evaluation/data/mathvision/raw/MathVision.tsv --annotations evaluation/data/mathvision/raw/test.jsonl --out evaluation/data/mathvision
curl -fL http://opencompass.openxlab.space/utils/benchmarks/MathVerse/MathVerse_MINIV.tsv -o evaluation/data/mathverse/raw/MathVerse_MINI.tsv
hf download AI4Math/MathVerse testmini.json --repo-type dataset --local-dir evaluation/data/mathverse/raw
python -m evaluation prepare --benchmark mathverse \
  --source evaluation/data/mathverse/raw/MathVerse_MINI.tsv --annotations evaluation/data/mathverse/raw/testmini.json --out evaluation/data/mathverse

# VisuLogic
hf download VisuLogic/VisuLogic data.jsonl images.zip --repo-type dataset --local-dir evaluation/data/visulogic/raw
unzip -q evaluation/data/visulogic/raw/images.zip -d evaluation/data/visulogic/raw
python -m evaluation prepare --benchmark visulogic \
  --source evaluation/data/visulogic/raw/data.jsonl --images evaluation/data/visulogic/raw --out evaluation/data/visulogic

# MM-Vet v2
mkdir -p evaluation/data/mmvet_v2/raw
curl -fL https://github.com/yuweihao/MM-Vet/releases/download/v2/mm-vet-v2.zip -o evaluation/data/mmvet_v2/raw/mm-vet-v2.zip
unzip -q evaluation/data/mmvet_v2/raw/mm-vet-v2.zip -d evaluation/data/mmvet_v2/raw
python -m evaluation prepare --benchmark mmvet_v2 \
  --source evaluation/data/mmvet_v2/raw/mm-vet-v2 --out evaluation/data/mmvet_v2

# MMMU-Pro Standard and Vision
mkdir -p evaluation/data/mmmu_pro/raw evaluation/data/mmmu_pro_vision/raw
curl -fL http://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_10c.tsv -o evaluation/data/mmmu_pro/raw/MMMU_Pro_10c.tsv
curl -fL http://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_V.tsv -o evaluation/data/mmmu_pro_vision/raw/MMMU_Pro_V.tsv
python -m evaluation prepare --benchmark mmmu_pro \
  --source evaluation/data/mmmu_pro/raw/MMMU_Pro_10c.tsv --setting standard --out evaluation/data/mmmu_pro
python -m evaluation prepare --benchmark mmmu_pro \
  --source evaluation/data/mmmu_pro_vision/raw/MMMU_Pro_V.tsv --setting vision --out evaluation/data/mmmu_pro_vision
```

For VisuLogic, `--images` points to the parent of the extracted `images/` folder.
MMMU-Pro Standard and Vision use separate directories.

</details>

### Generation

<details>
<summary>Download source files</summary>

```bash
mkdir -p evaluation/data/geneval evaluation/data/geneval2 \
  evaluation/data/dpg evaluation/data/longtext evaluation/data/t2i_reasonbench
curl -fL https://raw.githubusercontent.com/ByteDance-Seed/Bagel/main/eval/gen/geneval/prompts/evaluation_metadata_long.jsonl \
  -o evaluation/data/geneval/evaluation_metadata_long.jsonl
curl -fL https://raw.githubusercontent.com/facebookresearch/GenEval2/main/geneval2_data.jsonl \
  -o evaluation/data/geneval2/geneval2_data.jsonl
git clone https://github.com/TencentQQGYLab/ELLA.git evaluation/data/dpg/ELLA
curl -fL https://raw.githubusercontent.com/OpenSenseNova/SenseNova-U1/main/evaluation/gen/longtext/data/text_prompts.jsonl \
  -o evaluation/data/longtext/text_prompts.jsonl
curl -fL https://raw.githubusercontent.com/OpenSenseNova/SenseNova-U1/main/evaluation/gen/longtext/data/text_prompts_zh.jsonl \
  -o evaluation/data/longtext/text_prompts_zh.jsonl
python -m evaluation.generation.wise.download \
  --out evaluation/data/wise
git clone https://github.com/KaiyueSun98/T2I-ReasonBench.git \
  evaluation/data/t2i_reasonbench/T2I-ReasonBench
```

</details>

Run `python -m evaluation prepare` with the arguments below. Keep the source
annotations, including the DPG CSV and WISE `protocol.txt`, for scoring.

| Benchmark | Preparation arguments |
| :--- | :--- |
| [GenEval](https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/geneval/prompts/evaluation_metadata_long.jsonl) | `--benchmark geneval --source evaluation/data/geneval/evaluation_metadata_long.jsonl` |
| [GenEval 2](https://github.com/facebookresearch/GenEval2) | `--benchmark geneval2 --source evaluation/data/geneval2/geneval2_data.jsonl` |
| [DPG-Bench](https://github.com/TencentQQGYLab/ELLA) | `--benchmark dpg --source evaluation/data/dpg/ELLA/dpg_bench` |
| [LongText English](https://github.com/OpenSenseNova/SenseNova-U1/tree/main/evaluation/gen/longtext/data) | `--benchmark longtext --source evaluation/data/longtext/text_prompts.jsonl --out evaluation/data/longtext-en` |
| [LongText Chinese](https://github.com/OpenSenseNova/SenseNova-U1/tree/main/evaluation/gen/longtext/data) | `--benchmark longtext --source evaluation/data/longtext/text_prompts_zh.jsonl --out evaluation/data/longtext-zh` |
| [WISE-Verified](https://github.com/PKU-YuanGroup/WISE) | `--benchmark wise --source evaluation/data/wise` |
| [T2I-ReasonBench](https://github.com/KaiyueSun98/T2I-ReasonBench) | `--benchmark t2i_reasonbench --source evaluation/data/t2i_reasonbench/T2I-ReasonBench` |

### Editing

<details>
<summary>Download and prepare</summary>

```bash
# GEdit-Bench (English)
hf download stepfun-ai/GEdit-Bench --repo-type dataset \
  --include '*.arrow' dataset_info.json state.json \
  --local-dir evaluation/data/gedit/raw
python -m evaluation prepare --benchmark gedit

# ImgEdit-Bench
mkdir -p evaluation/data/imgedit/raw
curl -L --fail https://huggingface.co/datasets/sysuyy/ImgEdit/resolve/main/Benchmark.tar \
  -o evaluation/data/imgedit/raw/Benchmark.tar
tar -xf evaluation/data/imgedit/raw/Benchmark.tar -C evaluation/data/imgedit/raw
python -m evaluation prepare --benchmark imgedit

# KRIS-Bench
mkdir -p evaluation/data/kris
git clone --depth 1 https://github.com/mercurystraw/Kris_Bench.git evaluation/data/kris/raw
curl -L --fail https://raw.githubusercontent.com/ByteDance-Seed/Bagel/main/eval/gen/kris/final_data.json \
  -o evaluation/data/kris/raw/final_data.json
python -m evaluation prepare --benchmark kris

# RISEBench
hf download PhoenixZ/RISEBench --repo-type dataset \
  --include data.zip datav2_total_w_subtask.json \
  --local-dir evaluation/data/rise/raw
unzip -q evaluation/data/rise/raw/data.zip -d evaluation/data/rise/raw
python -m evaluation prepare --benchmark rise
```

</details>

Keep these extracted files at their default locations:

| Benchmark / CLI name | Required files under `evaluation/data/NAME/` |
| :--- | :--- |
| GEdit-Bench / `gedit` | All nine Arrow shards, `dataset_info.json` and `state.json` in `raw/`; preparation writes `images/` |
| ImgEdit-Bench / `imgedit` | `raw/Benchmark/singleturn/` with `singleturn.json`, `judge_prompt.json` and image folders |
| KRIS-Bench / `kris` | `raw/final_data.json` and `raw/KRIS_Bench/<category>/` images |
| RISEBench / `rise` | `raw/datav2_total_w_subtask.json` and `raw/data/` images |

## Inference

Use the benchmark's CLI name and prepared directory. For most benchmarks, these
names are the same:

```bash
source .venv-train/bin/activate
benchmark=mmstar
dataset=mmstar
python -m evaluation infer --benchmark "$benchmark" \
  --model-path /path/to/checkpoint \
  --data "evaluation/data/$dataset" --out "outputs/$dataset"
```

Use these names for the separately prepared variants:

| Setting | `benchmark` | `dataset` |
| :--- | :--- | :--- |
| MMMU-Pro Standard | `mmmu_pro` | `mmmu_pro` |
| MMMU-Pro Vision | `mmmu_pro` | `mmmu_pro_vision` |
| LongText English | `longtext` | `longtext-en` |
| LongText Chinese | `longtext` | `longtext-zh` |

The benchmark's `inference.json` supplies the inference settings, including
thinking. Responses are saved to `outputs/<dataset>/predictions.jsonl`; generated
and edited images are saved to `outputs/<dataset>/images/`.

## Scoring

API judges read `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`.
Scoring writes `metrics.json` and `per_sample.jsonl` to the selected output directory.

### Understanding

Use the same `benchmark` and `dataset` values as inference:

```bash
source .venv-evaluation/bin/activate
python -m evaluation score --benchmark "$benchmark" \
  --data "evaluation/data/$dataset" \
  --predictions "outputs/$dataset/predictions.jsonl" --out "outputs/$dataset/scores"
```

MathVerse, MM-Vet and MM-Vet v2 require an API judge (`gpt-4o` by default);
`--model` changes the judge model. Other understanding benchmarks score locally.

For MMMU-Pro, score both Standard and Vision, then compute their average:

```bash
python -m evaluation.understanding.mmmu_pro.average \
  --standard outputs/mmmu_pro/scores/metrics.json \
  --vision outputs/mmmu_pro_vision/scores/metrics.json --out outputs/mmmu_pro_average.json
```

### Generation

Activate `.venv-evaluation` and run `python -m evaluation score --benchmark NAME`
with the arguments below. Use `geneval`, `geneval2`, `dpg`, `longtext`, `wise` or
`t2i_reasonbench` for `NAME`.

| Benchmark | Additional scoring arguments |
| :--- | :--- |
| GenEval | `--model-path downloads/judges/geneval/mask2former.pth --model-config downloads/judges/geneval/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py --clip-cache downloads/judges/clip` |
| GenEval 2 | `--questions evaluation/data/geneval2/geneval2_data.jsonl --model-path downloads/judges/Qwen3-VL-8B-Instruct` |
| DPG-Bench | `--questions evaluation/data/dpg/ELLA/dpg_bench/dpg_bench.csv --model-path downloads/judges/mplug-vqa` |
| LongText English | `--data evaluation/data/longtext-en --images outputs/longtext-en/images --out outputs/longtext-en/scores --prompts evaluation/data/longtext/text_prompts.jsonl --mode en --model-path downloads/judges/Qwen2.5-VL-7B-Instruct` |
| LongText Chinese | `--data evaluation/data/longtext-zh --images outputs/longtext-zh/images --out outputs/longtext-zh/scores --prompts evaluation/data/longtext/text_prompts_zh.jsonl --mode zh --model-path downloads/judges/Qwen2.5-VL-7B-Instruct` |
| WISE-Verified | `--metadata-dir evaluation/data/wise --api-base http://127.0.0.1:18436/v1 --judge-model Qwen3.5-35B-A3B --api-key EMPTY` |
| T2I-ReasonBench | `--api-base http://127.0.0.1:18437/v1 --judge-model Qwen2.5-VL-72B-Instruct --api-key EMPTY` |

### Judge models

<details>
<summary>GenEval: Mask2Former and CLIP</summary>

```bash
source .venv-evaluation/bin/activate
mkdir -p downloads/judges/geneval
git clone --depth 1 --branch v2.28.2 https://github.com/open-mmlab/mmdetection.git \
  downloads/judges/geneval/mmdetection
```

Download the
**Swin-S, 50-epoch Mask2Former** checkpoint from the
[official release table](https://github.com/open-mmlab/mmdetection/tree/v2.28.2/configs/mask2former)
as `downloads/judges/geneval/mask2former.pth`. Keep the full cloned configuration
tree. OpenCLIP downloads its weights into `--clip-cache` on first use.

</details>

<details>
<summary>GenEval 2: Qwen3-VL-8B-Instruct</summary>

```bash
source .venv-evaluation/bin/activate
hf download Qwen/Qwen3-VL-8B-Instruct \
  --local-dir downloads/judges/Qwen3-VL-8B-Instruct
```

</details>

<details>
<summary>DPG-Bench: mPLUG VQA</summary>

```bash
source .venv-evaluation/bin/activate
modelscope download \
  --model damo/mplug_visual-question-answering_coco_large_en \
  --local_dir downloads/judges/mplug-vqa
```

</details>

<details>
<summary>LongText-Bench: Qwen2.5-VL OCR</summary>

```bash
source .venv-evaluation/bin/activate
hf download Qwen/Qwen2.5-VL-7B-Instruct \
  --local-dir downloads/judges/Qwen2.5-VL-7B-Instruct
```

</details>

<details>
<summary>WISE and T2I-ReasonBench: local API servers</summary>

Activate the server environment prepared above and start the server for the
benchmark being scored. Run scoring in another terminal using `.venv-evaluation`.

```bash
# WISE-Verified
source .venv-model-server/bin/activate
hf download Qwen/Qwen3.5-35B-A3B \
  --local-dir downloads/judges/Qwen3.5-35B-A3B
vllm serve downloads/judges/Qwen3.5-35B-A3B \
  --served-model-name Qwen3.5-35B-A3B --port 18436 \
  --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 \
  --gpu-memory-utilization 0.9 --enforce-eager --seed 42
```

```bash
# T2I-ReasonBench
source .venv-model-server/bin/activate
hf download Qwen/Qwen2.5-VL-72B-Instruct \
  --local-dir downloads/judges/Qwen2.5-VL-72B-Instruct
OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve downloads/judges/Qwen2.5-VL-72B-Instruct \
  --served-model-name Qwen2.5-VL-72B-Instruct --tensor-parallel-size 4 --port 18437 \
  --dtype bfloat16 --max-model-len 16384 --max-num-seqs 32 \
  --gpu-memory-utilization 0.9 --seed 0 --generation-config vllm \
  --limit-mm-per-prompt '{"image":1,"video":0}'
```

The WISE server must support `chat_template_kwargs.enable_thinking=False`.
The scoring commands above use `--api-key EMPTY` for these unauthenticated local
servers; supply the server's key if authentication is enabled.

</details>

### Editing

```bash
source .venv-evaluation/bin/activate
python -m evaluation score --benchmark gedit
```

Replace `gedit` with `imgedit`, `kris` or `rise` as needed. All four use an API
judge; `--judge-model` changes the model.

| Benchmark | Default API judge | Additional scoring input |
| :--- | :--- | :--- |
| GEdit-Bench | `gpt-4.1` | Source images |
| ImgEdit-Bench | `gpt-4o` | `raw/Benchmark/singleturn/judge_prompt.json` and source images |
| KRIS-Bench | `gpt-4o` | Ordered source images and benchmark references |
| RISEBench | `gpt-4.1` | Source and reference images |

## Attribution

We thank the benchmark authors and open-source contributors for sharing their
datasets, evaluation protocols and tools.

Third-party components retain their original copyright and license notices.
The applicable `LICENSE*` files remain in each benchmark directory; see also
[NOTICE](../NOTICE) and the [project license](../LICENSE). These include MIT,
Apache-2.0 and CC-BY-NC-4.0 components. The T2I-ReasonBench evaluator's
[Apache-2.0 license](generation/t2i_reasonbench/LICENSE) is retained from its
upstream evaluation source directory. WISE has no bundled covering license;
consult its linked repository. Model weights and datasets retain their providers'
licenses and access conditions.
