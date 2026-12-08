<h1 align="center">IRIS-OPD</h1>

<p align="center">
  <strong><a href="assets/IRIS-OPD.pdf">Unifying Expert Distillation for Multimodal Understanding and Generation</a></strong>
</p>

<div align="center">

[![Paper](https://img.shields.io/badge/arXiv-2612.06875-b31b1b.svg)](https://arxiv.org/pdf/2612.06875)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-FFD21E)](https://huggingface.co/hflqf88888/IRIS-OPD-7B)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Data-FFD21E)](https://huggingface.co/datasets/hflqf88888/IRIS-OPD-data)

</div>

IRIS-OPD brings task-specific teachers together to improve one BAGEL model across
multimodal understanding, image generation, and image editing. The code supports
joint on-policy distillation (OPD), supervised fine-tuning (SFT), and fixed-state
knowledge distillation (KD).

![IRIS-OPD method: task-specific frozen teachers jointly supervise a unified student.](assets/figures/method.png)


<!-- <p align="center">
  <a href="assets/figures/benchmark_radar.png"><img src="assets/figures/benchmark_radar.png" width="680" alt="Benchmark comparisons of IRIS-OPD, BAGEL, Reference-SFT, and Teacher-SFT across understanding, generation, and editing."></a>
</p> -->

### Generation and editing

![Image generation and editing comparisons, including examples with thinking enabled.](assets/figures/generation_editing.png)

### Understanding and reasoning

![Visual understanding and reasoning comparisons, with incorrect content in red and correct content in green.](assets/figures/understanding_reasoning.png)

## Models and Data

| Resource              | Hugging Face                                                                     |
| :-------------------- | :------------------------------------------------------------------------------- |
| Student / base model  | [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)                |
| Understanding teacher | [Qwen2.5-VL-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct)    |
| Generation teacher    | [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)                              |
| Editing teacher       | [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) |
| Trained model         | [IRIS-OPD-7B](https://huggingface.co/hflqf88888/IRIS-OPD-7B)                      |
| Training data         | [IRIS-OPD-data](https://huggingface.co/datasets/hflqf88888/IRIS-OPD-data)         |

## Installation

Use Linux, Python 3.10, and CUDA GPUs. Run commands from the repository root.

```bash
# env
bash scripts/install.sh train .venv-train
source .venv-train/bin/activate
python -m pip install --no-deps -e .
```

The student checkpoint is downloaded to `downloads/models/ByteDance-Seed/BAGEL-7B-MoT`.
```bash
# bagel model
python scripts/download_models.py --models student
```



## Quickstart

See the [inference guide](demo/README.md) for understanding, generation, and editing
examples, with and without thinking, and the Python API.

## Evaluation

See the [evaluation guide](evaluation/README.md) for benchmark data preparation,
inference, and scoring.

## Data

The training data is available on
[Hugging Face](https://huggingface.co/datasets/hflqf88888/IRIS-OPD-data).
See the [data preparation guide](data/README.md) for extraction, directory layout,
and input formats.

## Training

Prepare the task JSONL files using the [data guide](data/README.md).

| Method | Launch script | Training signal |
| :----- | :------------ | :-------------- |
| OPD | [opd.sh](scripts/train/opd.sh) | Teacher predictions at current-student states |
| SFT | [sft.sh](scripts/train/sft.sh) | Answers and target images in the input data |
| KD | [kd.sh](scripts/train/kd.sh) | Teacher predictions at fixed-student or target-induced states |

The OPD example below uses **48 learner GPUs (6 nodes × 8 GPUs)** plus
**16 teacher GPUs (2 nodes × 8 GPUs)**, for **64 GPUs in total**. Understanding
uses 12 GPUs for six two-GPU replicas; generation and editing each use two GPUs
for two single-GPU replicas. Teacher GPU allocation is controlled by each
service's `CUDA_VISIBLE_DEVICES`, independently of the
learner's `torchrun` command.

<details>
<summary><b>Teacher setup</b></summary>

Install the teacher environment:


```bash
bash scripts/install.sh teachers .venv-teachers
source .venv-teachers/bin/activate
```

Request access to [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
on Hugging Face and obtain approval before downloading the editing teacher.
Download the frozen experts:

```bash
python scripts/download_models.py \
  --models understanding_teacher generation_teacher editing_teacher
```


On **each of the two dedicated teacher nodes**, run the following five commands
in separate terminals with `.venv-teachers` activated. Each node hosts three
understanding replicas on GPUs 0–5, one generation replica on GPU 6, and one
editing replica on GPU 7:

```bash
# Understanding: three replicas, two GPUs each.
CUDA_VISIBLE_DEVICES=0,1 python -m iris_opd.teachers.server \
  --task U --model downloads/models/Qwen/Qwen2.5-VL-72B-Instruct \
  --student-model downloads/models/ByteDance-Seed/BAGEL-7B-MoT \
  --host 0.0.0.0 --port 29805 --device cuda:0 --max-memory-gib 78

CUDA_VISIBLE_DEVICES=2,3 python -m iris_opd.teachers.server \
  --task U --model downloads/models/Qwen/Qwen2.5-VL-72B-Instruct \
  --student-model downloads/models/ByteDance-Seed/BAGEL-7B-MoT \
  --host 0.0.0.0 --port 29815 --device cuda:0 --max-memory-gib 78

CUDA_VISIBLE_DEVICES=4,5 python -m iris_opd.teachers.server \
  --task U --model downloads/models/Qwen/Qwen2.5-VL-72B-Instruct \
  --student-model downloads/models/ByteDance-Seed/BAGEL-7B-MoT \
  --host 0.0.0.0 --port 29825 --device cuda:0 --max-memory-gib 78

# Generation: one replica on GPU 6.
CUDA_VISIBLE_DEVICES=6 python -m iris_opd.teachers.server \
  --task G --model downloads/models/Tongyi-MAI/Z-Image \
  --host 0.0.0.0 --port 29806 --device cuda:0

# Editing: one replica on GPU 7.
CUDA_VISIBLE_DEVICES=7 python -m iris_opd.teachers.server \
  --task E --model downloads/models/black-forest-labs/FLUX.1-Kontext-dev \
  --host 0.0.0.0 --port 29807 --device cuda:0
```

Use separate GPUs for teachers and learners. Both must be able to access the same
absolute image paths. Replace the hostnames below with reachable teacher hosts.

</details>

Launch joint OPD on **48 learner GPUs**. Run the following on each of the six
learner nodes. Set `NODE_RANK` to a unique value from `0` to `5`, and replace
`MASTER_ADDR` with the reachable hostname or IP address of learner node 0.
All nodes must use the same master address and port, with code, model checkpoints,
data, and the output directory available at shared paths. Set `TEACHER_0` and
`TEACHER_1` to the reachable addresses of the two teacher nodes.

```bash
source .venv-train/bin/activate
export NODE_RANK=0  # Set to 0, 1, 2, 3, 4, or 5 on the corresponding node.
export MASTER_ADDR=node-0-hostname
export TEACHER_0=teacher-0-hostname
export TEACHER_1=teacher-1-hostname

bash scripts/train/opd.sh
```

For SFT or KD, run `bash scripts/train/sft.sh` or `bash scripts/train/kd.sh`.
Configuration and data options are documented in the script comments.

## Citation

If you find IRIS-OPD useful, please cite:

```bibtex
@misc{lu2026unifyingexpertdistillationmultimodal,
      title={Unifying Expert Distillation for Multimodal Understanding and Generation},
      author={Quanfeng Lu and Yike Wang and Yuheng Lei and Haotian Liang and Jiayuan Guo and Sijun He and Ping Luo},
      year={2026},
      eprint={2612.06875},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.06875},
}
```

## License and acknowledgments

Original project code is licensed under [Apache 2.0](LICENSE). We thank the
BAGEL and UniRL projects and the expert-model and benchmark contributors.
Bundled third-party sources retain their own terms, including CC-BY-NC-4.0 and
GPL-3.0 source notices; see [NOTICE](NOTICE) and
[third-party licenses and acknowledgments](third_party/README.md).
