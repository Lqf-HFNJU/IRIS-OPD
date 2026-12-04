# Training data

The [IRIS-OPD dataset](https://huggingface.co/datasets/hflqf88888/IRIS-OPD-data)
provides prepared JSONL files for understanding, generation, and editing.

## Prepare the dataset

Place the downloaded dataset in `IRIS-OPD-data/` alongside the code repository.
With Python 3.10+, GNU tar, and zstd installed, run:

```bash
cd ../IRIS-OPD-data
python extract_images.py
cd ../IRIS-OPD
```

The script extracts the downloaded shards and checks the referenced image paths.
The resulting layout is:

```text
workspace/
├── IRIS-OPD/
└── IRIS-OPD-data/
    ├── extract_images.py
    ├── archives/
    ├── train/
    │   ├── reference/
    │   │   ├── understanding.jsonl
    │   │   ├── generation.jsonl
    │   │   └── editing.jsonl
    │   └── teacher/
    │       ├── understanding.jsonl
    │       ├── generation.jsonl
    │       └── editing.jsonl
    └── images/
        ├── understanding/
        ├── generation/
        └── editing/
```

Keep `train/` and `images/` together. Image references are relative to their JSONL
file, for example `../../images/understanding/input/...`; no path rewriting is
needed. A different data location is also supported through the training arguments.

## Select the data

`reference/` contains source annotations. `teacher/` contains offline
teacher-generated answers and target images for the same inputs.

| Training method | Input files |
|:--|:--|
| OPD or student-state KD | Use `train/reference/`; supervision comes from the frozen teachers |
| SFT | Use `train/reference/` or `train/teacher/` to choose the target annotations |
| Target-state KD | Use either directory to choose the answers and images that define the fixed states |

Reference-SFT and Teacher-SFT use the same training code and configuration; only
the JSONL paths change. Pass one file for each active task. From the code repository
root, check the prepared files with:

```bash
DATA_DIR=../IRIS-OPD-data/train/reference
python train.py --config configs/opd.json \
  --understanding "$DATA_DIR/understanding.jsonl" \
  --generation "$DATA_DIR/generation.jsonl" \
  --editing "$DATA_DIR/editing.jsonl" --check-data
```

`--check-data` validates records and image paths without loading models or teacher
services. Use the same `--config` and, for KD, `--state-source` as the intended
training run so that SFT and target-state KD also check for required answers and
target images. Omit a task argument to use fewer tasks. See [Training](../README.md#training)
for launch commands. Training reads records in file order and cycles back to the
start when a task file ends.

## Data format and examples

For your own data, use one UTF-8 JSONL file per task and one JSON object per line.
Image paths may be relative to that file or absolute.

For custom images, apply any EXIF/XMP orientation to the pixels and remove the
orientation metadata. Composite transparency onto a white background and save
as RGB before training. This keeps image orientation and background consistent
between the student and teachers.

| Field | Description |
|:--|:--|
| `id` | Optional identifier, unique within the file |
| `prompt` | Question, generation prompt, or editing instruction |
| `images` | Exactly one input image for understanding/editing; omitted for generation |
| `answer` | Understanding target text; required for SFT and target-state KD |
| `target` | Generation/editing target image; required for SFT and target-state KD |

OPD and student-state KD can read records without `answer` or `target`. Keep the
downloaded records and their image references intact when using the released data.

**Understanding**

```json
{"id":"u1","prompt":"What is the total?","images":["images/chart.png"],"answer":"The total is 42."}
```

**Generation**

```json
{"id":"g1","prompt":"A red bicycle beside a brick wall.","target":"images/bicycle.png"}
```

**Editing**

```json
{"id":"e1","prompt":"Make the bicycle blue.","images":["images/red.png"],"target":"images/blue.png"}
```

The repository includes two runnable examples per task:
[understanding](examples/understanding.jsonl), [generation](examples/generation.jsonl),
and [editing](examples/editing.jsonl), with all referenced images in
[`examples/images/`](examples/images/). Use these files in the check command above
by setting `DATA_DIR=data/examples`.

## Sources

The reference data and examples derive from
[FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision),
[LLaVA-OneVision-1.5](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Instruct-Data),
[BLIP3o-60k](https://huggingface.co/datasets/BLIP3o/BLIP3o-60k), and
[OmniEdit](https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M).
Their source-specific terms apply; see the dataset's
[license and attribution](https://huggingface.co/datasets/hflqf88888/IRIS-OPD-data/blob/main/LICENSE.md).
