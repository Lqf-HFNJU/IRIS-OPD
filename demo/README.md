# Inference demos

## Environment Setup

Run these commands from the repository root. Install and activate the inference
environment once before running the examples:

```bash
# Skip installation if .venv-train was already created from the main README.
bash scripts/install.sh train .venv-train
source .venv-train/bin/activate
```

Download the trained [IRIS-OPD checkpoint](https://huggingface.co/hflqf88888/IRIS-OPD-7B)
to the directory used below. 
```bash
huggingface-cli download hflqf88888/IRIS-OPD-7B \
  --local-dir downloads/models/IRIS-OPD-7B
```

## Inference

All example images are in [`assets/`](assets/), and their questions and
instructions are in [`prompts/`](prompts/). Use `--prompt-file` for these files or
`--prompt "your instruction"` to enter text directly.

* Adding `--think` generates reasoning before the text answer or image.
* Each command writes `result.json`, along with `answer.txt` and `image.png` when applicable.


### Understanding

```bash
python -m demo.understanding \
  --model-path downloads/models/IRIS-OPD-7B \
  --images demo/assets/chart.png \
  --prompt-file demo/prompts/understanding.txt \
  --output outputs/understanding
```

```bash
python -m demo.understanding \
  --model-path downloads/models/IRIS-OPD-7B \
  --images demo/assets/album_sales.png \
  --prompt-file demo/prompts/understanding_think.txt \
  --think --max-new-tokens 2048 \
  --output outputs/understanding-think
```

### Generation

```bash
python -m demo.generation \
  --model-path downloads/models/IRIS-OPD-7B \
  --prompt-file demo/prompts/generation.txt \
  --seed 42 --resolution 1024 --steps 50 \
  --output outputs/generation
```

```bash
python -m demo.generation \
  --model-path downloads/models/IRIS-OPD-7B \
  --prompt-file demo/prompts/generation_think.txt \
  --think --seed 42 --resolution 1024 --steps 50 \
  --output outputs/generation-think
```

### Editing

```bash
python -m demo.editing \
  --model-path downloads/models/IRIS-OPD-7B \
  --images demo/assets/boot.jpg \
  --prompt-file demo/prompts/editing.txt \
  --seed 42 --steps 50 \
  --output outputs/editing
```

```bash
python -m demo.editing \
  --model-path downloads/models/IRIS-OPD-7B \
  --images demo/assets/seaside_building.jpg \
  --prompt-file demo/prompts/editing_think.txt \
  --think --seed 42 --steps 50 \
  --output outputs/editing-think
```

Understanding and editing accept multiple paths after `--images`. Use
`--device cuda:0` to choose a visible GPU. `--max-new-tokens` limits text generation;
an insufficient limit can truncate the reasoning or final answer.
It must be at least 1. `--steps` must be at least 2; generation `--resolution`
must be a multiple of 16 between 16 and 1024.

### Python API

Load once to run several prompts or tasks:

```python
from pathlib import Path
from iris_opd.inference import BAGELInference

prompts = Path("demo/prompts")
model = BAGELInference("downloads/models/IRIS-OPD-7B", device="cuda:0")

question = (prompts / "understanding_think.txt").read_text(encoding="utf-8").rstrip("\r\n")
answer = model.understand(
    ["demo/assets/album_sales.png"], question, think=True,
)
print(answer.text)

prompt = (prompts / "generation.txt").read_text(encoding="utf-8").rstrip("\r\n")
image = model.generate(prompt, seed=42)
image.image.save("generation.png")

instruction = (prompts / "editing_think.txt").read_text(encoding="utf-8").rstrip("\r\n")
edit = model.edit(
    ["demo/assets/seaside_building.jpg"], instruction, think=True, seed=42,
)
edit.image.save("editing.png")
print(edit.thinking)
```
