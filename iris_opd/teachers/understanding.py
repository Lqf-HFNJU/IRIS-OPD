"""Frozen Qwen2.5-VL-72B teacher forcing over BAGEL's shared vocabulary."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import torch
from .client import InvalidTeacherSignal

HEAD_COLUMNS = 152064
HIDDEN_SIZE = 8192
TOKENIZER_COLUMNS = 151665


def raw_token_bytes(tokenizer, token_ids, padding_ids):
    """Decode ByteLevel pieces without re-tokenizing the student response."""
    base = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    decoder = {chr(value): value for value in base}
    decoder.update({chr(256 + i): value
                    for i, value in enumerate(v for v in range(256) if v not in base)})
    added = set(tokenizer.get_added_vocab().values())
    parts = []
    for token_id in token_ids:
        token_id = int(token_id)
        piece = tokenizer.convert_ids_to_tokens(token_id)
        if piece is None:
            if token_id in padding_ids:
                parts.append(b"")
                continue
            raise InvalidTeacherSignal(f"Unmapped response token {token_id}")
        try:
            parts.append(piece.encode("utf8") if token_id in added
                         else bytes(decoder[char] for char in piece))
        except KeyError as error:
            raise InvalidTeacherSignal(f"Invalid ByteLevel token {token_id}") from error
    return b"".join(parts)


def build_inputs(condition, response_ids, processor, student, *, context_budget=32768,
                 max_new_tokens=None):
    """Process the multimodal prefix, then append unchanged response token IDs."""
    from PIL import Image
    ids = [int(value) for value in response_ids]
    if not ids:
        raise InvalidTeacherSignal("Empty student response")
    if max_new_tokens is not None and len(ids) > max_new_tokens:
        raise ValueError("Response exceeds max_new_tokens")
    has_eos = ids[-1] == student.eos_token_id
    if student.eos_token_id in ids[:-1]:
        raise ValueError("Response contains EOS before its final token")
    body_ids = ids[:-1] if has_eos else ids
    tokenizer = processor.tokenizer
    placeholders = {value for value in (
        tokenizer.convert_tokens_to_ids(name)
        for name in ("<|image_pad|>", "<|video_pad|>", "<|vision_pad|>",
                     "<|vision_start|>", "<|vision_end|>")) if value is not None}
    if placeholders.intersection(body_ids):
        raise InvalidTeacherSignal("Response contains native vision placeholder tokens")
    padding_ids = frozenset(range(TOKENIZER_COLUMNS, HEAD_COLUMNS))
    body = raw_token_bytes(student, body_ids, padding_ids).decode("utf8", errors="replace")
    refs = condition.get("input_image_refs", [])
    if len(refs) != 1:
        raise ValueError("Understanding requires exactly one input image")
    with Image.open(Path(refs[0])) as source:
        image = source.convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": condition["prompt"]}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    trimmed = text.rstrip()
    if trimmed.endswith("<think>") and body.lstrip().startswith("<think>"):
        text = trimmed[:-len("<think>")]
    if condition["prompt"] not in text:
        raise ValueError("The teacher template omitted or changed the prompt")
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=False)
    prefix_length = int(inputs["input_ids"].shape[1])
    if has_eos and tokenizer.eos_token_id != student.eos_token_id:
        raise ValueError("Teacher and student EOS tokens differ")
    aligned_ids = list(body_ids) + ([tokenizer.eos_token_id] if has_eos else [])
    for key, fill in (("input_ids", None), ("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key not in inputs:
            continue
        prefix = inputs[key]
        if tuple(prefix.shape) != (1, prefix_length):
            raise ValueError(f"Unexpected prefix sequence shape for {key}")
        suffix = (torch.tensor([aligned_ids], dtype=prefix.dtype) if fill is None
                  else prefix.new_full((1, len(aligned_ids)), fill))
        inputs[key] = torch.cat((prefix, suffix), dim=1)
    if int(inputs["input_ids"].shape[1]) > context_budget:
        raise ValueError("The complete multimodal sequence exceeds the teacher context budget")
    return inputs, aligned_ids, prefix_length


def load_teacher_head(model_dir):
    """Load the frozen output projection locally; it is not transferred over RPC."""
    from safetensors import safe_open
    root = Path(model_dir)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    with safe_open(str(root / index["weight_map"]["lm_head.weight"]),
                   framework="pt", device="cpu") as weights:
        head = weights.get_tensor("lm_head.weight")
    if tuple(head.shape) != (HEAD_COLUMNS, HIDDEN_SIZE):
        raise ValueError("The understanding teacher must have a 152064 x 8192 output head")
    return head.to(torch.bfloat16).requires_grad_(False)


class UnderstandingTeacher:
    def __init__(self, model_dir, student_model_dir, *, device="cuda:0", context_budget=32768,
                 max_memory_gib=None):
        from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration
        self.device = torch.device(device)
        self.context_budget = int(context_budget)
        self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.student = AutoTokenizer.from_pretrained(str(student_model_dir), local_files_only=True,
                                                    trust_remote_code=False)
        vocabulary = self.student.get_vocab()
        ids = set(vocabulary.values())
        if (len(ids) != TOKENIZER_COLUMNS or min(ids) != 0
                or max(ids) != TOKENIZER_COLUMNS - 1):
            raise ValueError("Unexpected BAGEL tokenizer vocabulary")
        if vocabulary != self.processor.tokenizer.get_vocab():
            raise ValueError("Student and understanding teacher must share token IDs")
        placement = {}
        if max_memory_gib is not None:
            limit = float(max_memory_gib)
            if not math.isfinite(limit) or limit <= 0 or torch.cuda.device_count() < 1:
                raise ValueError("max_memory_gib requires a positive budget and visible GPUs")
            placement["max_memory"] = {
                index: int(limit * 1024 ** 3) for index in range(torch.cuda.device_count())}
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.bfloat16,
            device_map="auto", attn_implementation="sdpa", **placement)
        self.model.requires_grad_(False).eval()
        if tuple(self.model.lm_head.weight.shape) != (HEAD_COLUMNS, HIDDEN_SIZE):
            raise ValueError("Unexpected understanding-teacher output head")
        if "pixel_values" not in inspect.signature(self.model.model.forward).parameters:
            raise RuntimeError("Install the teacher environment with native multimodal inner forward support")
        text_config = self.model.config.get_text_config()
        if int(text_config.vocab_size) != HEAD_COLUMNS:
            raise ValueError("Understanding teacher vocabulary size differs from BAGEL")

    @torch.inference_mode()
    def __call__(self, request):
        inputs, response_ids, prefix_length = build_inputs(
            request["condition"], request["response_ids"], self.processor, self.student,
            context_budget=self.context_budget, max_new_tokens=request.get("max_new_tokens"))
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        output = self.model.model(**inputs, use_cache=False, return_dict=True,
                                  output_hidden_states=False, output_attentions=False)
        count = len(response_ids)
        hidden = output.last_hidden_state[0, prefix_length - 1:prefix_length - 1 + count]
        if tuple(hidden.shape) != (count, HIDDEN_SIZE) or hidden.dtype != torch.bfloat16:
            raise ValueError("Understanding hidden states do not match the response rows")
        if not bool(torch.isfinite(hidden).all()):
            raise FloatingPointError("Understanding teacher returned non-finite hidden states")
        return {"valid": True, "response_hidden": hidden.detach().cpu().contiguous(),
                "response_ids": response_ids}
