# Copyright 2024 The Qwen Team and The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
"""Model components required by BAGEL."""

import sys
from transformers.utils import _LazyModule

_imports = {
    "configuration_qwen2": ["Qwen2Config"],
    "tokenization_qwen2": ["Qwen2Tokenizer"],
    "modeling_qwen2": ["Qwen2ForCausalLM", "Qwen2Model", "Qwen2PreTrainedModel"],
}

sys.modules[__name__] = _LazyModule(__name__, __file__, _imports, module_spec=__spec__)
