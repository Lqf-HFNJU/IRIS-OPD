# Copyright 2024 The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
"""Model components required by BAGEL."""

import sys
from transformers.utils import _LazyModule

_imports = {
    "configuration_siglip": ["SiglipConfig", "SiglipTextConfig", "SiglipVisionConfig"],
    "modeling_siglip": [
        "SiglipModel",
        "SiglipPreTrainedModel",
        "SiglipTextModel",
        "SiglipVisionModel",
        "SiglipForImageClassification",
    ],
}

sys.modules[__name__] = _LazyModule(__name__, __file__, _imports, module_spec=__spec__)
