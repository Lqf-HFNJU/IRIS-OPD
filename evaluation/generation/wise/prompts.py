# Prompt reference: https://github.com/PKU-YuanGroup/WISE/blob/main/vllm_eval.py
# Thanks to the WISE authors for their contributions.
"""Compose WISE-Verified requests from the benchmark's downloaded protocol."""

SYSTEM = "You are a professional text-to-image quality auditor. Evaluate the image strictly according to the protocol."


def messages(metadata, image, protocol):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": protocol.format(
                        prompt=metadata["Prompt"], explanation=metadata["Explanation"]
                    ),
                },
                {"type": "image_url", "image_url": {"url": image}},
            ],
        },
    ]
