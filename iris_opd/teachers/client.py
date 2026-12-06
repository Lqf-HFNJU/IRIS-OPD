"""Tensor RPC client for explicitly configured frozen-teacher endpoints."""
from __future__ import annotations

import io
import itertools
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

PROTOCOL = "iris-opd-teacher-v1"
MAX_REQUEST_BYTES = 16 * 1024**2
MAX_REPLY_BYTES = 512 * 1024**2


class InvalidTeacherSignal(ValueError):
    """This response cannot supply an aligned understanding target."""


def encode(value):
    import torch
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def decode(payload):
    import torch
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class TeacherClient:
    def __init__(self, endpoints, *, rank=0, timeout=1800):
        self.endpoints = {task: [urls] if isinstance(urls, str) else list(urls)
                          for task, urls in endpoints.items()}
        if (not self.endpoints or not set(self.endpoints) <= {"U", "G", "E"}
                or any(not urls or any(not isinstance(url, str) or not url for url in urls)
                       for urls in self.endpoints.values())):
            raise ValueError("Configure a nonempty endpoint list for each active teacher task")
        self.rank, self.timeout = int(rank), float(timeout)
        self.sequence = itertools.count()
        self.ordinals = {task: 0 for task in self.endpoints}
        self.lock = threading.Lock()
        self.opener = build_opener(ProxyHandler({}))

    def query(self, task, payload):
        if task not in self.endpoints:
            raise ValueError(f"No teacher endpoint configured for task {task}")
        with self.lock:
            number = next(self.sequence)
            ordinal = self.ordinals[task]
            self.ordinals[task] += 1
        request_id = f"{self.rank}:{number}"
        request = dict(payload, protocol=PROTOCOL, task=task, request_id=request_id)
        urls = self.endpoints[task]
        url = urls[(self.rank + ordinal) % len(urls)].rstrip("/") + "/query"
        payload_bytes = encode(request)
        if len(payload_bytes) > MAX_REQUEST_BYTES:
            raise ValueError("Teacher request exceeds the 16 MiB limit")
        for attempt in range(3):
            try:
                req = Request(url, data=payload_bytes,
                              headers={"Content-Type": "application/octet-stream"})
                with self.opener.open(req, timeout=self.timeout) as response:
                    size = int(response.headers.get("Content-Length", "-1"))
                    if not 0 <= size <= MAX_REPLY_BYTES:
                        raise ValueError("Missing or oversized teacher reply length")
                    raw = response.read(size + 1)
                break
            except HTTPError as error:
                if error.code != 503 or attempt == 2:
                    raise
            except (URLError, ConnectionError) as error:
                # Teacher queries are stateless, so a refused or dropped connection
                # (e.g. a restarting teacher) is safe to resend. Timeouts are not retried.
                if isinstance(getattr(error, "reason", None), TimeoutError) or attempt == 2:
                    raise
            time.sleep(min(0.5 * 2 ** attempt, 2.0))
        if len(raw) != size:
            raise ValueError("Incomplete teacher reply")
        result = decode(raw)
        if (not isinstance(result, dict) or result.get("protocol") != PROTOCOL
                or result.get("request_id") != request_id or result.get("task") != task):
            raise ValueError("Teacher reply does not match the request")
        if not result.get("ok"):
            raise RuntimeError("Teacher query failed: " + str(result.get("error")))
        return result

    @staticmethod
    def condition(row):
        prompt = row["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A teacher query needs a nonempty prompt")
        return {"prompt": prompt, "input_image_refs": list(row.get("input_image_refs", []))}

    def understanding(self, row, response_ids, *, max_new_tokens=None):
        import torch
        ids = torch.as_tensor(response_ids, dtype=torch.long, device="cpu").detach()
        if ids.ndim != 1:
            raise ValueError("response_ids must be one-dimensional")
        result = self.query("U", {"condition": self.condition(row), "response_ids": ids,
                                  "max_new_tokens": len(ids) if max_new_tokens is None
                                  else int(max_new_tokens)})
        if not result.get("valid", False):
            return {"valid": False, "invalid_reason": result.get("invalid_reason", "invalid response")}
        hidden = result.get("response_hidden")
        if not isinstance(hidden, torch.Tensor) or tuple(hidden.shape) != (len(ids), 8192):
            raise ValueError("Understanding teacher returned unaligned hidden states")
        if hidden.dtype != torch.bfloat16 or hidden.requires_grad or not bool(torch.isfinite(hidden).all()):
            raise ValueError("Understanding hidden states must be finite, detached BF16")
        if result.get("response_ids") != ids.tolist():
            raise ValueError("Understanding teacher changed the response token history")
        return {"valid": True, "response_hidden": hidden, "response_ids": result["response_ids"]}

    def image(self, task, row, state, sigma, image_shape):
        import torch
        from .coordinates import validate_state
        if task not in {"G", "E"}:
            raise ValueError("An image teacher task must be G or E")
        state = state.detach().to(device="cpu", dtype=torch.float32)
        state, sigma, shape = validate_state(state, float(sigma), image_shape)
        result = self.query(task, {"condition": self.condition(row), "state": state,
                                   "sigma": sigma, "image_shape": list(shape)})
        velocity = result.get("velocity")
        if (not isinstance(velocity, torch.Tensor) or velocity.shape != state.shape
                or velocity.dtype != torch.float32 or velocity.requires_grad
                or not bool(torch.isfinite(velocity).all())):
            raise ValueError("Image teacher returned an invalid BAGEL velocity target")
        return velocity

    def close(self):
        self.opener.close()
