"""FP32 exponential moving average of local FSDP parameter shards."""
from contextlib import contextmanager
import torch


class EMA:
    def __init__(self, model, decay=0.995):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be in (0, 1)")
        self.model, self.decay, self.updates = model, float(decay), 0
        self.shadow = {name: p.detach().float().clone() for name, p in model.named_parameters()
                       if p.requires_grad}

    @torch.no_grad()
    def update(self):
        live = dict(self.model.named_parameters())
        values = [live[name].detach().float() for name in self.shadow]
        torch._foreach_mul_(list(self.shadow.values()), self.decay)
        torch._foreach_add_(list(self.shadow.values()), values, alpha=1 - self.decay)
        self.updates += 1

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates,
                "shadow": {name: p.cpu() for name, p in self.shadow.items()}}

    def load_state_dict(self, state):
        if state["decay"] != self.decay or state["shadow"].keys() != self.shadow.keys():
            raise ValueError("EMA configuration or parameter names differ from checkpoint")
        for name, value in state["shadow"].items():
            if value.shape != self.shadow[name].shape:
                raise ValueError(f"EMA shard shape changed: {name}")
            self.shadow[name].copy_(value)
        self.updates = int(state["updates"])

    @contextmanager
    @torch.no_grad()
    def apply(self):
        saved = {}
        try:
            for name, p in self.model.named_parameters():
                if name in self.shadow:
                    saved[name] = p.detach().clone()
                    p.copy_(self.shadow[name])
            yield
        finally:
            for name, p in self.model.named_parameters():
                if name in saved:
                    p.copy_(saved[name])
