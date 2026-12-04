"""KD uses fixed student states or states constructed from prepared targets."""
from .opd import OPD


class KD(OPD):
    def __init__(self, context):
        super().__init__(context)
        self.state_source = context.config["state_source"]
        if self.state_source not in {"student", "target"}:
            raise ValueError("KD state_source must be student or target")
