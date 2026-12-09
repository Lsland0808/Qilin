"""Small diagnostics for non-finite values in VLM training."""

import torch


class NonFiniteVLM(RuntimeError):
    def __init__(self, stage, value):
        flat = value.detach().flatten()
        bad = (~torch.isfinite(flat)).nonzero().flatten()
        self.details = {
            "stage": stage,
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "first_bad_offset": int(bad[0]),
            "first_bad": str(flat[bad[0]].item()),
            "nan_count": int(torch.isnan(flat).sum()),
            "inf_count": int(torch.isinf(flat).sum()),
        }
        super().__init__(f"Non-finite VLM {stage}: {self.details}")


def require_finite(stage, value):
    if not torch.isfinite(value.detach()).all().item():
        raise NonFiniteVLM(stage, value)
