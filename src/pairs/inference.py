"""Load the public tensor-only checkpoint derivatives."""
from pathlib import Path
import json
import numpy as np
import torch
from .core import PushTResponseAngleNet, pusht_response_features


class ResponseAdapter:
    def __init__(self, checkpoint):
        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.model = PushTResponseAngleNet(**payload["model_config"])
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.mean = torch.as_tensor(payload["context_mean"], dtype=torch.float32)
        self.std = torch.as_tensor(payload["context_std"], dtype=torch.float32)
        if not torch.isfinite(self.std).all() or not (self.std > 0).all():
            raise ValueError("Invalid checkpoint normalization")
        self.metadata = json.loads(payload["metadata_json"])

    @torch.inference_mode()
    def predict(self, context):
        context = np.asarray(context, dtype=np.float32)
        if context.ndim == 1:
            context = context[None]
        if context.ndim != 2 or context.shape[1] != 12 or not np.isfinite(context).all():
            raise ValueError("Expected finite [batch, 12] command/response features")
        x = torch.as_tensor(pusht_response_features(context))
        return self.model((x-self.mean)/self.std).numpy()
