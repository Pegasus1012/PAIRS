"""Response features and bounded adapter used by the archived PushT runs."""
import numpy as np
import torch

def pusht_response_features(context):
    """Expand observable command/displacement history with geometry terms."""
    value = np.asarray(context, dtype=np.float32)
    steps = value.reshape(value.shape[0], -1, 4)
    command, displacement = steps[..., :2], steps[..., 2:]
    dot = np.sum(command * displacement, axis=-1, keepdims=True)
    cross = (
        command[..., :1] * displacement[..., 1:2]
        - command[..., 1:2] * displacement[..., :1]
    )
    command_norm = np.linalg.norm(command, axis=-1, keepdims=True)
    displacement_norm = np.linalg.norm(displacement, axis=-1, keepdims=True)
    denominator = np.maximum(command_norm * displacement_norm, 1e-6)
    cosine, sine = dot / denominator, cross / denominator
    engineered = np.concatenate(
        [dot, cross, command_norm, displacement_norm, cosine, sine], axis=-1
    ).reshape(value.shape[0], -1)
    return np.concatenate([value.reshape(value.shape[0], -1), engineered], axis=-1)

class PushTResponseAngleNet(torch.nn.Module):
    """Predict a bounded action-compensation angle from response history."""

    def __init__(self, context_dim=12, hidden_dim=64, angle_limit=60.0):
        super().__init__()
        self.angle_limit = float(angle_limit)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(context_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, context):
        return self.angle_limit * torch.tanh(self.net(context).squeeze(-1))
