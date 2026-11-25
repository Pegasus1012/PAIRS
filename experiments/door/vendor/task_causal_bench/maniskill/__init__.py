"""ManiSkill benchmark registrations.

Importing this module registers the environments with Gymnasium/ManiSkill.
"""

# SAPIEN calls enable_gpu while constructing a CUDA environment.  Populate its
# cache before importing either environment module so offline workers never
# attempt a GitHub download.
from task_causal_bench.physx_cache import ensure_offline_physx_gpu

ensure_offline_physx_gpu()

from .stack_cube_hidden_dynamics import (  # noqa: F401
    STACK_CUBE_TASK_CAUSAL_SPEC,
    StackCubeTaskCausalEnv,
)
from .push_cube_hidden_delay import (  # noqa: F401
    PUSH_CUBE_TASK_CAUSAL_SPEC,
    PushCubeTaskCausalEnv,
)

__all__ = [
    "STACK_CUBE_TASK_CAUSAL_SPEC",
    "StackCubeTaskCausalEnv",
    "PUSH_CUBE_TASK_CAUSAL_SPEC",
    "PushCubeTaskCausalEnv",
]
