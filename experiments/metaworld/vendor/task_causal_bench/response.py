"""Hidden action-response maps used by the v2 mechanism benchmarks.

The maps represent an episode-constant calibration error between the commanded
and physical Cartesian controller frames.  They preserve action dimension and
budget.  A privileged oracle may invert the map; ordinary agents must infer it
from observed response to a probe.
"""

from __future__ import annotations

import numpy as np


def coupling_to_angle_degrees(value: float, *, scale: float = 70.0) -> float:
    """Map positive calibration codes around one to signed yaw angles."""

    return (float(value) - 1.0) * float(scale)


def rotate_xy(action, angle_degrees: float):
    """Rotate Cartesian x/y commands without modifying other action fields."""

    result = np.asarray(action, dtype=np.float32).copy()
    if result.shape[-1] < 2:
        raise ValueError("Cartesian response map requires at least two action dims")
    angle = np.deg2rad(float(angle_degrees))
    cosine, sine = np.cos(angle), np.sin(angle)
    x, y = result[..., 0].copy(), result[..., 1].copy()
    result[..., 0] = cosine * x - sine * y
    result[..., 1] = sine * x + cosine * y
    return np.clip(result, -1.0, 1.0)


def apply_response(action, mechanism_value: float, *, scale: float = 70.0):
    return rotate_xy(action, coupling_to_angle_degrees(mechanism_value, scale=scale))


def oracle_compensate(action, mechanism_value: float, *, scale: float = 70.0):
    result = np.asarray(action, dtype=np.float32).copy()
    angle = np.deg2rad(-coupling_to_angle_degrees(mechanism_value, scale=scale))
    cosine, sine = np.cos(angle), np.sin(angle)
    x, y = result[..., 0].copy(), result[..., 1].copy()
    result[..., 0] = cosine * x - sine * y
    result[..., 1] = sine * x + cosine * y
    # A rotated box-constrained command can leave [-1, 1] even when the
    # desired command was valid. Scale the whole planar vector, preserving its
    # direction, instead of independently clipping its components.
    peak = np.maximum(
        1.0,
        np.maximum(np.abs(result[..., 0]), np.abs(result[..., 1])),
    )
    result[..., 0] /= peak
    result[..., 1] /= peak
    return np.clip(result, -1.0, 1.0)
