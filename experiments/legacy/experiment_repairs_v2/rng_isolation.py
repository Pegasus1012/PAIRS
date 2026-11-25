"""Frozen checkpoint construction must not advance planner RNG streams."""
import functools
import random
import numpy as np
import torch


def preserve_rng(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            with torch.random.fork_rng():
                return function(*args, **kwargs)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
    return wrapped


def install_rng_isolation():
    import stable_worldmodel.doppler as doppler
    for name in ('PushTResponseAdapter','PushTResponseMatrixAdapter','PushTSystemIDAdapter'):
        cls = getattr(doppler, name, None)
        if cls is not None and not getattr(cls, '_repair_rng_isolated', False):
            cls.__init__ = preserve_rng(cls.__init__)
            cls._repair_rng_isolated = True
