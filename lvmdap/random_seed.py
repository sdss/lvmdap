from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


run_random_seed = ContextVar('run_random_seed', default=None)


def resolve_random_seed(seed):
    """Use a supplied seed or derive the next seed for this DAP run."""
    if seed is not None:
        return seed
    state = run_random_seed.get()
    if state is None:
        return None
    base, count = state
    run_random_seed.set((base, count + 1))
    return (base + count) % (2**32)


@contextmanager
def fiber_random_state(stage, fiber):
    """Use a fiber stream, including the legacy NumPy RNG used by FIT3D."""
    state = run_random_seed.get()
    if state is None:
        yield
        return
    base = state[0]
    seed = int(np.random.SeedSequence([base, stage, fiber]).generate_state(1)[0])
    token = run_random_seed.set((seed, 0))
    previous = np.random.get_state()
    np.random.seed(resolve_random_seed(None))
    try:
        yield
    finally:
        np.random.set_state(previous)
        run_random_seed.reset(token)
