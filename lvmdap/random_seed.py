"""Derive repeatable random streams for fitting calls.

The run and fiber seeds support reproducible Monte Carlo measurements.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


run_random_seed = ContextVar('run_random_seed', default=None)


def resolve_random_seed(seed):
    """Use a supplied seed or derive the next seed for this DAP run.

    Stochastic fit routines request a new seed at each call unless their caller supplies one.

    Parameters
    ----------
    seed : int
        Seed for the stochastic fit, with run-level seeding when omitted.

    Returns
    -------
    int
        Explicit or run-derived random seed, or None when stochastic seeding is active.
    """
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
    """Use a fiber stream, including the legacy NumPy RNG used by FIT3D.

    The RSS worker assigns the random stream by stage and fiber so that scheduling does not
    choose the stream.

    Parameters
    ----------
    stage : str
        Processing phase identifying this diagnostic.
    fiber : int
        Fiber index for deterministic random draws.

    Yields
    ------
    None
        This routine returns no value.
    """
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
