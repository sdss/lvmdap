from contextvars import ContextVar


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
