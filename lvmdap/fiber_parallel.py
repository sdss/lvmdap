"""Ordered process workers for RSS fiber fits.

Workers inherit immutable template arrays while each fiber fit uses private mutable
fitting state.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from ctypes import CDLL, c_int
from multiprocessing import get_context
import os

from lvmdap import memory_diagnostics


_THREAD_ENV = (
    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
)
_fiber_fit = None
_worker_limiter = None


def worker_count(value=None):
    """Resolve and validate the RSS worker count.

    Uses the explicit input, the Slurm CPU count, or one worker.

    Parameters
    ----------
    value : int
        Requested number of concurrent fiber fits. Defaults to ``None``.

    Returns
    -------
    int
        Validated positive number of fiber-worker processes.

    Raises
    ------
    ValueError
        Reported for ``fiber_workers must be a positive integer``.
    """
    if value is None:
        value = os.environ.get('SLURM_CPUS_PER_TASK', '1')
    if not str(value).isdecimal() or int(value) < 1:
        raise ValueError('fiber_workers must be a positive integer')
    return int(value)


def _limit_native_pools():
    # The fallback covers the common Linux BLAS/OpenMP runtimes and both
    # OpenBLAS symbol conventions used by the NumPy and SciPy wheels.
    """Limit loaded numerical-library thread pools in a forked process.

    The worker uses these limits to avoid nested native-thread parallelism.

    Raises
    ------
    RuntimeError
        Reported for ``f'Cannot limit worker thread pool for {name}'``.
    """
    setters = {
        'openblas': ('openblas_set_num_threads', 'openblas_set_num_threads64_',
                     'scipy_openblas_set_num_threads', 'scipy_openblas_set_num_threads64_'),
        'mkl_rt': ('MKL_Set_Num_Threads', 'mkl_set_num_threads'),
        'blis': ('bli_thread_set_num_threads',),
        'libgomp': ('omp_set_num_threads',),
        'libomp': ('omp_set_num_threads',),
        'libiomp': ('omp_set_num_threads',),
        'flexiblas': ('flexiblas_set_num_threads',),
    }
    with open('/proc/self/maps') as maps:
        libraries = {fields[5].strip() for line in maps
                     if len(fields := line.split(maxsplit=5)) == 6 and fields[5].startswith('/')}
    limited = set()
    for path in sorted(libraries):
        name = os.path.basename(path).lower()
        for backend, names in setters.items():
            if backend not in name:
                continue
            library = CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
            for symbol in names:
                setter = getattr(library, symbol, None)
                if setter is not None:
                    setter.argtypes = [c_int]
                    setter.restype = None
                    setter(1)
                    limited.add(path)
                    break
            if path not in limited:
                raise RuntimeError(f'Cannot limit worker thread pool for {name}')


def _start_worker(fit):
    """Initialize private state for an RSS worker process.

    Stores the fitting callable and applies the native library thread limit.

    Parameters
    ----------
    fit : callable
        Per-fiber fitting function inherited by worker processes.

    Notes
    -----
    Updates module state through ``_fiber_fit``.
    """
    global _fiber_fit
    _fiber_fit = fit


def _fit_worker(index):
    """Evaluate the adopted fit callable for a fiber index.

    The ordered pool uses this entry point for each submitted row.

    Parameters
    ----------
    index : int
        Zero-based row or element selected for processing.

    Returns
    -------
    Any
        Callback result for one fiber, whose fields depend on the fit stage.

    Notes
    -----
    Updates module state through ``_worker_limiter``.
    """
    global _worker_limiter
    if _worker_limiter is None:
        for name in _THREAD_ENV:
            os.environ[name] = '1'
        os.environ['LVMDAP_MEM_PROFILE'] = '0'
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            _limit_native_pools()
            _worker_limiter = True
        else:
            _worker_limiter = threadpool_limits(limits=1)
    with open(os.devnull, 'w') as stream, redirect_stdout(stream):
        return _fiber_fit(index)


def _pss_kib(pid):
    """Read proportional set size for a process in KiB.

    The optional profile queries Linux process memory and tolerates missing counters.

    Parameters
    ----------
    pid : int
        Linux process identifier for memory accounting.

    Returns
    -------
    int
        Process memory in KiB from the Linux memory counters.
    """
    try:
        with open(f'/proc/{pid}/smaps_rollup') as memory:
            for line in memory:
                if line.startswith('Pss:'):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _worker_pids():
    """List the worker process IDs visible to the pool profiler.

    The memory diagnostics sample those processes together with the parent.

    Returns
    -------
    set
        Child process identifiers visible to the parent.
    """
    try:
        pid = os.getpid()
        with open(f'/proc/{pid}/task/{pid}/children') as children:
            return set(map(int, children.read().split()))
    except OSError:
        return set()


def fiber_results(fit, count, workers, stage):
    """Call fit(index), keeping a bounded number of results in flight.

    Stellar, emission and component fits use this iterator to collect results in input order.

    Parameters
    ----------
    fit : callable
        Independent fit function accepting one integer fiber index.
    count : int
        Number of spectrum rows in the stage.
    workers : int
        Number of forked fit processes, or one for serial evaluation.
    stage : str
        Stage label used in the memory diagnostic.

    Yields
    ------
    Any
        Callback result for one fiber, whose fields depend on the fit stage.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    if workers == 1 or count < 2:
        for index in range(count):
            yield fit(index)
        return

    workers = min(workers, count)
    profile = memory_diagnostics.enabled()
    original_children = _worker_pids() if profile else set()
    peak = 0

    def sample():
        """Record a memory sample for the active worker pool.

        The profiling path updates the peak parent and worker proportional set size.
        """
        nonlocal peak
        pids = (_worker_pids() - original_children) | {os.getpid()}
        peak = max(peak, sum(_pss_kib(pid) for pid in pids))

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('fork'),
                             initializer=_start_worker, initargs=(fit,)) as pool:
        indices = iter(range(count))
        pending = deque(pool.submit(_fit_worker, next(indices)) for _ in range(workers))
        if profile:
            sample()
        while pending:
            future = pending.popleft()
            if profile:
                while not wait([future], timeout=0.1).done:
                    sample()
                sample()
            row = future.result()
            next_index = next(indices, None)
            if next_index is not None:
                pending.append(pool.submit(_fit_worker, next_index))
            yield row

    if profile:
        print(f'# MEM {stage}: sampled parent + worker peak PSS={peak / 1024:.1f} MiB')


def copy_stellar_fit(master):
    """Copy mutable synthesis state for an independent fiber fit.

    Flux-model and wavelength arrays stay shared through the deepcopy memo.

    Parameters
    ----------
    master : StellarSynthesis
        Previously fitted synthesis state reused as the starting model.

    Returns
    -------
    StellarSynthesis
        Deep copy of the fit state sharing immutable template flux and wavelength arrays.
    """
    from copy import deepcopy

    # Private mutable synthesis state, shared inherited template arrays.
    templates = {}
    for model in (master.models, master.ssp_nl_fit):
        for array in (model.flux_models, model.wavelength):
            templates[id(array)] = array
    return deepcopy(master, templates)
