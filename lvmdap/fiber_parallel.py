"""Ordered process workers for RSS fiber fits."""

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
    if value is None:
        value = os.environ.get('SLURM_CPUS_PER_TASK', '1')
    if not str(value).isdecimal() or int(value) < 1:
        raise ValueError('fiber_workers must be a positive integer')
    return int(value)


def _limit_native_pools():
    # The fallback covers the common Linux BLAS/OpenMP runtimes and both
    # OpenBLAS symbol conventions used by the NumPy and SciPy wheels.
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
    global _fiber_fit
    _fiber_fit = fit


def _fit_worker(index):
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
    try:
        with open(f'/proc/{pid}/smaps_rollup') as memory:
            for line in memory:
                if line.startswith('Pss:'):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _worker_pids():
    try:
        pid = os.getpid()
        with open(f'/proc/{pid}/task/{pid}/children') as children:
            return set(map(int, children.read().split()))
    except OSError:
        return set()


def fiber_results(fit, count, workers, stage):
    """Call fit(index), keeping a bounded number of results in flight."""
    if workers == 1 or count < 2:
        for index in range(count):
            yield fit(index)
        return

    workers = min(workers, count)
    profile = memory_diagnostics.enabled()
    original_children = _worker_pids() if profile else set()
    peak = 0

    def sample():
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
    from copy import deepcopy

    # Private mutable synthesis state, shared inherited template arrays.
    templates = {}
    for model in (master.models, master.ssp_nl_fit):
        for array in (model.flux_models, model.wavelength):
            templates[id(array)] = array
    return deepcopy(master, templates)
