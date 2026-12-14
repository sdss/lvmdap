"""Populate the shared Gaia DR4 cache without running a DAP fit.

The tools use the exposure footprint and the DAP cache to prefetch or report Gaia
catalogue status.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from pathlib import Path
from time import perf_counter, sleep

from lvmdap import __version__
from lvmdap.gaia_live import SETTINGS, acquire, atomic_write, cache_directory, exposure_geometry


FIELDS = ('expnum', 'status', 'archive', 'query_date', 'stars', 'seconds', 'error',
          'frame', 'gmax', 'radius', 'nmax')


def prefetch_frame(frame, exposure, options):
    """Acquire a Gaia catalogue for one selected exposure.

    Records the source and status needed by the prefetch inventory.

    Parameters
    ----------
    frame : str or pathlib.Path
        File path read or written by this routine.
    exposure : int
        Exposure identifier for the manifest record.
    options : argparse.Namespace
        Gaia prefetch arguments including cache settings.

    Returns
    -------
    dict
        Acquisition status for the exposure manifest.
    """
    start = perf_counter()
    expnum, ra, dec = exposure
    row = dict.fromkeys(FIELDS, '')
    row.update(frame=str(frame), expnum=expnum, gmax=str(options.gaia_star_gmax),
               radius=str(options.gaia_radius), nmax=str(options.gaia_star_nmax))
    try:
        if expnum == '':
            expnum, ra, dec, _ = exposure_geometry(frame)
        row['expnum'] = expnum
        stars, status, _ = acquire(options, expnum, ra, dec, str(__version__))
        row.update(status=status, archive=stars.meta['ARCHIVE'],
                   query_date=stars.meta['DATE'], stars=len(stars))
    except Exception as exc:
        row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    row['seconds'] = round(perf_counter() - start, 3)
    return row


def prefetch(options):
    """Prefetch Gaia catalogues for the requested exposures.

    Reads the previous inventory when available and records completed or failed requests.

    Parameters
    ----------
    options : argparse.Namespace
        Gaia prefetch arguments including cache settings.

    Returns
    -------
    int
        Command exit status, zero for success.

    Raises
    ------
    ValueError
        Reported for ``No lvmSFrame files found``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    directory = cache_directory(options)
    manifest = options.manifest or directory/'prefetch.csv'
    manifest.parent.mkdir(parents=True, exist_ok=True)
    records = {}

    def key(row):
        """Return the ordering key for a prefetch inventory row.

        The key orders the exposure status records before storage.

        Parameters
        ----------
        row : dict
            Manifest record for an exposure and query configuration.

        Returns
        -------
        tuple
            Manifest fields identifying a unique frame and query.
        """
        return tuple(str(row[name]) for name in ('frame', 'gmax', 'radius', 'nmax'))

    def write(path):
        """Write prefetch inventory rows to a temporary path.

        Used by the atomic file publisher for the status list.

        Parameters
        ----------
        path : str or pathlib.Path
            File path read or written by this routine.
        """
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records.values())

    if manifest.exists():
        with manifest.open(newline='') as stream:
            records.update((key(row), row) for row in csv.DictReader(stream))

    frames = []
    for path in options.paths:
        if path.is_dir():
            frames.extend(sorted(path.glob('lvmSFrame*.fits*')))
        else:
            frames.append(path)
    seen = set()
    jobs = []
    failed = False
    for frame in dict.fromkeys(path.resolve() for path in frames):
        request = (str(frame), str(options.gaia_star_gmax),
                   str(options.gaia_radius), str(options.gaia_star_nmax))
        if (records.get(request, {}).get('status') == 'failed'
                and not (options.retry_failed or options.gaia_refresh)):
            failed = True
            continue
        try:
            expnum, ra, dec, _ = exposure_geometry(frame)
        except Exception:
            expnum, ra, dec = '', None, None
        exposure = (expnum, ra, dec)
        if expnum != '' and exposure in seen:
            continue
        seen.add(exposure)
        jobs.append((frame, exposure))

    if not frames:
        raise ValueError('No lvmSFrame files found')
    with ProcessPoolExecutor(max_workers=options.jobs) as executor:
        pending = set()
        last_submit = None
        while jobs or pending:
            while jobs and len(pending) < options.jobs:
                if last_submit is not None:
                    sleep(max(0, options.pause - (perf_counter() - last_submit)))
                frame, exposure = jobs.pop(0)
                pending.add(executor.submit(prefetch_frame, frame, exposure, options))
                last_submit = perf_counter()
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                row = future.result()
                records[key(row)] = row
                atomic_write(manifest, write)
                print(f"{row['expnum']} {row['status']} {row['stars']}", flush=True)
                failed |= row['status'] == 'failed'
    return int(failed)


def main(argv=None):
    """The Gaia prefetch command requests catalogues for the input frames and records acquisition
    status.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line tokens for this invocation. Defaults to ``None``.

    Returns
    -------
    int
        Command exit status, zero for success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command', required=True)
    fetch = command.add_parser('prefetch')
    fetch.add_argument('paths', nargs='+', type=Path)
    fetch.add_argument('--manifest', type=Path)
    fetch.add_argument('--jobs', type=int, default=2)
    fetch.add_argument('--pause', type=float, default=2.)
    fetch.add_argument('--retry-failed', action='store_true')
    fetch.add_argument('--gaia-refresh', action='store_true')
    fetch.add_argument('--gaia-offline', action='store_true')
    for key, kind in (('gaia_cache_dir', Path), ('gaia_tap_url', str),
                      ('gaia_star_gmax', float), ('gaia_star_nmax', int), ('gaia_radius', float),
                      ('gaia_timeout', float)):
        fetch.add_argument('--' + key.replace('_', '-'), type=kind, default=SETTINGS[key])
    options = parser.parse_args(argv)
    if options.jobs < 1 or not 0 <= options.pause < float('inf'):
        parser.error('jobs must be positive and pause must be finite and nonnegative')
    if options.gaia_offline and options.gaia_refresh:
        parser.error('gaia-offline conflicts with gaia-refresh')
    return prefetch(options)


if __name__ == '__main__':
    raise SystemExit(main())
