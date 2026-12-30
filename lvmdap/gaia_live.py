"""Query and cache Gaia DR4 stars for one LVM exposure.

The DAP uses the exposure footprint to read or query a Gaia DR4 catalogue and annotate
observed fibers with foreground-star predictions.
"""
from datetime import datetime, timezone
from fcntl import flock, LOCK_EX, LOCK_SH
from hashlib import sha256
from io import BytesIO
import re
from pathlib import Path
import socket
from time import perf_counter, sleep
from urllib.parse import urlencode
from urllib.request import urlopen
from uuid import uuid4
import warnings

from astropy.io import fits
from astropy.table import Table
import numpy as np

from lvmdap import gaia_stars as gs

RELEASE = 'gaiadr4'
CONE_COLUMNS = tuple(k for k in gs.SOURCE_COLUMNS if k not in ('has_xp_continuous', 'non_single_star'))
PARAMETERS = {
    'ap_xp': tuple(k for k in gs.AP_COLUMNS if '_gspphot' in k),
    'ap_rvs': tuple(k for k in gs.AP_COLUMNS if '_gspspec' in k),
    'xp_summary': (),
    'nss_multiplicity': (),
}
ARCHIVE = 'https://gea.esac.esa.int/tap-server/tap'
# Owner 2026-12-30: a reduced-again frame moves its centre by a fraction of an arcsec. The search
# radius exceeds the field by ~1 arcmin, so a cached cone this close holds the same fiber stars.
CENTER_TOLERANCE_ARCSEC = 5.0
CIRCLE = re.compile(r"CIRCLE\('ICRS',([-+.\d]+),([-+.\d]+),([-+.\d]+)\)")
FLAGS = ('gaia_star', 'gaia_star_scat', 'gaia_fg_dominated')


def query(ra, dec, gmax=16., nmax=20000, radius=gs.RADIUS_DEG):
    """Build a Gaia DR4 cone-search statement.

    Uses the centre and radius in degrees and filters by the requested G magnitude and row
    limit.

    Parameters
    ----------
    ra : float or array-like
        Right ascension in degrees.
    dec : float or array-like
        Declination in degrees.
    gmax : float
        Gaia G-magnitude upper limit for the catalogue. Defaults to ``16.0``.
    nmax : int
        Maximum number of Gaia catalogue rows requested. Defaults to ``20000``.
    radius : float
        Angular search radius in degrees. Defaults to ``gs.RADIUS_DEG``.

    Returns
    -------
    str
        ADQL for the magnitude-limited DR4 cone search.
    """
    fields = ', '.join(f'g.{key} AS {key}' for key in CONE_COLUMNS)
    return (f'SELECT TOP {nmax} {fields} FROM {RELEASE}.gaia_source AS g '
            f"WHERE 1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{ra:.10f},{dec:.10f},{radius:.10f})) "
            f'AND g.phot_g_mean_mag < {gmax} ORDER BY phot_g_mean_mag ASC')


def validate_ids(column):
    """Validate the Gaia source identifiers for matching.

    Accepts unique, positive, unmasked integer IDs in the signed 64-bit range.

    Parameters
    ----------
    column : array-like
        Catalogue column containing Gaia source identifiers.

    Returns
    -------
    numpy.ndarray of int64, shape (n_source,)
        Validated Gaia source identifiers.

    Raises
    ------
    ValueError
        Reported for ``Gaia source_id must be an unmasked integer column``, ``Gaia
        source_id exceeds int64 range``, ``Gaia source_id values must be positive and
        unique``.
    """
    data = np.ma.asarray(column)
    if data.dtype.kind not in 'iu' or np.any(np.ma.getmaskarray(data)):
        raise ValueError('Gaia source_id must be an unmasked integer column')
    if data.dtype.kind == 'u' and np.any(data > np.iinfo(np.int64).max):
        raise ValueError('Gaia source_id exceeds int64 range')
    ids = np.asarray(data,dtype=np.int64)
    if np.any(ids <= 0) or len(np.unique(ids)) != len(ids):
        raise ValueError('Gaia source_id values must be positive and unique')
    return ids


def tap(archive, adql, timeout):
    """Submit an ADQL query to the Gaia TAP sync endpoint.

    The response is parsed as VOTable and column names are normalized to lower case.

    Parameters
    ----------
    archive : str
        Base URL of the Gaia TAP archive.
    adql : str
        Gaia ADQL statement.
    timeout : float
        Timeout in seconds.

    Returns
    -------
    astropy.table.Table
        VOTable response with lower-case column names.
    """
    request = urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='votable', QUERY=adql))
    with urlopen(archive.rstrip('/') + '/sync', request.encode('ascii'), timeout=timeout) as response:
        payload = response.read()
    rows = Table.read(BytesIO(payload), format='votable')
    rows.rename_columns(rows.colnames, [k.lower() for k in rows.colnames])
    return rows


def parameters_query(table, columns, ids=None):
    """Build a DR4 source-parameter lookup query.

    Selects the requested columns for source IDs or requests a schema-only projection.

    Parameters
    ----------
    table : str
        Gaia release table queried for stellar parameters.
    columns : sequence
        Column names to include in the result.
    ids : array-like
        Integer Gaia source identifiers restricting the query. Defaults to ``None``.

    Returns
    -------
    str
        ADQL selecting the requested supplementary columns.
    """
    fields = ', '.join(('source_id', *columns))
    if ids is None:
        return f'SELECT TOP 0 {fields} FROM {RELEASE}.{table}'
    selected = ','.join(map(str, ids))
    distinct = 'DISTINCT ' if table == 'nss_multiplicity' else ''
    return f'SELECT {distinct}{fields} FROM {RELEASE}.{table} WHERE source_id IN ({selected})'


def probe_schema(archive=ARCHIVE, timeout=300):
    """Check all requested DR4 projections without downloading catalog rows.

    Not called within lvmdap.

    Parameters
    ----------
    archive : str
        Base URL of the Gaia TAP archive. Defaults to ``ARCHIVE``.
    timeout : float
        Timeout in seconds. Defaults to ``300``.

    Raises
    ------
    ValueError
        Reported for ``f'Gaia DR4 query missing columns: {sorted(missing)}'``.
    """
    queries = [(query(0., 0., nmax=0), CONE_COLUMNS)]
    queries.extend((parameters_query(table, columns), ('source_id', *columns))
                   for table, columns in PARAMETERS.items())
    for adql, columns in queries:
        missing = set(columns) - set(tap(archive, adql, timeout).colnames)
        if missing:
            raise ValueError(f'Gaia DR4 query missing columns: {sorted(missing)}')


def split_catalog(archive, adql, timeout):
    """Acquire Gaia catalogue rows and supplementary source columns.

    Merges the requested Gaia tables by source ID and normalizes them for the cache.

    Parameters
    ----------
    archive : str
        Base URL of the Gaia TAP archive.
    adql : str
        Gaia ADQL statement.
    timeout : float
        Timeout in seconds.

    Returns
    -------
    astropy.table.Table
        DR4 source rows merged with the requested supplementary columns.
    """
    rows = retry(lambda: tap(archive, adql, timeout), timeout)
    ids = validate_ids(rows['source_id'])
    for key in gs.AP_COLUMNS:
        rows[key] = (np.full(len(ids), b'', dtype='S41') if key == 'flags_gspspec'
                     else np.full(len(ids), np.nan))
    rows['has_xp_continuous'] = np.zeros(len(ids), bool)
    rows['non_single_star'] = np.zeros(len(ids), bool)
    memberships = {'xp_summary': 'has_xp_continuous', 'nss_multiplicity': 'non_single_star'}
    for start in range(0, len(ids), 1000):
        batch = ids[start:start + 1000]
        index = {source: start + position for position, source in enumerate(batch)}
        for table, columns in PARAMETERS.items():
            statement = parameters_query(table, columns, batch)
            part = retry(lambda: tap(archive, statement, timeout), timeout)
            returned = validate_ids(part['source_id'])
            position = np.array([index[source] for source in returned], dtype=np.intp)
            if table in memberships:
                rows[memberships[table]][position] = True
            for key in columns:
                if key == 'flags_gspspec':
                    rows[key][position] = np.asarray(np.ma.asarray(part[key]).filled(''), dtype='S41')
                else:
                    rows[key][position] = gs.values(part, key)
    return normalize(rows)


def retry(func, timeout=300):
    """Call a Gaia query with bounded retries.

    The routine sets a socket timeout during the call, waits between failed attempts and
    restores the old timeout.

    Parameters
    ----------
    func : callable
        Zero-argument callable that performs one attempt.
    timeout : float
        Timeout in seconds. Defaults to ``300``.

    Returns
    -------
    Any
        Successful callback result with its original type. The final exception propagates
        after exhausted retries.
    """
    previous = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(timeout)
        for attempt in range(3):
            try:
                return func()
            except Exception:
                if attempt == 2:
                    raise
                sleep(2**attempt)
    finally:
        socket.setdefaulttimeout(previous)


def normalize(rows, *, keep_meta=False):
    """Normalize catalogue columns and the Gaia source ID dtype.

    Converts masked values according to the numerical or text column conventions of the
    cache.

    Parameters
    ----------
    rows : astropy.table.Table
        Gaia query or cache rows to normalize.
    keep_meta : bool
        Carry over table metadata when normalizing catalogue fields. Defaults to ``False``.

    Returns
    -------
    astropy.table.Table
        Normalized Gaia rows, retaining input metadata only when requested.

    Raises
    ------
    ValueError
        Reported for ``'Gaia query missing columns: ' + ', '.join(sorted(missing))``.
    """
    rows = rows.copy()
    rows.rename_columns(rows.colnames, [k.lower() for k in rows.colnames])
    missing = set(gs.SOURCE_COLUMNS+gs.AP_COLUMNS)-set(rows.colnames)
    if missing:
        raise ValueError('Gaia query missing columns: '+', '.join(sorted(missing)))
    result = {'source_id':validate_ids(rows['source_id'])}
    for key in gs.SOURCE_COLUMNS[1:]+gs.AP_COLUMNS:
        col = np.ma.asarray(rows[key])
        if key in ('flags_gspspec','phot_variable_flag'):
            result[key] = np.asarray(col.filled(''),dtype='S41' if key=='flags_gspspec' else 'S16')
        elif key=='has_xp_continuous':
            if col.dtype.kind in 'SU':
                result[key] = np.isin(np.char.lower(np.asarray(col.filled(''),dtype='U8')),['true','1','t'])
            else:
                result[key] = np.asarray(col.filled(False),dtype=bool)
        else:
            result[key] = gs.values(rows,key)
    return Table(result, meta=rows.meta if keep_meta else None)


def empty_rows():
    """Create an empty catalogue in the normalized Gaia schema.

    The returned table supplies the expected columns even when no rows are available.

    Returns
    -------
    astropy.table.Table
        Zero-row table with the normalized Gaia schema.
    """
    keys = gs.SOURCE_COLUMNS+gs.AP_COLUMNS
    return normalize(Table({k:np.empty(0,dtype=('i8' if k=='source_id' else 'S41'
                           if k in ('flags_gspspec','phot_variable_flag') else 'f8')) for k in keys}))


def atomic_write(path, write):
    """Publish a file through a temporary sibling path.

    Calls the supplied write function and replaces the final path when it succeeds.

    Parameters
    ----------
    path : pathlib.Path
        Final location for the file.
    write : callable
        Callback that creates the supplied temporary sibling file.
    """
    tmp = path.with_name(f'.{uuid4().hex}.{path.name}')
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def cache_directory(args):
    """Resolve the Gaia catalogue directory.

    Uses the configured directory or the default per-user Gaia DR4 location and expands the
    home path.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    pathlib.Path
        Resolved parent directory for Gaia ECSV files.
    """
    return Path(args.gaia_cache_dir or '~/.cache/lvmdap/gaia/gaiadr4').expanduser()


def cache_paths(directory, expnum, gmax, radius, nmax):
    """Form the catalogue cache filename for an exposure.

    The name includes the magnitude, radius, row cap and Gaia release.

    Parameters
    ----------
    directory : str or pathlib.Path
        Location of the catalogue cache or cached file.
    expnum : int
        Exposure number used in product identifiers or cache keys.
    gmax : float
        Gaia G-magnitude upper limit for the catalogue.
    radius : float
        Angular search radius in degrees.
    nmax : int
        Maximum number of Gaia catalogue rows requested.

    Returns
    -------
    pathlib.Path
        Cache filename encoding exposure and query limits.
    """
    stem = f'{expnum:08d}_g{gmax!r}_r{radius:.10f}_n{nmax}_{RELEASE}_gaia'
    return directory/(stem+'.ecsv')


def cache_hit(directory, expnum, ra, dec, gmax, radius, nmax):
    """Find a cache entry that covers the requested cone and magnitude.

    Requires valid provenance and subsets a covering entry to the requested limits.

    Parameters
    ----------
    directory : str or pathlib.Path
        Location of the catalogue cache or cached file.
    expnum : int
        Exposure number used in product identifiers or cache keys.
    ra : float or array-like
        Right ascension in degrees.
    dec : float or array-like
        Declination in degrees.
    gmax : float
        Gaia G-magnitude upper limit for the catalogue.
    radius : float
        Angular search radius in degrees.
    nmax : int
        Maximum number of Gaia catalogue rows requested.

    Returns
    -------
    tuple
        Compatible catalogue rows and cache path, or None on a miss.
    """
    exact = cache_paths(directory, expnum, gmax, radius, nmax)
    candidates = [(exact, gmax, radius, nmax)]
    for cat in sorted(directory.glob(f'{expnum:08d}_g*_r*_n*_{RELEASE}_gaia.ecsv')):
        match = re.fullmatch(rf'.+_g([^_]+)_r([^_]+)_n(\d+)_{RELEASE}_gaia', cat.stem)
        if cat == exact or match is None:
            continue
        try:
            larger_g, larger_r, cap = float(match[1]), float(match[2]), int(match[3])
        except ValueError:
            continue
        if larger_g >= gmax and larger_r >= radius:
            candidates.append((cat, larger_g, larger_r, cap))
    for cat, upper_g, upper_r, cap in candidates:
        try:
            hit = cached(cat, query(ra, dec, upper_g, cap, upper_r), CENTER_TOLERANCE_ARCSEC)
        except (OSError, KeyError, ValueError) as exc:
            warnings.warn(f'Ignoring invalid Gaia cache: {exc}')
            continue
        if hit is None:
            continue
        rows = hit
        if cat != exact:
            mags = np.asarray(rows['phot_g_mean_mag'])
            # A truncated download is only complete strictly above its faintest
            # returned magnitude. Account for ties at the archive TOP boundary.
            if len(rows) >= cap and gmax > np.max(mags):
                continue
            delta = np.linalg.norm(gs.unit_vectors(rows['ra'], rows['dec']) -
                                   gs.unit_vectors([ra], [dec]), axis=1)
            rows = rows[(mags < gmax) & (delta <= gs.chord(radius))][:nmax]
        return rows, cat
    return None


CACHE_KEYS = ('QUERY', 'DATE', 'ARCHIVE', 'GAIAREL', 'CODEVER', 'CACHEID')


def same_query(stored, adql, tolerance=0.0):
    """Compare two cone queries, allowing a small offset between their centres.

    Everything except the centre (columns, release, limits and radius) must be identical.

    Parameters
    ----------
    stored, adql : str
        Stored and requested ADQL statements.
    tolerance : float
        Largest accepted separation between the centres, in arcsec.

    Returns
    -------
    bool
        Whether the stored query can replace the requested one.
    """
    if stored == adql:
        return True
    old, new = CIRCLE.search(stored or ''), CIRCLE.search(adql)
    if tolerance <= 0 or not old or not new or old[3] != new[3]:
        return False
    if CIRCLE.sub('', stored) != CIRCLE.sub('', adql):
        return False
    a, b = (gs.unit_vectors([float(m[1])], [float(m[2])]) for m in (old, new))
    return bool(np.linalg.norm(a - b) <= gs.chord(tolerance / 3600.0))


def cached(cat, adql, tolerance=0.0):
    """Read an ECSV table if its Gaia query and provenance match.

    Returns None for missing or incompatible cache entries.

    Parameters
    ----------
    cat : pathlib.Path
        ECSV cache entry path.
    adql : str
        Gaia ADQL statement.
    tolerance : float
        Accepted offset between the stored and requested centres, in arcsec.

    Returns
    -------
    astropy.table.Table or None
        Normalized catalogue when the ECSV metadata and the ADQL agree, or None.
    """
    if not cat.is_file():
        return None
    rows = Table.read(cat, format='ascii.ecsv')
    if (not same_query(rows.meta.get('QUERY'), adql, tolerance) or rows.meta.get('GAIAREL') != RELEASE
            or any(not rows.meta.get(key) for key in CACHE_KEYS)):
        return None
    return normalize(rows, keep_meta=True)


def acquire(args, expnum, ra, dec, code_version):
    """Load or retrieve the Gaia catalogue for one exposure.

    Validates options and coordinates access using the per-exposure cache lock.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    expnum : int
        Exposure number used in product identifiers or cache keys.
    ra : float or array-like
        Right ascension in degrees.
    dec : float or array-like
        Declination in degrees.
    code_version : str
        DAP version and revision string stored with Gaia provenance.

    Returns
    -------
    tuple
        Normalized Gaia catalogue, acquisition source string and cache provenance
        dictionary.

    Raises
    ------
    ValueError
        Reported for ``Invalid Gaia magnitude, radius or row limit``, ``gaia_refresh and
        gaia_offline are mutually exclusive``.
    """
    gmax, nmax = float(args.gaia_star_gmax), int(args.gaia_star_nmax)
    radius = round(float(args.gaia_radius), 10)
    if not np.isfinite(gmax) or not 0 < radius < 180 or nmax < 1:
        raise ValueError('Invalid Gaia magnitude, radius or row limit')
    if args.gaia_refresh and args.gaia_offline:
        raise ValueError('gaia_refresh and gaia_offline are mutually exclusive')
    directory = cache_directory(args)
    lock_path = directory/f'{expnum:08d}.lock'
    request = (args, directory, expnum, ra, dec, gmax, radius, nmax, code_version)
    if args.gaia_offline:
        if not lock_path.is_file():
            # Catalog publication is atomic even when copies omit the lock.
            return acquire_locked(*request)
        with lock_path.open('r') as lock:
            flock(lock, LOCK_SH)
            return acquire_locked(*request)
    directory.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        flock(lock, LOCK_EX)
        return acquire_locked(*request)


def acquire_locked(args, directory, expnum, ra, dec, gmax, radius, nmax, code_version):
    """Resolve an exposure catalogue while its cache is protected.

    Uses a matching entry unless refreshing, and writes newly retrieved catalogues with
    query provenance.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    directory : str or pathlib.Path
        Location of the catalogue cache or cached file.
    expnum : int
        Exposure number used in product identifiers or cache keys.
    ra : float or array-like
        Right ascension in degrees.
    dec : float or array-like
        Declination in degrees.
    gmax : float
        Gaia G-magnitude upper limit for the catalogue.
    radius : float
        Angular search radius in degrees.
    nmax : int
        Maximum number of Gaia catalogue rows requested.
    code_version : str
        DAP version and revision string stored with Gaia provenance.

    Returns
    -------
    tuple
        Normalized Gaia catalogue, cache or query source string, and cache provenance.

    Raises
    ------
    RuntimeError
        Reported for ``No matching Gaia cache in offline mode``.
    ValueError
        Reported for ``gaia_timeout must be positive and finite``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    if not args.gaia_refresh:
        hit = cache_hit(directory, expnum, ra, dec, gmax, radius, nmax)
        if hit is not None:
            rows, cat = hit
            return rows, 'cache', cache_provenance(cat)
    if args.gaia_offline:
        raise RuntimeError('No matching Gaia cache in offline mode')

    cat = cache_paths(directory, expnum, gmax, radius, nmax)
    adql = query(ra, dec, gmax, nmax, radius)
    archive = args.gaia_tap_url
    timeout = float(args.gaia_timeout)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError('gaia_timeout must be positive and finite')
    start = perf_counter()
    rows = split_catalog(archive, adql, timeout)
    query_s = perf_counter() - start
    rows.meta.update(QUERY=adql, DATE=datetime.now(timezone.utc).isoformat(),
                     ARCHIVE=archive, GAIAREL=RELEASE, CODEVER=code_version,
                     CACHEID=uuid4().hex)
    atomic_write(cat, lambda path: rows.write(path, format='ascii.ecsv'))
    print(f'# Gaia TAP {archive}: query {query_s:.2f} s', flush=True)
    return rows, 'query', cache_provenance(cat)


def cache_provenance(cat):
    """Describe a Gaia cache file by its name, size and digest.

    The metadata are carried into DAP foreground provenance.

    Parameters
    ----------
    cat : str or pathlib.Path
        Location of the catalogue cache or cached file.

    Returns
    -------
    dict
        File identity and provenance of the catalogue used.
    """
    return dict(gaia_catalog_cache=cat.name,
                gaia_catalog_sha256=sha256(cat.read_bytes()).hexdigest(),
                gaia_cache_bytes=cat.stat().st_size)


def exposure_geometry(path):
    """Read the exposure number, Gaia search centre and primary header.

    Uses finite BINRA and BINDEC in degrees when both are present. Otherwise it computes
    the mean direction of science positions in SLITMAP.

    Parameters
    ----------
    path : str or pathlib.Path
        FITS exposure with primary header and science SLITMAP positions in degrees.

    Returns
    -------
    tuple
        Exposure number, right ascension in degrees, declination in degrees, and a copy of
        the primary FITS header.

    Raises
    ------
    ValueError
        Reported for ``Missing valid exposure number``, ``No science SLITMAP positions``.
    """
    with fits.open(path) as hdus:
        header = hdus[0].header.copy()
        fibers = Table(hdus['SLITMAP'].data)
    expnum = int(header.get('EXPOSURE', header.get('EXPNUM')))
    if expnum < 0:
        raise ValueError('Missing valid exposure number')
    science = np.isfinite(fibers['ra']) & np.isfinite(fibers['dec'])
    if 'telescope' in fibers.colnames:
        science &= np.char.lower(np.char.strip(np.asarray(fibers['telescope'], 'U'))) == 'sci'
    if not science.any():
        raise ValueError('No science SLITMAP positions')
    bin_ra, bin_dec = header.get('BINRA'), header.get('BINDEC')
    if (isinstance(bin_ra, (float, int)) and isinstance(bin_dec, (float, int))
            and np.isfinite(bin_ra) and np.isfinite(bin_dec)):
        return expnum, float(bin_ra), float(bin_dec), header
    x, y, z = np.mean(gs.unit_vectors(fibers['ra'][science], fibers['dec'][science]), axis=0)
    ra, dec = np.rad2deg(np.arctan2(y, x)) % 360, np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    return expnum, ra, dec, header


SETTINGS = dict(gaia_foreground=True, gaia_star_gmax=16., gaia_star_nmax=20000,
                gaia_tap_url=ARCHIVE, gaia_timeout=300., gaia_cache_dir=None, gaia_refresh=False,
                gaia_offline=False, gaia_star_seeing_arcsec=2., gaia_frac_dominated=.5,
                gaia_footprint=None, gaia_radius=gs.RADIUS_DEG)


def annotate(args, pt, wave, flux, error, bad, flux_scaling, code_version, *, stellar, rsp_file):
    """Estimate and record Gaia foreground contributions for an exposure.

    The DAP uses the catalogue and stellar model to produce pointing-table diagnostics and
    Gaia extensions, recording lookup failures in the output status.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    pt : astropy.table.Table
        One row per observed fiber with sky positions in degrees and fiber identifiers.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    flux : numpy.ndarray, shape (n_fiber, n_wave)
        Observed RSS flux density in the DAP scaled units.
    error : numpy.ndarray, shape (n_fiber, n_wave)
        One-sigma error in the same units as flux.
    bad : array-like of bool, shape (n_fiber, n_wave)
        True for pixels that cannot contribute to the annotation.
    flux_scaling : float
        Multiplier by which the input flux density was scaled for the DAP fit.
    code_version : str
        DAP version and revision string stored with Gaia provenance.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    rsp_file : str or pathlib.Path
        Path to the stellar RSP template FITS file.

    Returns
    -------
    tuple
        Per-fiber Gaia flags, the GAIA_STARS and GAIA_FIBER extensions, and a
        provenance/status dictionary. Failed annotations use −1 for integer availability
        flags and NaN for unavailable flux fractions.

    Raises
    ------
    ValueError
        Reported for ``gaia_refresh and gaia_offline are mutually exclusive``, ``Gaia
        footprint exposure differs from input exposure``, ``Invalid Gaia magnitude or row
        limit``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    start = perf_counter()
    info = dict(gaia_status='failed', gaia_error='', gaia_incomplete=False,
                gaia_truncated=False, G_lim_stat=np.nan, G_lim_scat=np.nan,
                gaia_seeing=np.nan, gaia_seeing_source='', gaia_archive='',
                gaia_release=RELEASE, gaia_query_date='', gaia_query='',
                gaia_catalog_cache='', gaia_catalog_sha256='', gaia_n_stars=0,
                gaia_spec_nonzero_flags=0)
    continuum = np.full(len(pt), np.nan)
    try:
        if args.gaia_refresh and args.gaia_offline:
            raise ValueError('gaia_refresh and gaia_offline are mutually exclusive')
        expnum, ra, dec, header = exposure_geometry(args.gaia_footprint or args.lvm_file)
        if args.gaia_footprint:
            with fits.open(args.lvm_file) as hdus:
                input_exp = hdus[0].header.get('EXPOSURE', hdus[0].header.get('EXPNUM'))
            if input_exp is None or int(input_exp) != expnum:
                raise ValueError('Gaia footprint exposure differs from input exposure')
        seeing = header.get('GDRCOADD FWHMMED')
        valid_seeing = isinstance(seeing, (int, float)) and np.isfinite(seeing) and seeing > 0
        if not valid_seeing:
            seeing = float(args.gaia_star_seeing_arcsec)
        info.update(gaia_seeing=seeing,
                    gaia_seeing_source='GDRCOADD FWHMMED' if valid_seeing else 'gaia_star_seeing_arcsec')
        gmax, nmax = float(args.gaia_star_gmax), int(args.gaia_star_nmax)
        if not np.isfinite(gmax) or nmax < 1:
            raise ValueError('Invalid Gaia magnitude or row limit')
        band = (wave >= 6000) & (wave <= 6800)
        scale = 1e16 / flux_scaling
        _, limits = gs.limits(flux[:, band]*scale, error[:, band]*scale, bad[:, band])
        if stellar is not None:
            continuum, _ = gs.limits(stellar[:, band]*scale, error[:, band]*scale, bad[:, band])
        info.update(limits, gaia_incomplete=bool(limits['G_lim_stat'] > gmax))
        rows, status, provenance = acquire(args, expnum, ra, dec, code_version)
        truncated = len(rows) >= nmax
        if truncated:
            warnings.warn(f'Gaia DR4 query reached TOP {nmax} for exposure {expnum}')
        from lvmdap.gaia_photometry import load_rsp, predict_pairs

        library = load_rsp(rsp_file)

        def predict(fi, si):
            """Predict the foreground spectra for matched star-fiber pairs.

            Delegates to the selected template-library prediction path.

            Parameters
            ----------
            fi : array-like
                Zero-based fiber row for each candidate pair.
            si : array-like
                Zero-based Gaia source row for each candidate pair.

            Returns
            -------
            tuple
                Predicted band flux densities of shape (n_pairs, n_bands) and one method label per
                pair before aperture weighting.
            """
            return predict_pairs(rows, wave, stellar, error, bad, continuum / scale, fi, si, library=library)

        # Owner 2026-12-19: actual aperture size (binned frames: equal-area radius).
        radius = gs.fiber_radii(args.lvm_file, pt['fiberid'])
        if np.any(radius > gs.FIBER_RADIUS):
            print(f'# Gaia match: binned apertures, radius {np.min(radius):.1f}-'
                  f'{np.max(radius):.1f} arcsec', flush=True)
        pairs, fibers = gs.match(pt, rows, continuum, limits['F_stat'], limits['F_scat'],
                                 radius=radius, seeing=seeing, dominated=float(args.gaia_frac_dominated),
                                 predict_pairs=predict)
        info.update(gaia_status=status, gaia_truncated=truncated,
                    gaia_archive=rows.meta['ARCHIVE'], gaia_query_date=rows.meta['DATE'],
                    gaia_query=rows.meta['QUERY'], **provenance,
                    gaia_n_stars=len(rows),
                    gaia_spec_nonzero_flags=sum(bool(set(q[:13]) - set(b'0 '))
                                                for q in np.asarray(rows['flags_gspspec'], 'S41')))
        size = provenance['gaia_cache_bytes']
        print(f'# Gaia {status}: {len(rows)} stars, {size} cache bytes', flush=True)
    except Exception as exc:
        info.update(gaia_status='failed', gaia_error=f'{type(exc).__name__}: {exc}'.encode('ascii', 'backslashreplace').decode('ascii'))
        warnings.warn(f"Gaia annotation unavailable: {info['gaia_error']}")
        rows = empty_rows()
        pairs, fibers = gs.match(pt, rows, continuum, np.nan, np.nan)
        fibers['gaia_frac'][:] = np.nan
        for key in ('n_gaia', 'n_gaia_scat'):
            fibers[key][:] = -1
    flags = {key: (np.asarray(fibers[key], dtype=np.int8) if info['gaia_status'] != 'failed'
                   else np.full(len(pt), -1, dtype=np.int8)) for key in FLAGS}
    for key in FLAGS[:2]:
        del fibers[key]
    fibers['gaia_fg_dominated'] = flags['gaia_fg_dominated']
    fibers['continuum_6000_6800'] = continuum
    flags['gaia_frac'] = np.asarray(fibers['gaia_frac'])
    print(f"# Gaia annotation completed in {perf_counter() - start:.2f} s "
          f"({info['gaia_status']})", flush=True)
    hdus = [fits.BinTableHDU(pairs, name='GAIA_STARS'), status_table(fibers, 'GAIA_FIBER')]
    return flags, hdus, info


def status_table(table, name='PT'):
    """Serialize Gaia annotation status and flags.

    Creates the named table with DAP-compatible column formats.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    name : str
        Field or extension identifier used to label the output. Defaults to ``'PT'``.

    Returns
    -------
    fits.BinTableHDU
        Gaia status extension with signed flag columns.
    """
    from lvmdap.step3_refine import status_hdu

    return status_hdu(table, name, extra_signed=FLAGS)


HEADER_KEYS = dict(gaia_status='GAIASTAT', gaia_incomplete='GAIAINC', gaia_truncated='GAIATRNC',
                   G_lim_stat='GLIMSTAT', G_lim_scat='GLIMSCAT', gaia_seeing='GAIASEE',
                   gaia_seeing_source='GAIASEES', gaia_archive='GAIATAP', gaia_release='GAIAREL',
                   gaia_query_date='GAIADATE', gaia_catalog_cache='GAIACAT',
                   gaia_catalog_sha256='GAIACSHA')


def write_header(header, info):
    """Write Gaia provenance fields into a FITS header.

    The fields describe acquisition status and the catalogue used by the annotation.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    info : dict
        Gaia acquisition metadata to record in the FITS header.

    Notes
    -----
    May modify ``header`` in place.
    """
    for key, card in HEADER_KEYS.items():
        value = info[key]
        if isinstance(value, float) and not np.isfinite(value):
            value = 'NaN'
        header[card] = value
