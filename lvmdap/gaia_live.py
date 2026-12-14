"""Query and cache Gaia DR4 stars for one LVM exposure."""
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
FLAGS = ('gaia_star', 'gaia_star_scat', 'gaia_fg_dominated')


def query(ra, dec, gmax=16., nmax=20000, radius=gs.RADIUS_DEG):
    fields = ', '.join(f'g.{key} AS {key}' for key in CONE_COLUMNS)
    return (f'SELECT TOP {nmax} {fields} FROM {RELEASE}.gaia_source AS g '
            f"WHERE 1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{ra:.10f},{dec:.10f},{radius:.10f})) "
            f'AND g.phot_g_mean_mag < {gmax} ORDER BY phot_g_mean_mag ASC')


def validate_ids(column):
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
    request = urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='votable', QUERY=adql))
    with urlopen(archive.rstrip('/') + '/sync', request.encode('ascii'), timeout=timeout) as response:
        payload = response.read()
    rows = Table.read(BytesIO(payload), format='votable')
    rows.rename_columns(rows.colnames, [k.lower() for k in rows.colnames])
    return rows


def parameters_query(table, columns, ids=None):
    fields = ', '.join(('source_id', *columns))
    if ids is None:
        return f'SELECT TOP 0 {fields} FROM {RELEASE}.{table}'
    selected = ','.join(map(str, ids))
    distinct = 'DISTINCT ' if table == 'nss_multiplicity' else ''
    return f'SELECT {distinct}{fields} FROM {RELEASE}.{table} WHERE source_id IN ({selected})'


def probe_schema(archive=ARCHIVE, timeout=300):
    """Check all requested DR4 projections without downloading catalog rows."""
    queries = [(query(0., 0., nmax=0), CONE_COLUMNS)]
    queries.extend((parameters_query(table, columns), ('source_id', *columns))
                   for table, columns in PARAMETERS.items())
    for adql, columns in queries:
        missing = set(columns) - set(tap(archive, adql, timeout).colnames)
        if missing:
            raise ValueError(f'Gaia DR4 query missing columns: {sorted(missing)}')


def split_catalog(archive, adql, timeout):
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
    keys = gs.SOURCE_COLUMNS+gs.AP_COLUMNS
    return normalize(Table({k:np.empty(0,dtype=('i8' if k=='source_id' else 'S41'
                           if k in ('flags_gspspec','phot_variable_flag') else 'f8')) for k in keys}))


def atomic_write(path, write):
    tmp = path.with_name(f'.{uuid4().hex}.{path.name}')
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def cache_directory(args):
    return Path(args.gaia_cache_dir or '~/.cache/lvmdap/gaia/gaiadr4').expanduser()


def cache_paths(directory, expnum, gmax, radius, nmax):
    stem = f'{expnum:08d}_g{gmax!r}_r{radius:.10f}_n{nmax}_{RELEASE}_gaia'
    return directory/(stem+'.ecsv')


def cache_hit(directory, expnum, ra, dec, gmax, radius, nmax):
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
            hit = cached(cat, query(ra, dec, upper_g, cap, upper_r))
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


def cached(cat, adql):
    if not cat.is_file():
        return None
    rows = Table.read(cat, format='ascii.ecsv')
    if (rows.meta.get('QUERY') != adql or rows.meta.get('GAIAREL') != RELEASE
            or any(not rows.meta.get(key) for key in CACHE_KEYS)):
        return None
    return normalize(rows, keep_meta=True)


def acquire(args, expnum, ra, dec, code_version):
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
    return dict(gaia_catalog_cache=cat.name,
                gaia_catalog_sha256=sha256(cat.read_bytes()).hexdigest(),
                gaia_cache_bytes=cat.stat().st_size)


def exposure_geometry(path):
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
            return predict_pairs(rows, wave, stellar, error, bad, continuum / scale, fi, si, library=library)

        pairs, fibers = gs.match(pt, rows, continuum, limits['F_stat'], limits['F_scat'],
                                 seeing=seeing, dominated=float(args.gaia_frac_dominated),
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
    from lvmdap.step3_refine import status_hdu

    return status_hdu(table, name, extra_signed=FLAGS)


HEADER_KEYS = dict(gaia_status='GAIASTAT', gaia_incomplete='GAIAINC', gaia_truncated='GAIATRNC',
                   G_lim_stat='GLIMSTAT', G_lim_scat='GLIMSCAT', gaia_seeing='GAIASEE',
                   gaia_seeing_source='GAIASEES', gaia_archive='GAIATAP', gaia_release='GAIAREL',
                   gaia_query_date='GAIADATE', gaia_catalog_cache='GAIACAT',
                   gaia_catalog_sha256='GAIACSHA')


def write_header(header, info):
    for key, card in HEADER_KEYS.items():
        value = info[key]
        if isinstance(value, float) and not np.isfinite(value):
            value = 'NaN'
        header[card] = value
