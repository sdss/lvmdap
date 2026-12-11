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
from zipfile import ZipFile

from astropy.io import fits
from astropy.table import Table, vstack
import numpy as np

from lvmdap import gaia_stars as gs

RELEASE = 'gaiadr4'
CONE_COLUMNS = tuple(k for k in gs.SOURCE_COLUMNS if k not in ('has_xp_continuous', 'non_single_star'))
GSPC_COLUMNS = ('r_jkc_flux', 'r_sdss_flux')
XP_BASIS = 'value_added'
PARAMETERS = {
    'ap_xp': tuple(k for k in gs.AP_COLUMNS if '_gspphot' in k),
    'ap_rvs': tuple(k for k in gs.AP_COLUMNS if '_gspspec' in k),
    'xp_summary': (),
    'nss_multiplicity': (),
    'synthetic_photometry_gspc': GSPC_COLUMNS,
}
ARCHIVE = 'https://gea.esac.esa.int/tap-server/tap'
DATALINK = 'https://gea.esac.esa.int/data-server/data'
SAMPLING = np.arange(336., 1021., 2.)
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
    for key in (*gs.AP_COLUMNS, *GSPC_COLUMNS):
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
            except ReleaseUnavailable:
                raise
            except Exception:
                if attempt == 2:
                    raise
                sleep(2**attempt)
    finally:
        socket.setdefaulttimeout(previous)


def normalize(rows, *, keep_meta=False):
    rows = rows.copy()
    rows.rename_columns(rows.colnames, [k.lower() for k in rows.colnames])
    missing = set(gs.SOURCE_COLUMNS+gs.AP_COLUMNS+list(GSPC_COLUMNS))-set(rows.colnames)
    if missing:
        raise ValueError('Gaia query missing columns: '+', '.join(sorted(missing)))
    result = {'source_id':validate_ids(rows['source_id'])}
    for key in gs.SOURCE_COLUMNS[1:]+gs.AP_COLUMNS+list(GSPC_COLUMNS):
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
    keys = gs.SOURCE_COLUMNS+gs.AP_COLUMNS+list(GSPC_COLUMNS)
    return normalize(Table({k:np.empty(0,dtype=('i8' if k=='source_id' else 'S41'
                           if k in ('flags_gspspec','phot_variable_flag') else 'f8')) for k in keys}))


def calibrate_xp(coefficients, ids, origin):
    from gaiaxpy import calibrate

    rows, sampling = calibrate(coefficients, sampling=SAMPLING, save_file=False,
                               release='dr4', basis_type=XP_BASIS, disable_info=True)
    if not np.array_equal(sampling, SAMPLING):
        raise ValueError('Unexpected GaiaXPy wavelength sampling')
    raw_ids = rows['source_id']
    if any(isinstance(i, (float, np.floating)) for i in raw_ids):
        raise ValueError('GaiaXPy returned floating-point source IDs')
    returned = validate_ids(np.asarray([int(i) for i in raw_ids], dtype=np.int64))
    if not np.isin(returned, ids).all():
        raise ValueError('GaiaXPy returned unexpected source IDs')
    if not len(returned):
        return empty_xp()
    flux, error = (np.asarray(list(rows[k]), dtype=float)*1e18 for k in ('flux', 'flux_error'))
    if flux.shape != (len(returned), len(SAMPLING)) or error.shape != flux.shape:
        raise ValueError('Unexpected GaiaXPy spectrum shape')
    return Table(dict(source_id=returned, flux=flux.astype('f4'), flux_error=error.astype('f4'),
                      xp_origin=np.full(len(returned), origin, dtype='U8')))


def datalink_coefficients(ids, timeout):
    import pandas as pd

    request = urlencode({
        'ID': ','.join(map(str, ids)), 'RELEASE': 'Gaia DR4',
        'DATA_STRUCTURE': 'DATAMODEL_GAIA', 'RETRIEVAL_TYPE': 'MEAN_SPECTRUM_XP',
        'FORMAT': 'csv', 'USE_ZIP_ALWAYS': 'true',
    })
    with urlopen(DATALINK, request.encode('ascii'), timeout=timeout) as response:
        payload = response.read()
    with ZipFile(BytesIO(payload)) as bundle:
        inputs = [name for name in bundle.namelist()
                  if Path(name).name.casefold().startswith('mean_spectrum_xp')
                  and name.casefold().endswith('.csv')]
        if not inputs:
            raise ValueError('Gaia DataLink returned no DR4 XP coefficient tables')
        return pd.concat([pd.read_csv(bundle.open(name), dtype={'source_id': 'int64'})
                          for name in inputs], ignore_index=True)


def fetch_xp(ids, args):
    pieces = []
    timeout = float(args.gaia_timeout)
    for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        try:
            raw = retry(lambda: datalink_coefficients(batch, timeout), timeout)
            pieces.append(calibrate_xp(raw, batch, 'DataLink'))
        except Exception as exc:
            warnings.warn(f'Gaia DR4 DataLink unavailable: {exc}')
            break
    xp = vstack(pieces, join_type='exact') if pieces else empty_xp()
    remaining = ids[~np.isin(ids, xp['source_id'])]
    session = getattr(args, 'xp_bulk_session', None)
    if len(remaining) and session is not None:
        from lvmdap.gaia_xp_bulk import coefficients

        try:
            rows = coefficients(remaining, cache_directory(args), session, timeout)
            if len(rows):
                xp = vstack([xp, calibrate_xp(rows, remaining, 'bulk')], join_type='exact')
        except Exception as exc:
            warnings.warn(f'Gaia DR4 bulk XP unavailable: {exc}')
    return xp


def empty_xp():
    return Table(dict(source_id=np.empty(0,'i8'),
                      flux=np.empty((0,len(SAMPLING)),'f4'),
                      flux_error=np.empty((0,len(SAMPLING)),'f4'),
                      xp_origin=np.empty(0,'U8')))


def xp_hdu(xp):
    hdu = fits.BinTableHDU(xp,name='GAIA_XP')
    hdu.header['XPBASIS'] = XP_BASIS
    hdu.header['WAVE0'] = SAMPLING[0]
    hdu.header['WAVESTEP'] = SAMPLING[1]-SAMPLING[0]
    hdu.header['NWAVE'] = len(SAMPLING)
    hdu.header['WAVEUNIT'] = 'nm'
    hdu.header['BUNIT'] = '1e-16 erg s-1 cm-2 Angstrom-1'
    return hdu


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
    return directory/(stem+'.ecsv'), directory/(stem+'_xp.fits')


def cache_hit(directory, expnum, ra, dec, gmax, radius, nmax):
    exact = cache_paths(directory, expnum, gmax, radius, nmax)
    candidates = [(exact, gmax, radius, nmax)]
    for cat in sorted(directory.glob(f'{expnum:08d}_g*_r*_n*_{RELEASE}_gaia.ecsv')):
        match = re.fullmatch(rf'.+_g([^_]+)_r([^_]+)_n(\d+)_{RELEASE}_gaia', cat.stem)
        if cat == exact[0] or match is None:
            continue
        try:
            larger_g, larger_r, cap = float(match[1]), float(match[2]), int(match[3])
        except ValueError:
            continue
        if larger_g >= gmax and larger_r >= radius:
            candidates.append(((cat, cat.with_name(cat.stem+'_xp.fits')), larger_g, larger_r, cap))
    for paths, upper_g, upper_r, cap in candidates:
        try:
            hit = cached(*paths, query(ra, dec, upper_g, cap, upper_r))
        except (OSError, KeyError, ValueError) as exc:
            warnings.warn(f'Ignoring invalid Gaia cache: {exc}')
            continue
        if hit is None:
            continue
        rows, xp = hit
        if paths != exact:
            mags = np.asarray(rows['phot_g_mean_mag'])
            # A truncated download is only complete strictly above its faintest
            # returned magnitude. Account for ties at the archive TOP boundary.
            if len(rows) >= cap and gmax > np.max(mags):
                continue
            delta = np.linalg.norm(gs.unit_vectors(rows['ra'], rows['dec']) -
                                   gs.unit_vectors([ra], [dec]), axis=1)
            rows = rows[(mags < gmax) & (delta <= gs.chord(radius))][:nmax]
            xp = xp[np.isin(xp['source_id'], rows['source_id'])]
        return rows, xp, paths
    return None


CACHE_KEYS = ('QUERY', 'DATE', 'ARCHIVE', 'GAIAREL', 'CODEVER', 'CACHEID')


def cached(cat, spectra, adql):
    if not (cat.is_file() and spectra.is_file()):
        return None
    catalog_hash = sha256(cat.read_bytes()).hexdigest()
    rows = Table.read(cat, format='ascii.ecsv')
    with fits.open(spectra, checksum=True) as hdus:
        ext = hdus['GAIA_XP']
        if (rows.meta.get('QUERY') != adql or rows.meta.get('GAIAREL') != RELEASE
                or any(not rows.meta.get(key) or rows.meta[key] != ext.header.get(key)
                       for key in CACHE_KEYS)
                or ext.header.get('CATSHA') != catalog_hash or ext.verify_checksum() != 1
                or ext.header.get('WAVE0') != SAMPLING[0]
                or ext.header.get('WAVESTEP') != SAMPLING[1] - SAMPLING[0]
                or ext.header.get('NWAVE') != len(SAMPLING)):
            return None
        xp = Table(ext.data)
        if 'xp_origin' not in xp.colnames or ext.header.get('XPBASIS') != XP_BASIS:
            return None
        xp['xp_origin'] = np.asarray(xp['xp_origin'], dtype='U8')
    rows = normalize(rows, keep_meta=True)
    ids = validate_ids(xp['source_id'])
    if (not np.isin(ids, rows['source_id'][rows['has_xp_continuous']]).all()
            or any(xp[key].shape != (len(ids), len(SAMPLING)) for key in ('flux', 'flux_error'))):
        return None
    xp['source_id'] = ids
    return rows, xp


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
            # Cache copies may omit the lock file. The pair is still checked
            # against the catalog digest, FITS checksum and shared identity.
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
            rows, xp, paths = hit
            return rows, xp, 'cache', cache_provenance(paths)
    if args.gaia_offline:
        raise RuntimeError('No matching Gaia cache in offline mode')

    cat, spectra = cache_paths(directory, expnum, gmax, radius, nmax)
    adql = query(ra, dec, gmax, nmax, radius)
    archive = args.gaia_tap_url
    timeout = float(args.gaia_timeout)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError('gaia_timeout must be positive and finite')
    start = perf_counter()
    rows = split_catalog(archive, adql, timeout)
    query_s = perf_counter() - start
    ids = rows['source_id'][rows['has_xp_continuous']]
    start = perf_counter()
    xp = fetch_xp(ids, args)
    xp_s = perf_counter() - start
    rows.meta.update(QUERY=adql, DATE=datetime.now(timezone.utc).isoformat(),
                     ARCHIVE=archive, GAIAREL=RELEASE, CODEVER=code_version,
                     CACHEID=uuid4().hex)
    directory.mkdir(parents=True, exist_ok=True)
    ext = xp_hdu(xp)
    for key in CACHE_KEYS:
        ext.header[key] = rows.meta[key]
    # The cache pair is accepted only when its shared identity, ECSV digest,
    # and FITS checksum match. An interrupted write is a cache miss.
    atomic_write(cat, lambda path: rows.write(path, format='ascii.ecsv'))
    ext.header['CATSHA'] = sha256(cat.read_bytes()).hexdigest()
    atomic_write(spectra, lambda path: ext.writeto(path, checksum=True))
    print(f'# Gaia TAP {archive}: query {query_s:.2f} s, XP {xp_s:.2f} s', flush=True)
    return rows, xp, 'query', cache_provenance((cat, spectra))


def cache_provenance(paths):
    cat, spectra = paths
    return dict(gaia_catalog_cache=cat.name, gaia_xp_cache=spectra.name,
                gaia_catalog_sha256=sha256(cat.read_bytes()).hexdigest(),
                gaia_xp_sha256=sha256(spectra.read_bytes()).hexdigest(),
                gaia_cache_bytes=cat.stat().st_size + spectra.stat().st_size)


def predict(rows, xp):
    g = gs.G_ZERO*10**(-.4*gs.values(rows,'phot_g_mean_mag'))
    c = gs.values(rows,'bp_rp')
    bands = np.full((len(rows),len(gs.FLUX)),np.nan)
    lookup = {int(s):i for i,s in enumerate(rows['source_id'])}
    dst = np.array([lookup[int(s)] for s in xp['source_id']],dtype=np.intp)
    for j,(lo,hi) in enumerate(gs.BANDS):
        wave = 10*SAMPLING
        ix = (wave>=lo)&(wave<=hi)
        bands[dst,j] = np.trapz(xp['flux'][:,ix],wave[ix],axis=1)/(hi-lo)
    direct = (np.isfinite(bands)&(bands>0)).all(axis=1)
    source = np.full(len(rows),'G-only',dtype='U7')
    guess = np.repeat(g[:,None],len(gs.FLUX),axis=1)
    training = direct & np.isfinite(c) & (g>0)
    rms = np.full(len(gs.FLUX),np.nan)
    if training.sum()>=5 and np.ptp(c[training])>0:
        coeff = np.polyfit(c[training],np.log10(bands[training]/g[training,None]),1)
        use = np.isfinite(c)
        guess[use] = g[use,None]*10**(c[use,None]*coeff[0]+coeff[1])
        source[use] = 'colour'
        delta = np.log10(bands[training]/guess[training])
        rms = 1.4826*np.median(abs(delta-np.median(delta,axis=0)),axis=0)
    # Synthetic photometry supplies the approved red reference band.
    red = gs.values(rows, 'r_jkc_flux')
    alternate = gs.values(rows, 'r_sdss_flux')
    red = np.where(np.isfinite(red) & (red > 0), red, alternate)
    use = ~direct & np.isfinite(red) & (red > 0)
    guess[use, 2] = red[use] * 1e18
    source[use] = 'GSPC'
    guess[direct] = bands[direct]
    source[direct] = 'XP'
    for j,key in enumerate(gs.FLUX):
        rows[key] = guess[:,j].astype('f4')
    rows['flux_source'] = source
    origin = np.full(len(rows), '', dtype='U8')
    origin[dst] = xp['xp_origin']
    rows['xp_origin'] = origin
    rows['member_class'] = gs.cloud_members(rows)
    return rms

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
    x, y, z = np.mean(gs.unit_vectors(fibers['ra'][science], fibers['dec'][science]), axis=0)
    ra, dec = np.rad2deg(np.arctan2(y, x)) % 360, np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    return expnum, ra, dec, header


SETTINGS = dict(gaia_foreground=True, gaia_star_gmax=16., gaia_star_nmax=20000,
                gaia_tap_url=ARCHIVE, gaia_timeout=300., gaia_cache_dir=None, gaia_refresh=False,
                gaia_offline=False, gaia_star_seeing_arcsec=2., gaia_frac_dominated=.5,
                gaia_footprint=None, gaia_radius=gs.RADIUS_DEG)


def annotate(args, pt, wave, flux, error, bad, flux_scaling, code_version):
    start = perf_counter()
    info = dict(gaia_status='failed', gaia_error='', gaia_incomplete=False,
                gaia_truncated=False, G_lim_stat=np.nan, G_lim_scat=np.nan,
                gaia_seeing=np.nan, gaia_seeing_source='', gaia_archive='',
                gaia_release=RELEASE, gaia_query_date='', gaia_query='',
                gaia_catalog_cache='', gaia_xp_cache='', gaia_catalog_sha256='',
                gaia_xp_sha256='', gaia_n_stars=0, gaia_n_xp=0,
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
        continuum, limits = gs.limits(flux[:, band]*scale, error[:, band]*scale, bad[:, band])
        info.update(limits, gaia_incomplete=bool(limits['G_lim_stat'] > gmax))
        rows, xp, status, provenance = acquire(args, expnum, ra, dec, code_version)
        truncated = len(rows) >= nmax
        if truncated:
            warnings.warn(f'Gaia DR4 query reached TOP {nmax} for exposure {expnum}')
        rms = predict(rows, xp)
        pairs, fibers = gs.match(pt, rows, continuum, limits['F_stat'], limits['F_scat'],
                                 seeing=seeing, dominated=float(args.gaia_frac_dominated))
        info.update(gaia_status=status, gaia_truncated=truncated,
                    gaia_archive=rows.meta['ARCHIVE'], gaia_query_date=rows.meta['DATE'],
                    gaia_query=rows.meta['QUERY'], **provenance,
                    gaia_n_stars=len(rows), gaia_n_xp=len(xp),
                    gaia_spec_nonzero_flags=sum(bool(set(q[:13]) - set(b'0 '))
                                                for q in np.asarray(rows['flags_gspspec'], 'S41')))
        info.update({key+'_colour_MAD_dex': v for key, v in zip(gs.FLUX, rms)})
        size = provenance['gaia_cache_bytes']
        print(f'# Gaia {status}: {len(rows)} stars, {len(xp)} XP, {size} cache bytes', flush=True)
    except Exception as exc:
        info.update(gaia_status='failed', gaia_error=f'{type(exc).__name__}: {exc}'.encode('ascii', 'backslashreplace').decode('ascii'))
        warnings.warn(f"Gaia annotation unavailable: {info['gaia_error']}")
        rows, xp = empty_rows(), empty_xp()
        predict(rows, xp)
        pairs, fibers = gs.match(pt, rows, continuum, np.nan, np.nan)
        for key in ('n_gaia', 'n_gaia_scat'):
            fibers[key][:] = -1
    flags = {key: (np.asarray(fibers[key], dtype=np.int8) if info['gaia_status'] != 'failed'
                   else np.full(len(pt), -1, dtype=np.int8)) for key in FLAGS}
    for key in FLAGS[:2]:
        del fibers[key]
    fibers['gaia_fg_dominated'] = flags['gaia_fg_dominated']
    fibers['continuum_6000_6800'] = continuum
    print(f"# Gaia annotation completed in {perf_counter() - start:.2f} s "
          f"({info['gaia_status']})", flush=True)
    hdus = [fits.BinTableHDU(pairs, name='GAIA_STARS'), status_table(fibers, 'GAIA_FIBER'),
            xp_hdu(xp)]
    return flags, hdus, info


def status_table(table, name='PT'):
    from lvmdap.step3_refine import status_hdu

    return status_hdu(table, name, extra_signed=FLAGS)


HEADER_KEYS = dict(gaia_status='GAIASTAT', gaia_incomplete='GAIAINC', gaia_truncated='GAIATRNC',
                   G_lim_stat='GLIMSTAT', G_lim_scat='GLIMSCAT', gaia_seeing='GAIASEE',
                   gaia_seeing_source='GAIASEES', gaia_archive='GAIATAP', gaia_release='GAIAREL',
                   gaia_query_date='GAIADATE', gaia_catalog_cache='GAIACAT',
                   gaia_xp_cache='GAIAXP', gaia_catalog_sha256='GAIACSHA',
                   gaia_xp_sha256='GAIAXSHA')


def write_header(header, info):
    for key, card in HEADER_KEYS.items():
        value = info[key]
        if isinstance(value, float) and not np.isfinite(value):
            value = 'NaN'
        header[card] = value
