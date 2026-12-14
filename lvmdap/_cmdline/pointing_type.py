"""Identify a Local Volume galaxy in an LVM exposure."""

import argparse
import csv
from fcntl import LOCK_EX, flock
import json
import math
from pathlib import Path
import sys

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy import units as u
from astroquery.exceptions import RemoteServiceError, TimeoutError as QueryTimeout
import numpy as np
from pyvo.dal.exceptions import DALServiceError
from requests.exceptions import RequestException
import yaml

from lvmdap import gaia_live
from lvmdap.gaia_velocity_lookup import cloud_map_region


LEGACY = Path(__file__).resolve().parents[2] / '_legacy'
SEED_CATALOG = LEGACY / 'lvm_LV_galaxies.csv'
GENERIC_YAML = LEGACY / 'lvm-dap_SN5_general_2.1.5.yaml'


def number(value):
    if np.ma.is_masked(value):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def lv_result(name, redshift, source):
    return dict(type='lv', name=name, redshift=redshift, source=source)


def other_result(source):
    return dict(type='other', name=None, redshift=None, source=source)


def in_table(rows, pointing, radius, z_max):
    candidates = []
    for row in rows:
        ra, dec, redshift = (number(row[key]) for key in ('ra', 'dec', 'redshift'))
        if (row.get('is_lv', '').lower() == 'false' or not abs(redshift) < z_max
                or not math.isfinite(ra) or not abs(dec) <= 90 or (ra == 0 and dec == 0)):
            continue
        candidates.append((ra, dec, redshift, row['name']))
    if not candidates:
        return None
    ra, dec, redshift, names = zip(*candidates)
    within = pointing.separation(SkyCoord(np.asarray(ra, float), np.asarray(dec, float), unit=u.deg)).deg <= radius
    matches = np.flatnonzero(within)
    if not matches.size:
        return None
    best = min(matches, key=lambda i: abs(redshift[i]))
    return lv_result(names[best], redshift[best], 'table')


def in_services(pointing, radius, z_max):
    from astroquery.ipac.ned import Ned
    from astroquery.simbad import Simbad

    simbad = Simbad()
    simbad.add_votable_fields('rvz_redshift')
    galaxies = simbad.query_region(pointing, radius=radius * u.deg, criteria="otype='G..'")
    best = None
    for galaxy in galaxies if galaxies is not None else ():
        name = str(galaxy['main_id'])
        redshift = number(galaxy['rvz_redshift'])
        source = 'simbad'
        if not math.isfinite(redshift):
            try:
                ned = Ned.query_object(name)
            except RemoteServiceError as exc:
                message = str(exc).casefold()
                if 'no object found' in message or 'no objects found' in message:
                    continue
                raise
            if ned is None or not len(ned):
                continue
            redshift = number(ned['Redshift'][0])
            source = 'ned'
        if abs(redshift) < z_max and (best is None or abs(redshift) < abs(best['redshift'])):
            best = lv_result(name, redshift, source)
    return best


def classify(header, cache, radius, z_max):
    ra, dec = (number(header.get(key)) for key in ('POSCIRA', 'POSCIDE'))
    if not math.isfinite(ra) or not abs(dec) <= 90:
        return dict(type='other', reason='no pointing')
    region = cloud_map_region(ra, dec)
    if region is not None:
        return dict(type='cloud', name=region, redshift=None, source='footprint')
    pointing = SkyCoord(ra, dec, unit=u.deg)
    expnum = str(header.get('EXPOSURE', '')).strip()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(cache.suffix + '.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        with (cache if cache.is_file() else SEED_CATALOG).open(newline='') as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fields = list(reader.fieldnames)

        for row in rows:
            if expnum and row['expnum'].strip() == expnum:
                redshift = number(row['redshift'])
                if row.get('is_lv', '').lower() == 'false' or not abs(redshift) < z_max:
                    return other_result('table')
                return lv_result(row['name'], redshift, 'table')

        match = in_table(rows, pointing, radius, z_max)
        if match is None:
            match = in_services(pointing, radius, z_max)
        if match is None:
            return other_result('simbad')

        if 'is_lv' not in fields:
            fields.append('is_lv')
        rows.append(dict(
            tileid=header.get('TILE_ID', ''), mjd=header.get('MJD', ''), expnum=expnum,
            exptime=header.get('EXPTIME', ''), dpos=header.get('DPOS', ''),
            target=str(header.get('OBJECT', '')).strip(), ra=ra, dec=dec,
            pa=header.get('POSCIPA', header.get('PA', '')), redshift=match['redshift'],
            e_redshift='', name=match['name'], is_lv='true',
        ))

        def write(path):
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        gaia_live.atomic_write(cache, write)
        return match


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lvm_file', type=Path)
    parser.add_argument('--catalog-cache', type=Path, required=True)
    parser.add_argument('--z-max', type=float, default=0.0129)
    parser.add_argument('--radius-deg', type=float)
    args = parser.parse_args(argv)
    radius = args.radius_deg
    if radius is None:
        with GENERIC_YAML.open() as stream:
            radius = float(yaml.safe_load(stream)['gaia_radius'])
    if not math.isfinite(radius) or radius <= 0:
        parser.error('The search radius must be positive and finite')
    if not math.isfinite(args.z_max) or args.z_max <= 0:
        parser.error('--z-max must be positive and finite')
    header = fits.getheader(args.lvm_file.expanduser(), 0)
    try:
        result = classify(header, args.catalog_cache.expanduser(), radius, args.z_max)
    except (DALServiceError, RequestException, QueryTimeout, RemoteServiceError) as exc:
        print(f'lvm-dap-pointing-type: SIMBAD/NED lookup failed: {exc}', file=sys.stderr)
        result = other_result('none')
        result['note'] = 'No LV table match; SIMBAD/NED unavailable; run as MW'
    print(json.dumps(result, allow_nan=False))
    return 0
