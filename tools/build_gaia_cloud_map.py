"""Merge complete ESA Gaia DR4 Cloud cones into an existing velocity map."""

import argparse
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse
from astropy.table import Table
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree


COLUMNS = {
    'ra', 'dec', 'parallax', 'parallax_error', 'pmra', 'pmdec',
    'radial_velocity', 'radial_velocity_error',
}
STATISTICS = ('n_stars', 'avg_vel', 'std_vel', 'avg_vel_w', 'std_vel_intr', 'mean_rv_err')
REGIONS = (
    ('lmc', 1, 81.28, -69.78, 12.0),
    ('smc', 2, 13.19, -72.83, 6.0),
    ('bridge', 5, 45.0, -73.5, 7.0),
)


def read_cone(path):
    source = parse(path)
    statuses = [info.value for resource in source.resources for info in resource.infos
                if info.name == 'QUERY_STATUS']
    if not statuses or any(status != 'OK' for status in statuses):
        raise ValueError(f'{path}: incomplete TAP response ({statuses})')
    table = source.get_first_table().to_table(use_names_over_ids=True)
    for name in table.colnames:
        if name != name.lower():
            table.rename_column(name, name.lower())
    if set(table.colnames) != COLUMNS:
        raise ValueError(f'{path}: expected exactly the approved Gaia columns')
    return table


def bridge_motion(positions):
    lmc = SkyCoord(81.28*u.deg, -69.78*u.deg)
    smc = SkyCoord(13.19*u.deg, -72.83*u.deg)
    separation = lmc.separation(positions).rad
    bearing = (lmc.position_angle(positions) - lmc.position_angle(smc)).rad
    along_track = np.arctan2(np.sin(separation)*np.cos(bearing), np.cos(separation))
    fraction = np.clip(along_track/lmc.separation(smc).rad, 0, 1)
    return 1.85 - 1.16*fraction, 0.30 - 1.54*fraction, 1.5 - 0.5*fraction


def member_mask(stars, region):
    if region == 'bridge':
        pmra, pmdec, radius = bridge_motion(SkyCoord(stars['ra'].quantity, stars['dec'].quantity))
    else:
        pmra, pmdec, radius = {'lmc': (1.85, .30, 1.5), 'smc': (.69, -1.24, 1.)}[region]
    error = stars['radial_velocity_error']
    return np.ma.filled(
        (stars['parallax'] < 5*stars['parallax_error'])
        & (np.hypot(stars['pmra'] - pmra, stars['pmdec'] - pmdec) < radius)
        & np.isfinite(stars['radial_velocity']) & (error > 0) & (error < 5),
        False,
    )


def fill_sparse_cells(result, centers, regions):
    """Use one pass over direct donors within one degree."""
    source = result['prior_source']
    direct = np.flatnonzero(np.isin(source, (1, 2, 5)))
    sparse = np.flatnonzero((regions != 0) & (source == 0))
    source[sparse] = 4
    if not len(direct) or not len(sparse):
        return
    xyz = centers.cartesian.xyz.value.T
    neighbours = cKDTree(xyz[direct]).query_ball_point(
        xyz[sparse], 2*np.sin(np.deg2rad(1)/2))
    for row, indices in zip(sparse, neighbours):
        if indices:
            donors = direct[indices]
            for name in STATISTICS:
                result[name][row] = np.median(result[name][donors])
            source[row] = 3


def build_map(base, cones):
    healpix = HEALPix(nside=128, order='nested')
    centers = SkyCoord(base['ra'].quantity, base['dec'].quantity)
    if (len(base) != healpix.npix or not np.array_equal(base['hpx'], np.arange(healpix.npix))
            or not np.array_equal(healpix.lonlat_to_healpix(centers.ra, centers.dec), base['hpx'])):
        raise ValueError('Base map must contain ordered NESTED nside 128 cells')
    result = base.copy()
    result['prior_source'] = np.zeros(len(base), dtype=np.uint8)
    result['n_members'] = np.zeros(len(base), dtype=np.int64)
    regions = np.zeros(len(base), dtype=np.uint8)
    for name, code, ra, dec, size in REGIONS:
        center = SkyCoord(ra*u.deg, dec*u.deg)
        footprint = centers.separation(center).deg <= size
        regions[footprint & (regions == 0)] = code
        stars = cones[name]
        members = stars[member_mask(stars, name)]
        velocities = np.asarray(members['radial_velocity'], dtype=float)
        errs = np.asarray(members['radial_velocity_error'], dtype=float)
        pixel = healpix.lonlat_to_healpix(members['ra'].quantity, members['dec'].quantity)
        order = np.argsort(pixel, kind='stable')
        cells, starts, counts = np.unique(pixel[order], return_index=True, return_counts=True)
        for cell, start, count in zip(cells, starts, counts):
            if regions[cell] != code:
                continue
            result['n_members'][cell] = count
            if count < 5:
                continue
            use = order[start:start+count]
            velocity, error = velocities[use], errs[use]
            std = np.std(velocity, ddof=1)
            values = (count, np.mean(velocity), std, np.average(velocity, weights=error**-2),
                      np.sqrt(max(0., std**2 - np.mean(error**2))), np.mean(error))
            for key, value in zip(STATISTICS, values):
                result[key][cell] = value
            result['prior_source'][cell] = code
        n_footprint = np.count_nonzero(regions == code)
        n_direct = np.count_nonzero(result['prior_source'] == code)
        contamination = np.mean(velocities < 100) if len(velocities) else np.nan
        print(f'{name}: {len(members)} selected, {contamination:.3%} below 100 km/s; '
              f'{n_direct}/{n_footprint} assigned footprint cells have at least five members')
    fill_sparse_cells(result, centers, regions)
    result['prior_source'].description = '0 all-sky; 1 LMC; 2 SMC; 3 interpolated; 4 fallback; 5 Bridge'
    result['n_members'].description = 'Number of selected member stars in this cell, before interpolation'
    result.meta['BASE_REL'] = base.meta['GAIAREL']
    result.meta['GAIAREL'] = 'DR4'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_map', type=Path)
    parser.add_argument('cones', type=Path, help='Directory with lmc.vot, smc.vot, and bridge.vot')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base = Table.read(args.base_map)
    cones = {name: read_cone(args.cones/f'{name}.vot') for name, *_ in REGIONS}
    result = build_map(base, cones)
    result.write(args.output)
    print('Cells by prior_source:', dict(zip(*np.unique(result['prior_source'], return_counts=True))))


if __name__ == '__main__':
    main()
