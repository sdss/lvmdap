"""Tests for the offline Gaia Cloud-map builder (requires astropy-healpix)."""

from importlib.util import find_spec
import unittest

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table


@unittest.skipUnless(find_spec('astropy_healpix'), 'offline builder requires astropy-healpix')
class GaiaCloudMapTest(unittest.TestCase):
    def test_bridge_motion_uses_both_approved_endpoints(self):
        from tools.build_gaia_cloud_map import bridge_motion

        centers = SkyCoord([81.28, 13.19]*u.deg, [-69.78, -72.83]*u.deg)
        np.testing.assert_allclose(bridge_motion(centers), [[1.85, .69], [.30, -1.24], [1.5, 1.0]])

    def test_interpolation_uses_direct_donors_in_one_pass(self):
        from tools.build_gaia_cloud_map import STATISTICS, fill_sparse_cells

        centers = SkyCoord([0, .4, .7, 1.6, 2.6, 50]*u.deg, np.zeros(6)*u.deg)
        table = Table({name: [8, 10, 0, 3, 5, 13] for name in STATISTICS})
        table['prior_source'] = np.array([1, 2, 0, 0, 0, 0], np.uint8)
        fill_sparse_cells(table, centers, np.array([1, 2, 5, 5, 5, 0]))
        np.testing.assert_array_equal(table['prior_source'], [1, 2, 3, 4, 4, 0])
        np.testing.assert_array_equal(table['n_stars'], [8, 10, 9, 3, 5, 13])

    def test_merged_cells_receive_member_sample_statistics(self):
        from astropy_healpix import HEALPix
        from tools.build_gaia_cloud_map import STATISTICS, build_map

        healpix = HEALPix(nside=128, order='nested')
        idx = np.arange(healpix.npix)
        ra, dec = healpix.healpix_to_lonlat(idx)
        target = healpix.lonlat_to_healpix(81.28*u.deg, -69.78*u.deg)
        base = Table({'hpx': idx, 'ra': ra, 'dec': dec,
                      **{name: np.ones(len(idx)) for name in STATISTICS}},
                     meta={'GAIAREL': 'DR3'})
        stars = Table({
            'ra': np.repeat(ra[target].deg, 5)*u.deg,
            'dec': np.repeat(dec[target].deg, 5)*u.deg,
            'parallax': [0.]*5, 'parallax_error': [.1]*5,
            'pmra': [1.85]*5, 'pmdec': [.30]*5,
            'radial_velocity': [260., 263., 266., 269., 272.],
            'radial_velocity_error': [2.]*5,
        })
        result = build_map(base, {'lmc': stars, 'smc': stars[:0], 'bridge': stars[:0]})
        self.assertEqual(result['prior_source'][target], 1)
        self.assertEqual(result['n_members'][target], 5)
        self.assertEqual(result['avg_vel'][target], 266.)
        self.assertAlmostEqual(result['std_vel'][target], np.std(stars['radial_velocity'], ddof=1))
        untouched = np.isin(result['prior_source'], (0, 4))
        for name in STATISTICS:
            np.testing.assert_array_equal(result[name][untouched], base[name][untouched])
        self.assertEqual(result.meta['BASE_REL'], 'DR3')
        self.assertEqual(result.meta['GAIAREL'], 'DR4')
