import unittest

import numpy as np

from lvmdap._cmdline.set_dap_redshift import gas_region_prior


def region(name, ra, dec, radius, center, half):
    return dict(name=name, ra_deg=ra, dec_deg=dec, radius_deg=radius,
                center_kms=center, half_range_kms=half)


class TestGasRegions(unittest.TestCase):
    def setUp(self):
        self.rules = dict(
            default=dict(half_range_nsigma=2., half_range_min_kms=40.,
                         half_range_max_kms=100., sigma_gaia_mixed_kms=60.),
            regions=[region('LMC', 80.894, -69.756, 10., 262., 150.),
                     region('SMC', 13.187, -72.829, 6., 146., 100.),
                     region('MagBridge', 45., -73.5, 7., 200., 100.)],
        )

    def test_region_membership_and_frame(self):
        cases = [(80.894, -69.756, 'LMC', 240., 150., -58.),
                 (13.187, -72.829, 'SMC', 124., 100., -59.),
                 (45., -73.5, 'MagBridge', 178., 100., -58.)]
        for ra, dec, name, center, width, outside_dec in cases:
            with self.subTest(region=name):
                self.assertEqual(gas_region_prior(self.rules, ra, dec, 30., 34., -22.),
                                 (center, width, name))
                self.assertEqual(gas_region_prior(self.rules, ra, outside_dec, 30., 34., -22.),
                                 (8., 68., 'gaia'))

    def test_wrap_and_precedence(self):
        self.rules['regions'] = [region('first', 359., 0., 3., 150., 40.),
                                 region('second', 1., 0., 3., 200., 50.)]
        self.assertEqual(gas_region_prior(self.rules, 1., 0., 30., 34., -22.),
                         (128., 40., 'first'))

    def test_raw_dispersion_and_mixed_flag(self):
        for raw, width, source in [(10., 40., 'gaia'), (34., 68., 'gaia'),
                                   (90., 100., 'gaia-mixed')]:
            self.assertEqual(gas_region_prior(self.rules, 97., 5., 30., raw, -22.),
                             (8., width, source))

    def test_missing_dispersion_outside_regions(self):
        with self.assertRaisesRegex(ValueError, 'raw Gaia dispersion'):
            gas_region_prior(self.rules, 97., 5., 30., np.nan, -22.)


class CloudStellarSigmaTest(unittest.TestCase):
    def test_only_clouds_and_explicit_values_win(self):
        from lvmdap._cmdline.set_dap_redshift import cloud_stellar_sigma as entries

        config = dict(stellar_sigma_cloud=[30, 10, .1, 90], stellar_sigma=None)
        for source in ('LMC', 'SMC', 'MagBridge'):
            self.assertEqual(entries(config, source), dict(
                stellar_sigma=[30., 10., .1, 90.], stellar_grid_self_sigma_range=90.))
        for source in ('gaia', 'gaia-mixed', 'LV', None):
            self.assertEqual(entries(config, source), {})
        self.assertEqual(entries({**config, 'stellar_sigma': [1, 5, .1, 30]}, 'LMC'), {})
        self.assertEqual(entries({}, 'LMC'), {})
        self.assertEqual(entries({**config, 'stellar_grid_self_sigma_range': 20}, 'LMC'),
                         dict(stellar_sigma=[30., 10., .1, 90.]))
        for bad in ([30, 10, .1], [100, 10, .1, 90], [30, -1, .1, 90], ['a', 1, 2, 3], 5):
            with self.assertRaises(ValueError):
                entries({'stellar_sigma_cloud': bad}, 'LMC')


class CloudMemberMapWindowsTest(unittest.TestCase):
    def test_new_lmc_footprint_and_frame_conversion(self):
        from lvmdap._cmdline.set_dap_redshift import cloud_map_region, cloud_map_windows

        self.assertEqual(cloud_map_region(81.28, -58.78), 'LMC')
        self.assertIsNone(cloud_map_region(81.28, -57.68))
        self.assertEqual(cloud_map_windows(266, 10, -22), (244, 40, -82, 58))
        self.assertEqual(cloud_map_windows(146, 70, 5), (151, 100, -55, 85))
