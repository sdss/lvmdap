"""Regression tests for retaining measured profiles in an incomplete group."""
import unittest

import numpy as np
from astropy.table import Table

from lvmdap.dap_core import select_best_emission_lines


class IncompleteBestGroupTest(unittest.TestCase):
    def setUp(self):
        self.catalog = Table({'id': ['Hbeta', 'neighbor'], 'wl': [4861.36, 4870.]})
        self.wave = np.arange(4845, 4890, .5)
        self.spectrum = 100 * np.exp(-.5 * (self.wave - 4861.36)**2) / np.sqrt(2*np.pi)
        self.pek = Table({'id': ['test'], 'flux_Hbeta_4861.36_pek': [100.],
                          'vel_Hbeta_4861.36_pek': [0.], 'disp_Hbeta_4861.36_pek': [1.]})

    def select(self, **kwargs):
        return select_best_emission_lines(
            self.catalog, None, None, self.pek, wl=self.wave,
            gas_spectrum=self.spectrum, error_spectrum=np.ones_like(self.wave),
            el_clusters=[self.catalog], **kwargs,
        )

    def test_incomplete_group_keeps_only_the_measured_line(self):
        self.assertTrue(np.isnan(self.select()['flux_Hbeta_4861.36_best'][0]))
        best = self.select(retain_partial=True)
        self.assertEqual(best['flux_Hbeta_4861.36_best'][0], 100.)
        self.assertEqual(best['best_method_Hbeta_4861.36_best'][0], 'PEK')
        self.assertTrue(np.isnan(best['flux_neighbor_4870.00_best'][0]))

    def test_mask_and_explicit_exclusion_preserve_missing_flux(self):
        for options in ({'bad_pixel_mask': np.ones(self.wave.shape, bool)},
                        {'excluded_lines': np.array([[True, False]])},
                        {'method_limits': {('PEK', 'Hbeta_4861.36'): np.array([True])}}):
            best = self.select(retain_partial=True, **options)
            self.assertTrue(np.isnan(best['flux_Hbeta_4861.36_best'][0]))

    def test_complete_group_identical(self):
        self.pek['flux_neighbor_4870.00_pek'] = [0.]
        self.pek['vel_neighbor_4870.00_pek'] = [0.]
        self.pek['disp_neighbor_4870.00_pek'] = [1.]
        before, after = self.select(), self.select(retain_partial=True)
        self.assertEqual(before.colnames, after.colnames)
        for col in before.colnames:
            np.testing.assert_array_equal(before[col], after[col])
