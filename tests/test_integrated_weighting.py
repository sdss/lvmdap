"""Regression for signed continuum weights and masked integrated data."""
import unittest

import numpy as np

from lvmdap.dap_core import create_integrated_spectra


class IntegratedWeightingTest(unittest.TestCase):
    def setUp(self):
        self.wave = np.linspace(6400, 6700, 301)
        self.flux = np.repeat([[-4.], [1.], [5.]], len(self.wave), axis=1)
        self.error = np.repeat([[2.], [3.], [4.]], len(self.wave), axis=1)
        self.mask = np.zeros_like(self.flux, dtype=bool)

    def products(self):
        return create_integrated_spectra(self.wave, self.flux, self.error,
                                         np.ones_like(self.flux), bad_pixels=self.mask)

    def test_masked_positive_fiber_cannot_flip_sign_of_weights(self):
        self.mask[2, -3] = True
        self.mask[1:, -2] = True
        self.mask[:, -1] = True
        result = self.products()
        np.testing.assert_array_equal(result['cw'], [0., 1., 5.])
        self.assertAlmostEqual(result['int_flux_cw'][-4], 26 / 6)
        self.assertAlmostEqual(result['int_eflux_cw'][-4], np.hypot(3, 20) / 6)
        self.assertEqual(result['int_flux_cw'][-3], 1.)
        self.assertTrue(np.isnan(result['int_flux_cw'][-2]))
        np.testing.assert_allclose(result['int_flux_mean'][-4:], [2/3, -1.5, -4., np.nan])
        np.testing.assert_allclose(result['int_eflux_mean'][-4:],
                                   [np.sqrt(29)/3, np.sqrt(13)/2, 2., np.nan])
        np.testing.assert_array_equal(result['int_nvalid'][-4:], [3, 2, 1, 0])

    def test_no_positive_continua_fallback_is_the_unweighted_mean(self):
        self.flux[:] = -np.abs(self.flux)
        result = self.products()
        self.assertTrue(result['int_cw_fallback'])
        np.testing.assert_array_equal(result['int_flux_cw'], result['int_flux_mean'])
        np.testing.assert_array_equal(result['int_eflux_cw'], result['int_eflux_mean'])
