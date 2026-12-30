"""A negative continuum must not turn the stellar absorption into emission."""
import unittest
from types import SimpleNamespace

import numpy as np

from lvmdap.pyFIT3D.modelling.dust import scale_to_observed_flux
from lvmdap.residual_continuum import stellar_model_for_negative_flux


class NegativeStellarContinuumTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(nsp_width=51)
        self.wave = 3600. + 0.5 * np.arange(12401)
        self.window = np.abs(self.wave - 5500.) <= 45
        self.continuum = (self.wave / 5500.) ** -1.
        line = 0.5 * np.exp(-0.5 * ((self.wave - 4101.77) / 4.) ** 2)
        self.template = self.continuum * (1. - line)

    def model(self, flux):
        return scale_to_observed_flux(self.template, self.window, flux)

    def test_zero_and_positive_flux_are_unchanged(self):
        for flux in (0., 1e-3, 2., np.nan):
            model = self.model(flux)
            self.assertIs(stellar_model_for_negative_flux(self.args, self.wave, model, flux), model)

    def test_negative_flux_keeps_the_level_without_the_line(self):
        model = self.model(-2.)
        trend = stellar_model_for_negative_flux(self.args, self.wave, model, -2.)
        self.assertAlmostEqual(np.median(trend[self.window]), -2., delta=0.01)
        core = np.abs(self.wave - 4101.77) < 5
        inverted = np.max(np.abs(model + 2 * self.continuum)[core])
        self.assertLess(np.max(np.abs(trend + 2 * self.continuum)[core]), 0.05 * inverted)
        self.assertTrue(np.all(np.isfinite(trend)) and np.all(trend < 0))

    def test_default_width_and_nan_samples(self):
        model = self.model(-1.)
        model[:20] = np.nan
        trend = stellar_model_for_negative_flux(SimpleNamespace(), self.wave, model, -1.)
        self.assertTrue(np.all(np.isfinite(trend)))

    def test_no_usable_model_gives_zero(self):
        trend = stellar_model_for_negative_flux(
            self.args, self.wave, np.full(self.wave.size, np.nan), -1.)
        np.testing.assert_array_equal(trend, 0.)


if __name__ == '__main__':
    unittest.main()
