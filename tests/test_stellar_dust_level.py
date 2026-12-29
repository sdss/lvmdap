"""The attenuated stellar model must reach the observed continuum level for every AV."""
import unittest

import numpy as np

from lvmdap.pyFIT3D.modelling.dust import scale_to_observed_flux, spec_apply_dust


class StellarDustLevelTest(unittest.TestCase):
    def setUp(self):
        self.wave = 3600. + 0.5 * np.arange(12401)
        self.window = np.abs(self.wave - 5500.) <= 45
        line = 0.5 * np.exp(-0.5 * ((self.wave - 4101.77) / 4.) ** 2)
        self.template = (1. - line) * (self.wave / 5500.) ** -1.   # one at 5500 A

    def test_level_and_absorption(self):
        for av in (0., 0.5, 1., 2.):
            with self.subTest(av=av):
                dusty = spec_apply_dust(self.wave, self.template, av, R_V=3.1, extlaw='CCM')
                observed = 7e-15 * dusty
                flux = np.median(observed[self.window])
                model = scale_to_observed_flux(dusty, self.window, flux)
                np.testing.assert_allclose(model, observed, rtol=1e-10)

    def test_masked_and_nan_samples(self):
        window = self.window.copy()
        window[self.wave > 5500.] = False
        dusty = spec_apply_dust(self.wave, self.template, 1., R_V=3.1, extlaw='CCM')
        observed = 3. * dusty
        flux = np.median(observed[window])
        dusty = dusty.copy()
        dusty[np.flatnonzero(self.window)[-1]] = np.nan        # outside the accepted samples
        model = scale_to_observed_flux(dusty, window, flux)
        good = np.isfinite(model)
        np.testing.assert_allclose(model[good], observed[good], rtol=1e-10)

    def test_no_usable_window_keeps_the_plain_product(self):
        dusty = np.ones(self.wave.size)
        model = scale_to_observed_flux(dusty, np.zeros(self.wave.size, bool), 2.)
        np.testing.assert_allclose(model, 2.)


if __name__ == '__main__':
    unittest.main()
