"""Direct fit of the stellar kinematics (2.1.7): recover known values, as the Rust unit tests."""
import unittest
from types import SimpleNamespace

import numpy as np

from lvmdap.stellar_fourier import (C_KMS, _edges, _rebin, fit_stellar_kinematics_fourier,
                                    fit_stellar_kinematics_fourier_grid)

LINES = np.array([3820., 3860., 3889., 3934., 3968.5, 4005., 4046., 4101.7, 4144., 4172.])
V_TRUE, S_TRUE = 150., 60.


def _templates():
    wave = 3600. + 0.5 * np.arange(3000)
    line = lambda c, a, s: a * np.exp(-0.5 * ((wave - c) / s) ** 2)
    first = 1 - sum(line(c, 0.4, 0.6) for c in LINES)
    second = 1 - sum(line(c + 7, 0.2 + 0.03 * i, 0.5) for i, c in enumerate(LINES))
    return wave, np.array([first, second])


def _observed():
    wave, (t1, t2) = _templates()
    wl = 3650. + 0.5 * np.arange(2000)
    u = 2. * np.arange(-200, 201)
    weight = np.exp(-0.5 * ((u - V_TRUE) / S_TRUE) ** 2)
    rest = wl[:, None] * np.exp(-u / C_KMS)
    flux = np.interp(rest, wave, 0.7 * t1 + 0.3 * t2) @ weight / weight.sum()
    return wl, flux, np.full(wl.size, 0.002), np.zeros(wl.size, bool)


class FourierKinematicsTest(unittest.TestCase):
    limits = dict(w_range_nl=(3750., 4200.), z_bounds=(-.003, .003), sigma_bounds=(1., 300.), mdegree=2)

    def _check(self, result, sigma_tolerance=3.):
        self.assertLess(abs(C_KMS * np.log(1 + result['z']) - V_TRUE), 2.)
        self.assertLess(abs(result['sigma'] - S_TRUE), sigma_tolerance)
        self.assertFalse(result['z_at_edge'] or result['sigma_at_edge'])

    def test_recovers_injected_kinematics(self):
        wl, flux, error, bad = _observed()
        fit = lambda f, b: fit_stellar_kinematics_fourier(
            wl, f, error, b, templates=_templates(), z_start=0., sigma_start=30., **self.limits)
        self._check(fit(flux, bad))
        # masked emission does not enter the fit, and the polynomial absorbs a slope
        emission = np.abs(wl - 3970.) < 3
        self._check(fit(np.where(emission, 5., flux) * (1 + 0.2 * (wl - 3975.) / 225.), emission))

    def test_hybrid_keeps_the_velocity_of_the_direct_fit(self):
        wl, flux, error, bad = _observed()
        wave, fluxes = _templates()
        models = SimpleNamespace(wavelength=wave, flux_models=fluxes)
        first = SimpleNamespace(models=models, models_nl_fit=models, coeffs_ssp_MC=np.array([.7, .3]),
                                best_AV=0., best_redshift=0., best_sigma=30.)
        args = (wl, flux, error, np.full(wl.size, 0.8), bad)
        kwargs = dict(SPS=first, sigma_range=60., **self.limits)
        direct = fit_stellar_kinematics_fourier_grid(*args, method='fourier', **kwargs)
        hybrid = fit_stellar_kinematics_fourier_grid(*args, **kwargs)
        self._check(direct)
        self._check(hybrid, 5.)
        self.assertEqual((direct['z'], direct['e_z']), (hybrid['z'], hybrid['e_z']))
        self.assertNotEqual(direct['sigma'], hybrid['sigma'])

    def test_rejects_invalid_ranges(self):
        wl = 3600. + 0.5 * np.arange(100)
        ones = np.ones(100)
        with self.assertRaisesRegex(ValueError, 'fewer than 20 pixels'):
            fit_stellar_kinematics_fourier(wl, ones, ones, ones < 0, templates=(wl, ones), z_start=0.,
                                           sigma_start=30., **self.limits)
        wl, flux, error, bad = _observed()
        wave, fluxes = _templates()
        with self.assertRaisesRegex(ValueError, 'do not cover'):
            fit_stellar_kinematics_fourier(wl, flux, error, bad, templates=(wave[300:], fluxes[:, 300:]),
                                           z_start=0., sigma_start=30., **self.limits)

    def test_rebinning_conserves_flux_and_propagates_the_mask(self):
        x = np.linspace(4000., 4100., 201)
        y = 1 + np.sin(x / 7)
        e_in = _edges(x)
        e_out = np.exp(np.linspace(np.log(e_in[0] + .1), np.log(e_in[-1] - .1), 150))
        (out,), (bad,) = _rebin(e_in, y, np.arange(201) == 100, e_out)
        cumulative = np.interp(e_out, e_in, np.r_[0, np.cumsum(y * np.diff(e_in))])
        np.testing.assert_allclose(out * np.diff(e_out), np.diff(cumulative), rtol=1e-9)
        self.assertEqual(set(np.flatnonzero(bad)), set(np.flatnonzero((e_out[1:] > e_in[100]) & (e_out[:-1] < e_in[101]))))


if __name__ == '__main__':
    unittest.main()
