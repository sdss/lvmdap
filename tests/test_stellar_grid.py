"""2D (v*, sigma*) grid stellar kinematics (owner 2026-12-19): recover known values."""
import time
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d

from types import SimpleNamespace

from lvmdap.stellar_grid import fit_stellar_kinematics_grid, fit_stellar_kinematics_grid_self
from lvmdap.stellar_nnls import C_KMS, SIGMA_REFERENCE

LSF = 0.8  # instrumental sigma, Angstrom


def _template():
    wave = 3400. + 0.5 * np.arange(2400)
    rng = np.random.default_rng(1)
    spec = np.ones_like(wave)
    for centre in rng.uniform(3600, 4500, 60):
        spec -= rng.uniform(0.05, 0.4) * np.exp(-0.5 * ((wave - centre) / rng.uniform(0.6, 2.)) ** 2)
    for centre, depth in ((3933.66, .6), (3968.47, .55), (4101.74, .3)):
        spec -= depth * np.exp(-0.5 * ((wave - centre) / 2.) ** 2)
    return wave, spec


def _observed(z_true, sigma_true, tilt=0.2, noise=0.01):
    twave, tflux = _template()
    # templates already at the instrumental resolution: only sigma* broadens them
    pixels = sigma_true * SIGMA_REFERENCE / C_KMS / 0.5
    wl = 3700. + 0.5 * np.arange(1200)
    model = np.interp(wl / (1 + z_true), twave, gaussian_filter1d(tflux, pixels))
    flux = model * (1 + tilt * (wl - 4000.) / 300.)
    flux = flux + np.random.default_rng(2).normal(0, noise, wl.shape)
    return wl, flux, np.full(wl.shape, noise), (twave, tflux)


class GridKinematicsTest(unittest.TestCase):
    def _fit(self, wl, flux, error, template, z_range):
        return fit_stellar_kinematics_grid(
            wl, flux, error, np.full(wl.shape, LSF), np.zeros(wl.shape, bool),
            template=template, w_range_nl=(3750., 4200.), z0=0.0019, z_range=z_range,
            sigma_range=(0., 300.), av=0.)

    def test_recovers_velocity_and_dispersion(self):
        for sigma_true in (40., 120.):
            with self.subTest(sigma=sigma_true):
                z_true = 0.002
                wl, flux, error, template = _observed(z_true, sigma_true)
                start = time.perf_counter()
                result = self._fit(wl, flux, error, template,
                                   (0.0019 - 150 / C_KMS, 0.0019 + 150 / C_KMS))
                self.assertLess(time.perf_counter() - start, 10.)
                self.assertEqual(result['n_grid'], (61, 61))
                self.assertLess(abs((result['z'] - z_true) * C_KMS), 5.)
                self.assertLess(abs(result['sigma'] - sigma_true), 15.)
                self.assertFalse(result['z_at_edge'] or result['sigma_at_edge'])
                self.assertTrue(0 < result['e_z'] * C_KMS < 20)
                self.assertTrue(0 < result['e_sigma'] < 30)

    def _self_fit(self, offset, **kwargs):
        z_true = 0.0002
        wl, flux, error, (twave, tflux) = _observed(z_true, 20.)
        fit = SimpleNamespace(
            coeffs_ssp_MC=np.array([1., -.5]), best_AV=0., best_sigma=10.,
            best_redshift=z_true + offset / C_KMS,
            models=SimpleNamespace(wavelength=twave, flux_models=np.array([tflux, tflux[::-1]])))
        result = fit_stellar_kinematics_grid_self(
            wl, flux, error, np.full(wl.shape, LSF), np.zeros(wl.shape, bool), SPS=fit,
            w_range_nl=(3750., 4200.), vel_range=30., sigma_range=30.,
            z_bounds=(-300 / C_KMS, 300 / C_KMS), sigma_bounds=(.1, 30.), **kwargs)
        return result, (result['z'] - z_true) * C_KMS

    def test_grid_self_narrow_range_around_first_fit(self):
        result, dv = self._self_fit(15.)
        self.assertEqual(result['n_grid'], (13, 7))
        self.assertEqual(result['shifts'], 0)
        self.assertLess(abs(dv), 5.)
        self.assertLessEqual(result['sigma'], 30.)

    def test_grid_self_moves_from_the_edge(self):
        result, dv = self._self_fit(70.)
        self.assertGreater(result['shifts'], 0)
        self.assertLess(abs(dv), 5.)
        result, dv = self._self_fit(70., max_shifts=0)
        self.assertTrue(result['z_at_edge'])
        self.assertAlmostEqual(dv, 40., delta=1.)

    def test_two_pass_masks_residual_emission(self):
        z_true, sigma_true = 0.002, 120.
        wl, flux, error, template = _observed(z_true, sigma_true)
        # H8 and [Ne III] 3869 emission (narrow) inside the absorption spectrum, above the
        # 5 sigma detection threshold (owner 2026-12-19; 0.08 was below it for [Ne III])
        for rest, amp in ((3889.05, 0.15), (3868.75, 0.15)):
            flux = flux + amp * np.exp(-0.5 * ((wl - rest * (1 + z_true)) / LSF) ** 2)
        pass1_bad = np.zeros(wl.shape, bool)
        result = fit_stellar_kinematics_grid(
            wl, flux, error, np.full(wl.shape, LSF), pass1_bad, template=template,
            w_range_nl=(3750., 4200.), z0=0.0019,
            z_range=(0.0019 - 150 / C_KMS, 0.0019 + 150 / C_KMS), sigma_range=(0., 300.), av=0.,
            refine_bad=np.zeros(wl.shape, bool))
        found = np.array(result['lines_masked'])
        self.assertTrue(np.any(np.abs(found - 3889.05) < 2), found)
        self.assertTrue(np.any(np.abs(found - 3868.75) < 2), found)
        self.assertFalse(np.any(np.abs(found - 3968.47) < 3), found)  # Ca H kept
        self.assertIn('pass1', result)
        self.assertLess(abs((result['z'] - z_true) * C_KMS), 5.)
        self.assertLess(abs(result['sigma'] - sigma_true), 15.)

    def test_edge_reports_half_range(self):
        wl, flux, error, template = _observed(0.0017, 100.)  # 60 km/s above the range
        result = self._fit(wl, flux, error, template, (0.001, 0.0015))
        self.assertTrue(result['z_at_edge'])
        self.assertAlmostEqual(result['z'], 0.0015, places=6)
        self.assertAlmostEqual(result['e_z'], 0.00025, places=6)

    def test_no_template_raises(self):
        wl, flux, error, _ = _observed(0.002, 100.)
        with self.assertRaises(ValueError):
            self._fit(wl, flux, error, None, (0.001, 0.003))


if __name__ == '__main__':
    unittest.main()
