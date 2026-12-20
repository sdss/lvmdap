"""NNLS stellar kinematics (owner 2026-12-19): recover a known velocity and dispersion."""
import os
import tempfile
import unittest

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

from lvmdap.stellar_nnls import C_KMS, SIGMA_REFERENCE, fit_stellar_kinematics_nnls

LSF = 0.8  # instrumental sigma, Angstrom


def _templates(path):
    wave = 3400. + 0.5 * np.arange(2400)
    rng = np.random.default_rng(1)
    flux = []
    for k in range(4):
        spec = np.ones_like(wave)
        for centre in rng.uniform(3600, 4500, 60):
            spec -= rng.uniform(0.05, 0.4) * np.exp(-0.5 * ((wave - centre) / rng.uniform(0.6, 2.)) ** 2)
        for centre, depth in ((3933.66, .6), (3968.47, .55), (4101.74, .3 + .1 * k)):
            spec -= depth * np.exp(-0.5 * ((wave - centre) / 2.) ** 2)
        flux.append(spec)
    hdu = fits.PrimaryHDU(np.array(flux))
    hdu.header.update(CRVAL1=3400., CDELT1=0.5, CRPIX1=1)
    hdu.writeto(path)
    return wave, np.array(flux)


class NNLSKinematicsTest(unittest.TestCase):
    def test_recovers_velocity_and_dispersion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'rsp.fits')
            twave, tflux = _templates(path)
            z_true, sigma_true = 0.002, 120.
            # templates already at the instrumental resolution: only sigma* broadens them
            pixels = sigma_true * SIGMA_REFERENCE / C_KMS / 0.5
            mix = 0.7 * tflux[0] + 0.3 * tflux[2]
            wl = 3700. + 0.5 * np.arange(1200)
            model = np.interp(wl / (1 + z_true), twave, gaussian_filter1d(mix, pixels))
            error = np.full(wl.shape, 0.01)
            flux = model + np.random.default_rng(2).normal(0, 0.01, wl.shape)
            # one emission line that the second pass must mask
            flux += 0.5 * np.exp(-0.5 * ((wl - 4861.3 * (1 + z_true)) / LSF) ** 2)
            # a smooth continuum tilt that the 5 A ratio correction must absorb
            tilted = flux * (1 + 0.2 * (wl - 4000.) / 300.)
            for ratio_dw, spectrum in ((None, flux), (5., tilted)):
                with self.subTest(ratio_dw=ratio_dw):
                    result = fit_stellar_kinematics_nnls(
                        wl, spectrum, error, np.full(wl.shape, LSF), np.zeros(wl.shape, bool),
                        rsp_file=path, w_range_nl=(3750., 4200.), z0=0.0019,
                        z_range=(0.0019 - 150 / C_KMS, 0.0019 + 150 / C_KMS), sigma_range=(0., 300.),
                        av=0., line_rest=[4101.74, 4861.3], tol_kms=150., ratio_dw=ratio_dw)
                    self.assertLess(abs(result['z'] * C_KMS - z_true * C_KMS), 10.)
                    self.assertLess(abs(result['sigma'] - sigma_true), 25.)
                    self.assertFalse(result['z_at_edge'])
                    self.assertTrue(np.isfinite(result['e_z']) and result['e_z'] > 0)
                    self.assertTrue(np.isfinite(result['e_sigma']) and result['e_sigma'] > 0)

    def test_edge_reports_half_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'rsp.fits')
            twave, tflux = _templates(path)
            wl = 3700. + 0.5 * np.arange(1200)
            flux = np.interp(wl / 1.003, twave, tflux[1])
            z_range = (0.001, 0.0015)
            result = fit_stellar_kinematics_nnls(
                wl, flux, np.full(wl.shape, 0.01), np.full(wl.shape, LSF), np.zeros(wl.shape, bool),
                rsp_file=path, w_range_nl=(3750., 4200.), z0=0.0012, z_range=z_range,
                sigma_range=(0., 300.), av=0., line_rest=[], tol_kms=150.)
            self.assertTrue(result['z_at_edge'])
            self.assertAlmostEqual(result['e_z'], 0.5 * (z_range[1] - z_range[0]))


if __name__ == '__main__':
    unittest.main()
