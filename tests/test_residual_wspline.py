"""Synthetic checks for the weighted residual continuum."""
from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lvmdap.dap_core import (
    _residual_continuum, _weighted_continuum_mask, fit_masked_residual_continuum,
)


class WeightedSplineTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(smooth_method='wspline', n_medium=15)
        self.wave = np.linspace(4800, 5400, 1801)
        self.error = np.full(self.wave.shape, 2.)
        self.mask = np.abs(self.wave - 5100) < 6
        self.trend = 5 + np.sin((self.wave - 4800) / 90)
        self.noisy = self.trend + np.random.default_rng(417).normal(0, self.error)

    def run_fit(self, data, mask=None, error=None):
        return _residual_continuum(
            self.args, self.wave, data, self.mask if mask is None else mask,
            self.error if error is None else error, 11)

    def test_default_matches_explicit_25_angstrom_scale(self):
        from lvmdap.residual_continuum import metadata

        self.args = SimpleNamespace(smooth_method='wspline', n_medium=25)
        expected, _, expected_clipped = self.run_fit(self.noisy)
        self.args = SimpleNamespace(n_medium=15)
        actual, scale, clipped = self.run_fit(self.noisy)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(scale, 25.)
        self.assertEqual(clipped, expected_clipped)
        self.assertEqual(metadata(self.args)['res_smooth_scale'], scale)

    def test_holdout_and_masked_line(self):
        data = self.noisy.copy()
        data[self.mask] += 100
        fit, scale, _ = self.run_fit(data)
        self.assertEqual(scale, 15)
        np.testing.assert_array_equal(fit, self.run_fit(self.noisy)[0])

    def test_zeroed_and_mask_file_samples_have_no_weight(self):
        flux = self.trend.copy()
        flux[100:120] = 0
        flux[800] = np.nan
        bad = np.zeros_like(self.mask)
        bad[200:220] = True
        file_band = (self.wave >= 4900) & (self.wave <= 4910)
        expected = self.mask | bad | file_band | ~np.isfinite(flux) | (flux == 0)
        data = self.noisy.copy()
        data[expected] = -1000
        with TemporaryDirectory() as folder:
            mask_file = Path(folder) / 'mask.txt'
            mask_file.write_text('4900 4910\n')
            self.args.mask_file = mask_file
            self.args.w_range = (self.wave[0], self.wave[-1])
            for selection in (None, ~file_band):
                with self.subTest(reused_synthesis=selection is None):
                    combined = _weighted_continuum_mask(
                        self.args, self.wave, flux, self.mask, bad, selection)
                    np.testing.assert_array_equal(combined, expected)
                    actual, _, _ = _residual_continuum(
                        self.args, self.wave, data, self.mask, self.error, 11,
                        bad_pixels=combined)
                    np.testing.assert_array_equal(
                        actual, self.run_fit(self.noisy, mask=expected)[0])
            self.args.smooth_method = 'spline'
            np.testing.assert_array_equal(
                self.run_fit(data)[0], _residual_continuum(
                    self.args, self.wave, data, self.mask, self.error, 11,
                    bad_pixels=expected)[0])

    def test_gap_bias(self):
        sigma_mean = 1. / np.sqrt(np.sum(self.error[self.mask]**-2))
        for h in (15, 25):
            self.args.n_medium = h
            for amplitude, trend_scale in ((1., 90), (1., 200), (.3, 40)):
                trend = 5 + amplitude * np.sin((self.wave - 4800) / trend_scale)
                rng = np.random.default_rng(418)
                biases = []
                for _ in range(256):
                    sample = trend + rng.normal(0, self.error)
                    correction, scale, _ = self.run_fit(sample)
                    self.assertEqual(scale, h)
                    biases.append(np.mean((correction - trend)[self.mask]))
                bias = np.mean(biases)
                stderr = np.std(biases, ddof=1) / np.sqrt(len(biases))
                print(f'h={h} A={amplitude} trend={trend_scale} bias={bias:.6f} '
                      f'stderr={stderr:.6f} limit={0.1 * sigma_mean:.6f}', flush=True)
                if amplitude == 1:
                    with self.subTest(h=h, trend_scale=trend_scale):
                        self.assertLess(abs(bias), 0.1 * sigma_mean)

    def test_clip_line_at_mask_edge(self):
        data = self.noisy.copy()
        data[np.abs(self.wave - 5107) < 0.8] += 20
        fit, _, nclip = self.run_fit(data)
        self.assertGreaterEqual(nclip, 4)
        self.assertLess(abs(np.mean((fit - self.run_fit(self.noisy)[0])[self.mask])), 0.2)

    def test_fallback(self):
        cases = ((np.ones_like(self.mask), self.error),
                 (self.mask, np.zeros_like(self.error)),
                 (self.wave > 4820, self.error))
        for mask, error in cases:
            with self.subTest(usable=np.count_nonzero(~mask & (error > 0))):
                trend, scale, nclip = self.run_fit(self.noisy, mask, error)
                self.assertTrue(np.isnan(scale))
                self.assertEqual(nclip, 0)
                np.testing.assert_array_equal(trend, 0)

    def test_legacy(self):
        for method in ('spline', 'legendre'):
            self.args.smooth_method = method
            baseline = fit_masked_residual_continuum(
                self.wave, self.noisy, self.mask, 11, method=method)
            correction, _, _ = _residual_continuum(
                self.args, self.wave, self.noisy, self.mask, self.error, 11,
                method=method)
            np.testing.assert_array_equal(correction, baseline)


if __name__ == '__main__':
    unittest.main()
