"""Synthetic checks for the weighted residual continuum."""
from types import SimpleNamespace
import unittest

import numpy as np

from lvmdap.dap_core import _residual_continuum, fit_masked_residual_continuum
from lvmdap.residual_continuum import configure


class WeightedSplineTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(res_smooth_method='wspline')
        configure(self.args)
        self.wave = np.linspace(4800, 5400, 1801)
        self.error = np.full(self.wave.shape, 2.)
        self.mask = np.abs(self.wave - 5100) < 6
        self.trend = 5 + np.sin((self.wave - 4800) / 90)
        self.noisy = self.trend + np.random.default_rng(417).normal(0, self.error)

    def run_fit(self, data, mask=None, error=None):
        return _residual_continuum(
            self.args, self.wave, data, self.mask if mask is None else mask,
            self.error if error is None else error, 11)

    def test_holdout_and_masked_line(self):
        data = self.noisy.copy()
        data[self.mask] += 100
        fit, scale, _ = self.run_fit(data)
        self.assertIn(scale, self.args.res_smooth_scales)
        rng = np.random.default_rng(418)
        biases = []
        for _ in range(32):
            sample = self.trend + rng.normal(0, self.error)
            correction, _, _ = self.run_fit(sample)
            biases.append(np.mean((correction - self.trend)[self.mask]))
        # Compare the systematic bias to the uncertainty of one gap mean.
        sigma_mean = 1. / np.sqrt(np.sum(self.error[self.mask]**-2))
        self.assertLess(abs(np.mean(biases)), 0.1 * sigma_mean)
        np.testing.assert_array_equal(fit, self.run_fit(self.noisy)[0])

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
        self.args.res_smooth_method = 'binned_spline'
        baseline = fit_masked_residual_continuum(self.wave, self.noisy, self.mask, 11)
        np.testing.assert_array_equal(self.run_fit(self.noisy)[0], baseline)


if __name__ == '__main__':
    unittest.main()
