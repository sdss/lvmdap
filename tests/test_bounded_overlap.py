"""Numerical checks for subtracting and refining overlapping components."""

from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np
from astropy.table import Table

from lvmdap.dap_core import create_best_emission_model
from lvmdap.linked_line_fitter import fit_linked_lines
from lvmdap.step3_refine import C, overlapping_pair, profiles
from lvmdap.two_component import subtract_component


class BoundedOverlapTests(unittest.TestCase):
    def test_bounded_ratio_fit(self):
        for rest, bounds in (([3726.03, 3728.82], (.35, 1.50)),
                             ([6730.82, 6716.44], (.44, 1.45))):
            rest = np.tile(rest, 2)
            labels = np.repeat([0, 1], 2)
            w = np.arange(min(rest) - 12, max(rest) + 10, .25)
            lsf = np.full_like(w, .7)
            for separation in (150, 200, 250):
                speed = np.array([0., -separation])
                center = rest * (1 + speed[labels]/C)
                design = profiles(w, center, lsf[:4])
                for ratio in (.5, 1., 1.4):
                    for sn in (5, 20):
                        amplitudes = np.array([20., 20.*ratio, 12., 12.*ratio])
                        observed = design @ amplitudes
                        error = np.full_like(w, 12 * np.linalg.norm(design[:, 2]) / sn)
                        with self.subTest(rest=rest[:2], separation=separation, ratio=ratio, sn=sn):
                            result = fit_linked_lines(
                                w, observed, error, rest, lsf, initial_velocity=0.,
                                velocity_groups=labels, dispersion_groups=labels,
                                fixed_velocities=dict(enumerate(speed)),
                                fixed_sigmas_kms={0: 0., 1: 0.},
                                bounded_ratios={1: (0, *bounds), 3: (2, *bounds)})
                            self.assertTrue(result['success'], result['message'])
                            np.testing.assert_allclose(result['flux'], amplitudes, rtol=2e-6)
                            self.assertTrue(np.all(result['e_flux'] > 0))
                            np.testing.assert_array_equal(result['rbound'], 0)

    def test_cross_component_overlap_rescues_signal_and_rejects_noise(self):
        w = np.arange(3710., 3740., .2)
        rest = np.array([3726.03, 3728.82])
        lsf = np.full_like(w, .7)
        speed = np.array([0., -230.])
        centers = (rest[None, :] * (1 + speed[:, None]/C)).ravel()
        widths = np.hypot(.7, centers * 30/C)
        observed = profiles(w, centers, widths) @ [20., 16., 12., 6.]
        error = np.full_like(w, .05)
        args = SimpleNamespace(pek_fit_padding=6., pek_flux_lower_nsigma=1.)
        initial = [np.arange(2), np.array([0])]
        fitted_widths = [widths[:2], widths[2:3]]
        def refine(data):
            return overlapping_pair(w, data, error, np.zeros(len(w), bool), lsf, rest,
                                    np.arange(2), initial, fitted_widths, speed,
                                    np.full(2, 10.), args)
        result = refine(observed)
        self.assertIsNotNone(result)
        self.assertTrue(result[-1])
        np.testing.assert_allclose(result[2][0], [20., 16., 12., 6.], rtol=2e-5)
        noise = np.random.default_rng(3489).normal(0, .05, len(w))
        self.assertIsNone(refine(noise))

    def test_subtraction_and_variance_with_diagonal_np_errors(self):
        key = 'Halpha_6562.85'
        w = np.linspace(6555., 6570., 50)
        unit = profiles(w, [6562.85], [.8])[:, 0]
        error = np.ones(len(w))
        best = Table({f'{field}_{key}_best': [value] for field, value in
                      (('flux', 10.), ('vel', 0.), ('disp', .8), ('e_flux', .5),
                       ('e_vel', 0.), ('e_disp', 0.), ('best_method', 'NP'))})
        observed = create_best_emission_model(w, best)[0].astype(float) + 1.
        residual, sigma = subtract_component(w, observed, error, np.zeros(len(w), bool),
                                             best, [key], [[0]])
        np.testing.assert_allclose(residual, 1., atol=1e-6)
        np.testing.assert_allclose(sigma**2, 1. + (.5*unit)**2)
        best[f'e_vel_{key}_best'][0] = np.nan
        qa = Counter()
        residual, sigma = subtract_component(w, observed, error, np.zeros(len(w), bool),
                                             best, [key], [[0]], qa=qa)
        np.testing.assert_allclose(residual, 1., atol=1e-6)
        np.testing.assert_allclose(sigma**2, 1. + (.5*unit)**2)
        self.assertEqual(qa, {'lines_missing_errors': 1})

    def test_rank_deficient_pek_group_still_subtracts_both_lines(self):
        keys = ['line_a_6562.85', 'line_b_6562.85']
        w = np.linspace(6555., 6570., 50)
        unit = profiles(w, [6562.85], [.8])[:, 0]
        error = np.ones(len(w))
        best = Table({f'{field}_{key}_best': [value]
                      for key, flux in zip(keys, (10., 3.)) for field, value in
                      (('flux', flux), ('vel', 0.), ('disp', .8), ('e_flux', .5),
                       ('e_vel', 0.), ('e_disp', 0.), ('best_method', 'PEK'))})
        observed = create_best_emission_model(w, best)[0].astype(float) + 1.
        qa = Counter()
        residual, sigma = subtract_component(w, observed, error, np.zeros(len(w), bool),
                                             best, keys, [[0, 1]], qa=qa)
        np.testing.assert_allclose(residual, 1., atol=1e-6)
        np.testing.assert_allclose(sigma**2, 1. + 2*(.5*unit)**2)
        self.assertEqual(qa, {'pek_diagonal_groups': 1})
