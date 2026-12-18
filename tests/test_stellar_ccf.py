"""Synthetic stellar CCF checks. This file uses no LVM data."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from astropy.table import Table
import numpy as np

from lvmdap import dap_core
from lvmdap.stellar_ccf import C_KMS, measure_stellar_ccf


WINDOWS = ((3890., 4050.), (3890., 5300.))
Z_TRUE = 0.0055
OFFSETS = (35., 100.)
Z_GUESS = (1 + Z_TRUE) * np.exp(-OFFSETS[0] / C_KMS) - 1
V_RANGE = 450.
SIGMA_LSF_ANGSTROM = .6
SIGMAS = np.arange(0., 301., 5.)
LINES = (
    (3889.1, .40, 1.25), (3933.66, .72, 1.65), (3968.47, .63, 1.55),
    (3970.07, .42, 1.3), (4101.74, .44, 1.65), (4300., .39, 3.2),
    (4340.47, .52, 1.6), (4861.33, .53, 1.75), (5167.32, .33, .85),
    (5172.68, .47, 1.05), (5183.60, .46, .95), (5270.40, .40, 1.1),
)


def spectrum(wave, redshift, dispersion):
    """Sample analytically broadened absorption lines with a 0.6 Å LSF."""
    continuum = 1.15 + 0.00022 * (wave - 4600)
    absorption = np.zeros_like(wave)
    for rest, depth, width in LINES:
        observed = rest * (1 + redshift)
        log_width = np.hypot(width * (1 + redshift), SIGMA_LSF_ANGSTROM) / observed
        broadened = np.hypot(log_width, dispersion / C_KMS)
        offset = np.log(wave / observed) / broadened
        absorption += depth * log_width / broadened * np.exp(-0.5 * offset**2)
    return continuum * (1 - absorption)


def setup(window, z_guess=Z_GUESS):
    low, high = np.asarray(window) * (1 + z_guess)
    wave = np.arange(low - 25., high + 25., .5)
    template = spectrum(wave, z_guess, 0)
    return wave, template


def measure(window, wave, template, data, error=None, mask=None, *, z_guess=Z_GUESS, seed=35145):
    if error is None:
        error = np.full_like(data, .01)
    if mask is None:
        mask = np.zeros_like(data, dtype=bool)
    return measure_stellar_ccf(wave, data, error, mask, template, z_guess,
                               SIGMAS, V_RANGE, window=window, seed=seed)


def velocity_error(result):
    return C_KMS * np.log((1 + result['z']) / (1 + Z_TRUE))


def velocity_tolerance(window):
    """One tenth of the instrumental FWHM at the observed window centre."""
    centre = np.mean(window) * (1 + Z_TRUE)
    fwhm = 2 * np.sqrt(2 * np.log(2)) * SIGMA_LSF_ANGSTROM
    return .1 * C_KMS * fwhm / centre


class StellarCCFTest(unittest.TestCase):
    def test_noise_free(self):
        self._check_calibration(mask_ca_h=False)

    def test_masking(self):
        self._check_calibration(mask_ca_h=True)

    def _check_calibration(self, *, mask_ca_h):
        for window in WINDOWS:
            for offset in OFFSETS:
                z_guess = (1 + Z_TRUE) * np.exp(-offset / C_KMS) - 1
                wave, template = setup(window, z_guess)
                if mask_ca_h:
                    mask = np.abs(wave - 3968.47 * (1 + Z_TRUE)) <= 4.
                else:
                    mask = np.zeros_like(wave, dtype=bool)
                for dispersion in (30, 80, 150, 250):
                    with self.subTest(window=window, offset=offset, dispersion=dispersion):
                        data = spectrum(wave, Z_TRUE, dispersion)
                        data[mask] = 1000.
                        result = measure(window, wave, template, data, mask=mask, z_guess=z_guess)
                        print(f'CCF calibration {window} masked={mask_ca_h} offset={offset:g} '
                              f'sigma={dispersion} v={velocity_error(result):+.3f} '
                              f'disp={result["disp"]:.3f} v_bias={result["v_bias"]:+.3f} '
                              f'calib_resid={result["calib_resid"]:+.3f} '
                              f'mocks={result["n_mc_valid"]}/50 reason={result["reason"]}', flush=True)
                        self.assertTrue(result['valid'], result)
                        self.assertLessEqual(abs(velocity_error(result)), velocity_tolerance(window), result)
                        tolerance = .05 if mask_ca_h else .03
                        self.assertLessEqual(abs(result['disp'] - dispersion), tolerance * dispersion, result)

    def test_noisy_recovery(self):
        for window in WINDOWS:
            wave, template = setup(window)
            truth = spectrum(wave, Z_TRUE, 80)
            continuum = 1.15 + .00022 * (wave - 4600)
            for sn in (5, 15, 50):
                with self.subTest(window=window, sn=sn):
                    rng = np.random.default_rng(20261217 + sn)
                    error = continuum / sn
                    start = perf_counter()
                    results = [measure(window, wave, template, truth + rng.normal(0, error), error,
                                       seed=20261217 + i) for i in range(30)]
                    seconds = (perf_counter() - start) / len(results)
                    valid = [item for item in results if item['valid']]
                    self.assertTrue(valid, [item['reason'] for item in results])
                    v = np.array([velocity_error(item) for item in valid])
                    sigma = np.array([item['disp'] - 80 for item in valid])
                    uncertainty = [item for item in valid if np.isfinite(item['e_z'])]
                    e_v = np.median([item['e_z'] * C_KMS / (1 + item['z'])
                                     for item in uncertainty]) if uncertainty else np.nan
                    e_sigma = np.median([item['e_disp'] for item in uncertainty]) if uncertainty else np.nan
                    bias_v, bias_sigma = np.median(v), np.median(sigma)
                    spread_v, spread_sigma = np.std(v), np.std(sigma)
                    ratio_v, ratio_sigma = e_v / spread_v, e_sigma / spread_sigma
                    print(f'CCF {window} S/N={sn}: {len(valid)}/30; uncertainty={len(uncertainty)}/30; '
                          f'v={bias_v:+.3f} scatter={spread_v:.3f} e={e_v:.3f} ratio={ratio_v:.3f}; '
                          f'disp={bias_sigma:+.3f} scatter={spread_sigma:.3f} '
                          f'e={e_sigma:.3f} ratio={ratio_sigma:.3f}; {seconds:.4f} s/spectrum',
                          flush=True)
                    for measurement, bias, error_median, ratio in (
                        ('velocity', bias_v, e_v, ratio_v),
                        ('dispersion', bias_sigma, e_sigma, ratio_sigma),
                    ):
                        with self.subTest(measurement=measurement):
                            self.assertLessEqual(abs(bias), error_median)
                            self.assertTrue(1 / 1.5 <= ratio <= 1.5, ratio)

    def test_seed(self):
        for window in WINDOWS:
            with self.subTest(window=window):
                wave, template = setup(window)
                data = spectrum(wave, Z_TRUE, 80)
                first = measure(window, wave, template, data, seed=6101)
                repeat = measure(window, wave, template, data, seed=6101)
                self.assertTrue(first['valid'], first)
                self.assertGreaterEqual(first['n_mc_valid'], 25)
                for field in ('e_z', 'e_disp', 'n_mc_valid'):
                    self.assertEqual(first[field], repeat[field])

    def test_edges_and_failure(self):
        for window in WINDOWS:
            wave, template = setup(window)
            for name in ('outside_velocity', 'all_masked', 'outside_dispersion'):
                with self.subTest(window=window, case=name):
                    outside = (1 + Z_GUESS) * np.exp(535 / C_KMS) - 1
                    redshift = outside if name == 'outside_velocity' else Z_TRUE
                    dispersion = 380 if name == 'outside_dispersion' else 80
                    data = spectrum(wave, redshift, dispersion)
                    mask = np.full_like(wave, name == 'all_masked', dtype=bool)
                    result = measure(window, wave, template, data, mask=mask)
                    self._assert_invalid(result)

    def _assert_invalid(self, result):
        self.assertFalse(result['valid'], result)
        self.assertTrue(result['reason'])
        self.assertTrue(all(np.isnan(result[key]) for key in ('z', 'e_z', 'disp', 'e_disp', 'r')))

    def test_default_off_identity(self):
        for window in WINDOWS:
            with self.subTest(window=window):
                self._check_default_off(window)

    def _check_default_off(self, window):
        wave, template = setup(window)
        data = spectrum(wave, Z_TRUE, 80)
        error = np.ones_like(wave)
        args = SimpleNamespace(
            redshift=[Z_GUESS, 0., Z_GUESS - .001, Z_GUESS + .001],
            plot=False, mask_file=None, rsp_file='rsp.fits', rsp_nl_file='rsp_nl.fits',
            config_file='fit.config', w_range=window, w_range_nl=window,
            flux_scale=(-1, 1), emission_lines_file=None, ignore_gas=True,
            single_gas_fit=True, sigma_gas=1., sigma=(1., 10., .1, 300.),
            AV=(0., .1, 0., 1.), sigma_inst=.6, label='test', output_path='.',
            bin_AV=10)
        state = SimpleNamespace(
            best_redshift=Z_GUESS, e_redshift=.0001, best_sigma=70., e_sigma=20.,
            spectra={'model_ssp_min_uncorr': template, 'model_joint': template})
        decomposition = {'stellar_interpolated': data,
                         'line_mask': np.zeros_like(wave, dtype=bool),
                         'eline_residual': np.zeros_like(wave)}
        def make_fit(*_, **__):
            sps = deepcopy(state)
            sps.output_fits_hdu = lambda **_: sps.spectra['model_joint'].copy()
            return None, sps

        with (patch.object(dap_core, 'decompose_spectrum_masked_iterative',
                           return_value=decomposition),
              patch.object(dap_core, 'process_elines_spec'),
              patch.object(dap_core, 'auto_rsp_elines_rnd', side_effect=make_fit) as rsp,
              patch.object(dap_core, '_adopt_stellar_ccf') as ccf,
              patch.object(dap_core, '_residual_continuum', return_value=(np.zeros_like(wave), 25., 0)),
              patch.object(dap_core, 'create_rsp_table', side_effect=lambda i, sps: Table(
                  {'id_fib': [i], 'z': [sps.best_redshift], 'disp': [sps.best_sigma]})),
              patch.object(dap_core, 'create_coeffs_table', return_value=Table({'id_fib': [0]})),
              patch.object(dap_core, 'create_elines_table', return_value=Table({'id_fib': [0]}))):
            def run(**kwargs):
                return dap_core.fit_individual_rss_spectrum_or_adopt_result(
                    wave, data, error, error, Table({'id': ['fiber']}), 0, Table(),
                    [], {}, args, fixed_stellar_redshift=True, fit_PM=False, fit_NP=False, **kwargs)
            default = run()
            explicit = run(stellar_ccf=False)
            ccf.assert_not_called()
            self.assertEqual(rsp.call_args_list[0].kwargs, rsp.call_args_list[1].kwargs)
            for original, disabled in zip(rsp.call_args_list[0].args, rsp.call_args_list[1].args):
                np.testing.assert_array_equal(original, disabled)
            np.testing.assert_array_equal(default[0].as_array(), explicit[0].as_array())
            np.testing.assert_array_equal(default[-2], explicit[-2])
            self.assertEqual(explicit[-1].best_sigma, state.best_sigma)
