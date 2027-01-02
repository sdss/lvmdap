"""Synthetic checks for the per-spectrum CCF and FIT3D dispersion setup."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zlib import crc32

from astropy.table import Table
import numpy as np

from lvmdap import dap_core
from lvmdap.pyFIT3D.modelling.stellar import _sigma_profile_error
from lvmdap.random_seed import run_random_seed
from lvmdap.stellar_ccf import CCF_COLUMNS, C_KMS, NOISY_MOCKS, measure_stellar_ccf


WINDOW = (3750., 4200.)
Z = 0.001
PRIOR = (Z - 400. / C_KMS, Z + 400. / C_KMS)
LSF = 0.6
LINES = ((3889.1, .40, 1.25), (3933.66, .72, 1.65),
         (3968.47, .63, 1.55), (4101.74, .44, 1.65))


def spectrum(wave, redshift, lsf):
    flux = np.ones_like(wave)
    for rest, depth, width in LINES:
        centre = rest * (1 + redshift)
        intrinsic = width * (1 + redshift)
        broadened = np.hypot(intrinsic, lsf)
        flux -= depth * intrinsic / broadened * np.exp(-0.5 * ((wave - centre) / broadened)**2)
    return flux


def synthetic_spectrum():
    rest_wave = np.arange(3700., 4251., .5)
    wave = rest_wave * (1 + Z)
    template = (rest_wave, spectrum(rest_wave, 0., 0.))
    return wave, spectrum(wave, Z, LSF), np.full_like(wave, .01), np.full_like(wave, LSF), template


class StellarCCFTest(unittest.TestCase):
    def test_seeded_measurement(self):
        wave, flux, error, lsf, template = synthetic_spectrum()
        bad = np.zeros_like(wave, dtype=bool)
        operands = (wave, flux, error, lsf, bad, template, Z, PRIOR, WINDOW, 5.)
        first = measure_stellar_ccf(*operands, seed=35145)
        second = measure_stellar_ccf(*operands, seed=35145)
        self.assertIn(first['ccf_valid'], (1, 3))
        self.assertGreaterEqual(first['ccf_peak'], .2)
        self.assertTrue(np.isfinite(first['e_ccf_vel']))
        tolerance = .1 * C_KMS * 2 * np.sqrt(2 * np.log(2)) * LSF / (np.mean(WINDOW) * (1 + Z))
        self.assertLessEqual(abs(first['ccf_vel'] - C_KMS * Z), tolerance)
        np.testing.assert_equal(first, second)

    def test_all_masked(self):
        wave, flux, error, lsf, template = synthetic_spectrum()
        bad = np.ones_like(wave, dtype=bool)
        result = measure_stellar_ccf(wave, flux, error, lsf, bad, template, Z, PRIOR, WINDOW, 5., seed=6101)
        self.assertTrue(all(np.isnan(result[column]) for column in CCF_COLUMNS))
        self.assertTrue(np.isnan(result['unresolved_sigma_limit']))

    def test_unresolved_result_retains_zero_mc_error_and_calibration_limit(self):
        wave, flux, error, lsf, template = synthetic_spectrum()
        bad = np.zeros_like(wave, dtype=bool)
        velocity = C_KMS * Z
        unresolved = (velocity, 9., .9)
        calibration = [(velocity, 10. + i, .9) for i in range(21)]
        moments = [unresolved, *calibration, *([unresolved] * NOISY_MOCKS)]
        with patch('lvmdap.stellar_ccf._main_lobe', side_effect=moments):
            result = measure_stellar_ccf(wave, flux, error, lsf, bad, template, Z, PRIOR, WINDOW, 5., seed=6101)
        self.assertEqual(result['ccf_valid'], 3)
        self.assertEqual(result['ccf_disp'], 0.)
        self.assertEqual(result['e_ccf_disp'], 0.)
        self.assertEqual(result['unresolved_sigma_limit'], 20.)


class SigmaProfileTest(unittest.TestCase):
    def test_parabola_uses_nearby_samples_and_lowest_duplicate(self):
        sigma = (80., 92., 96., 100., 104., 108., 120.)
        profile = [(value, 30. + ((value - 100.) / 3.)**2) for value in sigma]
        profile.append((100., 1000.))
        fit = np.polynomial.polynomial.polyfit
        with patch.object(np.polynomial.polynomial, 'polyfit', wraps=fit) as parabola:
            self.assertAlmostEqual(_sigma_profile_error(profile), 3.)
        self.assertEqual(len(parabola.call_args.args[0]), 5)

    def test_one_sided_nearby_points_use_the_bracketing_triple(self):
        profile = [(70., 100.), (80., 0.), (81., .5), (82., 2.), (83., 4.5), (84., 8.)]
        self.assertAlmostEqual(_sigma_profile_error(profile), np.sqrt(110. / 105.))

    def test_fallbacks(self):
        self.assertTrue(np.isnan(_sigma_profile_error([(45., 2.), (45., 1.)])))
        self.assertEqual(_sigma_profile_error([(45., 1.), (60., 2.)]), 15.)
        self.assertEqual(_sigma_profile_error([(10., 1.), (20., 2.), (30., 5.)]), 20.)
        self.assertEqual(_sigma_profile_error([(10., 10.), (20., 0.), (30., np.nan)],
                                              fit_curvature=False), 20.)
        with patch.object(np.polynomial.polynomial, 'polyfit', side_effect=np.linalg.LinAlgError):
            self.assertEqual(_sigma_profile_error([(10., 12.), (20., 2.), (30., 12.)]), 20.)


class FIT3DSetupTest(unittest.TestCase):
    def _fit_inputs(self, sigma, *, dispersion=0., error=0., unresolved_limit=20., seed_state=(123, 7),
                    ccf_vel=Z * C_KMS, velocity_tolerance=None, max_stellar_sigma=None):
        wave, flux, eflux, lsf, template = synthetic_spectrum()
        args = SimpleNamespace(
            redshift=[Z, 0., *PRIOR], sigma=sigma, plot=False, mask_file=None,
            rsp_file='rsp.fits', rsp_nl_file='rsp_nl.fits', config_file='fit.config',
            w_range=WINDOW, w_range_nl=WINDOW, flux_scale=(-1, 1), emission_lines_file=None,
            ignore_gas=True, single_gas_fit=True, sigma_gas=1., AV=(0., .1, 0., 1.),
            sigma_inst=LSF, label='test', output_path='.', bin_AV=10,
        )
        if velocity_tolerance is not None:
            args.velocity_tolerance = velocity_tolerance
        decomposition = {'stellar_interpolated': flux, 'eline_residual': np.zeros_like(wave),
                         'line_mask': np.zeros_like(wave, dtype=bool)}
        result = dict(ccf_vel=ccf_vel, e_ccf_vel=2., ccf_disp=dispersion, e_ccf_disp=error,
                      ccf_peak=.9, ccf_valid=3, unresolved_sigma_limit=unresolved_limit)
        token = run_random_seed.set(seed_state)
        try:
            with (patch.object(dap_core, 'decompose_spectrum_masked_iterative', return_value=decomposition),
                  patch.object(dap_core, 'process_elines_spec'),
                  patch.object(dap_core, 'fit_emission_line_system', return_value=None) as ca_hk,
                  patch.object(dap_core, 'measure_stellar_ccf', return_value=result) as ccf,
                  patch.object(dap_core, 'auto_rsp_elines_rnd', side_effect=RuntimeError('FIT3D intercepted')) as fit):
                with self.assertRaisesRegex(RuntimeError, 'FIT3D intercepted'):
                    dap_core.fit_individual_rss_spectrum_or_adopt_result(
                        wave, flux, eflux, lsf, Table({'id': ['fiber']}), 0,
                        Table({'wl': np.array([], dtype=float)}), [], {}, args,
                        stellar_kinematics=(template, Z), fit_PM=False, fit_NP=False,
                        max_stellar_sigma=max_stellar_sigma,
                    )
            self.assertEqual(run_random_seed.get(), seed_state)
            self.assertEqual(ccf.call_args.kwargs['seed'].entropy,
                             [seed_state[0] if seed_state else 0, crc32(b'fiber')])
            self.ccf_kwargs = ccf.call_args.kwargs
            self.ca_hk_kwargs = ca_hk.call_args.kwargs
            return fit.call_args.kwargs
        finally:
            run_random_seed.reset(token)

    def _grid_self_calls(self, tolerance, **settings):
        """Run the direct fit with a fake first loop; return the grid call and both FIT3D calls."""
        wave, flux, eflux, lsf, template = synthetic_spectrum()
        args = SimpleNamespace(
            redshift=[Z, 0., *PRIOR], sigma=(10., 5., .1, 30.), plot=False, mask_file=None,
            rsp_file='rsp.fits', rsp_nl_file='rsp_nl.fits', config_file='fit.config',
            w_range=WINDOW, w_range_nl=WINDOW, flux_scale=(-1, 1), emission_lines_file=None,
            ignore_gas=True, single_gas_fit=True, sigma_gas=1., AV=(0., .1, 0., 1.),
            sigma_inst=LSF, label='test', output_path='.', bin_AV=10,
            velocity_tolerance=tolerance, **settings)
        models = SimpleNamespace(wavelength=wave, flux_models=flux[None])
        first = SimpleNamespace(models=models, ssp_nl_fit=models, best_redshift=Z, best_sigma=12.,
                                best_AV=.1, coeffs_ssp_MC=np.array([1.]))
        decomposition = {'stellar_interpolated': flux, 'eline_residual': np.zeros_like(wave),
                         'line_mask': np.zeros_like(wave, dtype=bool)}
        ccf = dict(ccf_vel=Z * C_KMS, e_ccf_vel=2., ccf_disp=0., e_ccf_disp=0., ccf_peak=.9,
                   ccf_valid=3, unresolved_sigma_limit=20.)
        kin = dict(z=Z + 1e-5, e_z=1e-6, sigma=9., e_sigma=3., z_at_edge=False, sigma_at_edge=False)
        with (patch.object(dap_core, 'decompose_spectrum_masked_iterative', return_value=decomposition),
              patch.object(dap_core, 'process_elines_spec'),
              patch.object(dap_core, 'fit_emission_line_system', return_value=None),
              patch.object(dap_core, 'measure_stellar_ccf', return_value=ccf),
              patch('lvmdap.stellar_grid.fit_stellar_kinematics_grid_self', return_value=kin) as grid,
              patch.object(dap_core, 'auto_rsp_elines_rnd', side_effect=lambda *a, **k: (None, first)) as fit):
            with self.assertRaises(AttributeError):  # the fake fit has no spectra: stops after the fits
                dap_core.fit_individual_rss_spectrum_or_adopt_result(
                    wave, flux, eflux, lsf, Table({'id': ['fiber']}), 0,
                    Table({'wl': np.array([], dtype=float)}), [], {}, args,
                    stellar_kinematics=(template, Z), fit_PM=False, fit_NP=False)
        return grid, fit.call_args_list, kin

    def test_fourier_is_the_default(self):
        target = 'lvmdap.stellar_fourier.fit_stellar_kinematics_fourier_grid'
        for settings in ({}, {'stellar_kinematics_method': None}):
            with patch(target, side_effect=ValueError('no fit')) as direct:
                grid, _, _ = self._grid_self_calls(150., **settings)
            grid.assert_not_called()
            self.assertEqual(direct.call_args.kwargs['method'], 'fourier')

    def test_grid_self_uses_a_fifth_of_the_tolerance(self):
        grid, fits, kin = self._grid_self_calls(150., stellar_kinematics_method='grid_self')
        self.assertEqual((grid.call_args.kwargs['vel_range'], grid.call_args.kwargs['sigma_range']), (30., 30.))
        self.assertEqual(len(fits), 2)
        second = fits[1].kwargs
        self.assertEqual([second[k] for k in ('min_redshift', 'max_redshift', 'min_sigma', 'max_sigma')],
                         [kin['z'], kin['z'], 9., 9.])

    def test_grid_self_yaml_ranges_and_fit3d(self):
        grid, _, _ = self._grid_self_calls(150., stellar_kinematics_method='grid_self',
                                           stellar_grid_self_vel_range=45, stellar_grid_self_sigma_range=20)
        self.assertEqual((grid.call_args.kwargs['vel_range'], grid.call_args.kwargs['sigma_range']), (45., 20.))
        grid, fits, _ = self._grid_self_calls(150., stellar_kinematics_method='fit3d')
        grid.assert_not_called()
        self.assertEqual(len(fits), 1)

    def test_fourier_methods_fix_their_values_in_the_second_fit(self):
        target = 'lvmdap.stellar_fourier.fit_stellar_kinematics_fourier_grid'
        kin = dict(z=Z + 2e-5, e_z=1e-6, sigma=21., e_sigma=3., z_at_edge=False, sigma_at_edge=False)
        for method in ('fourier', 'fourier_grid'):
            with patch(target, return_value=kin) as direct:
                grid, fits, _ = self._grid_self_calls(150., stellar_kinematics_method=method,
                                                      stellar_fourier_mdegree=0, stellar_hybrid_vel_range=8)
            grid.assert_not_called()
            call = direct.call_args.kwargs
            self.assertEqual([call[k] for k in ('method', 'mdegree', 'vel_range', 'sigma_range', 'sigma_bounds')],
                             [method, 0, 8., 30., (.1, 30.)])
            self.assertEqual([fits[1].kwargs[k] for k in ('min_redshift', 'max_redshift', 'min_sigma', 'max_sigma')],
                             [kin['z'], kin['z'], 21., 21.])
            # unset keys: degree 4 and 5 km/s; a failure keeps the first loop
            with patch(target, side_effect=ValueError('no fit')) as direct:
                _, fits, _ = self._grid_self_calls(150., stellar_kinematics_method=method)
            self.assertEqual([direct.call_args.kwargs[k] for k in ('mdegree', 'vel_range')], [4, 5.])
            self.assertEqual(len(fits), 1)

    def test_mask_lines_are_added_to_the_kinematics_only(self):
        target = 'lvmdap.stellar_fourier.fit_stellar_kinematics_fourier_grid'
        bad = {}
        for name, lines in (('null', None), ('none', []), ('lines', [3868.75, 4026.19])):
            with patch(target, side_effect=ValueError('no fit')) as direct:
                _, fits, _ = self._grid_self_calls(150., stellar_kinematics_mask_lines=lines)
            wave, _, _, lsf, bad[name] = direct.call_args.args
            self.assertEqual(len(fits), 1)
        np.testing.assert_array_equal(bad['null'], bad['none'])
        expected = np.zeros(wave.size, dtype=bool)
        for line in (3868.75, 4026.19):
            expected |= np.abs(wave - line * (1 + Z)) <= 3 * np.interp(line * (1 + Z), wave, lsf)
        self.assertTrue(expected.any())
        np.testing.assert_array_equal(bad['lines'], bad['null'] | expected)

    def test_stellar_velocity_tolerance(self):
        value = dap_core.stellar_velocity_tolerance
        self.assertEqual([value(SimpleNamespace(velocity_tolerance=150, stellar_velocity_tolerance=v))
                          for v in (None, 500)], [150., 500.])
        self.assertEqual(value(SimpleNamespace(velocity_tolerance=150)), 150.)

    def test_stellar_sigma_is_for_the_stars_only(self):
        grid, fits, _ = self._grid_self_calls(150., stellar_kinematics_method='grid_self', stellar_sigma=[40, 10, .1, 250])
        self.assertEqual(grid.call_args.kwargs['sigma_bounds'], (.1, 250.))
        grid, fits, _ = self._grid_self_calls(150., stellar_kinematics_method='grid_self', stellar_sigma=None)
        self.assertEqual(grid.call_args.kwargs['sigma_bounds'], (.1, 30.))
        args = SimpleNamespace(sigma=(1, 5, .1, 30), stellar_sigma=[40, 10, .1, 250])
        self.assertEqual(dap_core._stellar_sigma_settings(args), [40., 10., .1, 250.])
        self.assertEqual(args.sigma, (1, 5, .1, 30))  # the gas width limit is not touched
        for wrong in ([40, 10, .1], [1, 5, 10, 30], 'abcd', 250):
            args.stellar_sigma = wrong
            with self.assertRaises(ValueError):
                dap_core._stellar_sigma_settings(args)

    def test_unresolved_and_resolved_search_ranges(self):
        cases = (
            ((35., 5., .1, 300.), 0., 0., 20., (20., 5., .1, 20.)),
            ((10., 3., .1, 15.), 0., 2., 20., (10., 3., .1, 15.)),
            ((35., 5., 25., 300.), 0., 0., 20., (35., 5., 25., 300.)),
            ((10., 5., .1, 300.), 90., 5., np.nan, (90., 5., 75., 105.)),
            ((35., 5., 20., 300.), 0., 0., 20., (20., 0., 20., 20.)),
            ((10., 5., .1, 30.), 90., 5., np.nan, (10., 5., .1, 30.)),
            ((12., 5., 30., .1), 0., 0., 20., (12., 0., 12., 12.)),
            ((np.nan, np.nan, .1, 300.), 0., 0., 20., (.1, 0., .1, 20.)),
        )
        for yaml_sigma, dispersion, error, limit, expected in cases:
            with self.subTest(sigma=yaml_sigma, dispersion=dispersion, limit=limit):
                fit = self._fit_inputs(yaml_sigma, dispersion=dispersion, error=error, unresolved_limit=limit)
                self.assertEqual(tuple(fit[key] for key in ('input_sigma', 'delta_sigma', 'min_sigma', 'max_sigma')),
                                 expected)

    def test_ccf_seed_without_run_context(self):
        self._fit_inputs((10., 5., .1, 300.), seed_state=None)

    def test_ca_hk_range_and_ccf_search_follow_velocity_tolerance(self):
        self._fit_inputs((10., 5., .1, 300.), velocity_tolerance=150.)
        self.assertAlmostEqual(self.ca_hk_kwargs['velocity_range'], 30.)
        self.assertAlmostEqual(self.ccf_kwargs['half_range_kms'], 525.)

    def test_failed_ccf_gives_free_z_search(self):
        # Owner 2026-12-19: CCF not valid -> FIT3D z search over z_stars +- velocity_tolerance.
        sigma = (10., 5., .1, 300.)
        fit = self._fit_inputs(sigma, ccf_vel=np.nan, dispersion=np.nan, error=np.nan,
                               unresolved_limit=np.nan, velocity_tolerance=150.)
        half = 150. / C_KMS
        self.assertAlmostEqual(fit['input_redshift'], Z)
        self.assertAlmostEqual(fit['min_redshift'], max(Z - half, PRIOR[0]))
        self.assertAlmostEqual(fit['max_redshift'], min(Z + half, PRIOR[1]))
        self.assertAlmostEqual(fit['delta_redshift'], half / 10)
        self.assertEqual(tuple(fit[key] for key in ('input_sigma', 'delta_sigma', 'min_sigma', 'max_sigma')),
                         sigma)
        self.assertTrue(fit['strict_redshift_bounds'])
        self.assertFalse(fit['strict_sigma_bounds'])

    def test_lv_sigma_cap(self):
        # Owner 2026-12-19 (LV): per-bin sigma* <= 1.2 sigma* of the brightest spectrum.
        for ccf_vel in (Z * C_KMS, np.nan):
            with self.subTest(ccf_vel=ccf_vel):
                fit = self._fit_inputs((10., 5., .1, 300.), ccf_vel=ccf_vel, dispersion=np.nan,
                                       error=np.nan, unresolved_limit=np.nan, max_stellar_sigma=60.)
                self.assertLessEqual(fit['max_sigma'], 60.)
                self.assertLessEqual(fit['input_sigma'], fit['max_sigma'])
                self.assertLessEqual(fit['min_sigma'], fit['max_sigma'])

    def test_valid_ccf_sets_narrow_strict_search(self):
        fit = self._fit_inputs((10., 5., .1, 300.))
        half = 15. / C_KMS
        self.assertAlmostEqual(fit['min_redshift'], max(Z - half, PRIOR[0]))
        self.assertAlmostEqual(fit['max_redshift'], min(Z + half, PRIOR[1]))
        self.assertAlmostEqual(fit['delta_redshift'], half / 10)
        self.assertTrue(fit['strict_redshift_bounds'])
