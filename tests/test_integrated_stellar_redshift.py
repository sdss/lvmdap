"""Regression for the continuum-weighted integrated stellar redshift."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from astropy.table import Table
import numpy as np

from lvmdap import dap_core


class IntegratedStellarRedshiftTest(unittest.TestCase):
    def test_return_template_fit_and_use_cahk_as_grid_center(self):
        wave = np.arange(3890., 4051.)
        flux = np.full(wave.shape, 20.)
        error = np.ones_like(wave)
        step = 5. / dap_core.__c__
        ca_velocity = 15.
        velocity_tolerance = 150.
        rsp_redshift = 8. / dap_core.__c__
        args = SimpleNamespace(
            redshift=[0., step, -.001, .001], plot=False, mask_file=None,
            velocity_tolerance=velocity_tolerance,
            rsp_file='rsp.fits', rsp_nl_file='rsp_nl.fits', config_file='fit.config',
            w_range=(3890., 4050.), w_range_nl=(3890., 4050.), flux_scale=(-1, 1),
            emission_lines_file=None, ignore_gas=False, single_gas_fit=True,
            sigma_gas=1., sigma=(1., 1., .1, 10.), AV=(0., .1, 0., 1.),
            sigma_inst=0., label='test', output_path='.', bin_AV=10)
        absorption = dict(fit=SimpleNamespace(
            final_fit_params_mean=[[0., 0., 0., ca_velocity]],
            final_fit_params_std=[[0., 0., 0., 1.]]), config=None,
            mask=np.zeros(wave.shape, dtype=bool))
        decomposition = dict(stellar_interpolated=flux, line_mask=absorption['mask'],
                             eline_residual=np.zeros_like(wave))
        with (patch.object(dap_core, 'decompose_spectrum_masked_iterative',
                           return_value=decomposition),
              patch.object(dap_core, 'process_elines_spec'),
              patch.object(dap_core, 'fit_emission_line_system', return_value=absorption),
              patch.object(dap_core, 'auto_rsp_elines_rnd',
                           return_value=(None, SimpleNamespace(best_redshift=rsp_redshift))) as rsp):
            actual = dap_core.fit_individual_rss_spectrum_or_adopt_result(
                wave, flux, error, error, Table({'id': ['fiber']}), 0,
                Table(), [], {}, args, stellar_redshift_only=True)
        self.assertEqual(actual, rsp_redshift)
        rsp.assert_called_once()
        opts = rsp.call_args.kwargs
        self.assertAlmostEqual(opts['input_redshift'] * dap_core.__c__, ca_velocity)
        self.assertAlmostEqual(opts['min_redshift'] * dap_core.__c__, ca_velocity - velocity_tolerance / 3)
        self.assertAlmostEqual(opts['max_redshift'] * dap_core.__c__, ca_velocity + velocity_tolerance / 3)
        self.assertAlmostEqual(opts['delta_redshift'] * dap_core.__c__, velocity_tolerance / 30)
        self.assertTrue(opts['strict_redshift_bounds'])
        self.assertFalse(opts['fit_gas'])
        np.testing.assert_array_equal(rsp.call_args.args[1], flux)
        self.assertEqual(args.redshift, [0., step, -.001, .001])
