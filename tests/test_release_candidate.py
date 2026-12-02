"""Regression for PEP 440 prereleases and Step 3 uncertainty metadata."""
from pathlib import Path
import tempfile
import unittest

from astropy.io import fits
from astropy.table import Table
import numpy as np

from lvmdap.dap_core import split_fe_table
from lvmdap.dap_tools import read_DAP_file
from lvmdap.joint_uncertainty import analytic_errors, joint_errors


class CandidateTest(unittest.TestCase):
    def test_release_candidate_uses_the_wide_reader(self):
        main = fits.PrimaryHDU()
        main.header['DAP_VER'] = '2.1.0rc1'
        main.header['HVCOR'] = 0.
        row = Table({'id': ['fiber']})
        hdus = [main, *(fits.BinTableHDU(row, name=name)
                        for name in ('PT', 'RSP'))]
        hdus.append(fits.BinTableHDU(Table(names=('id', 'id_rsp'), dtype=('U8', int)), name='COEFFS'))
        for band in 'BRI':
            hdus.append(fits.BinTableHDU(row, name=f'NP_ELINES_{band}'))
            sample = row.copy()
            sample[f'flux_{band}_5007.00_pm'] = [1.]
            hdus.append(fits.BinTableHDU(sample, name=f'PM_ELINES_{band}'))
        with tempfile.TemporaryDirectory() as output:
            filename = Path(output) / 'rc.fits'
            fits.HDUList(hdus).writeto(filename)
            recovered = read_DAP_file(filename)
        self.assertEqual(recovered['flux_R_5007.00_pm'][0], 1.)

    def test_noise_and_degrees_of_freedom(self):
        wave = np.arange(4980., 5031., .5)
        err = np.full(wave.size, 2.)
        first = analytic_errors(wave, err, [5000.], [1.], [30.], .5, 120, 30)
        expected = 4 * np.sqrt(3 * np.sqrt(np.pi) * .5)
        self.assertAlmostEqual(first[0, 0], expected)
        self.assertTrue(np.isnan(analytic_errors(wave, err, [5000.], [1.], [30.],
                                                .5, 120, 0)).all())
        reported, raw, dof = joint_errors(
            wave, err, np.array([5000., 5000.8]), np.array([1., 1.]),
            np.array([30., 10.]), np.zeros(2), np.arange(2),
            np.ones(2, bool), np.array([True, False]), .5, 0.)
        self.assertEqual(dof, len(wave) - 5)
        self.assertTrue(np.isfinite(raw).all())
        self.assertTrue(np.all(reported >= raw))

    def test_error_columns_survive_band_partition(self):
        table = Table({'id': ['fiber'], 'e_flux_Halpha_6562.85_best_raw': [1.],
                       'e_flux_Halpha_6562.85_best_analytic_seq': [2.]})
        _, red, _ = split_fe_table(table)
        self.assertEqual(red.colnames, table.colnames)
