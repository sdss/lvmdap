"""Aperture flux of the degenerate BEST groups when a mask falls within the main line."""
import unittest

import numpy as np
from astropy.table import Table

from lvmdap.dap_core import split_fits_emission_hdus
from lvmdap.gas_width import aperture_error, aperture_flux, correct_degenerate_best_groups, fill_masked_aperture
from lvmdap.production_products import MEASUREMENT

WAVE = np.arange(4800.0, 4920.0, 0.5)
CENTER, WIDTH, FLUX = 4861.36, 0.67, 200.0
KEYS = ['HeII_4859.30', 'Hbeta_4861.36']


def spectrum():
    """Return a noiseless Gaussian line and constant errors."""
    return (FLUX / (WIDTH * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((WAVE - CENTER) / WIDTH)**2),
            np.full(WAVE.shape, 0.5))


def mask(n):
    """Mask the ``n`` pixels closest to the centre of the line."""
    bad = np.zeros(WAVE.shape, bool)
    bad[np.argsort(abs(WAVE - CENTER))[:n]] = True
    return bad


def replaced(n):
    """Run the correction on a degenerate pair with ``n`` masked pixels."""
    gas, error = spectrum()
    best = Table()
    for key, flux in zip(KEYS, (-100.0, 290.0)):
        for field, value in (('flux', flux), ('e_flux', 1.0), ('vel', 0.0), ('disp', WIDTH)):
            best[f'{field}_{key}_best'] = [value]
    count = correct_degenerate_best_groups(
        best, KEYS, WAVE, gas[None], error[None], mask(n)[None], np.full((1, WAVE.size), WIDTH),
        np.zeros(1), (30.0, 0.8))
    return count, best


class DegenerateMaskedCoreTest(unittest.TestCase):
    """Tests of ``fill_masked_aperture`` and of its use in the BEST table."""

    def test_no_mask_gives_the_same_aperture(self):
        """Without masked pixels nothing changes."""
        gas, error = spectrum()
        window = abs(WAVE - CENTER) < 4
        self.assertEqual(fill_masked_aperture(WAVE, gas, error, mask(0), window, CENTER, WIDTH),
                         (aperture_flux(WAVE, gas, mask(0), window), aperture_error(WAVE, error, mask(0), window), 1.0))

    def test_masked_centre_recovers_the_flux(self):
        """The flux is recovered, and its error grows with the masked fraction."""
        gas, error = spectrum()
        window = abs(WAVE - CENTER) < 4
        errors = []
        for n in range(4):
            flux, sigma, visible = fill_masked_aperture(WAVE, gas, error, mask(n), window, CENTER, WIDTH)
            self.assertAlmostEqual(flux / FLUX, 1, delta=0.01)
            errors.append(sigma)
        self.assertLess(visible, 0.4)
        self.assertTrue(np.all(np.diff(errors) > 0))
        self.assertLess(aperture_flux(WAVE, gas, mask(3), window), 0.4 * FLUX)

    def test_fully_masked_line(self):
        """Without any pixel of the line the visible fraction is zero."""
        gas, error = spectrum()
        self.assertEqual(fill_masked_aperture(WAVE, gas, error, abs(WAVE - CENTER) < 3, abs(WAVE - CENTER) < 6,
                                              CENTER, WIDTH)[2], 0.0)

    def test_best_table(self):
        """Flags and values without mask, with a small mask and with a large one."""
        for n, count, flags, flux in ((0, 1, (2, 1), FLUX), (2, 1, (2, 3), FLUX), (3, 1, (2, 3), FLUX), (6, 0, (4, 4), np.nan)):
            with self.subTest(masked=n):
                done, best = replaced(n)
                self.assertEqual(done, count)
                self.assertEqual(tuple(best[f'degen_{key}_best'][0] for key in KEYS), flags)
                self.assertTrue(np.isnan(best[f'flux_{KEYS[0]}_best'][0]))
                if done:
                    self.assertAlmostEqual(best[f'flux_{KEYS[1]}_best'][0] / flux, 1, delta=0.01)
                else:
                    self.assertTrue(np.isnan(best[f'flux_{KEYS[1]}_best'][0]))

    def test_flag_is_in_the_compact_products(self):
        """The compact profile keeps the ``degen`` columns."""
        self.assertTrue(MEASUREMENT.match('degen_Hbeta_4861.36_best'))

    def test_flag_is_written_as_an_integer(self):
        """The FITS table keeps the values of the flag."""
        table = Table({'id': ['a'] * 5, 'degen_Hbeta_4861.36_best': np.arange(5, dtype=np.int8)})
        hdu = split_fits_emission_hdus(table, 'BEST_ELINES_B')[0]
        self.assertEqual(hdu.data['degen_Hbeta_4861.36_best'].tolist(), [0, 1, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
