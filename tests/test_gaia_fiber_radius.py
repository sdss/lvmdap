"""Gaia match with the actual aperture size of binned spectra (owner 2026-12-19)."""
import os
import tempfile
import unittest

import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmdap import gaia_stars as gs


def _frame(path, nmember=None):
    cols = [fits.Column(name='fiberid', format='K', array=np.array([1, 2]))]
    if nmember is not None:
        cols.append(fits.Column(name='nmember', format='K', array=np.asarray(nmember)))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name='SLITMAP')]).writeto(path)


class FiberRadiusTest(unittest.TestCase):
    def test_radii_binned_and_unbinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            binned, native = os.path.join(tmp, 'b.fits'), os.path.join(tmp, 'n.fits')
            _frame(binned, [19, 4])
            _frame(native)
            np.testing.assert_allclose(gs.fiber_radii(binned, [1, 2, 3]),
                                       [17.65 * np.sqrt(19), 35.3, 17.65])
            np.testing.assert_allclose(gs.fiber_radii(native, [1, 2]), [17.65, 17.65])
            np.testing.assert_allclose(gs.fiber_radii(os.path.join(tmp, 'missing.fits'), [1]), [17.65])

    def test_star_off_centre_in_binned_aperture(self):
        fibers = Table({'ra': [150.0, 150.1], 'dec': [0.0, 0.0]})
        stars = Table({'ra': [150.0 + 42 / 3600.], 'dec': [0.0]})  # 42" from the first centre
        fi, _, _, _ = gs.pairs(fibers, stars, 17.65, 2.0)
        self.assertEqual(len(fi), 0)  # one native fibre: missed
        fi, _, sep, frac = gs.pairs(fibers, stars, np.array([17.65 * np.sqrt(12), 17.65]), 1.0)
        self.assertEqual(list(fi), [0])
        self.assertAlmostEqual(float(sep[0]), 42., places=3)
        self.assertGreater(float(frac[0]), 0.99)  # radius 61" > 100 sigma: no error

    def test_native_fraction_unchanged(self):
        sep = np.array([0., 10., 17.65, 20.])
        frac = gs.light_fraction(sep, 17.65, 2.0)
        self.assertGreater(frac[0], 0.99)
        self.assertAlmostEqual(float(frac[2]), 0.5, delta=0.05)
        self.assertTrue(np.all(np.diff(frac) <= 1e-12) and frac[3] < frac[2])


if __name__ == '__main__':
    unittest.main()
