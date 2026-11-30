"""Check optional FITS storage precision and protected measurements."""
from pathlib import Path
import tempfile
import unittest

from astropy.io import fits
import numpy as np

from lvmdap.output_precision import resolve_output_precision, write_dap_tables


class OutputPrecisionTest(unittest.TestCase):
    def test_keyword(self):
        self.assertEqual(resolve_output_precision(64), 64)
        self.assertEqual(resolve_output_precision('32'), 32)
        with self.assertRaises(ValueError):
            resolve_output_precision(16)

    def test_roundtrip(self):
        sample = np.array([1.123456789123, -3.987654321987, np.nan])
        doubles = ['ra', 'DEC', 'obs_wavelength', 'wl', 'mjd_obs',
                   'epoch', 'z', 'redshift', 'gas_z_seed']
        names = ['flux_Halpha', *doubles]
        cols = [fits.Column(name=key, format='D', array=sample, unit='Jy') for key in names]
        cols.extend([
            fits.Column(name='vec', format='2D', dim='(2)', array=np.column_stack((sample,sample))),
            fits.Column(name='fiberid', format='K', array=[1, 2, 9007199254740993]),
            fits.Column(name='flag', format='L', array=[True, False, True]),
            fits.Column(name='id', format='8A', array=['a','b','c']),
        ])
        source = fits.BinTableHDU.from_columns(cols, name='TEST')
        source.header['MW'] = True
        with tempfile.TemporaryDirectory() as temp:
            for precision in (64, 32):
                path = Path(temp) / f'{precision}.fits.gz'
                write_dap_tables(fits.HDUList([fits.PrimaryHDU(), source]), path, precision)
                with fits.open(path) as hdus:
                    hdu = hdus['TEST']
                    self.assertEqual(hdu.columns['flux_Halpha'].format, 'D' if precision == 64 else 'E')
                    self.assertEqual(hdu.columns['vec'].format, '2D' if precision == 64 else '2E')
                    self.assertTrue(hdu.header['MW'])
                    self.assertEqual(hdu.columns['vec'].dim, '(2)')
                    self.assertEqual(hdu.columns['flux_Halpha'].unit, 'Jy')
                    np.testing.assert_allclose(hdu.data['flux_Halpha'], sample, rtol=6e-8)
                    for name in doubles:
                        self.assertEqual(hdu.columns[name].format, 'D')
                        np.testing.assert_array_equal(hdu.data[name], source.data[name])
                    for name in ('fiberid','flag','id'):
                        self.assertEqual(hdu.columns[name].format, source.columns[name].format)
                        np.testing.assert_array_equal(hdu.data[name], source.data[name])
        self.assertEqual(source.columns['flux_Halpha'].format, 'D')


if __name__ == '__main__':
    unittest.main()
