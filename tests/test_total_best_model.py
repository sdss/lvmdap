"""MODEL totals use both adopted gas components while preserving primary BEST."""
from io import BytesIO
import unittest

from astropy.io import fits
import numpy as np

from lvmdap.dap_core import (adopt_best_model_planes, append_primary_model,
                             average_model_channels, include_secondary_model)


class TotalBestModelTest(unittest.TestCase):
    def test_total_and_average(self):
        data = np.zeros((9, 2, 4), dtype=np.float32)
        data[0] = 9.
        data[1] = 1.
        primary = np.full((2, 4), 2., 'f4')
        secondary = np.array([[3., 4., 0., np.nan], [0., 0., 0., 0.]], 'f4')
        result = adopt_best_model_planes(data, primary, secondary=secondary)
        np.testing.assert_array_equal(result[2], 1+primary+secondary)
        np.testing.assert_array_equal(result[4], 9-result[2])
        np.testing.assert_array_equal(result[5], 9-primary-secondary)
        np.testing.assert_array_equal(result[8], primary)
        np.testing.assert_array_equal(average_model_channels(result)[2], [4.5, 5., 3., 3.])

    def test_integrated_and_single_component(self):
        data = np.zeros((8, 4), dtype=np.float32)
        data[0] = 9.
        data[1] = 1.
        primary = np.full((1, 4), 2., 'f4')
        secondary = np.full(4, 3., 'f4')
        result = adopt_best_model_planes(data, primary, secondary=secondary)
        np.testing.assert_array_equal(result[2], 6.)
        np.testing.assert_array_equal(result[4], 3.)
        np.testing.assert_array_equal(result[5], 4.)
        np.testing.assert_array_equal(result[8], 2.)
        result = adopt_best_model_planes(data, primary)
        np.testing.assert_array_equal(result[2], 3.)
        np.testing.assert_array_equal(result[4], 6.)
        np.testing.assert_array_equal(result[5], 7.)

    def test_storage_precision_and_single_component_bits(self):
        rng = np.random.default_rng(3489)
        data = rng.normal(size=(8, 3, 32)).astype('f4')
        data[1, 1, 0] = -0.
        primary = rng.normal(size=(3, 32)).astype('f4')
        primary[1, 0] = -0.
        secondary = rng.normal(size=(3, 32)).astype('f4')
        secondary[1] = 0.
        data[:, 1, 2] = np.nan
        secondary[1, 2] = np.nan
        primary[1, 2] = np.nan
        baseline = adopt_best_model_planes(data, primary)
        model = adopt_best_model_planes(data, primary, secondary=secondary)
        model = np.concatenate((model, secondary[None]))
        average = average_model_channels(model)
        integrated = model[:, 0].copy()
        baseline /= 1e16
        for product in (model, average):
            product /= 1e16
            include_secondary_model(product, product[9])
        for product in (model, average, integrated):
            hdr = fits.Header()
            saved = append_primary_model(product, hdr)
            with BytesIO() as stream:
                fits.PrimaryHDU(saved, header=hdr).writeto(stream)
                stream.seek(0)
                with fits.open(stream) as hdus:
                    planes = hdus[0].data
                    self.assertEqual(hdus[0].header['NAME10'], 'mod_primary_best')
                    np.testing.assert_array_equal(planes[10], planes[1] + planes[8])
                    contributing = np.isfinite(planes[9]) & (planes[9] != 0)
                    np.testing.assert_array_equal(
                        planes[2][contributing],
                        (planes[1] + planes[8] + planes[9])[contributing])
                    np.testing.assert_array_equal(
                        planes[4][contributing],
                        (planes[0] - planes[2])[contributing])
        np.testing.assert_array_equal(model[:9, 1].view('u4'), baseline[:, 1].view('u4'))
