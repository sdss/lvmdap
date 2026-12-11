"""Cloud component identity uses the per-fiber field in both profiles."""

import unittest
import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmdap.production_products import dap_product_hdus
from lvmdap.two_component import pick_cloud_pair


class CloudRolesTest(unittest.TestCase):
    def test_cloud_and_mw_pair(self):
        wave = np.arange(6500., 6750., .5)
        lsf = np.full_like(wave, .8)
        pair = pick_cloud_pair(np.array([240., 35.]), np.array([False, True]),
                               np.array([1., 9.]), 240., wave, lsf, (100., 300.), (-60., 80.))
        self.assertEqual(pair, (240., 35., True, False, 2, (100., 300.)))

    def test_mw_only_scan_keeps_cloud_prior_and_assigns_mw_to_secondary(self):
        wave = np.arange(6500., 6750., .5)
        lsf = np.full_like(wave, .8)
        pair = pick_cloud_pair(np.array([5.]), np.array([True]), np.array([9.]),
                               278., wave, lsf, (227., 330.), (-60., 80.))
        self.assertEqual(pair, (278., 5., True, True, 2, (227., 330.)))

    def test_lone_overlap_peak_is_primary_with_unknown_mw_identity(self):
        wave = np.arange(6500., 6750., .5)
        lsf = np.full_like(wave, .8)
        p, s, _, fallback, mw, _ = pick_cloud_pair(
            np.array([55.]), np.array([False]), np.array([9.]), 65., wave, lsf,
            (20., 120.), (-60., 80.))
        self.assertEqual(p, 55.)
        self.assertTrue(np.isnan(s))
        self.assertFalse(fallback)
        self.assertEqual(mw, 0)

    def test_two_overlap_peaks_are_ranked_by_strength(self):
        wave = np.arange(6500., 6750., .5)
        lsf = np.full_like(wave, .8)
        pair = pick_cloud_pair(np.array([75., -50.]), np.array([False, True]),
                               np.array([3., 9.]), 75., wave, lsf,
                               (-55., 120.), (-60., 80.))
        self.assertEqual(pair, (-50., 75., False, False, 0, (-55., 120.)))

    def test_pt_serialization_keeps_signed_mwcomp(self):
        for profile in ('full', 'compact'):
            pt = Table({'MWCOMP':np.array([0,1,2,-1],dtype=np.int16)})
            hdr = fits.Header({'MWRESULT':2})
            product = dap_product_hdus(
                fits.HDUList([fits.PrimaryHDU(header=hdr),fits.BinTableHDU(pt,name='PT')]), profile)
            np.testing.assert_array_equal(product['PT'].data['MWCOMP'], [0,1,2,-1])
            self.assertEqual(product[0].header['MWRESULT'],2)
