import unittest

import numpy as np
from astropy.table import Table

from lvmdap.dap_tools import interpolate_emission_line_regions
from lvmdap.multicomp_continuum import MASK_DEFAULTS, assert_mask_superset, make_masks


class MultiComponentContinuumTest(unittest.TestCase):
    def setUp(self):
        self.wave = np.arange(6480., 6780., .25)
        self.lsf = np.full((1, len(self.wave)), .75)
        self.error = np.full_like(self.lsf, .1)
        self.bad = np.zeros_like(self.lsf, dtype=bool)
        self.rest = np.array([6548.05, 6562.85, 6583.45, 6716.44])
        self.truth = 20 + .005 * (self.wave - 6500)

    def make(self, flux):
        return make_masks(self.wave, flux[None], self.error, self.bad, self.lsf,
                          self.rest, self.rest, 260./299792.458, 0., MASK_DEFAULTS)

    def test_profiles_and_reconstructed_continuum(self):
        for amps in ((1., 5.), (5., 1.), (1., 20.)):
            with self.subTest(amps=amps):
                data = self.truth.copy()
                for vel, amp in zip((0., 260.), amps):
                    for wave, factor in zip(self.rest, (2, 10, 6, 4)):
                        center = wave * (1 + vel/299792.458)
                        data += amp*factor*np.exp(-.5*((self.wave-center)/.78)**2)
                mask, legacy, components = self.make(data)
                self.assertEqual(assert_mask_superset(legacy, mask), 0)
                np.testing.assert_allclose(sorted(components[0,:2]), [0,260], atol=5)
                clean, actual = interpolate_emission_line_regions(
                    self.wave,data,self.lsf[0],Table({'wl':self.rest}),260./299792.458,
                    continuum_mask=mask[0])
                np.testing.assert_array_equal(actual,mask[0])
                ha = np.array([6562.85,6562.85*(1+260/299792.458)])
                near = np.min(abs(self.wave[:,None]-ha),axis=1)<1
                self.assertTrue(np.all(actual[near]))
                np.testing.assert_allclose(clean[near],self.truth[near],rtol=.01)

    def test_single_and_no_components(self):
        for amp in (0.,10.):
            data = self.truth + amp*np.exp(-.5*((self.wave-6562.85)/.78)**2)
            masks, legacy, seeds = self.make(data)
            self.assertEqual(int(np.isfinite(seeds).sum()),int(amp>0))
            self.assertEqual(assert_mask_superset(legacy,masks),0)

    def test_invalid_observations_and_assertion(self):
        for bad_data in ('all masked','non-finite errors'):
            with self.subTest(bad_data=bad_data):
                self.bad[:]=bad_data=='all masked'
                self.error[:]=np.nan if bad_data=='non-finite errors' else .1
                masks, legacy, seeds = self.make(self.truth)
                self.assertFalse(np.any(np.isfinite(seeds)))
                self.assertEqual(assert_mask_superset(legacy,masks),0)
                with self.assertRaises(RuntimeError):
                    assert_mask_superset(legacy,np.zeros_like(legacy))
