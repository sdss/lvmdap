import unittest

import numpy as np
from astropy.table import Table

from lvmdap.component_scan import C_KMS
from lvmdap.multicomp_continuum import make_masks, MASK_DEFAULTS
from lvmdap.two_component import pick_pair, linked_clusters, blank_row, _linfit


class Stage1Test(unittest.TestCase):
    def inputs(self):
        wave=np.arange(6500.,6770.,.25)
        rest=np.array([6548.05,6562.85,6583.45,6716.44])
        return wave,rest,np.full(len(wave),.72),np.zeros(len(wave),bool)

    def profile(self,wave,rest,lsf,velocity,flux):
        center=rest*(1+velocity/C_KMS)
        sigma=np.hypot(lsf[0],center*20/C_KMS)
        return np.asarray(flux) @ (np.exp(-.5*((wave-center[:,None])/sigma[:,None])**2)/
                                  (np.sqrt(2*np.pi)*sigma[:,None]))

    def test_noisy_scanned_grid(self):
        wave,rest,lsf,bad=self.inputs()
        rng=np.random.default_rng(967)
        error=np.full_like(wave,.002)
        p=np.array([.2,1.,.62,.4])
        recover=[]
        for ratio in (.05,.1,1.,10.,20.):
            gas=self.profile(wave,rest,lsf,0.,p)+self.profile(wave,rest,lsf,250.,p*ratio)
            gas+=rng.normal(0,error)
            _,_,vel,kind,score=make_masks(wave,gas[None],error[None],bad[None],
                lsf[None],rest,rest,0.,0.,MASK_DEFAULTS,return_scan_metadata=True)
            a,b,_=pick_pair(vel[0],kind[0],score[0],0.,wave,lsf)
            self.assertTrue(np.isfinite(b),ratio)
            got=_linfit(wave,gas,error,bad,lsf,np.tile(rest,2),[a,b],np.repeat([0,1],len(rest)))
            self.assertTrue(got['success'])
            np.testing.assert_allclose(got['vel'][[1,5]],[0,250],atol=8)
            recover.append(got['flux'][[1,5]]/np.array([1.,ratio]))
        self.assertLess(np.max(np.abs(np.array(recover)-1)),.15)

    def test_halpha_only_from_scan(self):
        wave,rest,lsf,bad=self.inputs()
        main=self.profile(wave,rest,lsf,0.,[.2,1.,.62,.4])
        profile=self.profile(wave,rest,lsf,250.,[0,1,0,0])
        error=np.full_like(wave,.003)
        strength=np.linalg.norm(profile/error)
        for sn in (5.5,10,30):
            gas=main+sn/strength*profile
            _,_,vel,kind,score=make_masks(wave,gas[None],error[None],bad[None],
                lsf[None],rest,rest,0.,0.,MASK_DEFAULTS,return_scan_metadata=True)
            a,b,only=pick_pair(vel[0],kind[0],score[0],0.,wave,lsf)
            self.assertTrue(only,sn)
            self.assertLess(abs(b-250),10)
        _,_,vel,kind,score=make_masks(wave,np.ones_like(wave)[None],error[None],
            np.ones_like(bad)[None],lsf[None],rest,rest,0.,0.,MASK_DEFAULTS,return_scan_metadata=True)
        self.assertFalse(np.isfinite(vel).any())

    def test_missing_invalid_and_real_very_weak_helium(self):
        from lvmdap.strong_priority import set_ratio_flag
        wave,rest,lsf,bad=self.inputs()
        for error in (np.ones_like(wave),np.full_like(wave,np.nan)):
            _,_,vel,_,_=make_masks(wave,np.zeros_like(wave)[None],error[None],bad[None],
                lsf[None],rest,rest,0.,0.,MASK_DEFAULTS,return_scan_metadata=True)
            self.assertFalse(np.isfinite(vel).any())
        t=Table({'flux_Halpha_6562.85_pek':[1.,1.,1.],
                 'flux_HeII_6560.10_pek':[.05,.1,.11]})
        np.testing.assert_array_equal(set_ratio_flag(t,'_pek',.1),[False,False,True])
        np.testing.assert_allclose(t['flux_HeII_6560.10_pek'],[.05,.1,np.nan])
