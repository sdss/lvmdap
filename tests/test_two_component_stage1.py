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
            a,b,_,_=pick_pair(vel[0],kind[0],score[0],0.,wave,lsf)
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
            a,b,only,_=pick_pair(vel[0],kind[0],score[0],0.,wave,lsf)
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

    def test_pilot_config_yaml_and_cli(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from lvmdap.dap_core import parse_dap_arguments

        with TemporaryDirectory() as directory:
            config = Path(directory) / 'config.yaml'
            argv = ['input.fits', 'pilot-test', str(config), '--debug']
            for text, expected in (('{}', False), ('do_pilot_fit: false', False),
                                   ('do_pilot_fit: true', True)):
                with self.subTest(text=text):
                    config.write_text(text)
                    self.assertIs(parse_dap_arguments(argv).do_pilot_fit, expected)
            config.write_text('{}')
            self.assertIs(parse_dap_arguments(argv + ['--do-pilot-fit', 'true']).do_pilot_fit, True)
            for value in ('null', '~', "'None'"):
                with self.subTest(value=value):
                    config.write_text(f'do_pilot_fit: {value}')
                    with self.assertRaisesRegex(ValueError, 'automatic selection is not implemented'):
                        parse_dap_arguments(argv)

    def test_native_tables_and_model_for_halpha_only(self):
        from types import SimpleNamespace
        from astropy.io import fits
        from lvmdap.two_component import run_two_component
        from lvmdap.strong_priority import line_keys

        wave,rest,lsf,bad=self.inputs()
        cat=Table({'id':['[NII]','Halpha','[NII]','[SII]'],'wl':rest,'blended':[0]*4})
        gas=self.profile(wave,rest,lsf,0.,[.1,1.,.31,.15])
        gas+=self.profile(wave,rest,lsf,250.,[0,2.,0,0])
        err=np.full_like(wave,.003)
        h=fits.Header({'CRVAL1':wave[0],'CRPIX1':1.,'CDELT1':.25,
                   'NAXIS1':len(wave),'NAXIS2':1})
        for mode, pilot in (('sequential', False), ('sequential', True), ('joint', True)):
            with self.subTest(mode=mode, pilot=pilot):
                args=SimpleNamespace(secondary=True,strong_priority=True,multicomp_fit_mode=mode,do_pilot_fit=pilot,
                    heii6560_max_ratio=.1,pek_max_cluster_span=75.,pek_max_adjacent_distance=25.,
                    N_MC=30,w_range_FE=30,pm_fit_engine='scipy',pek_velocity_tolerance=50.,
                    pek_dispersion_tolerance=3.,pek_velocity_start='np_weighted',
                    pek_np_weighted_halfwidth=20.)
                pt=Table({'id':['fiber'],'fiberid':[5]})
                primary=tuple(blank_row(pt,0,line_keys(cat),s) for s in ('','_pm','_pek'))
                pilot_qa = {}
                first,sec,model,_,_=run_two_component(
                    wave,gas[None],err[None],lsf[None],np.ones_like(gas)[None],bad[None],
                    cat,cat,pt,h,args,primary,np.array([[0,250,np.nan]]),
                    np.array([[False,True,False]]),np.array([[500,100,np.nan]]),np.array([0.]),
                    [cat[:3],cat[3:]],pilot_qa=pilot_qa)
                self.assertEqual(pilot_qa['count'], int(pilot and mode == 'sequential'))
                self.assertTrue(pt['second'][0] and pt['second_halpha_only'][0])
                self.assertEqual('PM' in sec,mode=='joint')
                ha=sec['BEST']['flux_Halpha_6562.85_best'][0]
                self.assertTrue(np.isfinite(ha))
                self.assertGreater(model.max(),0)

    def test_prior_window_and_fallback(self):
        wave,rest,lsf,bad=self.inputs()
        # A sole Galactic peak must not displace the LMC seed.
        velocities=np.array([-3.,np.nan,np.nan])
        kinds=np.array([True,False,False])
        scores=np.array([500.,np.nan,np.nan])
        self.assertEqual(pick_pair(velocities,kinds,scores,250.,wave,lsf,(113.,413.)),
                         (250.,-3.,True,True))
        velocities=np.array([-3.,247.,365.])
        scores=np.array([500.,80.,900.])
        self.assertEqual(pick_pair(velocities,kinds,scores,250.,wave,lsf,(113.,413.)),
                         (247.,365.,False,False))
        self.assertEqual(pick_pair(np.array([-3.]),kinds[:1],scores[:1],100.,wave,lsf,(113.,413.)),
                         (113.,-3.,True,True))
