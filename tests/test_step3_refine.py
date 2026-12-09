from types import SimpleNamespace
import unittest
from io import BytesIO
from astropy.io import fits

from astropy.table import Table
import numpy as np

from lvmdap import step3_refine as ref
from lvmdap._cmdline.dap import _resolve_multicomp_forced


class JointRefineTests(unittest.TestCase):
    def test_forced_secondary_defaults_to_secondary_switch(self):
        self.assertTrue(_resolve_multicomp_forced(SimpleNamespace(), True))
        self.assertFalse(_resolve_multicomp_forced(SimpleNamespace(), False))
        self.assertFalse(_resolve_multicomp_forced(
            SimpleNamespace(multicomp_forced=False), True))

    def test_flux_error_calibration_preserves_raw_covariance(self):
        calibration = ref.joint_flux_calibration(SimpleNamespace(
            joint_flux_error_scale=2, joint_flux_error_systematic=0.1,
            joint_flux_error_source='synthetic'))
        neutral = ref.joint_flux_calibration(SimpleNamespace())
        self.assertEqual(ref.calibrated_flux_error(3., -40., neutral), 3.)
        self.assertAlmostEqual(ref.calibrated_flux_error(3., -40., calibration),
                               np.sqrt(52.))
        key = 'Halpha_6562.85'
        table = Table({'id': ['fiber']})
        ref.store_measurement(table, 0, '_best', key, -40.,
                              ref.calibrated_flux_error(3., -40., calibration),
                              0., lambda _: 1.)
        ref.store_refinement_errors(table, 0, '_best', key, (3., 1., 1.),
                                    (2., 1., 1.), (4., 1., 1.))
        self.assertEqual(table[f'flux_{key}_best'][0], -40.)
        self.assertAlmostEqual(table[f'e_flux_{key}_best'][0], np.sqrt(52.))
        self.assertEqual(table[f'e_flux_{key}_best_raw'][0], 2.)

    def setUp(self):
        self.wave=np.arange(6525.,6600.,.25)
        self.error=np.ones_like(self.wave)*.1
        self.bad=np.zeros(len(self.wave),bool)
        self.v=np.array([-5.,-155.])
        self.width=.6
        self.rest=(np.array([6562.85]),)*2

    def fit(self,y,v,win):
        return ref.joint_fit(self.wave,y,self.error,self.bad,self.rest,
                             ([self.width],[self.width]),v,win,4.)

    def signal(self,v):
        center=6562.85*(1+np.asarray(v)/ref.C)
        return ref.profiles(self.wave,center,self.width)@np.array([8.,-2.])

    def test_two_gaussians(self):
        signal=self.signal(self.v)+1.+.01*(self.wave-6560.)
        flux,_,_,v,edge=self.fit(signal,self.v+[.5,-.5],[1.,1.])
        np.testing.assert_allclose(flux,[8.,-2.],atol=1e-10)
        np.testing.assert_allclose(v,self.v)
        self.assertFalse(edge)

    def test_separated_independent(self):
        v=[100.,-400.]
        signal=self.signal(v)
        flux,*_=self.fit(signal,v,[0.,0.])
        np.testing.assert_allclose(flux,[8.,-2.],atol=1e-6)
        for actual,vel in zip(flux,v):
            c=6562.85*(1+vel/ref.C)
            estimate,_,_=ref._fit_fixed(self.wave,signal,self.error,self.bad,
                                         np.array([c]),np.array([self.width]))
            self.assertAlmostEqual(actual,estimate[0],places=6)

    def test_singular_keeps_sequential(self):
        pt=Table(dict(id=['f'],second=[True]))
        cat=Table(dict(id=['Halpha'],wl=[6562.85]))
        b=Table({'id_fib':[0],'vel_Halpha_6562.85_best':[0.],
                 'flux_Halpha_6562.85_best':[3.],'disp_Halpha_6562.85_best':[.6]})
        s=b.copy()
        s['flux_Halpha_6562.85_best']=[5.]
        values=np.array([[0.],[1.],[3.],[1.],[.6]])
        args=SimpleNamespace(multicomp_refine_dv=250,pek_fit_padding=4.,
                             pek_max_cluster_span=75.,pek_max_adjacent_distance=25.)
        ref.refine(self.wave,np.zeros((1,len(self.wave))),self.error[None,:],
                   self.bad[None,:],self.error[None,:],pt,cat,b,None,{'BEST':s},
                   values,values,np.zeros((1,2)),np.array([True]),args)
        self.assertEqual(pt['refined'][0],-1)
        self.assertTrue(pt['refine_vcap'][0])
        output=BytesIO()
        ref.status_hdu(pt,'PT').writeto(output)
        output.seek(0)
        with fits.open(output) as hdus:
            self.assertEqual(hdus['PT'].data['refined'][0],-1)
        self.assertEqual(b['flux_Halpha_6562.85_best'][0],3.)
        self.assertEqual(s['flux_Halpha_6562.85_best'][0],5.)

    def test_auto_window_cap(self):
        xyz = np.array([[1., 0., 0.], [0., 1., 0.]])
        p = np.array([[0., 0.], [40., 1.], [3., 3.], [1., 1.], [.6, .6]])
        sec = p.copy()
        sec[0] = [100., 200.]
        args = SimpleNamespace(**ref.DEFAULTS)
        win, capped, _ = ref.windows(xyz, p, sec, args)
        np.testing.assert_array_equal(win, [[50., 50.], [10., 10.]])
        np.testing.assert_array_equal(capped, [True, False])

    def test_coarse_to_fine_matches_full_grid(self):
        start = self.v + [3., -7.]
        args = (self.wave, self.signal(self.v), self.error, self.bad, self.rest,
                ([self.width], [self.width]), start, [18., 25.], 4.)
        fine = ref.joint_fit(*args)
        full = ref.joint_fit(*args, full_grid=True)
        np.testing.assert_array_equal(fine[3], full[3])
        self.assertFalse(fine[-1])

    def test_no_anchors(self):
        pt=Table(dict(id=['f'],second=[False],ra=[0.],dec=[0.]))
        cat=Table(dict(id=ref.LINE_IDS,wl=ref.LINE_HINTS))
        a=np.full((5,1),np.nan)
        args=SimpleNamespace(**ref.DEFAULTS)
        table,_,record=ref.forced_fit(self.wave,self.error[None,:],self.error[None,:],
                                       self.bad[None,:],self.error[None,:],pt,cat,a,a,
                                       ref.coordinates(pt),args)
        self.assertEqual(table['forced_status'][0],0)
        self.assertTrue(np.isnan(table['forced_vel'][0]))
        self.assertEqual(record['forced_null_n'],0)
