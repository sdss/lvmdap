"""Headless checks for the viewer's sparse tables and virtual channels."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from astropy.io import fits
from astropy.table import Table
from matplotlib.figure import Figure
import numpy as np

viewer_path = Path(__file__).resolve().parents[1]/'cmdline_tools/LVMview_DAP_model.py'
spec = importlib.util.spec_from_file_location('viewer_two_component',viewer_path)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


class ViewerComponents(unittest.TestCase):
    def test_secondary_joins_chunks_and_duplicate_ids(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'table.fits'
            pt=Table(dict(id=['f3','f1','f2']))
            tables=[
                fits.BinTableHDU(Table(dict(id=['f2','f3'],flux_Halpha_6562_85_best_sec=[1.,2.])),
                                 name='BEST_ELINES_R_SEC'),
                fits.BinTableHDU(Table(dict(id=['f3','f2'],marker=[7,5])),name='BEST_ELINES_R_SEC2')]
            fits.HDUList([fits.PrimaryHDU(),*tables]).writeto(path)
            data=viewer.read_secondary(path,pt)
            np.testing.assert_array_equal(data['flux_Halpha_6562_85_best_sec'],[2.,np.nan,1.])
            np.testing.assert_array_equal(data['marker'],[7.,np.nan,5.])
            with self.assertRaisesRegex(ValueError,'Duplicate PT'):
                viewer.read_secondary(path,pt[[0,0,1]])
            tables[0].data['id'][:]='f2'
            fits.HDUList([fits.PrimaryHDU(),*tables]).writeto(path,overwrite=True)
            with self.assertRaisesRegex(ValueError,'Duplicate IDs'):
                viewer.read_secondary(path,pt)

    def test_channels_are_virtual(self):
        names=['org_spec','model_spec','res_joint_spec','gas_model_best','gas_model_second']
        cube=np.arange(5*3*6,dtype='f4').reshape(5,3,6)
        cube[4,1,0]=np.nan
        def get(name,rows=slice(None),wave=slice(None)):
            return viewer.channel_data(cube,names+list(viewer.DERIVED),name,rows,wave)
        total=get('mod_2c_spec')
        np.testing.assert_array_equal(total-cube[1],cube[3]+cube[4])
        np.testing.assert_array_equal(get('res_2c_spec'),cube[0]-total)
        np.testing.assert_array_equal(get('gas_model_total',wave=slice(1,3)),cube[3,:,1:3]+cube[4,:,1:3])
        np.testing.assert_array_equal(get('res_primary',2), cube[0,2] - cube[1,2] - cube[3,2])
        np.testing.assert_array_equal(viewer.mean_channel(cube,names,'mod_2c_spec',np.arange(3)),
                                      np.nanmean(total,axis=0))
        self.assertEqual(viewer.channel_group('PEK_model'),'pek')
        self.assertEqual(viewer.channel_group('mod_2c_spec'),'2c')
        self.assertEqual(viewer.channel_group('org_spec'),'base')

    def test_derived_and_marker_fallback(self):
        cols=dict(second=np.array([1.,0.]), second_vel_det=np.array([-250.,np.nan]),
                  **{'flux_Halpha_6562.85_best':np.array([8.,4.]),
                     'flux_Halpha_6562.85_best_sec':np.array([2.,np.nan]),
                     'vel_Halpha_6562.85_best':np.array([-10.,-10.]),
                     'vel_Halpha_6562.85_best_sec':np.array([np.nan,np.nan])})
        values=viewer.derived_columns(cols)
        np.testing.assert_array_equal(values['flux_Halpha_total_2c'],[10.,np.nan])
        np.testing.assert_array_equal(values['frac_Halpha_sec'],[.2,np.nan])
        ax=Figure().subplots()
        lines=viewer.component_markers(ax,cols,0)
        self.assertEqual(len(lines),14)
        self.assertAlmostEqual(lines[10].get_xdata()[0],6562.85*(1-250/viewer.C_KMS))
        self.assertEqual(len(viewer.component_markers(ax,cols,1)),7)

    def test_legacy_names(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.fits'
            h=fits.PrimaryHDU(np.zeros((3,2,8),dtype='f4'))
            h.header['CRVAL1']=6500.
            h.header['CDELT1']=.5
            h.header['NAME0']='org_spec'
            h.header['NAME1']='model_spec'
            h.header['NAME2']='mod_joint_spec'
            h.writeto(path)
            _,cube,names,npek=viewer.read_model(path)
            self.assertEqual((len(names),npek),(3,0))
            self.assertEqual(cube.shape,(3,2,8))
            self.assertIsNone(viewer.read_model(path, with_error=True)[-1])

    def test_stored_primary_model_takes_precedence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.fits'
            names = ('org_spec', 'model_spec', 'res_joint_spec', 'gas_model_best',
                     'gas_model_second', 'mod_primary_best')
            data = np.arange(len(names), dtype='f4')[:, None, None] * np.ones((1, 2, 4))
            hdu = fits.PrimaryHDU(data)
            hdu.header['CRVAL1'] = 6500.
            hdu.header['CDELT1'] = 1.
            for index, name in enumerate(names):
                hdu.header[f'NAME{index}'] = name
            hdu.writeto(path)
            _, cube, channels, _ = viewer.read_model(path)
            self.assertEqual(channels.count('mod_primary_best'), 1)
            np.testing.assert_array_equal(
                viewer.channel_data(cube, channels, 'mod_primary_best'), data[5])
            np.testing.assert_array_equal(
                viewer.channel_data(cube, channels, 'res_primary'), data[0] - data[5])

    def test_spectrum_layers_and_measured_error(self):
        from types import SimpleNamespace

        names = ['org_spec', 'mod_2c_spec', 'mod_primary_best',
                 'mod_secondary_best', 'model_spec']
        figure = Figure()
        ax, residual = figure.subplots(2)
        wave = np.arange(5)
        flux = np.full((len(names), wave.size), 10.)
        lines = viewer.plot_spectrum_channels(ax, residual, wave, flux, names, True)
        self.assertEqual([line.get_linewidth() for line in lines], [3.0, 1.8, 1.3, 1.3, 1.5])
        order = [line.get_zorder() for line in lines]
        self.assertTrue(order[0] < order[1] < order[2] == order[3] < order[4])

        with TemporaryDirectory() as temp:
            path = Path(temp) / 'model.fits'
            hdu = fits.PrimaryHDU(np.repeat(flux[:, None, :], 2, axis=1))
            hdu.header['CRVAL1'] = 0.
            hdu.header['CDELT1'] = 1.
            for index, name in enumerate(names):
                hdu.header[f'NAME{index}'] = name
            errors = np.array([[2., 2., np.nan, 2., 2.], [4., 4., 4., 4., 4.]])
            fits.HDUList([hdu, fits.ImageHDU(errors, name='ERROR')]).writeto(path)
            _, cube, _, _, measured = viewer.read_model(path, with_error=True)
        np.testing.assert_array_equal(measured, errors)
        app = SimpleNamespace(
            _error_band=None, spectrum_error=measured, chan_names=names,
            _spec_lines=lines, current_fiber=0, selected=np.ones(2, dtype=bool),
            var_spec_mode=SimpleNamespace(get=lambda: 'single'),
            ax_spec=ax, wave=wave, cube=cube)
        viewer.DAPViewApp._draw_error_band(app, flux)
        self.assertLess(app._error_band.get_zorder(), order[0])
        self.assertEqual(len(app._error_band.get_paths()), 2)
        for path in app._error_band.get_paths():
            self.assertEqual(set(path.vertices[:, 1]), {8., 12.})
        app.var_spec_mode.get = lambda: 'mean'
        viewer.DAPViewApp._draw_error_band(app, flux)
        self.assertEqual(len(ax.collections), 1)
        np.testing.assert_allclose(
            sorted(set(app._error_band.get_paths()[0].vertices[:, 1])),
            [10. - np.sqrt(5.), 10. + np.sqrt(5.)])
        lines[0].set_visible(False)
        viewer.DAPViewApp._draw_error_band(app, flux)
        self.assertIsNone(app._error_band)
        self.assertEqual(len(ax.collections), 0)

    def test_group_toggles_independent(self):
        from types import SimpleNamespace
        flag=lambda enabled: SimpleNamespace(get=lambda: enabled)
        app=SimpleNamespace(
            n_pek=3,dap_pek=True,
            chan_names=['org_spec','gas_model_second','PEK_model','res_2c_spec'],
            var_show_pek=flag(False),var_show_2c=flag(True))
        app._pek_available=lambda: viewer.DAPViewApp._pek_available(app)
        app._group_shown=lambda name: viewer.DAPViewApp._group_shown(app,name)
        self.assertEqual(viewer.DAPViewApp._slice_channels(app),
                         ['org_spec','gas_model_second','res_2c_spec'])
        app.var_show_pek=flag(True)
        app.var_show_2c=flag(False)
        self.assertEqual(viewer.DAPViewApp._slice_channels(app),['org_spec','PEK_model'])
