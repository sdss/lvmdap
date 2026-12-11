"""Round-trip both FITS output profiles through the normal readers."""
import importlib.util
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

from astropy.io import fits
from astropy.table import Table
import numpy as np

from lvmdap import __version__
from lvmdap.dap_core import parse_dap_arguments, split_fits_emission_hdus
from lvmdap.dap_tools import read_DAP_file
from lvmdap.output_precision import write_dap_tables
from lvmdap.production_products import (
    COMPACT_DERIVED, combined_secondary_best, compact_model_derived, dap_product_hdus,
    model_product_hdus,
    resolve_output_profile,
)


def load_viewer(name):
    path = Path(__file__).resolve().parents[1] / 'cmdline_tools' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    viewer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = viewer
    spec.loader.exec_module(viewer)
    return viewer


class ProductionProducts(unittest.TestCase):
    def test_profile_precedence(self):
        self.addCleanup(setattr, sys, 'excepthook', sys.excepthook)
        def profile(config, *options):
            config.write_text('output_profile: full\n' if not options else '{}\n')
            args = parse_dap_arguments(['input.fits', 'test', str(config), *options])
            return resolve_output_profile(args.output_profile, args.debug)

        with TemporaryDirectory() as work:
            config = Path(work) / 'config.yaml'
            self.assertEqual(profile(config), 'full')
            self.assertEqual(profile(config, '--debug'), 'full')
            self.assertEqual(profile(config, '--output-profile', 'compact', '--debug'), 'compact')
            self.assertEqual(resolve_output_profile(None, False), 'compact')
            config.write_text('output_profile: compact\n')
            args = parse_dap_arguments(['input.fits', 'test', str(config),
                                        '--output-profile', 'full'])
            self.assertEqual(resolve_output_profile(args.output_profile, args.debug), 'full')

    def test_full_and_compact_tables(self):
        viewer = load_viewer('LVMview_DAP_model')
        header = fits.Header({'DAP_VER': __version__, 'HVCOR': 15., 'MWRESULT': 2})
        pt = Table({'id': ['fiber-b', 'fiber-a'], 'ra': [11., 12.], 'dec': [1., 2.],
                    'fiberid': [2, 1], 'second': [False, True], 'forced_status': [2, 1]})
        rsp = Table({'id': pt['id'], 'Av': [0.2, 0.3]})
        coeffs = Table({'id': pt['id'], 'rsp': [0, 0], 'COEFF': [1., 0.7]})
        for column in ('TEFF', 'LOGG', 'META', 'ALPHAM', 'Min.Coeff',
                       'log(M/L)', 'AV', 'N.Coeff', 'Err.Coeff'):
            coeffs[column] = [1., 1.]
        info = Table({'param': ['output_profile'], 'value': ['compact']})
        hdus = [fits.PrimaryHDU(header=header),
                fits.BinTableHDU(pt, name='PT'),
                fits.BinTableHDU(rsp, name='RSP'),
                fits.BinTableHDU(coeffs, name='COEFFS'),
                fits.BinTableHDU(info, name='INFO')]
        for band, wavelength in zip('BRI', ('4000.00', '6562.85', '9000.00')):
            line = f'Halpha_{wavelength}'
            for method in ('NP', 'PEK', 'BEST', 'PM'):
                suffix = '' if method == 'NP' else '_' + method.lower()
                tab = Table({'id': pt['id'], 'fiberid': [2, 1],
                             f'flux_{line}{suffix}': [1.5, np.nan],
                             f'fbound_{line}{suffix}': np.array([-1, 1], dtype='i1')})
                tab[f'flux_{line}{suffix}'].unit = 'erg / s'
                if method in ('NP', 'PEK', 'BEST'):
                    tab[f'X_sq_{line}{suffix}'] = [1.5, np.nan]
                    tab[f'RMS_{line}{suffix}'] = [0.75, np.nan]
                if method == 'BEST':
                    tab['X_sq_BEST'] = [1.75, np.nan]
                    tab['RMS_BEST'] = [0.5, np.nan]
                if method == 'BEST' and band == 'R':
                    tab[f'best_method_{line}{suffix}'] = ['PEK', '']
                    tab[f'flux_{line}{suffix}_seq'] = [1., np.nan]
                    for index in range(1000):
                        tab[f'e_flux_line_{index}{suffix}'] = [index, 0.]
                hdus.extend(split_fits_emission_hdus(tab, f'{method}_ELINES_{band}'))
        line = 'Halpha_6562.85'
        direct = Table({'id': ['fiber-a'], 'id_fib': [1], 'fiberid': [1],
                        f'flux_{line}_best': [0.5], f'best_method_{line}_best': ['NP'],
                        f'X_sq_{line}_best': [0.8], f'RMS_{line}_best': [0.6],
                        f'fbound_{line}_best': np.array([1], dtype='i2'),
                        f'blend_{line}_best': [True]})
        forced = Table({'id': pt['id'], 'forced_status': [2, 1],
                        'forced_vel': [-250., -240.], 'forced_disp': [.8, .9],
                        f'flux_{line}_forced': [2.5, 8.], f'e_flux_{line}_forced': [.3, .4]})
        second = combined_secondary_best(direct, forced, pt)
        for name in list(second.colnames):
            if name not in ('id', 'id_fib', 'fiberid'):
                second.rename_column(name, name + '_sec')
        hdus.extend(split_fits_emission_hdus(second, 'BEST_ELINES_R_SEC'))
        hdus.append(fits.BinTableHDU(forced, name='FORCED_SEC'))
        bad_pixels = np.array([[0, 1, 0], [1, 0, 0]], dtype=np.uint8)
        hdus.append(fits.ImageHDU(bad_pixels, name='BADPIX'))
        for name in ('GAIA_STARS', 'GAIA_XP', 'GAIA_FIBER'):
            hdus.append(fits.BinTableHDU(second, name=name))
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f'{profile}.fits.gz' for profile in ('full', 'compact')]
            for profile, path in zip(('full', 'compact'), paths):
                start = perf_counter()
                write_dap_tables(dap_product_hdus(fits.HDUList(hdus), profile), path, 32)
                print(f'{profile} DAP: {path.stat().st_size} B, {perf_counter() - start:.3f}s')
            for profile, path in zip(('full', 'compact'), paths):
                with fits.open(path) as h:
                    self.assertIn('FORCED_SEC', h)
                    ext, suffix = 'BEST_ELINES_R_1_C02', '_best_C02'
                    value = h[ext].data
                    self.assertEqual(value[f'flux_{line}{suffix}'][0], .5)
                    self.assertEqual(value[f'flux_{line}{suffix}'][1], h['FORCED_SEC'].data[f'flux_{line}_forced'][0])
                    self.assertAlmostEqual(value[f'e_flux_{line}{suffix}'][1], .3)
                    self.assertEqual(value[f'vel_{line}{suffix}'][1], -250.)
                    self.assertAlmostEqual(value[f'disp_{line}{suffix}'][1], .8)
                    self.assertTrue(np.isnan(value[f'RMS_{line}{suffix}'][1]))
                    np.testing.assert_array_equal(value[f'fbound_{line}{suffix}'], [1, -1])
                    np.testing.assert_array_equal(value[f'blend_{line}{suffix}'], [True, False])
                    self.assertEqual(value[f'best_method_{line}{suffix}'][1], '')
            full, compact = map(read_DAP_file, paths)
            for column in compact.colnames:
                self.assertIn(column, full.colnames)
                np.testing.assert_array_equal(compact[column], full[column])
            with fits.open(paths[0]) as full_fits, fits.open(paths[1]) as h:
                for compact_hdu in h[1:]:
                    self.assertIn(compact_hdu.name, full_fits)
                    full_hdu = full_fits[compact_hdu.name]
                    if isinstance(compact_hdu, fits.BinTableHDU):
                        for column in compact_hdu.columns.names:
                            np.testing.assert_array_equal(compact_hdu.data[column],
                                                          full_hdu.data[column])
                    else:
                        np.testing.assert_array_equal(compact_hdu.data, full_hdu.data)
                self.assertIn('PM_ELINES_R_1_C01', full_fits)
                self.assertEqual(h[0].header['OUTPROF'], 'compact')
                self.assertEqual(h[0].header['PRODVER'], h[0].header['DAP_VER'])
                for name in ('PM_ELINES_R', 'GAIA_STARS', 'GAIA_XP'):
                    self.assertNotIn(name, h)
                np.testing.assert_array_equal(h['BADPIX'].data, bad_pixels)
                for method, suffix in (('NP', ''), ('PEK', '_pek'), ('BEST', '_best')):
                    for metric, value in (('X_sq', 1.5), ('RMS', 0.75)):
                        name = f'{metric}_Halpha_6562.85{suffix}_C01'
                        np.testing.assert_array_equal(
                            h[f'{method}_ELINES_R_1_C01'].data[name], [value, np.nan])
                for name, value in (('X_sq_BEST', 1.75), ('RMS_BEST', 0.5)):
                    np.testing.assert_array_equal(
                        h['BEST_ELINES_R_1_C01'].data[name + '_C01'], [value, np.nan])
                for metric, value in (('X_sq', 0.8), ('RMS', 0.6)):
                    self.assertAlmostEqual(
                        h['BEST_ELINES_R_1_C02'].data[f'{metric}_Halpha_6562.85_best_C02'][0],
                        value)
                self.assertIn('GAIA_FIBER', h)
                band = h['BEST_ELINES_R_1_C01']
                self.assertFalse(band.header['MW'])
                self.assertTrue(h['BEST_ELINES_R_1_C02'].header['MW'])
                self.assertEqual(band.columns['flux_Halpha_6562.85_best_C01'].unit, 'erg s-1')
                self.assertNotIn('flux_Halpha_6562.85_best_seq_C01', band.columns.names)
                for chunk in ('BEST_ELINES_R_1_C01', 'BEST_ELINES_R_2_C01'):
                    self.assertLessEqual(len(h[chunk].columns), 999)
                    np.testing.assert_array_equal(h[chunk].data['fiberid'], [2, 1])
                np.testing.assert_array_equal(
                    band.data['fbound_Halpha_6562.85_best_C01'], [-1, 1])
            _, shown = viewer.read_dap(paths[1])
            for name in (f'flux_{line}_C01', f'flux_{line}_pek_C01',
                         f'flux_{line}_best_C01', f'flux_{line}_best_C02'):
                self.assertIn(name, shown)
                self.assertNotIn(name.removesuffix('_C01').removesuffix('_C02'), shown)
            self.assertNotIn(f'flux_{line}_best_sec', shown)
            np.testing.assert_array_equal(shown[f'flux_{line}_best_C02'], [2.5, 0.5])
            np.testing.assert_allclose(shown['flux_Halpha_total_2c'], [4., np.nan])
            np.testing.assert_allclose(shown['frac_Halpha_sec'], [.625, np.nan])
            np.testing.assert_allclose(shown[f'flux_{line}_direct_or_forced_sec'], [2.5, .5])
            with fits.open(paths[1]) as h:
                names = [ext.name for ext in h if '_ELINES_' in ext.name]
                self.assertTrue(all(re.fullmatch(
                    r'(NP|PEK|BEST)_ELINES_[BRI]_\d+_C0[12]', name) for name in names))
                legacy = Path(directory) / 'legacy-compact.fits.gz'
                h[0].header['DAP_VER'] = '2.1.1rc6'
                h[0].header['PRODVER'] = '1.0'
                for ext in h:
                    match = re.fullmatch(r'(.+_ELINES_[BRI])_(\d+)_(C0[12])', ext.name)
                    if match:
                        stem, part, component = match.groups()
                        ext.name = f'{stem}_{component}' + ('' if part == '1' else part)
                        for column in ext.columns.names:
                            if column.endswith(('_C01', '_C02')):
                                ext.columns.change_name(column, column[:-4] + column[-4:].lower())
                h.writeto(legacy)
            old_compact = read_DAP_file(legacy)
            for column in compact.colnames:
                stored = column[:-4] + column[-4:].lower() if column.endswith(('_C01', '_C02')) else column
                np.testing.assert_array_equal(old_compact[stored], compact[column])
            np.testing.assert_array_equal(
                viewer.read_secondary(legacy, pt)['flux_Halpha_6562.85_best_c02'],
                [2.5, 0.5])
            np.testing.assert_array_equal(
                viewer.read_secondary(paths[1], pt)['flux_Halpha_6562.85_best_C02'],
                [2.5, 0.5])

    @unittest.skipUnless(os.environ.get('LVMDAP_R2_REAL_DAP'), 'requires an archived DAP product')
    def test_archived_quality_columns(self):
        path = os.environ['LVMDAP_R2_REAL_DAP']
        checked = 0
        with fits.open(path) as source:
            compact = dap_product_hdus(source, 'compact')
            for hdu in source[1:]:
                match = re.fullmatch(r'((?:NP|PEK|BEST)_ELINES_[BRI])(_SEC)?(\d*)', hdu.name)
                if not match or not len(hdu.data):
                    continue
                component = '02' if match[2] else '01'
                slim = compact[f'{match[1]}_{match[3] or 1}_C{component}']
                for column in hdu.columns:
                    name = column.name.removesuffix('_sec')
                    quality = (name.startswith(('X_sq_', 'RMS_')) and (
                        re.search(r'_\d+\.\d+(?:_pek|_best)?$', name)
                        or name in ('X_sq_BEST', 'RMS_BEST')))
                    if quality:
                        checked += 1
                        new_name = f'{name}_C{component}'
                        np.testing.assert_array_equal(slim.data[new_name], hdu.data[column.name])
                        self.assertEqual(slim.columns[new_name].unit, column.unit)
            self.assertGreater(checked, 0)
            np.testing.assert_array_equal(compact['BADPIX'].data, source['BADPIX'].data)
        print(f'{Path(path).name}: {checked} per-line and global BEST quality columns preserved')

    def test_full_and_compact_model_views(self):
        viewer = load_viewer('LVMview_DAP_model')
        cube_viewer = load_viewer('LVMview_DAP_cube')
        names = ('org_spec', 'model_spec', 'mod_joint_spec', 'gas_spec',
                 'res_joint_spec', 'no_gas_spec', 'gas_model_NP', 'gas_model_PEK',
                 'gas_model_best', 'gas_model_second')
        rng = np.random.default_rng(3489)
        with TemporaryDirectory() as directory:
            for label, shape in (('rss', (2, 256)), ('m', (256,)), ('avg', (256,))):
                model = rng.normal(size=(len(names), *shape)).astype('f4')
                mask = np.zeros(shape, dtype=bool)
                mask[..., 14] = True
                model[:, mask] = np.nan
                error = np.abs(model[0]) + 0.1
                header = fits.Header({'CRVAL1': 6000., 'CDELT1': 0.5, 'CRPIX1': 9.0,
                                      'BUNIT': 'erg / (s cm2 Angstrom)'})
                if label != 'rss':
                    header['NFIBERS'] = 1
                for index, name in enumerate(names):
                    header[f'NAME{index}'] = name
                for name, plane in zip(COMPACT_DERIVED, compact_model_derived(model, names)):
                    model[names.index(name)] = plane
                paths = {}
                for profile in ('full', 'compact'):
                    path = Path(directory) / f'{label}-{profile}.fits.gz'
                    start = perf_counter()
                    model_product_hdus(model, header, error, mask, profile).writeto(path)
                    print(f'{label} {profile} MODEL: {path.stat().st_size} B, '
                          f'{perf_counter() - start:.3f}s')
                    paths[profile] = path
                wave, full, channels, _, full_error = viewer.read_model(paths['full'], with_error=True)
                small_wave, small, small_names, _, small_error = viewer.read_model(
                    paths['compact'], with_error=True)
                np.testing.assert_array_equal(wave, small_wave)
                np.testing.assert_array_equal(full_error, small_error)
                for name in (*COMPACT_DERIVED, 'org_spec', 'model_spec',
                             'gas_model_best', 'gas_model_second'):
                    np.testing.assert_array_equal(
                        viewer.channel_data(small, small_names, name),
                        viewer.channel_data(full, channels, name))
                with fits.open(paths['compact']) as h:
                    self.assertEqual(h[0].header['CONTENT3'], 'gas_model_best_C02')
                    self.assertEqual(h[0].header['BUNIT'], h['ERROR'].header['BUNIT'])
                    np.testing.assert_array_equal(h['MASK'].data, mask)
                if label == 'rss':
                    lazy = cube_viewer.LazyModel(str(paths['compact']))
                    try:
                        index = lazy.names.index('res_joint_spec')
                        np.testing.assert_array_equal(lazy.spectrum(0)[index], full[4, 0])
                    finally:
                        lazy.close()

    def test_forced_model_plane_is_stored_in_both_profiles(self):
        names = ('org_spec', 'model_spec', 'gas_model_best', 'gas_model_forced')
        data = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
        header = fits.Header({f'NAME{i}': name for i, name in enumerate(names)})
        for profile in ('full', 'compact'):
            with self.subTest(profile=profile):
                hdus = model_product_hdus(
                    data, header.copy(), np.ones((2, 3)), np.zeros((2, 3), bool),
                    profile, secondary_accepted=False)
                self.assertEqual(hdus[0].header['NAME3'], 'gas_model_forced_C02')
                np.testing.assert_array_equal(hdus[0].data, data)

    def test_combined_secondary_without_direct_fit_table(self):
        pt = Table({'id': ['a', 'b', 'c', 'd'], 'second': [False] * 4})
        forced = Table({'forced_status': [0, -1, 2, 3], 'forced_vel': [1.] * 4,
                        'forced_disp': [.5] * 4, 'flux_Halpha_6562.85_forced': [3.] * 4,
                        'e_flux_Halpha_6562.85_forced': [.2] * 4})
        rows = combined_secondary_best(None, forced, pt)
        np.testing.assert_array_equal(rows['id'], ['c', 'd'])
        np.testing.assert_array_equal(rows['id_fib'], [2, 3])

    def test_compact_cube_writer(self):
        from lvmdap.cube_io import write_dap_parameter_cubes

        with TemporaryDirectory() as work:
            directory = Path(work)
            source = directory / 'cube.fits'
            wcs = fits.Header({'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN',
                               'CTYPE3': 'WAVE', 'CRPIX1': 1., 'CRPIX2': 1.,
                               'CRPIX3': 1., 'CRVAL1': 180., 'CRVAL2': 0.,
                               'CRVAL3': 6500., 'CDELT1': -0.01, 'CDELT2': 0.01,
                               'CDELT3': 1., 'CUNIT3': 'Angstrom'})
            fits.PrimaryHDU(np.zeros((3, 2, 2)), header=wcs).writeto(source)
            pt = Table({'id': ['fiber-b', 'fiber-a'], 'xpix': [0, 1], 'ypix': [0, 1],
                        'ra': [180., 179.99], 'dec': [0., 0.01]})
            lines = Table({'id': pt['id'], 'flux_Halpha_6562.85_best': [3., np.nan],
                           'fbound_Halpha_6562.85_best': [-1, 1],
                           'flux_Halpha_6562.85_best_seq': [2., np.nan]})
            tables = {'PT_MAP': pt, 'BEST_ELINES_R': lines,
                      'BEST_ELINES_R_SEC': lines[:1], 'PM_ELINES_R': lines}
            header = fits.Header({'MWRESULT': 2, 'DAP_VER': '2.1.0'})
            destinations = [directory / f'{profile}.fits' for profile in ('full', 'compact')]
            for profile, path in zip(('full', 'compact'), destinations):
                write_dap_parameter_cubes(path, source, pt, tables,
                                          primary_header=header, output_profile=profile)
            with fits.open(destinations[0]) as full, fits.open(destinations[1]) as compact:
                self.assertNotIn('PM_ELINES_R', compact)
                self.assertTrue(compact['BEST_ELINES_R_1_C02'].header['MW'])
                self.assertFalse(compact['BEST_ELINES_R_1_C01'].header['MW'])
                secondary = compact['BEST_ELINES_R_1_C02']
                index = next(i for i in range(len(secondary.data))
                             if secondary.header[f'NAME_{i}'] == 'flux_Halpha_6562.85_best_C02')
                self.assertEqual(secondary.data[index, 0, 0], 3.)
                self.assertTrue(np.isnan(secondary.data[index, 1, 1]))
                self.assertEqual(full['BEST_ELINES_R_1_C01'].header['CTYPE1'],
                                 compact['BEST_ELINES_R_1_C01'].header['CTYPE1'])
                np.testing.assert_array_equal(compact['BEST_ELINES_R_1_C01'].data,
                                              full['BEST_ELINES_R_1_C01'].data[:len(compact['BEST_ELINES_R_1_C01'].data)])

    def test_compact_average_summary(self):
        summary = Table({'source': ['META', 'NP', 'PM', 'BEST'],
                         'parameter': ['EXPNUM', 'flux_Halpha_6562.85',
                                       'flux_Halpha_6562.85_pm', 'X_sq_BEST'],
                         'mean': [3489., 7., 8., 2.]})
        hdus = fits.HDUList([fits.PrimaryHDU(),
                             fits.BinTableHDU(summary, name='AVG_PARAM_STATS'),
                             fits.BinTableHDU(summary, name='AVG_EL_FIT_QA')])
        compact = dap_product_hdus(hdus, 'compact')
        self.assertNotIn('AVG_EL_FIT_QA', compact)
        np.testing.assert_array_equal(compact['AVG_PARAM_STATS'].data['mean'], [3489., 7.])
