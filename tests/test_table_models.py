"""``lvm-dap-gen-out-mod`` and ``lvm-dap-sim`` with the products of version 2.1.6 (example of the Rosette nebula)."""

import contextlib
import inspect
import io
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits
from astropy.table import Table

from lvmdap._cmdline import gen_output_model, sim_spec_rsp
from lvmdap.table_models import (Measurements, emission_model, read_measurements, read_templates, stellar_spectrum,
                                 template_weights)

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / '_examples/rosette'
PRODUCTS = EXAMPLE / 'products'
FRAME = EXAMPLE / 'lvmSFrame-bin-00030873.fits.gz'


def run(command, *arguments):
    """Run a command and return its text."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        command([str(token) for token in arguments])
    return text.getvalue()


class ProductCommands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._folder = tempfile.TemporaryDirectory()
        cls.folder = Path(cls._folder.name)
        config = yaml.safe_load((REPO / '_legacy/lvm-dap_SN5_general_2.1.7.yaml').read_text())
        config.update({'output_path': str(cls.folder), 'lvmdap_dir': str(REPO), 'rsp-file': str(REPO / '_rsp/rsp-36.fits'),
                       'rsp-nl-file': str(REPO / '_rsp/rsp-4.fits'), 'do_plots': 0})
        cls.config = cls.folder / 'fit.yaml'
        cls.config.write_text(yaml.safe_dump(config, sort_keys=False))

    @classmethod
    def tearDownClass(cls):
        cls._folder.cleanup()

    def check_model(self, frame, dap, model, label):
        run(gen_output_model._main, frame, PRODUCTS / dap, label, self.config, '-output_path', self.folder, '-d')
        with fits.open(self.folder / f'{label}.output.fits.gz') as new, fits.open(PRODUCTS / model) as old:
            names = [[hdus[0].header[f'NAME{i}'] for i in range(len(hdus[0].data))] for hdus in (new, old)]
            self.assertEqual(*names)
            np.testing.assert_array_equal(new['MASK'].data, old['MASK'].data)
            error = np.nanmedian(old['ERROR'].data)
            for name, rebuilt, stored in zip(names[0], new[0].data.astype(float), old[0].data.astype(float)):
                np.testing.assert_array_equal(np.isnan(rebuilt), np.isnan(stored))
                difference = np.abs(rebuilt - stored)
                if name == 'model_spec':                      # the smooth correction is measured again
                    self.assertLess(np.nanmedian(difference), 0.15 * error)
                else:
                    self.assertLess(np.nanmax(difference), 1e-3 * np.nanmax(np.abs(stored)), name)

    def test_model_of_a_frame(self):
        self.check_model(FRAME, 'rosette-bin.dap.fits.gz', 'rosette-bin.model.fits.gz', 'bin')

    def test_model_of_a_cube(self):
        self.check_model(EXAMPLE / 'lvmCube-00030873.fits.gz', 'rosette-cube.cube.dap.fits.gz',
                         'rosette-cube.model.fits.gz', 'cube')

    def simulate(self, label, *options):
        run(sim_spec_rsp._main, FRAME, label, self.config, '-n_sim', 6, '-n_st', 4, '-f_st', 5000, '-v_st', 20, '--seed', 3,
            '--dap-table', PRODUCTS / 'rosette-bin.dap.fits.gz', *options, '-d')
        name = f'sim_{label}_6_4_5000.0_1.0'
        return self.folder / f'sim_{name}.fits', Table.read(self.folder / f'{name}.dap.ecsv')

    def check_simulation(self, frame, truth):
        """The simulated spectra must be the model of the table with the parameters plus noise with the errors."""
        wave = 3600 + 0.5 * np.arange(12401)
        table = Measurements({name: np.asarray(truth[name]) for name in truth.colnames})
        library = read_templates(REPO / '_rsp/rsp-36.fits')
        weights = template_weights(table, 36)
        self.assertEqual(set((weights > 0).sum(axis=1)), {4})
        model = emission_model(wave, table, '_best_C01') + [
            stellar_spectrum(wave, library, w, *(table[f'{name}_st'][i] for name in ('redshift', 'disp', 'Av', 'med_flux')))
            for i, w in enumerate(weights)]
        with fits.open(frame) as hdus, fits.open(FRAME) as reference:
            self.assertTrue(hdus[0].header['SIMUL'])
            self.assertEqual([hdu.name for hdu in hdus], [hdu.name for hdu in reference])
            for name in ('IVAR', 'MASK', 'LSF', 'SLITMAP'):
                self.assertEqual(len(hdus[name].data), 6)
            np.testing.assert_array_equal(hdus['IVAR'].data, reference['IVAR'].data[:6])
            good = (hdus['MASK'].data == 0) & (hdus['IVAR'].data > 0)
            return ((hdus['FLUX'].data * 1e16 - model) * np.sqrt(np.where(good, hdus['IVAR'].data, 0)) / 1e16)[good]

    def test_simulation_with_gaussian_noise(self):
        noise = self.check_simulation(*self.simulate('gaussian', '--noise', 'gaussian'))
        self.assertAlmostEqual(noise.std(), 1, delta=0.02)
        self.assertAlmostEqual(noise.mean(), 0, delta=0.02)

    def test_simulation_with_the_residuals(self):
        noise = self.check_simulation(*self.simulate('residual', '--dap-model', PRODUCTS / 'rosette-bin.model.fits.gz'))
        width = np.diff(np.percentile(noise, (16, 84)))[0] / 2
        self.assertTrue(0.3 < width < 3, width)

    def test_same_seed_same_simulation(self):
        first, second = (self.simulate(label, '--noise', 'gaussian')[0] for label in ('one', 'two'))
        np.testing.assert_array_equal(fits.getdata(first, 'FLUX'), fits.getdata(second, 'FLUX'))

    def test_the_other_tables_are_matched_by_id(self):
        path = self.folder / 'shuffled.dap.fits'
        expected = read_measurements(PRODUCTS / 'rosette-bin.dap.fits.gz')
        with fits.open(PRODUCTS / 'rosette-bin.dap.fits.gz') as hdus:
            for hdu in hdus:
                if hdu.name == 'RSP' or '_ELINES_' in hdu.name:
                    hdu.data = hdu.data[::-1]
            hdus.writeto(path)
        result = read_measurements(path)
        for name in ('redshift_st', 'flux_Halpha_6562.85_best_C01', 'flux_Halpha_6562.85_best_C02'):
            np.testing.assert_array_equal(result[name], expected[name])

    def test_old_products_use_the_procedure_of_version_1(self):
        path = self.folder / 'old.fits'
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(Table({'id': [1]}), name='NP_ELINES_B')]).writeto(path)
        self.assertFalse(gen_output_model.is_current_product(path))
        self.assertTrue(gen_output_model.is_current_product(PRODUCTS / 'rosette-bin.dap.fits.gz'))
        called = []
        for module, arguments in ((gen_output_model, (FRAME, path, 'x', self.config)),
                                  (sim_spec_rsp, (FRAME, 'x', self.config, '--dap-table', path))):
            original, module._main_v1 = module._main_v1, lambda tokens: called.append(tokens)
            try:
                run(module._main, *arguments, '-d')
            finally:
                module._main_v1 = original
        self.assertEqual(len(called), 2)

    def test_full_verbose_is_defined(self):
        from lvmdap.modelling.auto_rsp_tools import model_rsp_elines_single_main
        self.assertIs(inspect.signature(model_rsp_elines_single_main).parameters['full_verbose'].default, False)


if __name__ == '__main__':
    unittest.main()
