"""Exercise all full-profile MODEL writes through the YAML CLI."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from astropy.io import fits
import yaml


class FullProfileCLI(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get('LVMDAP_FULL_PROFILE_INPUT') and os.environ.get('LVMDAP_FULL_PROFILE_CONFIG'),
        'set LVMDAP_FULL_PROFILE_INPUT and LVMDAP_FULL_PROFILE_CONFIG for the small RSS smoke test',
    )
    def test_writes_all_model_products(self):
        source = Path(__file__).resolve().parents[1]
        input_path = Path(os.environ['LVMDAP_FULL_PROFILE_INPUT']).resolve()
        template = Path(os.environ['LVMDAP_FULL_PROFILE_CONFIG']).resolve()
        config = yaml.safe_load(template.read_text())
        self.assertIn('ny_range', config, 'use a small-patch YAML for this test')
        ny_start, ny_stop = config['ny_range']
        self.assertIn(ny_stop - ny_start, range(1, 21), 'select at most 20 input rows')
        with tempfile.TemporaryDirectory() as work:
            output = Path(work)
            config.update(output_profile='full', lvmdap_dir=str(source),
                          output_path=str(output), dump_model=True, do_plots=0,
                          clear_outputs=False, only_integrated=False, gzip=False)
            path = output / 'fit.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            command = [sys.executable, '-c',
                       'from lvmdap._cmdline.dap import _dap_yaml; _dap_yaml()',
                       str(input_path), 'full-profile-smoke', str(path)]
            env = dict(os.environ, PYTHONPATH=str(source), MPLBACKEND='Agg',
                       MPLCONFIGDIR=str(output / 'mpl'), LVMDAP_NUM_THREADS='1')
            result = subprocess.run(command, cwd=source, env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout)
            for prefix in ('m_', '', 'avg_'):
                model = output / f'{prefix}full-profile-smoke.model.fits'
                with self.subTest(model=model.name), fits.open(model) as hdus:
                    header = hdus[0].header
                    self.assertEqual(header['OUTPROF'], 'full')
                    self.assertIn('ERROR', hdus)
                    self.assertIn(
                        'no_gas_spec subtracts primary and any accepted secondary BEST gas.',
                        list(header['COMMENT']),
                    )
                    names = [header[f'NAME{i}'] for i in range(len(hdus[0].data))]
                    self.assertIn('no_gas_spec', names)
                    self.assertIn('mod_primary_best', names)
