"""Prepare an exposure YAML with set-z and run LVM-DAP locally.

The runner calls set-z, selects the Cloud or Local Volume workflow, and launches the
DAP in the same environment.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from astropy.io import fits
import yaml

from lvmdap._cmdline.pointing_type import SEED_CATALOG


DEFAULT_CATALOG = '~/.cache/lvmdap/lvm_LV_galaxies.csv'
CLOUDS = ('LMC', 'SMC', 'MagBridge')


def run_command(command, env):
    """Print and run a command in the supplied environment.

    Returns the subprocess exit status to the DAP orchestrator.

    Parameters
    ----------
    command : sequence
        Executable and arguments in invocation order.
    env : dict
        Environment variables inherited by the subprocess.

    Returns
    -------
    int
        Command exit status, zero for success.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    print(shlex.join(command), flush=True)
    return subprocess.run(command, env=env).returncode


def write_yaml(path, config):
    """Write exposure settings to a YAML file.

    Serializes the mapping without sorting its keys.

    Parameters
    ----------
    path : str or pathlib.Path
        File path read or written by this routine.
    config : dict
        YAML settings for this exposure.
    """
    with path.open('w') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


def write_exposure_catalog(catalog, destination, header):
    """Write the selected Local Volume catalogue row for a refit.

    Matches the exposure number and updates the row's target label for the cleaner.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    destination : str or pathlib.Path
        File path read or written by this routine.
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.

    Raises
    ------
    ValueError
        Reported for ``f'Expected one Local Volume row for exposure {exposure} in
        {catalog}'``.
    """
    exposure = str(header.get('EXPOSURE', '')).strip()
    source = catalog if catalog.exists() else SEED_CATALOG
    with source.open(newline='') as stream:
        reader = csv.DictReader(stream)
        matches = [row for row in reader if row['expnum'].strip() == exposure]
        fields = reader.fieldnames
    if len(matches) != 1:
        raise ValueError(f'Expected one Local Volume row for exposure {exposure} in {catalog}')
    row = matches[0]
    row['target'] = str(header['OBJECT']).strip()
    with destination.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def run_prepared(lvm_file, label, target_yaml, output, catalog, lv, profile, workers, env,
                 *, pointing_note=None):
    """Run the DAP stages for a YAML already prepared by set-z.

    The local runner launches the first pass and, for Local Volume targets, passes its
    products to the cleaning command.

    The workflow selects the ordinary pass or preliminary and refit passes, and publishes
    successful Local Volume products.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.
    label : str
        Identifier used in diagnostics and output names.
    target_yaml : str or pathlib.Path
        Prepared configuration for the current exposure.
    output : str or pathlib.Path
        Directory receiving the exposure products.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    lv : bool
        Run the Local Volume cleaning and refit stage.
    profile : str
        Named product profile used when selecting the written fields.
    workers : int
        Number of fiber workers passed to the DAP.
    env : dict
        Environment variables inherited by the subprocess.
    pointing_note : str
        Classification diagnostic recorded as PNTNOTE. Defaults to ``None``.

    Returns
    -------
    int
        Exit status of the DAP or Local Volume workflow.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    bin_dir = Path(sys.executable).parent
    with target_yaml.open() as stream:
        config = yaml.safe_load(stream)
    cloud = config.get('gas_prior_source') in CLOUDS
    if cloud:
        config['gaia_star_cleaning'] = True
    if pointing_note:
        config['pointing_note'] = pointing_note
    if cloud or pointing_note:
        write_yaml(target_yaml, config)
        lv = False
    if lv:
        header = fits.getheader(lvm_file, 0)
        if not str(header.get('OBJECT', '')).strip():
            print(f'{label}: Local Volume pointing has no OBJECT, using a single pass', file=sys.stderr)
            lv = False

    if lv:
        preliminary = output / f'preliminar_tmp_{label}'
        preliminary.mkdir(exist_ok=True)
        preliminary_yaml = preliminary / f'{label}.yaml'
        config['output_path'] = str(preliminary)
        write_yaml(preliminary_yaml, config)
        target_yaml.unlink()
        target_yaml = preliminary_yaml

    dap = [str(bin_dir / 'lvm-dap-conf'), lvm_file, label, str(target_yaml)]
    if profile is not None:
        dap.extend(['--output-profile', profile])
    dap.extend(['--fiber-workers', str(workers)])
    status = run_command(dap, env)
    if not lv:
        return status
    if status:
        print(f'{label}: first-pass output is in {preliminary}', file=sys.stderr)
        return status

    first_pass = next((path for path in (preliminary / f'{label}.dap.fits.gz',
                                         preliminary / f'{label}.dap.fits')
                       if path.is_file()), None)
    if first_pass is None:
        print(f'{label}: first-pass DAP is missing in {preliminary}', file=sys.stderr)
        return 1
    config['fiber_workers'] = workers
    if profile is not None:
        config['output_profile'] = profile
    write_yaml(target_yaml, config)
    with TemporaryDirectory() as temporary:
        exposure_catalog = Path(temporary) / catalog.name
        write_exposure_catalog(catalog, exposure_catalog, header)
        status = run_command([
            str(bin_dir / 'lvm-dap-clean-st-mw'), str(first_pass), str(target_yaml),
            str(output), '--catalog-cache', str(exposure_catalog),
        ], env)
    if status or not (output / first_pass.name).is_file():
        print(f'{label}: refit incomplete, first-pass output is in {preliminary}', file=sys.stderr)
        return status or 1

    for path in preliminary.iterdir():
        path.rename(output / f'preliminar_{path.name}')
    preliminary.rmdir()
    return 0


def main(argv=None):
    """The local runner classifies each exposure, prepares its YAML and launches the required
    fitting and cleaning commands.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line tokens for this invocation. Defaults to ``None``.

    Returns
    -------
    int
        Command exit status, zero for success.
    """
    root = Path(__file__).resolve().parents[2]
    legacy = root / '_legacy'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lvm_file', type=Path)
    parser.add_argument('label')
    parser.add_argument('--rsp-file', type=Path, required=True)
    parser.add_argument('--rsp-nl-file', type=Path, required=True)
    parser.add_argument('--output-path', type=Path, required=True)
    parser.add_argument('--gaia-cache-dir', type=Path)
    parser.add_argument('--yaml', type=Path, default=legacy / 'lvm-dap_SN5_general_2.1.6.yaml')
    parser.add_argument('--output-profile', choices=('compact', 'full'))
    parser.add_argument('--fiber-workers', type=int, default=1)
    parser.add_argument('--catalog-cache', type=Path, default=Path(DEFAULT_CATALOG))
    args = parser.parse_args(argv)
    catalog = args.catalog_cache.expanduser().resolve()
    if catalog.is_dir():
        parser.error('--catalog-cache expects a Local Volume CSV. Use --gaia-cache-dir for a directory.')

    with args.yaml.expanduser().open() as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        parser.error('The generic YAML must contain a mapping')
    output = args.output_path.expanduser().resolve()
    config.update({
        'lvmdap_dir': str(root),
        'rsp-file': str(args.rsp_file.expanduser().resolve()),
        'rsp-nl-file': str(args.rsp_nl_file.expanduser().resolve()),
        'output_path': str(output),
    })
    if args.gaia_cache_dir is not None:
        config['gaia_cache_dir'] = str(args.gaia_cache_dir.expanduser().resolve())

    output.mkdir(parents=True, exist_ok=True)
    generic_yaml = output / f'{args.label}.generic.yaml'
    target_yaml = output / f'{args.label}.yaml'
    write_yaml(generic_yaml, config)

    bin_dir = Path(sys.executable).parent
    env = os.environ.copy()
    env['PATH'] = str(bin_dir) + os.pathsep + env.get('PATH', os.defpath)
    lvm_file = str(args.lvm_file.expanduser().resolve())
    set_z = [
        str(bin_dir / 'lvm-dap-yaml-set-z'), lvm_file, str(legacy / 'gaia_rv_map.fits'),
        str(generic_yaml), str(target_yaml), '--nsigma', '1', '--sigma-floor', '1000',
        '--gas-regions', str(legacy / 'gas_regions.yaml'),
    ]
    status = run_command(set_z, env)
    if status:
        return status

    with target_yaml.open() as stream:
        target = yaml.safe_load(stream)
    lv = False
    pointing_note = None
    if target.get('gas_prior_source') not in CLOUDS:
        pointing = [str(bin_dir / 'lvm-dap-pointing-type'), lvm_file,
                    '--catalog-cache', str(catalog)]
        if 'gaia_radius' in target:
            pointing.extend(['--radius-deg', str(target['gaia_radius'])])
        classified = subprocess.run(pointing, env=env, stdout=subprocess.PIPE, text=True)
        if classified.returncode:
            return classified.returncode
        classification = json.loads(classified.stdout)
        lv = classification['type'] == 'lv'
        pointing_note = classification.get('note')
    return run_prepared(lvm_file, args.label, target_yaml, output, catalog, lv,
                        args.output_profile, args.fiber_workers, env, pointing_note=pointing_note)
