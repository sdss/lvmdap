"""Common tools of the LVM-DAP 2.1.6 notebooks.

The notebooks of this directory use these functions to find the example data, to prepare the configuration, to run the
DAP commands from a cell, to divide the main script into its stages, and to draw the figures with the same style.

All the products are written in ``notebooks/output/``, which is not included in the repository.
"""
import ast
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from cycler import cycler
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, RegularPolygon

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if sys.path[0] != str(REPO):             # the notebooks use the code of this checkout, not other installed versions
    sys.path.insert(0, str(REPO))
LEGACY = REPO / '_legacy'
EXAMPLE = REPO / '_examples' / 'rosette'
FRAME = EXAMPLE / 'lvmSFrame-bin-00030873.fits.gz'
CUBE = EXAMPLE / 'lvmCube-00030873.fits.gz'
PRODUCTS = EXAMPLE / 'products'
RSP, RSP_NL = REPO / '_rsp' / 'rsp-36.fits', REPO / '_rsp' / 'rsp-4.fits'
OUTPUT = Path(os.environ.get('LVMDAP_NB_OUTPUT', HERE / 'output'))

C_KMS = 299792.458
SEQ, DIV = 'plasma', 'coolwarm'      # one-sided quantities; velocities and differences
BLUE, CORAL, GREEN, GOLD, PURPLE, GREY = '#4F9BD9', '#F0705A', '#4DB37E', '#F2B134', '#A97FD1', '#B9BDC4'


def set_style():
    """Set the style of the figures: large text, inner ticks and pastel colours of high contrast."""
    plt.rcParams.update({
        'font.size': 20, 'axes.labelsize': 20, 'axes.titlesize': 20, 'xtick.labelsize': 20,
        'ytick.labelsize': 20, 'legend.fontsize': 20, 'legend.frameon': False,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'axes.linewidth': 1.4, 'lines.linewidth': 1.8, 'image.cmap': SEQ, 'mathtext.default': 'regular',
        'figure.constrained_layout.use': True, 'figure.dpi': 55, 'savefig.dpi': 150,
        'axes.prop_cycle': cycler(color=[BLUE, CORAL, GREEN, GOLD, PURPLE])})


# ---------------------------------------------------------------------------------------------- configuration and runs
def run_command(entry, *arguments, quiet=True):
    """Run one of the DAP commands with the package of this checkout.

    Parameters
    ----------
    entry : str
        Entry point as in ``pyproject.toml``, e.g. ``'lvmdap._cmdline.dap:_dap_yaml'`` for ``lvm-dap-conf``.
    *arguments : str or Path
        Command-line arguments.
    quiet : bool
        Return the text of the command without the progress bars, instead of all of it.

    Returns
    -------
    str
        Printed text. An error of the command is raised with the end of its text.
    """
    module, function = entry.split(':')
    code = f'import sys; from {module} import {function} as f; sys.exit(f(sys.argv[1:]))'
    environment = dict(os.environ, PYTHONPATH=str(REPO), MPLBACKEND='Agg', PYTHONWARNINGS='ignore',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    done = subprocess.run([sys.executable, '-c', code, *map(str, arguments)], env=environment, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f'{entry} failed:\n{done.stdout[-3000:]}')
    if not quiet:
        return done.stdout
    return '\n'.join(line for line in re.split(r'[\r\n]+', done.stdout) if line.strip() and '|' not in line)


def write_config(path, **changes):
    """Write the survey configuration of version 2.1.6 with the local paths of the example.

    The input is ``_legacy/lvm-dap_SN5_general_2.1.7.yaml``. Only the paths, the templates (the two small DESI libraries
    of the repository, with 36 and 4 spectra, in place of those with 342 and 36), the Gaia catalogue (stored with the
    example, no internet needed) and the random seed are changed.

    Parameters
    ----------
    path : str or Path
        Output YAML file.
    **changes
        Other entries to be replaced or added, with ``_`` in place of ``-`` if the entry is new.

    Returns
    -------
    Path
        The output file.
    """
    import yaml
    config = yaml.safe_load((LEGACY / 'lvm-dap_SN5_general_2.1.7.yaml').read_text())
    config.update({'output_path': str(OUTPUT), 'lvmdap_dir': str(REPO), 'rsp-file': str(RSP),
                   'rsp-nl-file': str(RSP_NL), 'gaia_cache_dir': str(EXAMPLE / 'gaia_cache'),
                   'gaia_offline': True, 'do_plots': 0, 'random_seed': 30873})
    config.update(changes)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def set_velocity_prior(frame, config_in, config_out, *options):
    """Run ``lvm-dap-yaml-set-z`` with the options of the survey and return its text.

    The cubes of ``lvm-dap-3dcube-gen`` are already in the heliocentric frame: add ``'--hvcor', '0'`` for them.
    """
    return run_command('lvmdap._cmdline.set_dap_redshift:_main', frame, LEGACY / 'gaia_rv_map.fits', config_in,
                       config_out, '--nsigma', '1', '--sigma-floor', '1000', '--gas-regions',
                       LEGACY / 'gas_regions.yaml', '--create-missing', *options)


# ------------------------------------------------------------------------------------------------ stages of the script
# (key, title, first text of the stage in the source of lvmdap/_cmdline/dap.py)
STAGES = (
    ('configuration', 'Configuration', "print(f'##############################################################')"),
    ('input', 'Input data and masks', '# START: Reading the input data to be analyzed'),
    ('lines', 'Line lists and clusters', '# Reading the emission lines file and identify the instrumental LSF'),
    ('integrated', 'Integrated spectrum and scan of components', '# START: Generate integrated spectra'),
    ('redshift', 'Gas redshift', '# START: Automatic search of the guess redshift'),
    ('stellar_redshift', 'Stellar redshift of the integrated spectrum',
     '# START: Removing the emission lines and fitting just the stellar continuum'),
    ('integrated_fit', 'Fit of the integrated spectrum',
     "print(f'### START RSP fitting the integrated spectrum ###')"),
    ('integrated_lines', 'Emission lines of the integrated spectrum',
     '# PEK fit of the integrated spectrum, using its own Halpha PM kinematics.'),
    ('integrated_products', 'Products of the integrated spectrum', '# Test plot'),
    ('star_cleaning', 'Cleaning of Milky Way stars (Magellanic Clouds only)', 'cleaned = None'),
    ('bright', 'Stellar fit of the bright spectra and interpolation',
     "print(f'### START analyzing the RSS for the strong stellar component ###')"),
    ('gas_seeds', 'Velocity seeds of the gas', '# Gas-velocity map from the original RSS before the full EL fitting pass.'),
    ('full_fit', 'Continuum, NP and PM of all the spectra',
     '# START: Fitting the full RSS spectra using the interpolated RSPs and coefficients'),
    ('gas_kinematics', 'Map of the gas kinematics',
     '# START: Interpolating the velocity map of the emission lines for the spaxels with low S/N'),
    ('pek', 'PEK analysis', '# PEK: SciPy refinement of PM using PM/NP error-defined kinematic bounds.'),
    ('components', 'BEST selection and two-component analysis', '# Writting DAP file'),
    ('forced', 'Forced fit of the second component',
     "if str_to_bool(getattr(args,'multicomp_refine',False)) or args.multicomp_forced:"),
    ('final_tables', 'Final tables and averages', '# Degenerate blend groups (opposite-sign fluxes cancelling'),
    ('write_dap', 'Writing of the DAP file', 'if stage1: write_start = perf_counter()'),
    ('write_model', 'Writing of the MODEL file', '# Finalize the existing MODEL planes, and save the averaged spectrum.'),
)


def dap_stages():
    """Divide the main function of ``lvm-dap-conf`` into stages.

    The code is read from the installed module, so it is always that of the current version. Each stage is a block of
    complete statements of ``_run_dap_yaml`` without its indentation. The only change is that ``nonlocal`` becomes
    ``global``, because in a notebook the variables of the function are global.

    Returns
    -------
    dict
        ``{key: (title, code)}`` in the order of the analysis.

    Raises
    ------
    ValueError
        If the first text of a stage is not found once, or if a stage is not valid Python.
    """
    from lvmdap._cmdline import dap
    source = inspect.getsource(dap._run_dap_yaml)
    lines = source.split('\n')
    starts = []
    for key, _, text in STAGES:
        found = [i for i, line in enumerate(lines)
                 if line.startswith('    ' + text) and not line.startswith('     ')]
        if key == 'configuration':
            found = found[:1]
        if len(found) != 1:
            raise ValueError(f'stage {key!r}: {len(found)} lines start with {text!r}')
        first = found[0]
        while lines[first - 1].startswith('    #'):      # keep the header of the comment with the stage
            first -= 1
        starts.append(first)
    stages = {}
    for (key, title, _), first, last in zip(STAGES, starts, [*starts[1:], len(lines)]):
        code = '\n'.join(line[4:] if line.startswith('    ') else line for line in lines[first:last]).strip()
        code = re.sub(r'(?m)^(\s*)nonlocal ', r'\1global ', code)
        ast.parse(code)
        stages[key] = title, code
    return stages


def dap_namespace(command):
    """Return the names of the module of ``lvm-dap-conf`` and the command-line arguments.

    Parameters
    ----------
    command : sequence of str
        Arguments as in the terminal: input file, label, YAML file and options.

    Returns
    -------
    dict
        Names needed by the code of the stages.
    """
    from lvmdap._cmdline import dap
    from lvmdap.random_seed import run_random_seed
    run_random_seed.set(None)
    names = {key: value for key, value in vars(dap).items() if not key.startswith('__') or key in ('__c__', '__version__')}
    names['cmd_args'] = [str(item) for item in command]
    return names


# --------------------------------------------------------------------------------------------------------- DAP products
def read_table(path):
    """Read a DAP product as one table, one row per spectrum, with ``lvmdap.dap_tools.read_DAP_file``.

    That function sorts the rows by the text of ``id`` (30873.1, 30873.10, ...). Here they are returned in the order of the
    ``PT`` extension, which is also that of the MODEL file.
    """
    from lvmdap.dap_tools import read_DAP_file
    table = read_DAP_file(str(path))
    with fits.open(path) as hdus:
        position = {str(name).strip(): row for row, name in enumerate(hdus['PT'].data['id'])}
    return table[np.argsort([position[str(name).strip()] for name in table['id']])]


def read_model(path):
    """Read a MODEL product.

    Parameters
    ----------
    path : str or Path
        ``LABEL.model.fits.gz`` file.

    Returns
    -------
    tuple
        Wavelength in Angstrom and a dictionary ``{name of the plane: spectra}``, with fluxes in units of 1e-16
        erg/s/cm2/A. The names are those of the ``NAMEi`` keywords. ``error`` and ``mask`` are added.
    """
    with fits.open(path) as hdus:
        header, data = hdus[0].header, np.asarray(hdus[0].data, float)
        wave = header['CRVAL1'] + header['CDELT1'] * (np.arange(data.shape[-1]) + 1 - header.get('CRPIX1', 1))
        # The MODEL file of the integrated spectrum (m_LABEL) is already in units of 1e-16 erg/s/cm2/A.
        scale = 1e16 if np.nanmax(np.abs(data[0])) < 1e-5 else 1.0
        planes = {header[f'NAME{i}'].strip(): data[i] * scale for i in range(len(data))}
        planes['error'] = np.asarray(hdus['ERROR'].data, float) * scale
        planes['mask'] = np.asarray(hdus['MASK'].data, bool)
    return wave, planes


def values(table, name):
    """Return one column as an array of floats, with NaN in the masked values."""
    return np.ma.asarray(table[name], dtype=float).filled(np.nan)


# -------------------------------------------------------------------------------------------------------------- figures
def field_map(ax, table, quantity, label='', cmap=None, vmin=None, vmax=None, log=False, scale=1.0):
    """Draw a map of the field with one symbol for each spectrum.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes of the map.
    table : astropy.table.Table
        Table with ``ra`` and ``dec`` in degrees.
    quantity : array-like
        Value of each row. The non-finite values are drawn in grey.
    label : str
        Text of the colour bar.
    cmap : str
        Colour map. The default is plasma, for quantities with one sign; use coolwarm for velocities and differences.
    vmin, vmax : float
        Limits of the colours. The default is the range between the percentiles 2 and 98.
    log : bool
        Draw the decimal logarithm.
    scale : float
        Size of the symbols relative to the distance between neighbors.
    """
    x0, dec = np.asarray(table['ra'], float), np.asarray(table['dec'], float)
    x, y = (x0 - np.nanmean(x0)) * np.cos(np.radians(np.nanmean(dec))) * 60, (dec - np.nanmean(dec)) * 60
    z = np.ma.asarray(quantity, dtype=float).filled(np.nan)
    if log:
        z = np.log10(np.where(z > 0, z, np.nan))
    ok = np.isfinite(z)
    distance = np.hypot(x[:, None] - x, y[:, None] - y) + np.diag(np.full(len(x), np.inf))
    step = np.median(distance.min(axis=1))
    if len(x) > 1000:
        shapes = [Circle((a, b), step / 2 * scale) for a, b in zip(x, y)]
    else:
        j = np.argmin(distance[len(x) // 2])
        angle = np.arctan2(y[j] - y[len(x) // 2], x[j] - x[len(x) // 2])
        shapes = [RegularPolygon((a, b), 6, radius=step / np.sqrt(3) * scale, orientation=angle) for a, b in zip(x, y)]
    if ok.any():
        low, high = np.nanpercentile(z, [2, 98])
        drawn = PatchCollection([s for s, good in zip(shapes, ok) if good], cmap=cmap or SEQ, edgecolor='none')
        drawn.set_array(z[ok])
        drawn.set_clim(low if vmin is None else vmin, high if vmax is None else vmax)
        ax.add_collection(drawn)
        ax.figure.colorbar(drawn, ax=ax, label=label, shrink=0.85)
    ax.add_collection(PatchCollection([s for s, good in zip(shapes, ok) if not good], facecolor='#E6E8EB', edgecolor='none'))
    ax.set_xlim(x.max() + step, x.min() - step)
    ax.set_ylim(y.min() - step, y.max() + step)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$\Delta$RA (arcmin)')
    ax.set_ylabel(r'$\Delta$Dec (arcmin)')


def windows(axes, wave, spectra, ranges, titles=None):
    """Draw several spectra in some wavelength windows, one window in each axes.

    Parameters
    ----------
    axes : sequence of matplotlib.axes.Axes
        One for each window.
    wave : ndarray
        Wavelength in Angstrom.
    spectra : dict
        ``{label: (flux, colour)}``.
    ranges : sequence of tuple
        First and last wavelength of each window.
    titles : sequence of str
        Title of each window.
    """
    for k, (ax, (low, high)) in enumerate(zip(np.ravel(axes), ranges)):
        inside = (wave >= low) & (wave <= high)
        for label, (flux, colour) in spectra.items():
            ax.plot(wave[inside], np.asarray(flux)[inside], color=colour, label=label, drawstyle='steps-mid')
        ax.set_xlim(low, high)
        ax.set_xlabel(r'Wavelength ($\AA$)')
        if titles:
            ax.set_title(titles[k])


def gaussian_line(wave, flux, velocity, sigma, rest):
    """Return a Gaussian line, with the convention of the DAP.

    Parameters
    ----------
    wave : ndarray
        Wavelength in Angstrom.
    flux : float
        Integrated flux.
    velocity : float
        Velocity in km/s, as ``c z``.
    sigma : float
        Observed dispersion in Angstrom, including the instrumental resolution.
    rest : float
        Rest wavelength in Angstrom, in air.
    """
    centre = rest * (1 + velocity / C_KMS)
    return flux * np.exp(-0.5 * ((wave - centre) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
