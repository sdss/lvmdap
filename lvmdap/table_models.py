"""Model spectra from the tables of the DAP.

Shared by ``lvm-dap-gen-out-mod``, which rebuilds the MODEL file, and ``lvm-dap-sim``, which creates simulated
spectra. All the fluxes are in units of 1e-16 erg/s/cm2/A, as in the DAP.
"""

from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmdap.dap_core import eline
from lvmdap.pyFIT3D.common.stats import shift_convolve
from lvmdap.pyFIT3D.modelling.dust import scale_to_observed_flux, spec_apply_dust
from lvmdap.residual_continuum import stellar_model_for_negative_flux

C_KMS = 299792.458


def column(table, name):
    """Return a column as floats, with NaN in the masked rows."""
    return np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)


class Measurements(dict):
    """Columns of a DAP file: arrays with one value for each spectrum, in the order of the MODEL planes."""

    @property
    def colnames(self):
        """Names of the columns."""
        return list(self)

    def __len__(self):
        """Number of spectra."""
        return len(self['id'])


_KINDS = ('flux_', 'e_flux_', 'vel_', 'disp_')


def _keep(extension, name):
    """Return the name in ``read_DAP_file`` of a column that is required by the models, or None."""
    if extension == 'RSP':
        return f'{name}_st' if name in ('Av', 'redshift', 'disp', 'med_flux') else None
    if '_ELINES_' in extension:
        return name if name.startswith(_KINDS) else None
    return name if name in ('second', 'forced_status', 'ra', 'dec') else None


def _text(values):
    """Return the identifiers as a list of strings without blanks."""
    return [str(value.decode() if isinstance(value, bytes) else value).strip() for value in values]


def read_measurements(dap_file):
    """Read the kinematics, coefficients and lines of a DAP file (version 2.1.3 or later), of a frame or of a cube.

    It is much faster than ``read_DAP_file``, since it reads only what the models require. The names of the columns are
    the same. The rows follow ``PT`` (or ``SPAXEL_INDEX`` in the cubes), i.e. the order of the planes of the MODEL file.
    The other tables are matched by ``id``, since those of the second component can have fewer rows or another order.

    Parameters
    ----------
    dap_file : str or pathlib.Path
        File created by ``lvm-dap-conf``.

    Returns
    -------
    Measurements
        Columns by name. The missing values are NaN.
    """
    with fits.open(dap_file) as hdus:
        if 'SPAXEL_INDEX' in hdus:
            return _read_maps(hdus)
        ids = _text(hdus['PT'].data['id'])
        position = {name: row for row, name in enumerate(ids)}
        table = Measurements(id=np.array(ids))
        for hdu in hdus:
            if hdu.name not in ('PT', 'RSP', 'COEFFS') and '_ELINES_' not in hdu.name:
                continue
            rows = np.array([position[name] for name in _text(hdu.data['id'])], dtype=int)
            if hdu.name == 'COEFFS':
                template, values = np.asarray(hdu.data['rsp'], int), np.asarray(hdu.data['N.Coeff'], float)
                for i in np.unique(template):
                    chosen = template == i
                    table[f'n_W_rsp_{i}'] = np.full(len(ids), np.nan)
                    table[f'n_W_rsp_{i}'][rows[chosen]] = values[chosen]
                continue
            for name in hdu.columns.names:
                kept = _keep(hdu.name, name)
                if kept is not None and kept not in table:
                    table[kept] = np.full(len(ids), np.nan)
                    table[kept][rows] = hdu.data[name]
    return table


def _read_maps(hdus):
    """Read the parameter maps of a cube, with one row for each fitted spaxel."""
    spaxels = hdus['SPAXEL_INDEX'].data
    x, y = np.asarray(spaxels['xpix'], int), np.asarray(spaxels['ypix'], int)
    table, maps = Measurements(id=np.array(_text(spaxels['id']))), {}
    index = hdus['PLANE_INDEX'].data
    for extension, plane, name in zip(*(index[key] for key in ('HDU', 'PLANE', 'PARAMETER'))):
        extension, name = extension.strip(), name.strip()
        if extension == 'COEFFS':
            kind, template = name.split('@rsp=')
            kept = f'n_W_rsp_{template}' if kind == 'N.Coeff' else None
        else:
            kept = _keep(extension, name)
        if kept is not None and kept not in table:
            if extension not in maps:
                maps[extension] = np.asarray(hdus[extension].data[:, y, x], float)
            table[kept] = maps[extension][plane]
    return table


def line_names(table, suffix):
    """Return the lines measured with one method and component, e.g. ``suffix='_best_C01'`` or ``'_C01'`` (NP)."""
    names = [name[5:-len(suffix)] for name in table.colnames if name.startswith('flux_') and name.endswith(suffix)]
    if suffix.count('_') == 1:                                 # NP: without the columns of the other methods
        names = [name for name in names if not name.endswith(('_pm', '_pek', '_best'))]
    return names


def add_line(spectrum, wave, rest, flux, sigma, velocity):
    """Add a Gaussian line to a spectrum, in place. It is evaluated within 13 sigma of its center."""
    center = rest * (1 + velocity / C_KMS)
    first, last = np.searchsorted(wave, (center - 13 * sigma, center + 13 * sigma))
    if last > first:
        spectrum[first:last] += eline(wave[first:last], rest, flux, sigma, velocity, dap_fwhm=1.0)


def emission_model(wave, table, suffix, lines=None):
    """Return the sum of the Gaussian lines of one method and component, with one row for each spectrum.

    ``disp`` is the observed dispersion in Angstrom. The negative fluxes are included, as in the DAP. The lines without a
    finite flux, velocity or dispersion do not contribute.
    """
    wave = np.asarray(wave, float)
    model = np.zeros((len(table), len(wave)), dtype=np.float32)
    for line in line_names(table, suffix) if lines is None else lines:
        rest = float(line.rsplit('_', 1)[1])
        flux, velocity, sigma = (column(table, f'{kind}_{line}{suffix}') for kind in ('flux', 'vel', 'disp'))
        valid = np.isfinite(flux) & (flux != 0) & np.isfinite(velocity) & np.isfinite(sigma) & (sigma > 0)
        for row in np.flatnonzero(valid):
            add_line(model[row], wave, rest, flux[row], sigma[row], velocity[row])
    return model


def forced_emission_model(wave, table, lsf):
    """Return the lines of the second component with the forced fits, from the extension ``FORCED_SEC``.

    Parameters
    ----------
    wave : array-like
        Observed wavelength in Angstrom.
    table : astropy.table.Table
        Extension ``FORCED_SEC``. It has one row for each spectrum, with the order of ``PT``.
    lsf : ndarray
        Instrumental dispersion (Angstrom) of each spectrum and wavelength. The fitted width is never below it.
    """
    wave = np.asarray(wave, float)
    model = np.zeros((len(table), len(wave)), dtype=np.float32)
    velocity, sigma = column(table, 'forced_vel'), column(table, 'forced_disp')
    for name in table.colnames:
        if not (name.startswith('flux_') and name.endswith('_forced')):
            continue
        rest, flux = float(name[:-len('_forced')].rsplit('_', 1)[1]), column(table, name)
        for row in np.flatnonzero(np.isfinite(flux) & np.isfinite(velocity) & np.isfinite(sigma)):
            width = max(np.interp(rest * (1 + velocity[row] / C_KMS), wave, lsf[row]), sigma[row])
            add_line(model[row], wave, rest, flux[row], width, velocity[row])
    return model


def read_templates(path):
    """Read an RSP library: wavelength, spectra and wavelength of the normalization."""
    with fits.open(path) as hdus:
        header, spectra = hdus[0].header, np.nan_to_num(np.asarray(hdus[0].data, float))
        wave = header['CRVAL1'] + header['CDELT1'] * np.arange(spectra.shape[1])
        return wave, spectra, float(header.get('WAVENORM', 5500.0))


def stellar_spectrum(wave, library, weights, redshift, sigma, av, level, *, sigma_inst=0.01, nsp_width=51.0):
    """Return the stellar model of one spectrum, with the same steps as the DAP.

    Parameters
    ----------
    wave : array-like
        Observed wavelength in Angstrom.
    library : tuple
        Output of ``read_templates``.
    weights : array-like
        Coefficient of each template.
    redshift, sigma, av : float
        Redshift, velocity dispersion (km/s) and dust attenuation (mag).
    level : float
        Observed flux in the normalization window (``med_flux_st``), which includes the attenuation.
    sigma_inst : float
        Instrumental dispersion (Angstrom), ``sigma-inst`` of the configuration.
    nsp_width : float
        Bins (Angstrom) of the trend adopted when ``level`` is negative.

    Returns
    -------
    ndarray
        Flux density. It is zero when the spectrum has no stellar solution.
    """
    wave, weights = np.asarray(wave, float), np.nan_to_num(np.asarray(weights, float))
    if not weights.sum() > 0 or not np.all(np.isfinite([redshift, sigma, av, level])):
        return np.zeros(len(wave))
    grid, spectra, normalization = library
    model = shift_convolve(wave, grid, weights / weights.sum() @ spectra, redshift, sigma, sigma_inst)
    model = spec_apply_dust(wave, model, av, R_V=3.1, extlaw='CCM')
    window = np.abs(wave - normalization * (1 + redshift)) <= 45
    model = scale_to_observed_flux(model, window, level)
    return stellar_model_for_negative_flux(SimpleNamespace(nsp_width=nsp_width), wave, model, level)


def template_weights(table, n_templates):
    """Return the coefficients of the templates (spectrum, template) from ``read_measurements``.

    Raises
    ------
    ValueError
        If the number of templates is not that of the library.
    """
    stored = sum(name.startswith('n_W_rsp_') for name in table.colnames)
    if stored != n_templates:
        raise ValueError(f'The products have {stored} templates and the library of the configuration (rsp-file) has '
                         f'{n_templates}: the library must be the one used in the fit')
    return np.column_stack([column(table, f'n_W_rsp_{i}') for i in range(n_templates)])
