"""Emission-line width limit and blend-group helpers.

The maximum gas Gaussian width is the larger of the YAML stellar ``sigma``
maximum (``sigma[3]``, km/s, intrinsic) added in quadrature to the instrumental
LSF, and the NP ``sigma-gas`` width (observed Gaussian sigma in Angstrom).
"""
import numpy as np

C_KMS = 299792.458
FWHM_PER_SIGMA = 2.354
# Relative floor of the fit/aperture flux tolerance (fraction of |aperture flux|).
FIT_VALIDITY_REL_TOL = 0.2


def gas_sigma_max_observed(center, inst_sigma, sigma_max_kms, sigma_gas):
    """Largest allowed observed Gaussian sigma [Angstrom] at an observed wavelength.

    Parameters
    ----------
    center : float or array-like
        Observed line centre in Angstrom.
    inst_sigma : float or array-like
        Instrumental Gaussian sigma in Angstrom at ``center``.
    sigma_max_kms : float
        YAML ``sigma[3]``: maximum intrinsic dispersion in km/s.
    sigma_gas : float or None
        YAML ``sigma-gas``: NP observed Gaussian sigma in Angstrom.

    Returns
    -------
    numpy.ndarray or float
        max(sqrt(inst_sigma**2 + (center*sigma_max_kms/c)**2), sigma_gas).
    """
    center = np.asarray(center, dtype=float)
    inst_sigma = np.asarray(inst_sigma, dtype=float)
    limit = np.sqrt(inst_sigma**2 + (center * float(sigma_max_kms) / C_KMS)**2)
    if sigma_gas is not None and np.isfinite(float(sigma_gas)):
        limit = np.maximum(limit, float(sigma_gas))
    return limit


def gas_sigma_max_intrinsic_kms(center, inst_sigma, sigma_max_kms, sigma_gas):
    """The same limit expressed as an intrinsic (LSF-deconvolved) dispersion in km/s."""
    center = np.asarray(center, dtype=float)
    inst_sigma = np.asarray(inst_sigma, dtype=float)
    observed = gas_sigma_max_observed(center, inst_sigma, sigma_max_kms, sigma_gas)
    return C_KMS * np.sqrt(np.maximum(0.0, observed**2 - inst_sigma**2)) / center


def blend_groups(centers, inst_sigma, n_resolution):
    """Group lines whose observed centres are closer than n resolution elements.

    Parameters
    ----------
    centers : array-like
        Observed line centres in Angstrom.
    inst_sigma : array-like
        Instrumental Gaussian sigma in Angstrom at each centre.
    n_resolution : float
        Maximum separation between neighbouring lines, in units of the
        instrumental FWHM (2.354 sigma) at the redder line.

    Returns
    -------
    list of numpy.ndarray
        Index arrays into ``centers``; each array is one blend group.
    """
    centers = np.asarray(centers, dtype=float)
    inst_sigma = np.asarray(inst_sigma, dtype=float)
    order = np.argsort(centers)
    groups, current = [], []
    for k in order:
        if current and (centers[k] - centers[current[-1]]
                        > n_resolution * FWHM_PER_SIGMA * inst_sigma[k]):
            groups.append(np.array(current, dtype=int))
            current = []
        current.append(k)
    if current:
        groups.append(np.array(current, dtype=int))
    return groups


def group_window(wave, centers, widths, n_width):
    """Boolean wavelength window covering centre +- n_width * width for every line."""
    window = np.zeros(np.shape(wave), dtype=bool)
    for center, width in zip(np.atleast_1d(centers), np.atleast_1d(widths)):
        window |= np.abs(wave - center) <= n_width * width
    return window


def aperture_error(wave, error, bad, window):
    """1-sigma error of a flux summed over ``window`` from the per-pixel errors.

    Returns NaN when no unmasked pixel with a finite positive error is in the window.
    """
    dl = np.gradient(np.asarray(wave, dtype=float))
    ok = window & ~np.asarray(bad, dtype=bool) & np.isfinite(error) & (error > 0)
    if not ok.any():
        return np.nan
    return float(np.sqrt(np.sum((error[ok] * dl[ok])**2)))


def aperture_flux(wave, flux, bad, window):
    """Flux summed over the unmasked, finite pixels of ``window`` (NaN if none)."""
    dl = np.gradient(np.asarray(wave, dtype=float))
    ok = window & ~np.asarray(bad, dtype=bool) & np.isfinite(flux)
    if not ok.any():
        return np.nan
    return float(np.sum(flux[ok] * dl[ok]))


def invalid_line_fit(wave, gas, error, bad, centers, widths, fluxes, e_fluxes,
                     sigma_cap, n_width=3.0, n_sigma=2.0):
    """Validity test of one fitted line cluster against its aperture flux.

    The window covers centre +- n_width * width of every line, with widths clamped
    to ``sigma_cap``. A is the observed flux summed over its unmasked pixels,
    sigma_ap its error, and M the fitted Gaussians summed over the same pixels.
    With tol = max(n_sigma * sigma_ap, FIT_VALIDITY_REL_TOL * |A|), the cluster is
    invalid when a flux or error is not finite; when a line has e_flux > |flux| (b);
    when |M - A| > tol (c); or when a line sits at the width maximum while
    |M| > |A| + tol (a).

    Returns
    -------
    str
        Reason for rejection, or '' for a valid cluster.
    """
    wave = np.asarray(wave, dtype=float)
    centers, widths, fluxes, e_fluxes, sigma_cap = (
        np.atleast_1d(np.asarray(v, dtype=float))
        for v in (centers, widths, fluxes, e_fluxes, sigma_cap))
    if not (np.all(np.isfinite(fluxes)) and np.all(np.isfinite(e_fluxes))
            and np.all(np.isfinite(centers)) and np.all(np.isfinite(widths))
            and np.all(widths > 0)):
        return 'non-finite flux, error or width'
    if np.any(e_fluxes > np.abs(fluxes)):
        return 'flux error larger than flux'
    clamped = np.minimum(widths, sigma_cap)
    window = group_window(wave, centers, clamped, n_width)
    ok = window & ~np.asarray(bad, dtype=bool) & np.isfinite(gas)
    sigma_ap = aperture_error(wave, error, bad, window)
    if not ok.any() or not np.isfinite(sigma_ap):
        return 'no valid pixels in the line window'
    A = aperture_flux(wave, gas, bad, window)
    dl = np.gradient(wave)
    profile = sum(f / (np.sqrt(2 * np.pi) * w) * np.exp(-0.5 * ((wave[ok] - c) / w)**2)
                  for c, w, f in zip(centers, widths, fluxes))
    M = float(np.sum(profile * dl[ok]))
    tol = max(n_sigma * sigma_ap, FIT_VALIDITY_REL_TOL * abs(A))
    if abs(M - A) > tol:
        return 'fitted flux differs from the aperture flux'
    if np.any(widths >= 0.999 * sigma_cap) and abs(M) > abs(A) + tol:
        return 'width at the maximum with flux above the aperture flux'
    return ''


def correct_degenerate_best_groups(tab_best, keys, wave, gas, error, bad, lsf,
                                   anchor_velocity, sigma_limits, n_resolution=3.0,
                                   n_width=3.0, n_sigma=2.0):
    """Replace degenerate BEST blend groups by their aperture flux.

    For each fiber the fitted BEST lines are grouped when their centres, at the anchor
    velocity, are within ``n_resolution`` instrumental FWHM.  A group is degenerate when
    sum(|f_i|) - |sum(f_i)| exceeds ``n_sigma`` times the aperture error of the window
    centre +- ``n_width`` x width (widths clamped to the gas limit).  The line with the
    largest |f_i| then receives the aperture flux of the gas spectrum in that window and
    the aperture error, the anchor velocity and the instrumental width; the other lines of
    the group become NaN.  ``degen_<line>_best`` is 1 for the line carrying the group
    flux, 2 for the lines merged into it and 0 otherwise.

    Parameters
    ----------
    tab_best : astropy.table.Table
        BEST table, one row per fiber; modified in place.
    keys : sequence of str
        Line keys used in the ``*_<key>_best`` columns.
    wave : numpy.ndarray
        Observed wavelength in Å, shape (n_wave,).
    gas, error : numpy.ndarray
        Gas spectra (observed minus stellar model) and 1-sigma errors in the BEST flux
        density units, shape (n_fiber, n_wave).
    bad : numpy.ndarray of bool
        Pixels excluded from the aperture sums, same shape.
    lsf : numpy.ndarray
        Instrumental Gaussian sigma in Å, same shape.
    anchor_velocity : numpy.ndarray
        Velocity per fiber [km/s]: Halpha BEST velocity, or the gas prior when missing.
    sigma_limits : tuple
        ``(sigma[3] [km/s], sigma-gas [Å])``.
    n_resolution, n_width, n_sigma : float
        Grouping separation in FWHM, window half-width in dispersions and degeneracy
        threshold in aperture sigma.

    Returns
    -------
    int
        Number of degenerate groups replaced.
    """
    fields = ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW', 'sigma_kms')
    keys = [k for k in keys if f'flux_{k}_best' in tab_best.colnames]
    for key in keys:
        if f'degen_{key}_best' not in tab_best.colnames:
            tab_best[f'degen_{key}_best'] = np.zeros(len(tab_best), dtype=np.int8)
    rest = np.array([float(k.rsplit('_', 1)[-1]) for k in keys])
    values = {field: np.column_stack([
        np.ma.asarray(tab_best[f'{field}_{k}_best'], dtype=float).filled(np.nan)
        if f'{field}_{k}_best' in tab_best.colnames else np.full(len(tab_best), np.nan)
        for k in keys]) for field in ('flux', 'vel', 'disp')}
    replaced = 0
    for i in range(len(tab_best)):
        v = float(anchor_velocity[i])
        if not np.isfinite(v):
            continue
        fitted = np.flatnonzero(np.isfinite(values['flux'][i]) & np.isfinite(values['vel'][i])
                                & np.isfinite(values['disp'][i]) & (values['disp'][i] > 0))
        if len(fitted) < 2:
            continue
        centers = rest[fitted] * (1.0 + v / C_KMS)
        inst = np.interp(centers, wave, lsf[i])
        widths = np.minimum(values['disp'][i][fitted],
                            gas_sigma_max_observed(centers, inst, *sigma_limits))
        for group in blend_groups(centers, inst, n_resolution):
            if len(group) < 2:
                continue
            fluxes = values['flux'][i][fitted[group]]
            window = group_window(wave, centers[group], widths[group], n_width)
            sigma = aperture_error(wave, error[i], bad[i], window)
            if not (np.isfinite(sigma) and
                    np.sum(np.abs(fluxes)) - abs(np.sum(fluxes)) > n_sigma * sigma):
                continue
            carrier = group[int(np.argmax(np.abs(fluxes)))]
            for k in group:
                key = keys[fitted[k]]
                for field in fields:
                    column = f'{field}_{key}_best'
                    if column in tab_best.colnames:
                        tab_best[column][i] = np.nan
                tab_best[f'degen_{key}_best'][i] = 2
            key = keys[fitted[carrier]]
            tab_best[f'flux_{key}_best'][i] = aperture_flux(wave, gas[i], bad[i], window)
            tab_best[f'e_flux_{key}_best'][i] = sigma
            tab_best[f'vel_{key}_best'][i] = v
            tab_best[f'disp_{key}_best'][i] = inst[carrier]
            tab_best[f'degen_{key}_best'][i] = 1
            replaced += 1
    return replaced
