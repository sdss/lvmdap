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
# Relative error of the flux filled in the masked pixels of a line: the first value, or the second
# divided by the visible fraction of the profile if it is larger. Masking real unmasked lines, the
# 16-84 per cent scatter of the total flux is 10 per cent for a visible fraction of 0.5-0.8, 20 per
# cent for 0.3-0.5, 30 per cent for 0.2-0.3 and 50 per cent for 0.1-0.2. Below 0.1 it is a factor
# of several, and the flux is not useful.
FILL_REL_ERROR = (0.2, 0.1)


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
                     sigma_cap, n_width=3.0, n_sigma=2.0, background=None):
    """Validity test of each fitted line of a cluster against its own aperture flux.

    Every line is judged separately. Its window covers centre +- n_width * width
    (width clamped to ``sigma_cap``). A is the observed flux summed over the unmasked
    pixels of that window, sigma_ap its error, and M the fitted Gaussians of all the
    finite lines of the cluster summed over the same pixels (so a blended neighbour
    is accounted for). With tol = max(n_sigma * sigma_ap, FIT_VALIDITY_REL_TOL * |A|),
    a line is invalid when its centre, width, flux or error is not finite; when
    e_flux > |flux| (b); or when its width sits at the maximum while |M| > |A| + tol (a).
    The former test |M - A| > tol was removed (owner decision): a second kinematic
    component inside the window makes A differ from M for a good fit. ``background`` is the local background fitted
    together with the lines (PM); it is subtracted from ``gas`` so that A and M measure
    the same quantity.

    Returns
    -------
    list of str
        One entry per line: the reason for rejection, or '' for a valid line.
    """
    wave = np.asarray(wave, dtype=float)
    bad = np.asarray(bad, dtype=bool)
    gas = np.asarray(gas, dtype=float)
    if background is not None:
        gas = gas - np.nan_to_num(np.asarray(background, dtype=float))
    centers, widths, fluxes, e_fluxes = (
        np.atleast_1d(np.asarray(v, dtype=float))
        for v in (centers, widths, fluxes, e_fluxes))
    sigma_cap = np.broadcast_to(np.atleast_1d(np.asarray(sigma_cap, dtype=float)),
                                centers.shape)
    finite = (np.isfinite(fluxes) & np.isfinite(e_fluxes) & np.isfinite(centers)
              & np.isfinite(widths) & (widths > 0))
    dl = np.gradient(wave)
    reasons = []
    for k in range(centers.size):
        if not finite[k]:
            reasons.append('non-finite flux, error or width')
            continue
        if e_fluxes[k] > abs(fluxes[k]):
            reasons.append('flux error larger than flux')
            continue
        window = group_window(wave, centers[k:k+1],
                              np.minimum(widths[k:k+1], sigma_cap[k:k+1]), n_width)
        ok = window & ~bad & np.isfinite(gas)
        sigma_ap = aperture_error(wave, error, bad, window)
        if not ok.any() or not np.isfinite(sigma_ap):
            reasons.append('no valid pixels in the line window')
            continue
        A = aperture_flux(wave, gas, bad, window)
        profile = sum(f / (np.sqrt(2 * np.pi) * w) * np.exp(-0.5 * ((wave[ok] - c) / w)**2)
                      for c, w, f in zip(centers[finite], widths[finite], fluxes[finite]))
        M = float(np.sum(profile * dl[ok]))
        tol = max(n_sigma * sigma_ap, FIT_VALIDITY_REL_TOL * abs(A))
        if widths[k] >= 0.999 * sigma_cap[k] and abs(M) > abs(A) + tol:
            reasons.append('width at the maximum with flux above the aperture flux')
        else:
            reasons.append('')
    return reasons


def fill_masked_aperture(wave, flux, error, bad, window, center, width, n_width=3.0):
    """Aperture flux with the masked pixels of the main line filled with its profile.

    The Gaussian of the given centre and width is scaled by least squares to the unmasked pixels
    within ``n_width`` widths, and it replaces the masked pixels of ``window`` in that range. The
    error is that of the resulting linear combination of pixels, plus the relative error of
    ``FILL_REL_ERROR`` times the filled flux in quadrature.

    Parameters
    ----------
    wave, flux, error : numpy.ndarray
        Wavelength in Å, gas spectrum and 1-sigma errors, shape (n_wave,).
    bad, window : numpy.ndarray of bool
        Excluded pixels and pixels of the aperture, same shape.
    center, width : float
        Observed centre and dispersion of the line in Å.
    n_width : float
        Half-width of the range of the profile, in dispersions.

    Returns
    -------
    flux, error, visible : float
        Flux, its error, and fraction of the profile in unmasked pixels. Without masked pixels the
        first two are those of ``aperture_flux`` and ``aperture_error``, and ``visible`` is 1.
    """
    total = aperture_flux(wave, flux, bad, window)
    sigma = aperture_error(wave, error, bad, window)
    good = ~np.asarray(bad, dtype=bool) & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    near = np.abs(wave - center) <= n_width * width
    missing = near & window & ~good
    if not missing.any():
        return total, sigma, 1.0
    dl = np.gradient(np.asarray(wave, dtype=float))
    profile = np.where(near, np.exp(-0.5 * ((wave - center) / width)**2), 0.0)
    fitted = near & good
    visible = float(np.sum(profile[fitted] * dl[fitted]) / np.sum(profile[near] * dl[near]))
    norm = np.sum(profile[fitted]**2)
    if not norm > 0:
        return total, sigma, visible
    lost = np.sum(profile[missing] * dl[missing])
    filled = lost * np.sum(profile[fitted] * flux[fitted]) / norm
    weight = np.where(window & good, dl, 0.0) + np.where(fitted, lost * profile / norm, 0.0)
    used = weight != 0
    relative = max(FILL_REL_ERROR[0], FILL_REL_ERROR[1] / visible)
    sigma = np.sqrt(np.sum((weight[used] * error[used])**2) + (relative * filled)**2)
    return float(total + filled), float(sigma), visible


def correct_degenerate_best_groups(tab_best, keys, wave, gas, error, bad, lsf,
                                   anchor_velocity, sigma_limits, n_resolution=3.0,
                                   n_width=3.0, n_sigma=2.0, min_visible=0.1):
    """Replace degenerate BEST blend groups by their aperture flux.

    For each fiber the fitted BEST lines are grouped when their centres, at the anchor
    velocity, are within ``n_resolution`` instrumental FWHM.  A group is degenerate when
    sum(|f_i|) - |sum(f_i)| exceeds ``n_sigma`` times the aperture error of the window
    centre +- ``n_width`` x width (widths clamped to the gas limit).  The line with the
    largest |f_i| then receives the aperture flux of the gas spectrum in that window and
    the aperture error, the anchor velocity and the instrumental width; the other lines of
    the group become NaN.  The masked pixels of that line are filled with its Gaussian profile
    (``fill_masked_aperture``).  When less than ``min_visible`` of the profile is unmasked, there
    is no measurement: all the lines of the group become NaN.  ``degen_<line>_best`` is 1 for the line carrying the
    group flux, 2 for the lines merged into it, 3 as 1 but with more than 1 per cent of the
    profile filled, 4 for the lines of a degenerate group not measured because of the mask, and
    0 otherwise.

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
    min_visible : float
        Minimum unmasked fraction of the profile of the brightest line to measure the group.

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
            flux, sigma, visible = fill_masked_aperture(
                wave, gas[i], error[i], bad[i], window, centers[carrier], inst[carrier], n_width)
            measured = visible >= min_visible
            for k in group:
                key = keys[fitted[k]]
                for field in fields:
                    column = f'{field}_{key}_best'
                    if column in tab_best.colnames:
                        tab_best[column][i] = np.nan
                tab_best[f'degen_{key}_best'][i] = 2 if measured else 4
            if not measured:
                continue
            key = keys[fitted[carrier]]
            tab_best[f'flux_{key}_best'][i] = flux
            tab_best[f'e_flux_{key}_best'][i] = sigma
            tab_best[f'vel_{key}_best'][i] = v
            tab_best[f'disp_{key}_best'][i] = inst[carrier]
            tab_best[f'degen_{key}_best'][i] = 1 if visible > 0.99 else 3
            replaced += 1
    return replaced
