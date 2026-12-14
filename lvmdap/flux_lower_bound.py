"""Noise-based lower bounds for integrated Gaussian line fluxes.

The Gaussian amplitude solvers use error-weighted profile information to evaluate
configurable lower bounds.
"""

import numpy as np
from scipy.optimize import lsq_linear

DEFINITION = 'median(error within 2 sigma_obs)*sqrt(2 sqrt(pi) sigma_obs dlambda)'


def line_limits(wave, spectrum, error, centers, widths, pixel_step, nsigma):
    """Use only the usable pixels supplied by the calling fit.

    The amplitude solver derives its lower bounds from local flux-density uncertainties.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    spectrum : array-like
        Sampled flux density on the input wavelength grid, in the input spectral units.
    error : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    centers : array-like
        Observed line centers in Å.
    widths : array-like
        Observed Gaussian sigmas in Å for the fitted lines.
    pixel_step : float
        Spectral sampling in Å per pixel.
    nsigma : float
        Number of Gaussian standard deviations defining the limit.

    Returns
    -------
    tuple
        Per-line integrated flux floors and limit flags.

    Raises
    ------
    ValueError
        Reported for ``pek_flux_lower_nsigma must be finite and positive or null``.
    """
    if not np.isfinite(nsigma) or nsigma <= 0:
        raise ValueError('pek_flux_lower_nsigma must be finite and positive or null')
    lower = np.full(len(centers), -np.inf)
    upper_flag = np.full(len(centers), np.nan)
    for i, (center, width) in enumerate(zip(centers, widths)):
        core = np.abs(wave - center) <= 2 * width
        if core.any():
            noise = np.median(error[core])
            lower[i] = -nsigma * noise * np.sqrt(2 * np.sqrt(np.pi) * width * pixel_step)
            upper_flag[i] = 1.5 * np.sqrt(2 * np.pi) * np.max(spectrum[core]) * width
    return lower, upper_flag


def bounded_coefficients(design, rhs, lower):
    """Return bounded coefficients and BVLS active-set flags.

    The line fitter uses the active set to distinguish amplitudes limited by a bound from
    unconstrained measurements.

    Parameters
    ----------
    design : array-like
        Weighted design or derivative matrix with one row per fitted sample.
    rhs : array-like
        Weighted target values in design-matrix row order.
    lower : array-like
        Minimum allowed amplitude per coefficient.

    Returns
    -------
    tuple
        Fitted coefficients and Boolean lower-bound activity per coefficient.

    Raises
    ------
    FloatingPointError
        Reported for ``f'Bounded flux solve failed: {result.message}'``.
    """
    result = lsq_linear(design, rhs, bounds=(lower, np.inf), method='bvls')
    if not result.success:
        raise FloatingPointError(f'Bounded flux solve failed: {result.message}')
    return result.x, result.active_mask == -1


def flags_for_flux(flux, lower, upper_flag, active):
    """Encode whether fitted fluxes lie on active bounds.

    Returns flags for the lower and upper limit state of the coefficients.

    Parameters
    ----------
    flux : array-like
        Integrated flux of each line in flux-density units times Å.
    lower : array-like
        Minimum allowed amplitude per coefficient.
    upper_flag : array-like
        Upper line-flux thresholds for diagnostic flags.
    active : ndarray of bool
        Coefficients at their lower bounds.

    Returns
    -------
    array-like
        Limit flags in coefficient order.
    """
    flags = np.zeros(len(flux), dtype=np.int8)
    flags[~np.isfinite(lower)] = -1
    flags[np.isfinite(upper_flag) & (flux > upper_flag)] = 2
    flags[active] = 1
    return flags


def coefficient_covariance(jacobian):
    """Compute amplitude covariance from a weighted Jacobian.

    The fit uses the inverse or numerical inverse of the normal matrix.

    Parameters
    ----------
    jacobian : array-like
        Fit derivatives by observation and parameter.

    Returns
    -------
    array-like
        Parameter covariance matrix or None for insufficient rank.
    """
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    if len(singular) == jacobian.shape[1] and singular.size and singular[-1] > singular[0] * 1e-10:
        return (vt.T * (1.0 / singular**2)) @ vt
    return None
