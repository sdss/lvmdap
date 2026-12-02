"""Noise-based lower bounds for integrated Gaussian line fluxes."""

import numpy as np
from scipy.optimize import lsq_linear

DEFINITION = 'median(error within 2 sigma_obs)*sqrt(2 sqrt(pi) sigma_obs dlambda)'


def line_limits(wave, spectrum, error, centers, widths, pixel_step, nsigma):
    """Use only the usable pixels supplied by the calling fit."""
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
    """Return bounded coefficients and BVLS active-set flags."""
    result = lsq_linear(design, rhs, bounds=(lower, np.inf), method='bvls')
    if not result.success:
        raise FloatingPointError(f'Bounded flux solve failed: {result.message}')
    return result.x, result.active_mask == -1


def flags_for_flux(flux, lower, upper_flag, active):
    flags = np.zeros(len(flux), dtype=np.int8)
    flags[~np.isfinite(lower)] = -1
    flags[np.isfinite(upper_flag) & (flux > upper_flag)] = 2
    flags[active] = 1
    return flags


def coefficient_covariance(jacobian):
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    if len(singular) == jacobian.shape[1] and singular.size and singular[-1] > singular[0] * 1e-10:
        return (vt.T * (1.0 / singular**2)) @ vt
    return None
