"""Residual-scaled Gaussian errors for the Step 3 gas model."""

import numpy as np

from lvmdap.flux_lower_bound import coefficient_covariance

C = 299792.458


def analytic_errors(wave, error, centers, widths, flux, pixel_step, chi2, dof):
    """Return analytic flux, velocity, and observed-width errors per line."""
    result = np.full((3, len(centers)), np.nan)
    if dof <= 0 or not np.isfinite(chi2):
        return result
    inflation = np.sqrt(max(1., chi2 / dof))
    for j, (center, width, amplitude) in enumerate(zip(centers, widths, flux)):
        near = (np.abs(wave - center) <= 2 * width) & np.isfinite(error) & (error > 0)
        if not near.any() or not np.isfinite(width) or width <= 0:
            continue
        noise = np.median(error[near]) * inflation
        result[0, j] = noise * np.sqrt(3 * np.sqrt(np.pi) * width * pixel_step)
        peak = abs(amplitude) / (np.sqrt(2 * np.pi) * width)
        if np.isfinite(peak) and peak > 0 and center > 0:
            result[2, j] = noise / peak * np.sqrt(2 * width * pixel_step / np.sqrt(np.pi))
            result[1, j] = C * result[2, j] / center
    return result


def joint_errors(wave, error, rest, widths, flux, velocity, labels, free_velocity,
                 at_floor, pixel_step, chi2):
    """Compute analytic errors and retain joint covariance for overlapping lines."""
    centers = rest * (1 + velocity[labels] / C)
    free_flux = ~at_floor
    dof = len(wave) - np.count_nonzero(free_flux) - 2 - np.count_nonzero(free_velocity)
    result = analytic_errors(wave, error, centers, widths, flux, pixel_step, chi2, dof)
    raw = np.full_like(result, np.nan)

    delta = wave[:, None] - centers
    gaussian = np.exp(-.5 * (delta / widths)**2) / (np.sqrt(2 * np.pi) * widths)
    center_derivative = gaussian * flux * delta / widths**2
    width_derivative = gaussian * flux * (delta**2 / widths**3 - 1 / widths)
    varied = np.flatnonzero(free_velocity)
    dv = [center_derivative[:, labels == k] @ (rest[labels == k] / C) for k in varied]
    linear = np.column_stack((gaussian, np.ones(len(wave)),
                              (wave - wave.mean()) / max(np.ptp(wave), 1.)))
    jac = np.column_stack((linear, *dv, width_derivative)) / error[:, None]
    n = len(rest)
    mask = np.r_[free_flux, np.ones(2 + len(varied) + n, dtype=bool)]

    def covariance_errors(selected):
        values = np.full(jac.shape[1], np.nan)
        design = jac[:, selected]
        norms = np.linalg.norm(design, axis=0)
        if np.any(~np.isfinite(norms) | (norms == 0)):
            return values
        cov = coefficient_covariance(design / norms)
        if cov is not None:
            values[selected] = np.sqrt(np.maximum(np.diag(cov), 0)) / norms
        return values

    errors = covariance_errors(mask)
    if at_floor.any():
        unconstrained = covariance_errors(np.ones(jac.shape[1], dtype=bool))
        errors[np.flatnonzero(at_floor)] = unconstrained[np.flatnonzero(at_floor)]
    raw[0] = errors[:n]
    raw[2] = errors[-n:]
    for j, k in enumerate(varied):
        raw[1, labels == k] = errors[n + 2 + j]
    separated = np.abs(centers[:, None] - centers)
    np.fill_diagonal(separated, np.inf)
    overlap = np.any(separated < 3 * widths[:, None], axis=1)
    result[:, overlap] = np.fmax(result[:, overlap], raw[:, overlap])
    return result, raw, dof
