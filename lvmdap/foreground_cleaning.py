"""Estimate a replacement spectrum from neighboring fibers.

LV and Magellanic cleaning use the median or distance-weighted estimator and
per-wavelength valid sample counts.
"""

import warnings

import numpy as np


def neighbor_statistics(spectra, valid, distances=None):
    """Return a neighbor spectrum, its MAD uncertainty, and sample counts.

    Both Local Volume and Magellanic cleaners estimate the local spectrum from valid
    surrounding fibers.

    Parameters
    ----------
    spectra : array-like
        Flux densities with one row per spectrum and one column per wavelength.
    valid : ndarray of bool
        Usable neighbor spectra or pixels for the local estimate.
    distances : array-like
        One separation per neighbor in common spatial units for inverse-distance weighting.
        Defaults to ``None``.

    Returns
    -------
    tuple
        Neighbor flux density, robust uncertainty and usable neighbor count at each
        wavelength.
    """
    if distances is not None:
        coincident = distances == 0
        if coincident.any():
            valid = valid & coincident[:, None]
            weights = coincident.astype(float)
        else:
            weights = 1.0 / distances
    values = np.where(valid, spectra, np.nan)
    count = valid.sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        center = np.nanmedian(values, axis=0)
        mad = np.nanmedian(np.abs(values - center), axis=0)
    error = np.divide(1.4826 * mad, np.sqrt(count),
                      out=np.full(center.shape, np.nan), where=count > 0)
    if distances is not None:
        weight = np.sum(weights[:, None] * valid, axis=0)
        total = np.sum(weights[:, None] * np.where(valid, spectra, 0), axis=0)
        center = np.divide(total, weight, out=np.full(center.shape, np.nan), where=weight > 0)
    return center, error, count
