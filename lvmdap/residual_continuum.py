"""Inverse-variance smoothing of the residual stellar continuum.

Residual fitting uses masked, error-weighted wavelength bins and guides rejection of
sharp features.
"""

import numpy as np
from scipy.interpolate import make_smoothing_spline


CLIP_SIGMA = 3.
CLIP_PASSES = 3
DEFAULT_SCALE = 25.


def uses_weighted_spline(args):
    """The residual fit checks the configured smoothing method before building its stellar
    exclusion mask.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    bool
        Whether residual smoothing uses the weighted spline.
    """
    return getattr(args, 'smooth_method', 'wspline') == 'wspline'


def scale_from_args(args):
    """Use 25 Å by default and honor explicit wspline configurations.

    Both smoothing and provenance recording need the effective scale after configuration
    parsing.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    float
        Adopted residual smoothing scale.

    Raises
    ------
    ValueError
        Reported for ``n_medium must be finite and positive for smooth_method: wspline``.
    """
    if not hasattr(args, 'smooth_method'):
        return DEFAULT_SCALE
    scale = float(getattr(args, 'n_medium', DEFAULT_SCALE))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('n_medium must be finite and positive for smooth_method: wspline')
    return scale


def nspline_width(args):
    """Return the wavelength bin width in Å for the masked median-bin spline."""
    width = float(getattr(args, 'nsp_width', 51.0))
    if not np.isfinite(width) or width <= 0:
        raise ValueError('nsp_width must be finite and positive for smooth_method: nspline')
    return width


def metadata(args):
    """The exposure writer records the residual smoothing parameters alongside the fit
    configuration.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    dict
        Smoothing settings to record in product metadata.
    """
    if getattr(args, 'smooth_method', None) == 'nspline':
        return {'res_smooth_scale': nspline_width(args)}
    if not uses_weighted_spline(args):
        return {}
    return {'res_smooth_scale': scale_from_args(args),
            'res_smooth_clip': CLIP_SIGMA, 'res_smooth_niter': CLIP_PASSES}


def weighted_spline(wave, residual, mask, eflux, scale):
    """Return the correction, fixed scale in Å, and clipped pixel count.

    After stellar subtraction the fit estimates the remaining broad baseline while excluding
    masked pixels.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    residual : array-like
        Residual flux density on the observed wavelength grid.
    mask : ndarray of bool
        Invalid spectral samples, aligned with the flux array.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    scale : float
        Residual smoothing scale.

    Returns
    -------
    tuple
        Continuum trend in input flux-density units, smoothing scale and number of rejected
        samples.

    Raises
    ------
    ValueError
        Reported for ``Continuum wavelength, residual, mask and error must have equal 1D
        shapes``.
    """
    wave, residual, eflux = (np.asarray(array, dtype=float)
                             for array in (wave, residual, eflux))
    mask = np.asarray(mask, dtype=bool)
    if wave.ndim != 1 or any(array.shape != wave.shape
                            for array in (residual, eflux, mask)):
        raise ValueError('Continuum wavelength, residual, mask and error must have equal 1D shapes')
    usable = ~mask & np.isfinite(wave) & np.isfinite(residual) & np.isfinite(eflux) & (eflux > 0)
    rows = np.flatnonzero(usable)
    rows = rows[np.argsort(wave[rows], kind='stable')]
    initial_count = rows.size

    def fit():
        """Each iteration refits the continuum on the surviving samples and computes residuals for
        clipping.

        Returns
        -------
        tuple
            Fitted spline and residual differences at the selected samples.

        Raises
        ------
        ValueError
            Reported for ``Non-finite spline residual``.
        """
        x, y, error = wave[rows], residual[rows], eflux[rows]
        # Rescale before squaring to avoid overflowing inverse variances.
        weights = (error.min() / error)**2
        weights /= weights.mean()
        lam = (x.size / (x[-1] - x[0])) * scale**4
        spline = make_smoothing_spline(x, y, w=weights, lam=lam)
        delta = (y - spline(x)) / error
        if not np.all(np.isfinite(delta)):
            raise ValueError('Non-finite spline residual')
        return spline, delta

    try:
        if rows.size >= 200 and np.all(np.diff(wave[rows]) > 0):
            spline, delta = fit()
            for _ in range(CLIP_PASSES):
                keep = delta <= CLIP_SIGMA
                if keep.all():
                    break
                rows = rows[keep]
                if rows.size < 200:
                    break
                spline, delta = fit()
            if rows.size >= 200:
                trend = np.zeros_like(wave)
                finite = np.isfinite(wave)
                trend[finite] = spline(np.clip(wave[finite], wave[rows[0]], wave[rows[-1]]))
                if np.all(np.isfinite(trend)):
                    return trend, scale, initial_count - rows.size
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        # Degenerate or ill-conditioned spline inputs get no correction.
        pass
    return np.zeros_like(wave), np.nan, initial_count - rows.size
