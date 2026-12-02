"""Inverse-variance smoothing of the residual stellar continuum."""

import numpy as np
from scipy.interpolate import make_smoothing_spline


CLIP_SIGMA = 3.
CLIP_PASSES = 3
DEFAULT_SCALE = 25.


def uses_weighted_spline(args):
    return getattr(args, 'smooth_method', 'wspline') == 'wspline'


def scale_from_args(args):
    """Use 25 Å by default and honor explicit wspline configurations."""
    if not hasattr(args, 'smooth_method'):
        return DEFAULT_SCALE
    scale = float(getattr(args, 'n_medium', DEFAULT_SCALE))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('n_medium must be finite and positive for smooth_method: wspline')
    return scale


def metadata(args):
    if not uses_weighted_spline(args):
        return {}
    return {'res_smooth_scale': scale_from_args(args),
            'res_smooth_clip': CLIP_SIGMA, 'res_smooth_niter': CLIP_PASSES}


def weighted_spline(wave, residual, mask, eflux, scale):
    """Return the correction, fixed scale in Å, and clipped pixel count."""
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
