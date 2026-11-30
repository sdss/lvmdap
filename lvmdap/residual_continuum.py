"""Inverse-variance smoothing of the residual stellar continuum."""

import numpy as np
from scipy.interpolate import make_smoothing_spline


DEFAULTS = {
    'res_smooth_method': 'wspline',
    'res_smooth_scales': (10., 25., 60., 150.),
    'res_smooth_clip': 3.,
    'res_smooth_niter': 3,
    'res_smooth_dw': 11.,
}


def configure(args):
    """Resolve and validate the continuum settings before writing INFO."""
    for key, default in DEFAULTS.items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if args.res_smooth_method not in ('wspline', 'binned_spline'):
        raise ValueError('res_smooth_method must be wspline or binned_spline')
    args.res_smooth_scales = sorted(set(map(float, args.res_smooth_scales)))
    args.res_smooth_clip = float(args.res_smooth_clip)
    args.res_smooth_dw = float(args.res_smooth_dw)
    if int(args.res_smooth_niter) != args.res_smooth_niter or args.res_smooth_niter < 0:
        raise ValueError('res_smooth_niter must be a nonnegative integer')
    args.res_smooth_niter = int(args.res_smooth_niter)
    values = [*args.res_smooth_scales, args.res_smooth_clip, args.res_smooth_dw]
    if (not args.res_smooth_scales or not np.all(np.isfinite(values))
            or np.any(np.asarray(values) <= 0)):
        raise ValueError('Continuum scales, clipping threshold and bin width must be finite and positive')


def write_header(header, args):
    for key in DEFAULTS:
        value = getattr(args, key)
        header['HIERARCH ' + key.upper()] = str(value) if isinstance(value, list) else value


def weighted_spline(wave, residual, mask, eflux, scales, clip, niter):
    """Return the correction, selected scale in Å, and clipped pixel count."""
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

    def fit(scale):
        x, y, error = wave[rows], residual[rows], eflux[rows]
        # Rescale before squaring to avoid overflowing inverse variances.
        weights = (error.min() / error)**2
        weights /= weights.mean()
        lam = (x.size / (x[-1] - x[0])) * scale**4
        spline = make_smoothing_spline(x, y, w=weights, lam=lam)
        delta = (y - spline(x)) / error
        chi2 = np.dot(delta, delta)
        if not np.isfinite(chi2):
            raise ValueError('Non-finite spline residual')
        return spline, delta, chi2

    try:
        if rows.size >= 200 and np.all(np.diff(wave[rows]) > 0):
            for _ in range(niter):
                _, delta, _ = fit(25.)
                keep = delta <= clip
                if keep.all():
                    break
                rows = rows[keep]
                if rows.size < 200:
                    break
            if rows.size >= 200:
                reference, _, chi2 = fit(scales[0])
                limit = chi2 * (1 + 3 * np.sqrt(2 / rows.size))
                spline, scale = reference, scales[0]
                for candidate in reversed(scales[1:]):
                    trial, _, score = fit(candidate)
                    if score <= limit:
                        spline, scale = trial, candidate
                        break
                trend = np.zeros_like(wave)
                finite = np.isfinite(wave)
                trend[finite] = spline(np.clip(wave[finite], wave[rows[0]], wave[rows[-1]]))
                if np.all(np.isfinite(trend)):
                    return trend, scale, initial_count - rows.size
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        # Degenerate or ill-conditioned spline inputs get no correction.
        pass
    return np.zeros_like(wave), np.nan, initial_count - rows.size
