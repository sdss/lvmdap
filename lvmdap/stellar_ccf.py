"""Tonry–Davis stellar kinematics with a template-specific width calibration."""

import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import correlate
from scipy.signal.windows import tukey

C_KMS = 299792.458
CONTINUUM_ORDER = 2
NOISY_MOCKS = 50


def _invalid(reason):
    return dict(z=np.nan, e_z=np.nan, disp=np.nan, e_disp=np.nan, r=np.nan,
                valid=False, reason=reason, v_bias=np.nan, calib_resid=np.nan, n_mc_valid=0)


def _mean_subtract(spectrum, coordinate, good):
    prepared = np.zeros_like(spectrum)
    prepared[good] = spectrum[good] - np.mean(spectrum[good])
    return prepared


def _flatten(spectrum, coordinate, good):
    coefficients = np.polynomial.polynomial.polyfit(
        coordinate[good], spectrum[good], CONTINUUM_ORDER)
    continuum = np.polynomial.polynomial.polyval(coordinate[good], coefficients)
    if np.any(~np.isfinite(continuum) | (continuum <= 0)):
        return None
    flattened = np.zeros_like(spectrum)
    flattened[good] = spectrum[good] / continuum - 1
    return flattened


def _correlation(data, template, window, extent):
    middle = len(template) - 1
    selected = slice(middle - extent, middle + extent + 1)
    numerator = correlate(data * window, template * window, method='fft')[selected]
    power_data = correlate(data**2 * window, window, method='fft')[selected]
    power_template = correlate(window, template**2 * window, method='fft')[selected]
    overlap = (power_data > 0) & (power_template > 0)
    norm = np.sqrt(np.maximum(power_data, 0)) * np.sqrt(np.maximum(power_template, 0))
    return np.divide(numerator, norm, out=np.zeros_like(numerator), where=overlap)


def _gaussian(lag, height, center, width, baseline):
    return height * np.exp(-0.5 * ((lag - center) / width)**2) + baseline


def _gaussian_jac(lag, height, center, width, baseline):
    offset = (lag - center) / width
    unit = np.exp(-0.5 * offset**2)
    scaled = height * unit * offset / width
    return np.column_stack((unit, scaled, scaled * offset, np.ones_like(lag)))


def _peak(lags, ccf, index, *, min_points):
    level = ccf[index] / 2
    if level <= 0:
        return None
    below = np.flatnonzero(ccf[:index] <= level)
    first = below[-1] + 1 if below.size else 0
    below = np.flatnonzero(ccf[index + 1:] <= level)
    stop = index + 1 + below[0] if below.size else len(ccf)
    if stop - first < min_points or first == 0 or stop == len(ccf):
        return None

    wave = lags[first:stop]
    values = ccf[first:stop]
    initial = (ccf[index], lags[index], (wave[-1] - wave[0]) / 2.355, 0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            parameters, _ = curve_fit(_gaussian, wave, values, p0=initial,
                                        jac=_gaussian_jac, maxfev=100)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return None
    height, center, width, _ = parameters
    if not (np.all(np.isfinite(parameters)) and height > 0 and width > 0
            and lags[index - 1] < center < lags[index + 1]):
        return None
    return height, center, width


def measure_stellar_ccf(wl, flux, eflux, mask, template_flux, z_guess, sigma_grid_kms,
                        v_halfrange_kms, *, window=None, seed=0, divide_continuum=True):
    """Measure redshift and intrinsic dispersion from a sampled stellar spectrum.

    The template must already include the instrumental LSF, at z_guess and
    zero intrinsic dispersion. If supplied, window is the rest-frame nonlinear
    wavelength interval. The observed interval is padded by the velocity search
    range. Linear rebinning uses a constant log-wavelength step equal to one
    native pixel at the centre, excludes both sides of any masked interpolation
    bracket, and propagates the interpolation variance. The unweighted CCF uses
    the same zeroed mask and per-end 5% cosine taper on each spectrum. Lag
    normalization uses the overlap of their windows. The width and velocity
    calibrations use shifted, broadened, noiseless template mocks sampled on
    the native wavelength array. Fifty mock spectra with native-pixel noise
    replay both calibrations to estimate the sampling errors.
    With divide_continuum=False the data, template and mocks are only
    mean-subtracted (no division by a fitted continuum).
    Once the observed CCF is computed, the result also carries ``ccf_curve``:
    the CCF against absolute velocity (km/s) and the search interval.
    """
    wavelength, data, error, template = (
        np.asarray(values, dtype=float) for values in (wl, flux, eflux, template_flux))
    excluded = np.asarray(mask, dtype=bool)
    sigma_grid = np.asarray(sigma_grid_kms, dtype=float)
    if (wavelength.ndim != 1 or wavelength.size < 2 or
            any(a.shape != wavelength.shape for a in (data, error, template, excluded)) or
            not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0) or
            not np.all(np.diff(wavelength) > 0) or not np.isfinite(z_guess) or z_guess <= -1 or
            not np.isfinite(v_halfrange_kms) or v_halfrange_kms <= 0 or
            sigma_grid.ndim != 1 or sigma_grid.size < 2 or not np.all(np.isfinite(sigma_grid)) or
            sigma_grid[0] != 0 or not np.all(np.diff(sigma_grid) > 0)):
        return _invalid('invalid wavelength, velocity bounds or dispersion grid')

    low, high = (wavelength[0], wavelength[-1]) if window is None else (
        np.asarray(window, dtype=float) * (1 + z_guess))
    if not (0 < low < high < np.inf):
        return _invalid('invalid wavelength window')
    logwave = np.log(wavelength)
    center_wave = (low + high) / 2
    center_pixel = np.clip(np.searchsorted(wavelength, center_wave), 1, len(wavelength) - 1)
    step = (wavelength[center_pixel] - wavelength[center_pixel - 1]) / center_wave
    pixel_velocity = step * C_KMS
    padded = v_halfrange_kms / C_KMS if window is not None else 0
    start = max(logwave[0], np.log(low) - padded)
    end = min(logwave[-1], np.log(high) + padded)
    grid = start + step * np.arange(max(0, int(np.floor((end - start) / step)) + 1))
    if len(grid) < 50:
        return _invalid('fewer than 50 unmasked pixels')

    right = np.clip(np.searchsorted(logwave, grid), 1, len(logwave) - 1)
    left = right - 1
    fraction = (grid - logwave[left]) / (logwave[right] - logwave[left])
    valid = ~excluded & np.isfinite(data) & np.isfinite(error) & (error > 0) & np.isfinite(template)
    rebinned_error = np.hypot((1 - fraction) * error[left], fraction * error[right])
    good = valid[left] & valid[right] & np.isfinite(rebinned_error) & (rebinned_error > 0)
    if np.count_nonzero(good) < 50:
        return _invalid('fewer than 50 unmasked pixels')

    coordinate = np.linspace(-1., 1., len(grid))
    window_weights = tukey(len(grid), alpha=0.1) * good
    prepare = _flatten if divide_continuum else _mean_subtract
    prepared_template = prepare(np.interp(grid, logwave, template), coordinate, good)
    if prepared_template is None:
        return _invalid('invalid template continuum')

    search = min(int(v_halfrange_kms / pixel_velocity), len(grid) - 1)
    if search < 1:
        return _invalid('lag range is narrower than one pixel')
    # Search within the velocity prior. Extra lags supply both flanks of a broad peak.
    extent = min(search + int(np.ceil(5 * sigma_grid[-1] / pixel_velocity)) + 1, len(grid) - 1)
    lags = np.arange(-extent, extent + 1, dtype=float)
    lower, upper = extent - search, extent + search

    # All input spectra, including the mocks, use the same native samples,
    # interpolation brackets, continuum fit, taper, and CCF peak search.
    native = slice(left[0], right[-1] + 1)
    native_logwave = logwave[native]
    left = left - native.start
    right = right - native.start

    def fit_ccf(spectrum):
        rebinned = (1 - fraction) * spectrum[left] + fraction * spectrum[right]
        prepared = prepare(rebinned, coordinate, good)
        if prepared is None:
            return None, None, 'invalid stellar continuum'
        ccf = _correlation(prepared, prepared_template, window_weights, extent)
        index = lower + np.argmax(ccf[lower:upper + 1])
        if index in (lower, upper):
            return None, ccf, 'peak touches the lag-range edge'
        peak = _peak(lags, ccf, index, min_points=5)
        return peak, ccf, '' if peak is not None else 'Gaussian peak fit failed'

    peak, ccf, reason = fit_ccf(data[native])
    # Observed CCF against absolute velocity, kept for the diagnostic plot.
    curve = dict(z_guess=z_guess, search_kms=(
        C_KMS * (z_guess + (1 + z_guess) * np.expm1(-search * step)),
        C_KMS * (z_guess + (1 + z_guess) * np.expm1(search * step))))
    if ccf is not None:
        curve.update(velocity=C_KMS * (z_guess + (1 + z_guess) * np.expm1(lags * step)), ccf=ccf)
    if peak is None:
        return dict(_invalid(reason), ccf_curve=curve)

    # Synthesise at a finer sampling before sampling the mocks on the original
    # grid. Cubic reconstruction avoids the extra broadening induced by linear
    # interpolation of the native template during synthesis. This represents
    # widths below one native pixel without smoothing
    # the observed data. Pad for both the velocity shift and Gaussian support.
    mock_step = step / 4
    padding = (v_halfrange_kms + 5 * sigma_grid[-1]) / C_KMS
    mock_low = native_logwave[0] - padding
    mock_high = native_logwave[-1] + padding
    mock_grid = mock_low + mock_step * np.arange(int(np.ceil((mock_high - mock_low) / mock_step)) + 1)
    finite_template = np.isfinite(template)
    template_logwave = logwave[finite_template]
    reconstruct = CubicSpline(template_logwave, template[finite_template], extrapolate=False)
    mock_template = reconstruct(np.clip(mock_grid, template_logwave[0], template_logwave[-1]))

    def broaden(dispersion):
        if dispersion == 0:
            return mock_template
        return gaussian_filter1d(mock_template, dispersion / (C_KMS * mock_step))

    broadened_grid = [broaden(dispersion) for dispersion in sigma_grid]

    def native_mock(broadened_template, shift):
        return np.interp(native_logwave - shift * step, mock_grid, broadened_template)

    def calibrate(peak):
        _, shift, width = peak
        widths, dispersions, biases = [], [], []
        for dispersion, broad in zip(sigma_grid, broadened_grid):
            mock_peak, _, _ = fit_ccf(native_mock(broad, shift))
            if mock_peak is not None and (not widths or mock_peak[2] > widths[-1]):
                widths.append(mock_peak[2])
                dispersions.append(dispersion)
                biases.append(mock_peak[1] - shift)
        if len(widths) < 2 or dispersions[0] != 0:
            return None, 'Gaussian calibration peak fit failed'
        if not widths[0] <= width <= widths[-1]:
            return None, 'peak width is outside the dispersion calibration range'
        dispersion = np.interp(width, widths, dispersions)
        bias = np.interp(width, widths, biases)
        return (shift - bias, dispersion, bias, widths, dispersions), ''

    calibrated, reason = calibrate(peak)
    if calibrated is None:
        return _invalid(reason)
    shift, dispersion, bias, widths, dispersions = calibrated
    height, raw_shift, _ = peak
    noise_free = broaden(dispersion)
    check, _, _ = fit_ccf(native_mock(noise_free, raw_shift))
    calib_resid = np.nan
    if check is not None and widths[0] <= check[2] <= widths[-1]:
        calib_resid = np.interp(check[2], widths, dispersions) - dispersion

    noisy_base = native_mock(noise_free, shift)
    noise_error = np.where(valid[native], error[native], 0.)
    rng = np.random.default_rng(seed)
    noisy_kinematics = []
    for _ in range(NOISY_MOCKS):
        noisy_peak, _, _ = fit_ccf(noisy_base + rng.normal(0., noise_error))
        if noisy_peak is None:
            continue
        noisy_calibrated, _ = calibrate(noisy_peak)
        if noisy_calibrated is not None:
            noisy_shift, noisy_sigma = noisy_calibrated[:2]
            noisy_kinematics.append(((1 + z_guess) * np.expm1(noisy_shift * step), noisy_sigma))

    n_mc_valid = len(noisy_kinematics)
    e_z = e_disp = np.nan
    if n_mc_valid >= NOISY_MOCKS / 2:
        e_z, e_disp = np.std(noisy_kinematics, axis=0, ddof=1)

    offsets = np.arange(1, int(extent - abs(raw_shift)) + 1)
    antisymmetric = (np.interp(raw_shift + offsets, lags, ccf) -
                     np.interp(raw_shift - offsets, lags, ccf)) / 2
    noise = np.sqrt(np.mean(antisymmetric**2))
    r = height / (np.sqrt(2) * noise) if noise > 0 else np.inf
    redshift = z_guess + (1 + z_guess) * np.expm1(shift * step)
    return dict(z=redshift, e_z=e_z, disp=dispersion, e_disp=e_disp, r=r, valid=True,
                reason='', v_bias=bias * pixel_velocity, calib_resid=calib_resid,
                n_mc_valid=n_mc_valid, ccf_curve=curve)
