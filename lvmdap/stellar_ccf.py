"""Per-spectrum stellar CCF guesses for the nonlinear FIT3D search."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate
from scipy.signal.windows import tukey

from lvmdap.dap_tools import median_fit_spectrum

C_KMS = 299792.458
NOISY_MOCKS = 50
_SIGMA_GRID_KMS = np.arange(0., 401., 20.)
CCF_COLUMNS = ('ccf_vel', 'e_ccf_vel', 'ccf_disp', 'e_ccf_disp', 'ccf_peak', 'ccf_valid')
_LSF_NODES, _LSF_WEIGHTS = np.polynomial.hermite.hermgauss(12)
_LSF_WEIGHTS /= np.sqrt(np.pi)


def _correlation(data, template, window, extent):
    middle = len(template) - 1
    selected = slice(middle - extent, middle + extent + 1)
    numerator = correlate(data * window, template * window, method='fft')[selected]
    power_data = correlate(data**2 * window, window, method='fft')[selected]
    power_template = correlate(window, template**2 * window, method='fft')[selected]
    overlap = (power_data > 0) & (power_template > 0)
    norm = np.sqrt(np.maximum(power_data, 0)) * np.sqrt(np.maximum(power_template, 0))
    return np.divide(numerator, norm, out=np.zeros_like(numerator), where=overlap)


def _main_lobe(velocity, ccf):
    peak_index = np.argmax(ccf)
    peak = ccf[peak_index]
    if peak <= 0:
        return np.nan, np.nan, peak
    left = np.flatnonzero(ccf[:peak_index] <= 0)
    right = np.flatnonzero(ccf[peak_index + 1:] <= 0)
    start = left[-1] + 1 if left.size else 0
    stop = peak_index + 1 + right[0] if right.size else ccf.size
    if stop - start < 3:
        return np.nan, np.nan, peak
    velocities = velocity[start:stop]
    weights = ccf[start:stop]
    centre = np.average(velocities, weights=weights)
    width = np.sqrt(np.average((velocities - centre)**2, weights=weights))
    return centre, width, peak


def measure_stellar_ccf(wave, flux, error, lsf, excluded, template, z_centre,
                        redshift_bounds, window, continuum_width, *, seed, half_range_kms=500.):
    """Measure a CCF velocity and dispersion guess in km/s before FIT3D.

    The CCF is searched within +-``half_range_kms`` of ``z_centre`` (the run passes 3.5 times the
    YAML ``velocity_tolerance``). The search is not clipped to ``redshift_bounds``: a velocity
    outside them does not pass the validation.
    """
    result = dict.fromkeys(CCF_COLUMNS, np.nan)
    result['unresolved_sigma_limit'] = np.nan
    half_range_kms = float(half_range_kms)
    if (template is None or wave.size < 2 or not half_range_kms > 0 or np.all(excluded)
            or not np.isfinite(z_centre) or z_centre <= -1):
        return result
    template_wave, template_flux = template
    low, high = np.asarray(window, dtype=float) * (1 + z_centre)
    low, high = max(low, wave[0]), min(high, wave[-1])
    if not 0 < low < high:
        return result

    pixel_velocity = 5.0
    step = pixel_velocity / C_KMS
    log_wave = np.log(wave)
    log_grid = np.arange(np.log(low), np.log(high), step)
    grid = np.exp(log_grid)
    extent = min(int(np.ceil(half_range_kms / pixel_velocity / (1 + z_centre))), grid.size - 1)
    if extent < 1:
        return result
    velocity = C_KMS * (z_centre + (1 + z_centre) * np.expm1(
        np.arange(-extent, extent + 1) * step))
    v_low, v_high = C_KMS * np.asarray(redshift_bounds, dtype=float)
    search = np.abs(velocity - C_KMS * z_centre) <= half_range_kms
    if np.count_nonzero(search) < 3:
        return result

    right = np.clip(np.searchsorted(log_wave, log_grid), 1, wave.size - 1)
    start, stop = right[0] - 1, right[-1] + 1
    native = slice(start, stop)
    right = right - start
    left = right - 1
    coordinates = log_wave[native]
    fraction = (log_grid - coordinates[left]) / (coordinates[right] - coordinates[left])

    def rebin(values):
        return (1 - fraction) * values[left] + fraction * values[right]

    # Evaluate the integrated RSP mixture in the observed frame with the bin's
    # wavelength-dependent instrumental LSF and zero intrinsic broadening.
    valid_lsf = np.isfinite(lsf[native]) & (lsf[native] > 0)
    if not valid_lsf.any():
        return result
    instrumental_sigma = np.where(valid_lsf, lsf[native], np.median(lsf[native][valid_lsf]))
    sample = wave[native, None] + np.sqrt(2) * instrumental_sigma[:, None] * _LSF_NODES
    model = np.interp(sample / (1 + z_centre), template_wave, template_flux)
    native_template = model @ _LSF_WEIGHTS
    log_template = rebin(native_template)
    in_template = ((sample[:, 0] / (1 + z_centre) >= template_wave[0])
                   & (sample[:, -1] / (1 + z_centre) <= template_wave[-1]))
    valid = (valid_lsf & in_template & ~excluded[native] & np.isfinite(flux[native])
             & np.isfinite(error[native]) & (error[native] > 0) & np.isfinite(native_template))
    good = valid[left] & valid[right]
    if np.count_nonzero(good) < 3:
        return result
    weights = tukey(grid.size, alpha=0.1) * good

    def prepare(values):
        try:
            continuum = median_fit_spectrum(grid, np.where(good, values, np.nan),
                                            continuum_width, method='spline')
            usable = good & np.isfinite(values) & np.isfinite(continuum) & (continuum > 0)
            return np.divide(values, continuum, out=np.ones_like(values), where=usable) - 1
        except Exception:
            return None

    prepared_template = prepare(log_template)
    if prepared_template is None or not np.any(prepared_template):
        return result

    def moments(values, keep=None):
        prepared = prepare(values)
        if prepared is None or not np.any(prepared):
            return np.nan, np.nan, np.nan
        curve = _correlation(prepared, prepared_template, weights, extent)
        if keep is not None:
            keep['ccf'] = curve[search]
        return _main_lobe(velocity[search], curve[search])

    observed = flux[native]
    # Diagnostic curve for the CCF plot (not an output column).
    curve_info = dict(velocity=velocity[search], z_centre=z_centre,
                      search_kms=(float(velocity[search][0]), float(velocity[search][-1])))
    centre, width, peak = moments(rebin(observed), keep=curve_info)
    curve_info.update(centre=centre, width=width)
    result['_curve'] = curve_info
    result['ccf_peak'] = peak
    if not np.isfinite(peak):
        return result
    result['ccf_valid'] = 0
    if peak < 0.2 or not v_low <= centre <= v_high:
        return result

    calibration_width, calibration_sigma, calibration_bias = [], [], []
    for intrinsic_sigma in _SIGMA_GRID_KMS:
        broadened = (gaussian_filter1d(log_template, intrinsic_sigma / pixel_velocity, mode='nearest')
                     if intrinsic_sigma else log_template)
        mock_centre, mock_width, _ = moments(broadened)
        if (not (np.isfinite(mock_centre) and np.isfinite(mock_width)) or
                (calibration_width and mock_width <= calibration_width[-1])):
            break
        calibration_width.append(mock_width)
        calibration_sigma.append(intrinsic_sigma)
        calibration_bias.append(mock_centre - C_KMS * z_centre)
    curve_info.update(calibration_sigma=list(calibration_sigma),
                      calibration_width=list(calibration_width))
    if not calibration_width:
        return dict.fromkeys(result, np.nan)

    def calibrated(centre, width, peak):
        if not peak >= 0.2 or not v_low <= centre <= v_high:
            return np.nan, np.nan
        dispersion = np.nan
        unresolved = bool(calibration_width and width < calibration_width[0])
        if unresolved:
            dispersion = 0.0
            centre -= calibration_bias[0]
        elif len(calibration_width) > 1 and width <= calibration_width[-1]:
            dispersion = np.interp(width, calibration_width, calibration_sigma)
            centre -= np.interp(width, calibration_width, calibration_bias)
        if not v_low <= centre <= v_high:
            return np.nan, np.nan
        return centre, dispersion

    measured_velocity, measured_dispersion = calibrated(centre, width, peak)
    if not np.isfinite(measured_velocity):
        return result
    if calibration_width and width < calibration_width[0]:
        result['unresolved_sigma_limit'] = _SIGMA_GRID_KMS[1]
    valid_dispersion = np.isfinite(measured_dispersion)
    result.update(ccf_vel=measured_velocity, ccf_disp=measured_dispersion,
                  ccf_valid=3 if valid_dispersion else 1)
    random = np.random.default_rng(seed)
    noise_error = np.where(valid, error[native], 0.)
    draws = []
    for _ in range(NOISY_MOCKS):
        try:
            draws.append(calibrated(*moments(rebin(observed + random.normal(0., noise_error)))))
        except Exception:
            continue
    if not draws or not np.any(np.isfinite(np.asarray(draws)[:, 0])):
        return dict.fromkeys(result, np.nan)
    for column, samples in zip(('e_ccf_vel', 'e_ccf_disp'), np.asarray(draws).T):
        finite = samples[np.isfinite(samples)]
        if finite.size >= 2:
            result[column] = np.std(finite, ddof=1)
    if not np.isfinite(measured_dispersion):
        result['e_ccf_disp'] = np.nan
    return result
