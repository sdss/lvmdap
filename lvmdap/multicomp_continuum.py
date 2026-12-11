"""Observed-frame masks for the opt-in multi-component stellar continuum."""
import numpy as np
from scipy.ndimage import median_filter

from lvmdap.component_scan import C_KMS, scan_components
from lvmdap.pek_tools import print_progress_bar

MASK_DEFAULTS = {
    'multicomp_scan_half_range_kms': 400.,
    'multicomp_scan_sn_cut': 5.,
    'multicomp_peak_nsigma': 3.,
    'multicomp_mask_nsigma': 3.,
    'multicomp_sigma_int_kms': 30.,
}


def scan_before_continuum(wave, spectra, errors, bad, lsf, strong, prior, *,
                          half_range, halpha_sn, return_scores=False, negate=False, windows=None):
    """Subtract a broad median trend solely for peak discovery."""
    window = 2 * int(np.ceil(100 / np.median(np.diff(wave)) / 2)) + 1
    signal = np.full_like(spectra, np.nan, dtype=float)
    for i, spectrum in enumerate(spectra):
        if negate:
            spectrum = -spectrum
        valid = np.isfinite(spectrum) & ~bad[i]
        if valid.sum() < 2:
            continue
        finite = np.interp(wave, wave[valid], spectrum[valid])
        signal[i, valid] = spectrum[valid] - median_filter(finite, size=window)[valid]
    baseline = np.zeros((1, len(wave)))
    result = scan_components(
        wave, signal, errors, bad, lsf, strong, prior, baseline, half_range=half_range, halpha_sn=halpha_sn,
        return_halpha_only=True, return_scores=return_scores, windows=windows)
    return (signal, *result)


def intervals(wave, selected):
    """Represent selected pixels as closed wavelength intervals."""
    bounds = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    return np.column_stack((wave[bounds[::2]], wave[bounds[1::2]-1]))


def line_windows(wave, lsf, centers, *, nsigma, sigma_int):
    mask = np.zeros(wave.shape, dtype=bool)
    for center in np.asarray(centers).ravel():
        inst = np.interp(center, wave, lsf, left=np.nan, right=np.nan)
        if np.isfinite(inst) and inst > 0:
            width = np.hypot(inst, center * sigma_int / C_KMS)
            low = np.searchsorted(wave, center-nsigma*width, side="left")
            high = np.searchsorted(wave, center+nsigma*width, side="right")
            mask[low:high] = True
    return mask


def continuum_mask(wave, signal, error, bad, lsf, rest, components, *,
                   peak_nsigma, nsigma, sigma_int):
    velocities = np.asarray(components)
    centers = (np.asarray(rest)[:, None] * (1 + velocities[np.isfinite(velocities)]/C_KMS))
    known = line_windows(wave, lsf, centers, nsigma=nsigma, sigma_int=sigma_int)
    high = (~bad & np.isfinite(signal) & np.isfinite(error) &
            (error > 0) & (signal >= peak_nsigma*error))
    bounds = np.flatnonzero(np.diff(np.r_[False, high, False]))
    unidentified = []
    for a, b in zip(bounds[::2], bounds[1::2]):
        if b-a < 2:
            continue
        peak = a + np.argmax(signal[a:b])
        width = np.hypot(lsf[peak], wave[peak]*sigma_int/C_KMS)
        if not known[peak] and wave[b-1]-wave[a] <= 6*width:
            unidentified.append(wave[peak])
    return known | line_windows(wave, lsf, unidentified, nsigma=nsigma, sigma_int=sigma_int)


def make_masks(wave, spectra, errors, bad, lsf, rest, strong, stellar_z, gas_z, settings, *, return_scan_metadata=False, windows=None):
    """Keep the legacy stellar windows and add the gas and observed peaks."""
    prior = stellar_z if gas_z is None else gas_z
    signal, multi, only, *scores = scan_before_continuum(
        wave, spectra, errors, bad, lsf, strong, prior*C_KMS,
        half_range=settings['multicomp_scan_half_range_kms'],
        halpha_sn=settings['multicomp_scan_sn_cut'], return_scores=return_scan_metadata,
        windows=windows)
    nsigma = settings['multicomp_mask_nsigma']
    sigma_int = settings['multicomp_sigma_int_kms']
    masks = np.zeros_like(bad, dtype=bool)
    reference = masks.copy()
    components = np.full_like(multi, np.nan)
    kinds = np.zeros(multi.shape, dtype=bool)
    ranks = np.full_like(multi, np.nan)
    for i, instrument in enumerate(lsf):
        candidates = np.r_[multi[i], only[i]]
        selected = np.flatnonzero(np.isfinite(candidates))[:3]
        values = candidates[selected]
        if return_scan_metadata:
            kinds[i, :len(values)] = selected >= multi.shape[1]
            ranks[i, :len(values)] = np.r_[scores[0][i], scores[1][i]**2][selected]
        components[i, :len(values)] = values
        reference[i] = catalogue_prior_mask(wave, instrument, rest, stellar_z)
        mask = reference[i] | continuum_mask(
            wave, signal[i], errors[i], bad[i], instrument, rest, values,
            peak_nsigma=settings['multicomp_peak_nsigma'], nsigma=nsigma, sigma_int=sigma_int)
        if gas_z is not None and gas_z != stellar_z:
            mask |= line_windows(wave, instrument, np.asarray(rest)*(1+gas_z),
                                 nsigma=nsigma, sigma_int=sigma_int)
        masks[i] = mask
        print_progress_bar(i, len(lsf), label='Multi-component continuum masks')
    assert_mask_superset(reference, masks)
    result = masks, reference, components
    return (*result, kinds, ranks) if return_scan_metadata else result


def assert_mask_superset(reference, actual):
    lost = int(np.count_nonzero(reference & ~actual))
    if lost:
        raise RuntimeError(f'Multi-component continuum mask lost {lost} V0 exclusions')
    return lost


def catalogue_prior_mask(wave, lsf, rest, redshift):
    """Use the legacy catalogue-window width of three instrumental sigmas."""
    selected = np.zeros(wave.shape, dtype=bool)
    if not np.isfinite(redshift):
        return selected
    for center in np.asarray(rest, dtype=float) * (1 + redshift):
        width = np.interp(center, wave, lsf, left=np.nan, right=np.nan)
        if np.isfinite(width) and width > 0:
            selected |= np.abs(wave-center) <= 3*width
    return selected
