"""Observed-frame masks for the opt-in multi-component stellar continuum.

The stellar fit uses wavelength windows around catalogue lines and peaks discovered in
the observed spectra.
"""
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
    """Subtract a broad median trend solely for peak discovery.

    The preliminary scan supplies velocity candidates to the continuum mask builder and can
    repeat on sign-reversed residuals.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    spectra : array-like
        Flux density for the supplied spectra on their wavelength grid.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    strong : array-like
        Rest wavelengths of the strong transitions in Å.
    prior : float
        Center of the velocity scan in km/s.
    half_range : float
        Search half-width in km/s.
    halpha_sn : float
        Minimum detection significance for Hα-only candidates.
    return_scores : bool
        Include the requested candidate diagnostics with the scan result. Defaults to
        ``False``.
    negate : bool
        Reverse the residual sign for the negative-control scan. Defaults to ``False``.
    windows : sequence
        Allowed velocity intervals in km/s. Defaults to ``None``.

    Returns
    -------
    tuple
        Continuum-subtracted signal and associated velocity scan results.
    """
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
    """Represent selected pixels as closed wavelength intervals.

    The stellar fitting interface represents contiguous pixel exclusions by their wavelength
    endpoints.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    selected : ndarray of bool
        Excluded pixels on the observed wavelength grid.

    Returns
    -------
    array-like
        Start and end wavelengths in Å for each contiguous masked run.
    """
    bounds = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    return np.column_stack((wave[bounds[::2]], wave[bounds[1::2]-1]))


def line_windows(wave, lsf, centers, *, nsigma, sigma_int):
    """Continuum and gas component fits exclude regions whose extent follows the local
    instrumental profile.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    centers : array-like
        Observed line centers in Å.
    nsigma : float
        Number of Gaussian standard deviations defining the limit.
    sigma_int : float
        Intrinsic velocity sigma in km/s added in quadrature to the LSF.

    Returns
    -------
    ndarray of bool
        Wavelength samples excluded from continuum fitting.
    """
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
    """The per-fiber mask builder combines catalogued transitions with additional detected peaks.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    signal : array-like
        Sampled flux density on the input wavelength grid, in the input spectral units.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    components : array-like
        Detected velocity components in km/s for each spectrum.
    peak_nsigma : float
        Significance threshold for unidentified peaks.
    nsigma : float
        Number of Gaussian standard deviations defining the limit.
    sigma_int : float
        Intrinsic velocity sigma in km/s added in quadrature to the LSF.

    Returns
    -------
    ndarray of bool
        Wavelength samples excluded from continuum fitting.
    """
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
    """Keep the legacy stellar windows and add the gas and observed peaks.

    The exposure driver prepares the stellar fit masks before processing integrated and
    individual spectra.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    spectra : array-like
        Flux density for the supplied spectra on their wavelength grid.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    strong : array-like
        Rest wavelengths of the strong transitions in Å.
    stellar_z : float
        Dimensionless redshift placing rest wavelengths on the observed grid.
    gas_z : float
        Dimensionless redshift placing rest wavelengths on the observed grid.
    settings : argparse.Namespace
        Component-search and continuum-mask controls.
    return_scan_metadata : bool
        Include the requested candidate diagnostics with the scan result. Defaults to
        ``False``.
    windows : sequence
        Allowed velocity intervals in km/s. Defaults to ``None``.

    Returns
    -------
    tuple
        Revised masks, reference masks and component velocities with optional candidate
        classifications and scores.
    """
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
    """The mask builder and exposure driver count exclusions lost during a mask revision.

    Parameters
    ----------
    reference : ndarray of bool
        Original or revised exclusion mask on the same wavelength grid.
    actual : ndarray of bool
        Original or revised exclusion mask on the same wavelength grid.

    Returns
    -------
    int
        Count of previously masked samples absent from the revised mask.

    Raises
    ------
    RuntimeError
        Reported for ``f'Multi-component continuum mask lost {lost} V0 exclusions'``.
    """
    lost = int(np.count_nonzero(reference & ~actual))
    if lost:
        raise RuntimeError(f'Multi-component continuum mask lost {lost} V0 exclusions')
    return lost


def catalogue_prior_mask(wave, lsf, rest, redshift):
    """Use the legacy catalogue-window width of three instrumental sigmas.

    The stellar fit protects catalogue transitions at the supplied redshift even without a
    detected peak.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    redshift : float
        Dimensionless redshift used to relate rest and observed wavelengths.

    Returns
    -------
    ndarray of bool
        Wavelength samples excluded from continuum fitting.
    """
    selected = np.zeros(wave.shape, dtype=bool)
    if not np.isfinite(redshift):
        return selected
    for center in np.asarray(rest, dtype=float) * (1 + redshift):
        width = np.interp(center, wave, lsf, left=np.nan, right=np.nan)
        if np.isfinite(width) and width > 0:
            selected |= np.abs(wave-center) <= 3*width
    return selected
