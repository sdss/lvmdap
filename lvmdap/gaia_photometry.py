"""Predict stellar flux density from DR4 BP/RP and the approved spectral shapes."""

from functools import lru_cache
import warnings
from pathlib import Path

from astropy.io import fits
import numpy as np

from lvmdap import gaia_stars as gs

# Official DR4 v3.5 electron-rate conversions, Table 5.1. Use the archive
# v3.4 zero points to recover the same electron rates from stored magnitudes.
ZERO = np.array([25.3313, 24.7747])
TO_DAP = np.array([3.08514e-21, 1.59466e-21]) * 1e18
HC_OVER_K_ANGSTROM = 1.438776877e8


@lru_cache(maxsize=1)
def passbands():
    data = np.loadtxt(Path(__file__).with_name('etc')/'gaia_dr4_bp_rp.dat')
    wave = data[:, 0] * 10
    response = np.where(data[:, 1:] == 99.99, 0., data[:, 1:]).T
    return wave, response


def scale_shape(observed, synthetic):
    if not (np.all(np.isfinite(observed) & (observed > 0))
            and np.all(np.isfinite(synthetic) & (synthetic > 0))):
        return np.nan
    # The geometric mean of the two flux ratios is the plain mean
    # of their magnitude offsets expressed as a multiplicative scale.
    return np.exp(np.mean(np.log(observed) - np.log(synthetic)))


def synthetic_bands(wave, spectrum, valid, response):
    weight = np.where(valid, response * wave * np.gradient(wave), 0.)
    total = weight.sum(axis=1)
    return np.divide(weight @ np.where(valid, spectrum, 0.), total,
                     out=np.full(total.shape, np.nan), where=total > 0)


def match_bp_rp(wave, spectrum, response, observed):
    """Solve both passband constraints for a linear spectral multiplier."""
    valid = np.isfinite(spectrum)
    # Center and scale lambda for conditioning. The multiplier is still a+b*lambda.
    x = (wave - 6500.) / 1000.
    moments = np.column_stack((synthetic_bands(wave, spectrum, valid, response),
                               synthetic_bands(wave, spectrum * x, valid, response)))
    return np.linalg.solve(moments, observed)


def load_rsp(filename):
    with fits.open(filename) as hdus:
        spectra = np.asarray(hdus[0].data, dtype=float)
        header = hdus[0].header
        wave = header['CRVAL1'] + header['CDELT1'] * (
            np.arange(spectra.shape[1]) + 1 - header.get('CRPIX1', 1))
        parameters = hdus['PARAMETERS'].data
        grid = np.column_stack((parameters['TEFF'], parameters['LOGG'])).astype(float)
    return wave, spectra, grid


def linear_extrapolate(wave, native, spectrum):
    result = np.interp(wave, native, spectrum)
    for left, end in ((True, 0), (False, -1)):
        outside = wave < native[end] if left else wave > native[end]
        if not np.any(outside):
            continue
        offset = native - native[end]
        edge = np.abs(offset) <= 200.
        # Fit the slope over the edge window, and join at the native endpoint.
        slope = np.polyfit(offset[edge], spectrum[edge], 1)[0]
        result[outside] = spectrum[end] + slope * (wave[outside] - native[end])
    return result


def nearest_templates(grid, temperature, gravity):
    target = np.array([np.log10(temperature), gravity])
    widths = np.ptp(grid, axis=0)
    delta = np.divide(grid - target, widths, out=np.zeros_like(grid), where=widths > 0)
    distance = np.linalg.norm(delta, axis=1)
    indices = np.argsort(distance, kind='stable')[:2]
    return indices, distance[indices]


def rsp_template_shape(library, temperature, gravity):
    native, spectra, grid = library
    indices, distance = nearest_templates(grid, temperature, gravity)
    exact = distance == 0
    weights = exact if np.any(exact) else 1. / distance
    shape = np.average(spectra[indices], axis=0, weights=weights)
    return native, shape, indices


def fit_rsp_spectrum(library, temperature, gravity, a0, observed):
    native, shape, _ = rsp_template_shape(library, temperature, gravity)
    wave, response = passbands()
    reddened = redden(wave, linear_extrapolate(wave, native, shape), a0)
    return native, shape, a0, match_bp_rp(wave, reddened, response, observed)


def evaluate_rsp(wave, model):
    native, spectrum, a0, (a, b) = model
    shape = linear_extrapolate(wave, native, spectrum)
    return redden(wave, shape, a0) * (a + b * (wave - 6500.) / 1000.)


@lru_cache(maxsize=1)
def extinction_curve():
    return np.loadtxt(Path(__file__).with_name('etc')/'gaia_dr4_g23_r31.dat').T


def redden(wave, spectrum, a0):
    extinction_wave, extinction = extinction_curve()
    return spectrum * 10**(-0.4 * a0 * np.interp(wave, extinction_wave, extinction))


def reddened_blackbody(wave, temperature, a0):
    with np.errstate(over='ignore'):
        shape = (6400 / wave)**5 / np.expm1(HC_OVER_K_ANGSTROM / (wave * temperature))
    return redden(wave, shape, a0)


def continuum_snr(continuum, error, valid):
    # Gaussian statistical approximation for the median from independent pixels.
    n = np.count_nonzero(valid)
    sigma = np.sqrt(np.pi / 2) * np.linalg.norm(error[valid]) / n if n else np.nan
    return continuum / sigma if np.isfinite(sigma) and sigma > 0 else np.nan


def mean_bands(wave, spectrum, valid):
    result = []
    for lo, hi in gs.BANDS:
        use = valid & (wave >= lo) & (wave <= hi)
        result.append(np.mean(spectrum[use]) if np.any(use) else np.nan)
    return np.asarray(result)


def mean_line_free(wave, spectra, bad):
    """Mean of the fitted (line-free) stellar spectra of the exposure."""
    values = np.where(bad | ~np.isfinite(spectra), np.nan, spectra)
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        shape = np.nanmean(values, axis=0)
    good = np.isfinite(shape)
    if good.sum() < 2:
        return None
    return np.interp(wave, wave[good], shape[good])


def predict_pairs(stars, wave, spectra, errors, bad, continuum, fi, si, *, library):
    """Return one prediction per star/fiber pair, before aperture weighting."""
    result = np.full((len(fi), len(gs.BANDS)), np.nan)
    methods = np.full(len(fi), 'missing_bp_rp', dtype='U24')
    if not len(fi):
        return result, methods

    wavelengths, response = passbands()
    response_on_lvm = np.array([np.interp(wave, wavelengths, band, left=0., right=0.)
                                for band in response])
    magnitudes = np.column_stack([gs.values(stars, f'phot_{band}_mean_mag')
                                 for band in ('bp', 'rp')])
    observed = 10**(0.4 * (ZERO - magnitudes)) * TO_DAP
    temperatures = gs.values(stars, 'teff_gspphot')
    extinction = gs.values(stars, 'azero_gspphot')
    gravity = gs.values(stars, 'logg_gspphot')
    known = np.isfinite(temperatures) & (temperatures > 0) & np.isfinite(gravity) & np.isfinite(extinction)
    # Owner rule (2026-12-11): stars without Gaia Teff and log g take the field means of
    # Teff, log g and A0; if no star has them, the mean line-free spectrum of the exposure.
    field = ((np.mean(temperatures[known]), np.mean(gravity[known]), np.mean(extinction[known]))
             if np.any(known) else None)
    rsp, average = {}, {}
    for pair, (fiber, star) in enumerate(zip(fi, si)):
        if not np.all(np.isfinite(observed[star]) & (observed[star] > 0)):
            continue
        temperature = temperatures[star]
        if np.isfinite(temperature) and temperature > 0 and np.isfinite(gravity[star]):
            if not np.isfinite(extinction[star]):
                methods[pair] = 'missing_a0'
                continue
            if star not in rsp:
                fitted = fit_rsp_spectrum(library, temperature, gravity[star],
                                          extinction[star], observed[star])
                shape = evaluate_rsp(wave, fitted)
                rsp[star] = mean_bands(wave, shape, np.isfinite(shape))
            result[pair] = rsp[star]
            methods[pair] = 'RSP template'
        elif field is not None:
            if star not in rsp:
                fitted = fit_rsp_spectrum(library, *field, observed[star])
                shape = evaluate_rsp(wave, fitted)
                rsp[star] = mean_bands(wave, shape, np.isfinite(shape))
            result[pair] = rsp[star]
            methods[pair] = 'RSP field mean'
        else:
            if spectra is None:
                methods[pair] = 'no_fiber_stellar_model'
                continue
            if 'shape' not in average:
                average['shape'] = mean_line_free(wave, spectra, bad)
            if average['shape'] is None:
                methods[pair] = 'no_line_free_spectrum'
                continue
            if star not in rsp:
                shape = average['shape']
                gaia_wave, response = passbands()
                extended = linear_extrapolate(gaia_wave, wave, shape)
                a, b = match_bp_rp(gaia_wave, extended, response, observed[star])
                model = shape * (a + b * (wave - 6500.) / 1000.)
                rsp[star] = mean_bands(wave, model, np.isfinite(model))
            result[pair] = rsp[star]
            methods[pair] = 'mean line-free spectrum'
        if not np.isfinite(result[pair, 2]):
            methods[pair] = 'invalid_synthetic_bp_rp'
    return result, methods
