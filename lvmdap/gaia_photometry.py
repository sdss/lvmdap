"""Predict stellar flux density from DR4 BP/RP and the approved spectral shapes."""

from functools import lru_cache
from pathlib import Path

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


@lru_cache(maxsize=1)
def extinction_curve():
    return np.loadtxt(Path(__file__).with_name('etc')/'gaia_dr4_g23_r31.dat').T


def reddened_blackbody(wave, temperature, a0):
    extinction_wave, extinction = extinction_curve()
    with np.errstate(over='ignore'):
        shape = (6400 / wave)**5 / np.expm1(HC_OVER_K_ANGSTROM / (wave * temperature))
    return shape * 10**(-0.4 * a0 * np.interp(wave, extinction_wave, extinction))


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


def predict_pairs(stars, wave, spectra, errors, bad, continuum, fi, si):
    """Return one prediction per star/fiber pair, before aperture weighting."""
    result = np.full((len(fi), len(gs.BANDS)), np.nan)
    methods = np.full(len(fi), 'missing_bp_rp', dtype='U24')
    if not len(fi):
        return result, methods

    wavelengths, response = passbands()
    finite_model = np.ones(wavelengths.size, bool)
    response_on_lvm = np.array([np.interp(wave, wavelengths, band, left=0., right=0.)
                                for band in response])
    magnitudes = np.column_stack([gs.values(stars, f'phot_{band}_mean_mag')
                                 for band in ('bp', 'rp')])
    observed = 10**(0.4 * (ZERO - magnitudes)) * TO_DAP
    temperatures = gs.values(stars, 'teff_gspphot')
    extinction = gs.values(stars, 'azero_gspphot')
    red = (wave >= 6000) & (wave <= 6800)
    blackbody, fiber_shape = {}, {}
    for pair, (fiber, star) in enumerate(zip(fi, si)):
        if not np.all(np.isfinite(observed[star]) & (observed[star] > 0)):
            continue
        temperature = temperatures[star]
        if np.isfinite(temperature) and temperature > 0:
            if not np.isfinite(extinction[star]):
                methods[pair] = 'missing_a0'
                continue
            if star not in blackbody:
                shape = reddened_blackbody(wavelengths, temperature, extinction[star])
                synthetic = synthetic_bands(wavelengths, shape, finite_model, response)
                scale = scale_shape(observed[star], synthetic)
                blackbody[star] = scale * mean_bands(wavelengths, shape, finite_model)
            result[pair] = blackbody[star]
            methods[pair] = 'blackbody'
        else:
            if spectra is None:
                methods[pair] = 'no_fiber_stellar_model'
                continue
            if fiber not in fiber_shape:
                spectrum, error = spectra[fiber], errors[fiber]
                valid = ~bad[fiber] & np.isfinite(spectrum) & np.isfinite(error) & (error > 0)
                if not continuum_snr(continuum[fiber], error, valid & red) >= 3:
                    fiber_shape[fiber] = None
                else:
                    synthetic = synthetic_bands(wave, spectrum, valid, response_on_lvm)
                    fiber_shape[fiber] = synthetic, mean_bands(wave, spectrum, valid)
            parts = fiber_shape[fiber]
            if parts is None:
                methods[pair] = 'fiber_snr_below_3'
                continue
            synthetic, bands = parts
            result[pair] = scale_shape(observed[star], synthetic) * bands
            methods[pair] = 'fiber shape'
        if not np.isfinite(result[pair, 2]):
            methods[pair] = 'invalid_synthetic_bp_rp'
    return result, methods
