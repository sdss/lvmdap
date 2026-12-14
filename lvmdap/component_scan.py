"""Matched-filter component scan and line-confusion diagnostics.

This stage compares strong-line templates over velocity grids and retains candidates
separated at the local instrumental resolution.
"""

import numpy as np

from lvmdap.pek_tools import print_progress_bar

C_KMS = 299792.458
HALPHA = 6562.85


def residual_error_floor(gas, errors, bad, median_model):
    """Use the detector error unless at least 20 valid rows support a MAD.

    The component scan guards against underestimated pixel errors by measuring the scatter of
    residuals across fibers.

    Parameters
    ----------
    gas : array-like
        Gas flux density on the observed wavelength grid. The leading axis indexes spectra
        when the routine consumes an RSS.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel. The leading
        axis indexes spectra when the routine consumes an RSS.
    median_model : array-like
        Median continuum estimate in spectral flux-density units.

    Returns
    -------
    array-like
        Effective one-sigma noise per sample after applying the residual floor.
    """
    effective = np.array(errors, dtype=float, copy=True)
    for start in range(0, gas.shape[1], 256):
        columns = slice(start, start + 256)
        residual = gas[:, columns] - median_model[:, columns]
        valid = ~bad[:, columns] & np.isfinite(residual)
        supported = np.count_nonzero(valid, axis=0) >= 20
        values = np.where(valid[:, supported], residual[:, supported], np.nan)
        mad = 1.4826 * np.nanmedian(
            np.abs(values - np.nanmedian(values, axis=0)), axis=0)
        block = effective[:, columns]
        block[:, supported] = np.maximum(block[:, supported], mad)
    return effective


def matched_line_grid(wave, signal, error, valid, lsf, rest, grid):
    """Measure signed fluxes and uncertainties for each line and velocity.

    The velocity scan compares candidate shifts using a matched profile for each strong
    transition.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    signal : array-like
        Sampled flux density on the input wavelength grid, in the input spectral units.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    valid : array-like
        Boolean array selecting usable spectral samples.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    grid : array-like
        Trial radial velocities in km/s.

    Returns
    -------
    tuple
        Integrated line fluxes and one-sigma errors by transition and trial velocity.
    """
    flux = np.full((len(rest), len(grid)), np.nan)
    uncertainty = flux.copy()
    for j, wavelength in enumerate(rest):
        centers = wavelength * (1 + grid / C_KMS)
        inst = np.interp(centers, wave, lsf, left=np.nan, right=np.nan)
        sigmas = np.hypot(inst, centers * 20 / C_KMS)
        usable = np.isfinite(inst) & (inst > 0)
        if not usable.any():
            continue
        lo = np.min(centers[usable] - 5 * sigmas[usable])
        hi = np.max(centers[usable] + 5 * sigmas[usable])
        core = (wave >= lo) & (wave <= hi)
        side = valid & (((wave >= lo - 40) & (wave < lo)) |
                        ((wave > hi) & (wave <= hi + 40)))
        if not side.any():
            continue
        keep = valid[core]
        template = np.exp(-0.5 * ((wave[core] - centers[usable, None]) /
                                   sigmas[usable, None])**2)
        template /= np.sqrt(2 * np.pi) * sigmas[usable, None]
        square = template**2
        weights = 1 / error[core][keep]**2
        denom = square[:, keep] @ weights
        coverage = square[:, keep].sum(axis=1) >= 0.60 * square.sum(axis=1)
        good = coverage & np.isfinite(denom) & (denom > 0)
        index = np.flatnonzero(usable)[good]
        values = signal[core][keep] - np.median(signal[side])
        flux[j, index] = (template[good][:, keep] @ (values * weights)) / denom[good]
        uncertainty[j, index] = 1 / np.sqrt(denom[good])
    return flux, uncertainty


def doublet_consistency(rest, flux, error):
    """Reject overbright weak doublet members when both fluxes are measurable.

    The scanner screens candidate peaks against the strengths of related doublet members.

    Parameters
    ----------
    rest : array-like
        Rest wavelength in Å for each fitted line.
    flux : array-like
        Flux density in the working units of the fit.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.

    Returns
    -------
    ndarray of bool
        Candidate velocities passing the doublet checks.
    """
    valid = np.ones(flux.shape[1], dtype=bool)
    for weak, strong, ratio in ((6548.05, 6583.45, 3.05), (4958.91, 5006.84, 2.98)):
        w = np.flatnonzero(np.abs(rest - weak) < 0.05)
        s = np.flatnonzero(np.abs(rest - strong) < 0.05)
        if w.size and s.size:
            excess = flux[w[0]] - flux[s[0]] / ratio
            sigma = np.hypot(error[w[0]], error[s[0]] / ratio)
            valid &= ~(excess > 3 * sigma)
    return valid


def scan_components(wave, gas, errors, bad, lsf, rest, prior, median_model, *,
                    half_range=400., halpha_sn=5., return_halpha_only=False, return_scores=False, windows=None):
    """Return up to three strong-line velocities, optionally with separate Hα-only peaks.

    Before fitting the continuum, locate velocity systems whose emission could bias the
    stellar fit.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    prior : float
        Center of the velocity scan in km/s.
    median_model : array-like
        Median continuum estimate in spectral flux-density units.
    half_range : float
        Search half-width in km/s. Defaults to ``400.0``.
    halpha_sn : float
        Minimum detection significance for Hα-only candidates. Defaults to ``5.0``.
    return_halpha_only : bool
        Include the requested candidate diagnostics with the scan result. Defaults to
        ``False``.
    return_scores : bool
        Include the requested candidate diagnostics with the scan result. Defaults to
        ``False``.
    windows : sequence
        Allowed velocity intervals in km/s. Defaults to ``None``.

    Returns
    -------
    ndarray or tuple
        Up to three velocities per fiber in km/s, shape (n_fiber, 3), padded with NaN.
        Optional Hα-only and score arrays follow the same layout.

    Raises
    ------
    ValueError
        Reported for ``Invalid strong-line scan prior, range or Halpha threshold``,
        ``Scored scan requires return_halpha_only``.
    """
    if not (np.isfinite(half_range) and half_range >= 10 and np.isfinite(prior)
            and np.isfinite(halpha_sn) and halpha_sn > 0):
        raise ValueError('Invalid strong-line scan prior, range or Halpha threshold')
    rest = np.asarray(rest, dtype=float)
    components = np.full((len(gas), 3), np.nan)
    halpha_only = np.full_like(components, np.nan)
    result = (components, halpha_only) if return_halpha_only else components
    scores = np.full_like(components, np.nan)
    ha_scores = scores.copy()
    if return_scores:
        if not return_halpha_only:
            raise ValueError('Scored scan requires return_halpha_only')
        result = (*result, scores, ha_scores)
    ha = np.flatnonzero(np.abs(rest - HALPHA) < 0.05)
    if ha.size == 0:
        return result
    if windows is not None:
        half_range = max(half_range, 15 + max(abs(bound-prior) for window in windows for bound in window))
    offsets = 5 * np.arange(-int(half_range / 5), int(half_range / 5) + 1)
    grid = prior + offsets
    partitions = None
    if windows is not None:
        cloud, mw = ((grid >= low) & (grid <= high) for low, high in windows)
        partitions = (cloud & ~mw, mw & ~cloud, cloud & mw) + (cloud | mw,) * 2
    invalid = (np.asarray(bad, bool) | ~np.isfinite(gas) | ~np.isfinite(errors)
               | (errors <= 0) | ~np.isfinite(lsf) | (lsf <= 0))
    effective = residual_error_floor(gas, errors, invalid, median_model)
    for i in range(len(gas)):
        flux, err = matched_line_grid(
            wave, gas[i], effective[i], ~invalid[i], lsf[i], rest, grid)
        sn = flux / err
        significant = sn >= 3
        has_other = np.any(np.delete(significant, ha[0], axis=0), axis=0)
        eligible = (sn[ha[0]] >= halpha_sn) & has_other & doublet_consistency(rest, flux, err)
        eligible[:2] = eligible[-2:] = False
        score = np.sum(np.where(significant, sn, 0.)**2, axis=0)
        # Score maxima can extend across neighbouring grid points.
        peaks = (score >= np.r_[np.inf, score[:-1]]) & (score >= np.r_[score[1:], np.inf])
        eligible &= peaks
        _pick_components(grid, score, eligible, wave, lsf[i], components[i], scores=scores[i], partitions=partitions)
        if return_halpha_only:
            ha_score = np.where(np.isfinite(sn[ha[0]]), sn[ha[0]], -np.inf)
            eligible = (ha_score >= halpha_sn) & (
                ha_score >= np.r_[np.inf, ha_score[:-1]]) & (
                ha_score >= np.r_[ha_score[1:], np.inf])
            eligible[:2] = eligible[-2:] = False
            _pick_components(grid, ha_score, eligible, wave, lsf[i], halpha_only[i],
                             exclude=components[i], scores=ha_scores[i], partitions=partitions)
        print_progress_bar(i, len(gas), label='Strong-line component scan')
    return result


def _pick_components(grid, score, eligible, wave, lsf, output, *, exclude=(), scores=None, partitions=None):
    """Use the same velocity separation for all candidates.

    The scan suppresses nearby duplicate detections while selecting distinct velocity systems.

    Parameters
    ----------
    grid : array-like
        Trial radial velocities in km/s.
    score : array-like
        Candidate significance on the velocity grid.
    eligible : ndarray of bool
        Candidate locations admitted or excluded from peak selection.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    output : str or pathlib.Path
        Exposure configuration path or output directory.
    exclude : sequence
        Already selected velocities in km/s used to suppress nearby candidates. Defaults to
        ``()``.
    scores : array-like
        Output score per accepted velocity peak. Defaults to ``None``.
    partitions : sequence
        Search regions treated separately when choosing peaks. Defaults to ``None``.

    Notes
    -----
    May modify ``output``, ``scores`` in place.
    """
    def outside(velocity):
        """Test whether a trial velocity is separated from existing components.

        Applies the candidate-separation rule using the shared wavelength and LSF inputs.

        Parameters
        ----------
        velocity : float
            Line-of-sight velocity in km/s.

        Returns
        -------
        ndarray of bool
            Trial velocities sufficiently separated from the accepted peak.
        """
        center = HALPHA * (1 + velocity / C_KMS)
        width = np.hypot(np.interp(center, wave, lsf), center * 20 / C_KMS)
        return np.abs(grid - velocity) > 2.5 * width * C_KMS / center

    for velocity in np.asarray(exclude)[np.isfinite(exclude)]:
        eligible &= outside(velocity)
    if partitions is None:
        partitions = (np.ones_like(eligible),) * len(output)
    j = 0
    for partition in partitions:
        candidates = eligible & partition
        if not candidates.any():
            continue
        best = np.argmax(np.where(candidates, score, -np.inf))
        output[j] = grid[best]
        if scores is not None:
            scores[j] = score[best]
        eligible &= outside(grid[best])
        j += 1
        if j == len(output):
            break
