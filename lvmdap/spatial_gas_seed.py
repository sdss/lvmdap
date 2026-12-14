"""Opt-in peak-based spatial gas seeds for the per-fiber fitting pass.

The RSS prepass uses strong peaks and neighboring fibers to select and refine the
starting velocities.
"""

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from lvmdap.dap_tools import find_redshift
from lvmdap.pyFIT3D.common.tools import peak_finder

C_KMS = 299792.458
def _measured_peaks(wave, gas, good, peak_threshold):
    """Run the existing peak finder and retain peaks on measured pixels.

    Both gas-seed searches refine peak locations before matching them to a line identity.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    good : array-like
        Boolean array selecting usable spectral samples.
    peak_threshold : float
        Threshold for identifying candidate line peaks.

    Returns
    -------
    tuple
        Detected pixel indices and corresponding refined observed wavelengths in Å.
    """
    if np.count_nonzero(good) < 5:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    filled = np.interp(wave, wave[good], gas[good])
    pixels, _, centers, _ = peak_finder(wave, filled, 2, peak_threshold=peak_threshold, dmin=2)
    pixels = np.asarray(pixels, dtype=int)
    centers = np.asarray(centers, dtype=float)
    if not pixels.size:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    # Interpolation is for detection. Use the measured pixel wavelength if
    # the subpixel centroid's immediate neighborhood contains missing data.
    interior = (pixels > 0) & (pixels < len(wave) - 1)
    neighbors = np.zeros(len(pixels), dtype=bool)
    neighbors[interior] = good[pixels[interior]-1] & good[pixels[interior]+1]
    centers = np.where(neighbors, centers, wave[pixels])
    keep = good[pixels] & np.isfinite(centers) & (gas[pixels] > 0)
    return pixels[keep], centers[keep]


def measure_peak_seed(wave, gas, error, good, rest, zmin, zmax, halpha, peak_threshold):
    """Return redshift and wavelength, flux density, and S/N of its strongest support.

    The velocity prepass estimates a redshift from detected peaks inside the prior window.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    good : array-like
        Boolean array selecting usable spectral samples.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    zmin : float
        Lower dimensionless redshift bound.
    zmax : float
        Upper dimensionless redshift bound.
    halpha : float
        Rest wavelength of Hα in Å.
    peak_threshold : float
        Threshold for identifying candidate line peaks.

    Returns
    -------
    tuple
        Candidate redshift, observed peak wavelength in Å, peak flux density and significance.
    """
    absent = (np.nan,) * 4
    pixels, centers = _measured_peaks(wave, gas, good, peak_threshold)
    keep = np.any((centers[:, None] >= rest * (1 + zmin)) &
                   (centers[:, None] <= rest * (1 + zmax)), axis=1)
    pixels, centers = pixels[keep], centers[keep]
    if not pixels.size:
        return absent
    if len(pixels) == 1:
        if halpha is None or not zmin <= centers[0] / halpha - 1 <= zmax:
            return absent
        rest = np.array([halpha])
    z = find_redshift(w_peak=centers, f_peak=gas[pixels], w_ref=rest,
                      z_min=zmin, z_max=zmax, d_z=5 / C_KMS)
    matched = np.min(np.abs(centers[:, None] - rest * (1 + z)), axis=1) <= .5
    if not np.any(matched):
        return absent
    best = np.flatnonzero(matched)[np.argmax(gas[pixels[matched]])]
    p = pixels[best]
    return z, centers[best], gas[p], gas[p] / error[p]


def guard_halpha_identity(raw, peak_wave, peak_sn, *, rest, integrated_z, halfwidth, sn_cut):
    """Reidentify a strong supporting peak consistent with integrated Halpha.

    Only revise a finite guess when its own supporting peak is inside the
    integrated Halpha velocity window but outside its guessed Halpha window.
    The original guess is kept by the caller for audit.

    Parameters
    ----------
    raw : array-like
        Initial dimensionless redshift estimate per fiber.
    peak_wave : array-like
        Observed peak wavelength in Å for each fiber.
    peak_sn : array-like
        Peak significance per fiber.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    integrated_z : float
        Dimensionless redshift placing rest wavelengths on the observed grid.
    halfwidth : float
        Velocity search half-width in km/s.
    sn_cut : float
        Minimum signal-to-noise ratio for using a measurement.

    Returns
    -------
    tuple
        Updated gas redshifts and Boolean replacement mask.
    """
    peak_z = peak_wave / rest - 1
    replaced = (np.isfinite(raw) & np.isfinite(peak_z) & np.isfinite(peak_sn) &
                (peak_sn >= sn_cut) &
                (np.abs(peak_z - integrated_z) * C_KMS <= halfwidth) &
                (np.abs(peak_z - raw) * C_KMS > halfwidth))
    return np.where(replaced, peak_z, raw), replaced


def filter_spatial_seeds(raw, peak_sn, coords, *, sn_cut, difference_kms):
    """Replace low-S/N disagreements, using only high-S/N interpolation anchors.

    Before interpolation, screen provisional velocities against nearby high-significance
    measurements.

    Parameters
    ----------
    raw : array-like
        Initial dimensionless redshift estimate per fiber.
    peak_sn : array-like
        Peak significance per fiber.
    coords : array-like
        Spatial coordinates with one pair per fiber.
    sn_cut : float
        Minimum signal-to-noise ratio for using a measurement.
    difference_kms : float
        Maximum velocity difference from the local estimate in km/s.

    Returns
    -------
    tuple
        Spatial seed redshifts, source labels and anchor, rejection, support and neighborhood
        diagnostics.
    """
    valid = np.all(np.isfinite(coords), axis=1)
    measured = valid & np.isfinite(raw)
    anchors = measured & np.isfinite(peak_sn) & (peak_sn >= sn_cut)
    seed = np.where(measured, raw, np.nan)
    source = np.where(measured, 'measured', 'unsupported').astype('U12')
    rejected = np.zeros(len(raw), dtype=bool)
    supported = np.zeros(len(raw), dtype=bool)
    local = np.full(len(raw), np.nan)
    if np.count_nonzero(anchors) < 3:
        return seed, source, anchors, rejected, supported, local

    # Scale RA by cos(dec) on this small field, and wrap around the RA seam.
    x, y = coords[valid].T
    dx = (x - x[0] + 180) % 360 - 180
    xy = np.column_stack((dx * np.cos(np.deg2rad(np.median(y))), y))
    rows = np.flatnonzero(valid)
    subset = anchors[valid]
    anchor_xy, anchor_z = xy[subset], raw[anchors]
    tree = cKDTree(anchor_xy)
    dist, indices = tree.query(xy, k=min(6, len(anchor_xy)))
    radius = 2 * cKDTree(xy).query(xy, k=min(7, len(xy)))[0][:, -1]
    close = dist <= radius[:, None]
    supported[rows] = np.count_nonzero(close, axis=1) >= 3
    local[rows] = np.ma.median(np.ma.array(anchor_z[indices], mask=~close), axis=1).filled(np.nan)
    rejected = measured & ~anchors & supported & (np.abs(raw - local) * C_KMS > difference_kms)
    fill = rows[(~measured | rejected)[rows] & supported[rows]]
    if fill.size:
        target = xy[np.searchsorted(rows, fill)]
        values = anchor_z[tree.query(target)[1]]
        if np.linalg.matrix_rank(anchor_xy - anchor_xy.mean(axis=0)) == 2:
            from scipy.spatial import QhullError
            try:
                linear = griddata(anchor_xy, anchor_z, target, method='linear')
                values = np.where(np.isfinite(linear), linear, values)
            except QhullError:
                pass  # Nearest anchors remain available for degenerate geometry.
        seed[fill], source[fill] = values, 'interpolated'
    return seed, source, anchors, rejected, supported, local


def guess_halpha_flux(wave, gas, error, lsf, good, center):
    """Signed Gaussian area from measured flux density at the predicted center.

    The velocity prepass uses the local line shape to estimate an Hα strength for spatial
    filtering.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    good : array-like
        Boolean array selecting usable spectral samples.
    center : float
        Observed line centroid in Å.

    Returns
    -------
    tuple
        Estimated integrated Hα flux and peak signal-to-noise ratio.
    """
    missing = (np.nan, np.nan)
    if not np.isfinite(center) or len(wave) < 2:
        return missing
    j = np.searchsorted(wave, center)
    if j == len(wave):
        return missing
    if wave[j] == center:
        pixels, weights = [j], np.ones(1)
    elif j == 0:
        return missing
    else:
        pixels = [j - 1, j]
        fraction = (center - wave[j - 1]) / (wave[j] - wave[j - 1])
        weights = np.array([1 - fraction, fraction])
    if not np.all(good[pixels]):
        return missing
    intensity = np.dot(weights, gas[pixels])
    noise = np.linalg.norm(weights * error[pixels])
    sigma = np.dot(weights, lsf[pixels])
    if not (np.isfinite(intensity) and np.isfinite(noise) and noise > 0 and
            np.isfinite(sigma) and sigma > 0):
        return missing
    return intensity * np.sqrt(2 * np.pi) * sigma, intensity / noise


def joint_spatial_settings(args):
    """Resolve separate thresholds, with the old common threshold as fallback.

    The exposure driver and prepass share the same validated neighborhood and clipping
    controls.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    dict
        Validated spatial filtering options or None when disabled.

    Raises
    ------
    ValueError
        Reported for ``f'{key} must resolve to a positive value'``,
        ``gas_map_spatial_neighbors must be an integer of at least 2``,
        ``gas_map_spatial_iterations must be a positive integer``.
    """
    common = getattr(args, 'gas_map_spatial_n_sigma', None)
    velocity = getattr(args, 'gas_map_spatial_velocity_n_sigma', None)
    flux = getattr(args, 'gas_map_spatial_flux_n_sigma', None)
    if common is None and velocity is None and flux is None:
        return None
    velocity = common if velocity is None else velocity
    flux = common if flux is None else flux
    for key, value in (('gas_map_spatial_velocity_n_sigma', velocity),
                       ('gas_map_spatial_flux_n_sigma', flux)):
        if value is None or not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f'{key} must resolve to a positive value')
    neighbors = float(getattr(args, 'gas_map_spatial_neighbors', 6))
    iterations = float(getattr(args, 'gas_map_spatial_iterations', 1))
    if not neighbors.is_integer() or neighbors < 2:
        raise ValueError('gas_map_spatial_neighbors must be an integer of at least 2')
    if not iterations.is_integer() or iterations < 1:
        raise ValueError('gas_map_spatial_iterations must be a positive integer')
    return dict(neighbors=int(neighbors), velocity_n_sigma=float(velocity),
                flux_n_sigma=float(flux), iterations=int(iterations))


def filter_joint_spatial_seeds(raw, peak_flux, peak_sn, coords, *, sn_cut, neighbors,
                               velocity_n_sigma, flux_n_sigma, iterations):
    """Reject joint velocity/peak-flux outliers and interpolate all retained seeds.

    The gas prepass checks neighboring velocities and fluxes together before filling rejected
    seeds.

    Parameters
    ----------
    raw : array-like
        Initial dimensionless redshift estimate per fiber.
    peak_flux : array-like
        Candidate peak flux per fiber in input units.
    peak_sn : array-like
        Peak significance per fiber.
    coords : array-like
        Spatial coordinates with one pair per fiber.
    sn_cut : float
        Minimum signal-to-noise ratio for using a measurement.
    neighbors : int
        Number of nearby fibers used for local statistics.
    velocity_n_sigma : float
        Rejection threshold in units of local scatter.
    flux_n_sigma : float
        Rejection threshold in units of local scatter.
    iterations : int
        Maximum number of rejection passes.

    Returns
    -------
    dict
        Interpolated gas redshifts and per-fiber spatial support diagnostics.
    """
    valid = np.all(np.isfinite(coords), axis=1)
    measured = valid & np.isfinite(raw) & np.isfinite(peak_flux)
    reference = measured & np.isfinite(peak_sn) & (peak_sn >= sn_cut)
    seed = np.where(measured, raw, np.nan)
    source = np.where(measured, 'measured', 'unsupported').astype('U12')
    rejected = np.zeros(len(raw), bool)
    supported = np.zeros(len(raw), bool)
    local_z, local_flux, std_z, std_flux = np.full((4, len(raw)), np.nan)
    rows = np.flatnonzero(valid)
    rejected_iteration = np.zeros(len(raw), dtype=np.int32)
    if np.count_nonzero(reference) >= neighbors:
        from astropy.coordinates import SkyCoord
        sky = SkyCoord(coords[rows, 0], coords[rows, 1], unit='deg')
        xyz = sky.cartesian.xyz.value.T
        for iteration in range(1, iterations + 1):
            active = reference & ~rejected
            ref = np.flatnonzero(active)
            if ref.size < neighbors:
                break
            take = min(neighbors + 1, len(ref))
            indices = ref[cKDTree(xyz[active[rows]]).query(xyz, k=take)[1]]
            supported[~rejected] = False
            for i, candidates in zip(rows, indices):
                if rejected[i]:
                    continue
                peers = candidates[candidates != i][:neighbors]
                if len(peers) < neighbors:
                    continue
                local_z[i], local_flux[i] = np.median(raw[peers]), np.median(peak_flux[peers])
                std_z[i], std_flux[i] = np.std(raw[peers], ddof=1), np.std(peak_flux[peers], ddof=1)
                supported[i] = True
            new = (measured & ~rejected & supported &
                   (np.abs(raw - local_z) > velocity_n_sigma * std_z) &
                   (np.abs(peak_flux - local_flux) > flux_n_sigma * std_flux))
            if not np.any(new):
                break
            rejected_iteration[new] = iteration
            rejected |= new
    anchors = measured & ~rejected
    missing = (~measured | rejected) & valid
    seed[rejected] = np.nan
    source[rejected] = 'unsupported'
    if np.any(anchors) and np.any(missing):
        x, y = coords[rows].T
        dx = (x-x[0]+180) % 360 - 180
        xy = np.c_[dx*np.cos(np.deg2rad(np.median(y))), y]
        anchor_xy, target = xy[anchors[rows]], xy[missing[rows]]
        values = raw[anchors][cKDTree(anchor_xy).query(target)[1]]
        if np.linalg.matrix_rank(anchor_xy-anchor_xy.mean(axis=0)) == 2:
            from scipy.spatial import QhullError
            try:
                linear = griddata(anchor_xy, raw[anchors], target, method='linear')
                values = np.where(np.isfinite(linear), linear, values)
            except QhullError:
                pass  # Use nearest for degenerate geometry.
        seed[missing], source[missing] = values, 'interpolated'
    return dict(z_gas_interpolated=seed, source=source, spatial_anchor=anchors,
                spatial_rejected=rejected, spatial_supported=supported,
                neighbor_z=local_z, neighbor_peak_flux=local_flux,
                neighbor_velocity_std=std_z*C_KMS, neighbor_peak_flux_std=std_flux,
                spatial_rejected_iteration=rejected_iteration)


def _separate_from_halpha(rest, halpha, zmin, zmax):
    """Require support and Halpha search windows to be disjoint.

    The weighted search uses isolated supporting lines to distinguish Hα from neighboring
    peaks.

    Parameters
    ----------
    rest : array-like
        Rest wavelength in Å for each fitted line.
    halpha : float
        Rest wavelength of Hα in Å.
    zmin : float
        Lower dimensionless redshift bound.
    zmax : float
        Upper dimensionless redshift bound.

    Returns
    -------
    bool
        Whether the candidate wavelength interval is disjoint from Hα.
    """
    return (rest * (1 + zmax) + 0.5 < halpha * (1 + zmin)
            or rest * (1 + zmin) - 0.5 > halpha * (1 + zmax))


def integrated_seed_weights(table, catalog, halpha, sn_cut, zmin, zmax):
    """Use positive, significant integrated BEST flux ratios as support weights.

    The velocity prepass derives the relative importance of supporting lines from the
    integrated fit.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    halpha : float
        Rest wavelength of Hα in Å.
    sn_cut : float
        Minimum signal-to-noise ratio for using a measurement.
    zmin : float
        Lower dimensionless redshift bound.
    zmax : float
        Upper dimensionless redshift bound.

    Returns
    -------
    dict
        Relative seed weights keyed by line identity.
    """
    primary = f'Halpha_{halpha:.2f}'
    weights = {}
    if table is not None and len(table) == 1:
        fluxes = {}
        for line in catalog:
            identity = f"{line['id']}_{float(line['wl']):.2f}"
            rest = float(identity.rsplit('_', 1)[1])
            if identity != primary and not _separate_from_halpha(rest, halpha, zmin, zmax):
                continue
            flux_col = f'flux_{identity}_best'
            error_col = f'e_flux_{identity}_best'
            if flux_col not in table.colnames or error_col not in table.colnames:
                continue
            flux, error = table[flux_col][0], table[error_col][0]
            if (not np.ma.is_masked(flux) and not np.ma.is_masked(error)
                    and np.isfinite(flux) and np.isfinite(error)
                    and flux > 0 and error > 0 and flux >= sn_cut * error):
                fluxes[identity] = float(flux)
        if primary in fluxes:
            weights = {identity: flux / fluxes[primary]
                       for identity, flux in fluxes.items()}
    weights[primary] = 1.0
    return weights


def measure_halpha_weighted_seed(wave, gas, error, lsf, good, zmin, zmax,
                                 halpha, weights, sn_cut, peak_threshold):
    """Rank redshift candidates anchored on detected, significant Halpha peaks.

    The prepass ranks possible Hα identifications using the supporting transitions visible in
    this exposure.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    good : array-like
        Boolean array selecting usable spectral samples.
    zmin : float
        Lower dimensionless redshift bound.
    zmax : float
        Upper dimensionless redshift bound.
    halpha : float
        Rest wavelength of Hα in Å.
    weights : dict
        Integrated line strengths used to rank candidate identifications.
    sn_cut : float
        Minimum signal-to-noise ratio for using a measurement.
    peak_threshold : float
        Threshold for identifying candidate line peaks.

    Returns
    -------
    tuple
        Candidate redshift, observed peak wavelength in Å, peak flux density and significance.
    """
    absent = (np.nan,) * 5
    valid = good & np.isfinite(gas) & np.isfinite(error) & (error > 0)
    pixels, centers = _measured_peaks(wave, gas, valid, peak_threshold)
    if not len(pixels):
        return absent

    dz = 5.0 / C_KMS
    grid = np.arange(zmin, zmax, dz)
    if not grid.size:
        return absent
    peak_sn = gas[pixels] / error[pixels]
    trial_z = centers / halpha - 1.0
    candidates = np.flatnonzero((trial_z >= zmin) & (trial_z <= zmax))
    best = absent
    best_score = -np.inf
    supporting = []
    for identity, weight in weights.items():
        rest = float(identity.rsplit('_', 1)[1])
        if weight > 0 and _separate_from_halpha(rest, halpha, zmin, zmax):
            supporting.append((rest, weight))
    supporting.sort(key=lambda item: -item[1])
    for i in candidates:
        flux, sn = guess_halpha_flux(wave, gas, error, lsf, valid, centers[i])
        if not np.isfinite(sn) or sn < sn_cut:
            continue
        step = int(np.clip(np.rint((trial_z[i] - zmin) / dz), 0, grid.size - 1))
        z = grid[step]
        score = sn
        available = np.ones(len(pixels), dtype=bool)
        available[i] = False
        # Each measured peak can support only one identity per candidate.
        for rest, weight in supporting:
            distance = np.abs(centers - rest * (1 + z))
            matched = np.flatnonzero(available & (distance <= 0.5))
            if matched.size:
                j = matched[np.argmin(distance[matched])]
                score += weight * peak_sn[j]
                available[j] = False
        if score > best_score:
            best_score = score
            best = (z, centers[i], gas[pixels[i]], sn, flux)
    return best
