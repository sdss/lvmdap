"""Clean Gaia foreground stars from selected Magellanic RSS fibers.

Before the per-fiber DAP fit, this module uses Gaia matches to interpolate nearby
spectra or subtract a model of the foreground star.
"""

import json
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from lvmdap import gaia_live, gaia_stars
from lvmdap.foreground_cleaning import neighbor_statistics
from lvmdap.gaia_velocity_lookup import cloud_map_region


def fiber_adjacency(lvm_file):
    """Find first-ring edges on the complete science slit map.

    Magellanic cleaning uses this adjacency to identify the two rings of potential replacement
    spectra.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.

    Returns
    -------
    dict
        Maps a science fiber ID to the IDs of its first-ring neighbors in the full SLITMAP.

    Raises
    ------
    ValueError
        Reported for ``Invalid science-fiber geometry for Gaia cleaning``, ``Duplicate
        science-fiber positions in SLITMAP``.
    """
    with fits.open(lvm_file) as hdus:
        slit = hdus['SLITMAP'].data
        science = slit['targettype'] == 'science'
        ids = np.asarray(slit['fiberid'][science])
        if {'xpmm', 'ypmm'} <= set(slit.names):
            positions = np.column_stack((slit['xpmm'][science], slit['ypmm'][science]))
        else:
            for ra_name, dec_name in (('ra', 'dec'), ('fib_ra', 'fib_dec')):
                if {ra_name, dec_name} <= set(slit.names):
                    positions = gaia_stars.unit_vectors(slit[ra_name][science], slit[dec_name][science])
                    break
            else:
                raise ValueError('SLITMAP requires focal-plane or sky coordinates for Gaia cleaning')
    if len(ids) < 2 or len(np.unique(ids)) != len(ids) or not np.isfinite(positions).all():
        raise ValueError('Invalid science-fiber geometry for Gaia cleaning')
    tree = cKDTree(positions)
    distance, _ = tree.query(positions, k=2)
    nearest = distance[:, 1]
    if np.any(nearest <= 0):
        raise ValueError('Duplicate science-fiber positions in SLITMAP')
    pitch = np.median(nearest)
    # The next hexagonal-lattice separation is sqrt(3) times the first.
    edges = tree.query_ball_point(positions, pitch * (1 + np.sqrt(3)) / 2)
    return {fiber: {ids[j] for j in adjacent if j != i}
            for i, (fiber, adjacent) in enumerate(zip(ids, edges))}


def fit_star_residual(wave, residual, error, usable, parameters, library):
    """Fit the annotation template shapes with linear wavelength multipliers.

    Subtraction mode adjusts the predicted foreground spectrum against the local background
    residual.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    residual : numpy.ndarray, shape (n_wave,)
        Fiber flux density minus its two-ring background, in the DAP working units.
    error : numpy.ndarray, shape (n_wave,)
        Flux-density error of the residual in the same units, including the neighbor
        estimate.
    usable : array-like of bool, shape (n_wave,)
        True for samples usable during the weighted residual fit.
    parameters : array-like, shape (n_star, 3)
        Gaia temperature in kelvin, log gravity in dex and A0 extinction in magnitudes per
        star.
    library : tuple
        RSP wavelength, spectral template and parameter-grid arrays.

    Returns
    -------
    tuple or None
        Model and one-sigma model error of shape (n_wave,) in input flux-density units, the
        template index pairs and reduced chi-square. Returns None when the fit has no
        usable solution.
    """
    from lvmdap.gaia_photometry import linear_extrapolate, redden, rsp_template_shape

    wavelength_factor = (wave - 6500.) / 1000.
    columns = []
    template_pairs = []
    for temperature, gravity, a0 in parameters:
        native, shape, indices = rsp_template_shape(library, temperature, gravity)
        template = redden(wave, linear_extrapolate(wave, native, shape), a0)
        columns.extend((template, template * wavelength_factor))
        template_pairs.append(indices.tolist())
    design = np.column_stack(columns)
    use = usable & np.isfinite(residual) & np.isfinite(error) & (error > 0)
    use &= np.isfinite(design).all(axis=1)
    if np.count_nonzero(use) <= design.shape[1]:
        return None
    weighted = design[use] / error[use, None]
    observed = residual[use] / error[use]
    try:
        u, singular, vh = np.linalg.svd(weighted, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    keep = singular > np.finfo(float).eps * max(weighted.shape) * singular[0]
    rank = np.count_nonzero(keep)
    if not rank:
        return None
    covariance_factor = vh[keep].T / singular[keep]
    coefficients = covariance_factor @ (u[:, keep].T @ observed)
    model = design @ coefficients
    model_error = np.linalg.norm(design @ covariance_factor, axis=1)
    chi_sq = np.sum((observed - weighted @ coefficients)**2) / (len(observed) - rank)
    return model, model_error, template_pairs, float(chi_sq)


def clean_magellanic_star_fibers(lvm_file, options, pt, flux, error, bad, code_version,
                                 *, method, wave=None, rsp_file=None,
                                 emission_mask=None):
    """Clean MW-star fibers in place and flag the spectra that were changed.

    The Cloud path applies the selected cleaning method before the per-fiber analysis and
    skips cleaning when Gaia acquisition fails.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.
    options : mapping
        Gaia acquisition and footprint options, passed to the catalogue client.
    pt : astropy.table.Table
        One row per RSS spectrum with RA and Dec in degrees and the fiber identifier.
        Receives the Gaia flags.
    flux : numpy.ndarray, shape (n_fiber, n_wave)
        Observed flux density in DAP fit units, updated in place for cleaned fibers.
    error : numpy.ndarray, shape (n_fiber, n_wave)
        One-sigma flux-density error in the same units, updated in place.
    bad : array-like of bool, shape (n_fiber, n_wave)
        True for excluded pixels.
    code_version : str
        DAP version and revision string stored with Gaia provenance.
    method : str
        Either interpolate the surrounding spectra or subtract a fitted foreground
        component, selected by interpolate or subtract.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum. Defaults to ``None``.
    rsp_file : str or pathlib.Path
        Path to the stellar RSP template FITS file. Defaults to ``None``.
    emission_mask : callable or None
        In subtract mode, accepts a fiber index and returns the wavelength exclusions for
        the stellar residual fit. Defaults to ``None``.

    Returns
    -------
    numpy.ndarray of bool, shape (n_fiber,), or None
        True marks each fiber changed in place. None indicates that cleaning was skipped
        because the pointing was outside the Cloud footprint or Gaia catalogue acquisition
        failed.

    Raises
    ------
    ValueError
        Reported for ``gaia_star_cleaning_method must be interpolate or subtract``, ``Gaia
        footprint exposure differs from input exposure``.

    Notes
    -----
    May modify ``error``, ``flux``, ``pt`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """
    if method not in ('interpolate', 'subtract'):
        raise ValueError('gaia_star_cleaning_method must be interpolate or subtract')
    footprint = options.get('gaia_footprint') or lvm_file
    expnum, ra, dec, header = gaia_live.exposure_geometry(lvm_file)
    if cloud_map_region(ra, dec) is None:
        print('# Gaia star cleaning ignored outside the LMC, SMC and Magellanic Bridge')
        return None
    if footprint != lvm_file:
        footprint_expnum, ra, dec, header = gaia_live.exposure_geometry(footprint)
        if footprint_expnum != expnum:
            raise ValueError('Gaia footprint exposure differs from input exposure')

    try:
        catalog, _, _ = gaia_live.acquire(SimpleNamespace(**options), expnum, ra, dec, code_version)
    except Exception as exc:
        print(f'# Gaia star cleaning skipped: Gaia catalogue unavailable ({type(exc).__name__}: {exc})')
        return None
    seeing = header.get('GDRCOADD FWHMMED')
    if not isinstance(seeing, (int, float)) or not np.isfinite(seeing) or seeing <= 0:
        seeing = float(options['gaia_star_seeing_arcsec'])

    return clean_gaia_star_fibers(
        lvm_file, catalog, pt, flux, error, bad, seeing, method=method,
        wave=wave, rsp_file=rsp_file, emission_mask=emission_mask,
        verbose=bool(options.get('verbose', False)))


def clean_gaia_star_fibers(lvm_file, catalog, pt, flux, error, bad, seeing,
                           *, method, wave, rsp_file, emission_mask, verbose=False, only=None):
    """Apply the Gaia foreground cleaning to spectra and a loaded catalogue.

    With ``only`` (bool per PT row) just those fibers are cleaned and flagged; ``gaia_mw_star`` and
    the choice of the star-free neighbors still use all the fibers.
    """
    parallax, parallax_error = (gaia_stars.values(catalog, key)
                                for key in ('parallax', 'parallax_error'))
    mw = (np.isfinite(parallax) & np.isfinite(parallax_error) &
          (parallax_error > 0) & (parallax >= 5 * parallax_error))
    foreground = catalog[mw]
    # Owner 2026-12-19: actual aperture size (binned frames: equal-area radius).
    fiber_index, star_index, _, _ = gaia_stars.pairs(
        pt, foreground, gaia_stars.fiber_radii(lvm_file, pt['fiberid']), seeing)
    subtract = method == 'subtract'
    if subtract and len(fiber_index):
        from lvmdap.gaia_photometry import load_rsp

        library = load_rsp(rsp_file)
        parameters = np.column_stack([
            gaia_stars.values(foreground, name)
            for name in ('teff_gspphot', 'logg_gspphot', 'azero_gspphot')
        ])
        band = (wave >= 6000) & (wave <= 6400)
    missing_parameters = insufficient_fit = insufficient_neighbors = 0
    contains_mw = np.zeros(len(pt), dtype=bool)
    contains_mw[fiber_index] = True
    replaced = np.zeros(len(pt), dtype=bool)
    coords = gaia_stars.unit_vectors(pt['ra'], pt['dec'])
    valid = ~bad & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    eligible = ~contains_mw & valid.any(axis=1) & np.isfinite(coords).all(axis=1)
    fiber_ids = np.asarray(pt['fiberid'])
    row_by_id = {fiber: i for i, fiber in enumerate(fiber_ids)}
    if contains_mw.any():
        adjacency = fiber_adjacency(lvm_file)
    selected = contains_mw if only is None else contains_mw & np.asarray(only, dtype=bool)
    for i in np.flatnonzero(selected):
        fiber = fiber_ids[i]
        first = adjacency[fiber]
        rings = first.union(*(adjacency[j] for j in first)) - {fiber}
        neighbors = np.asarray(sorted(row_by_id[j] for j in rings
                                      if j in row_by_id and eligible[row_by_id[j]]), dtype=int)
        if neighbors.size < 6:
            insufficient_neighbors += 1
            continue
        distance = np.linalg.norm(coords[neighbors] - coords[i], axis=1)
        arc = np.rad2deg(2 * np.arcsin(np.clip(distance / 2, 0, 1)))
        spectrum, uncertainty, count = neighbor_statistics(flux[neighbors], valid[neighbors], arc)
        usable = ~bad[i] & (count > 0) & np.isfinite(spectrum) & np.isfinite(uncertainty)
        if not subtract:
            flux[i, usable] = spectrum[usable]
            error[i, usable] = uncertainty[usable]
            replaced[i] = usable.any()
            continue
        star_parameters = parameters[star_index[fiber_index == i]]
        if not np.isfinite(star_parameters).all() or np.any(star_parameters[:, 0] <= 0):
            missing_parameters += 1
            print(f'# Gaia star subtract fiber {fiber}: not cleaned (missing Gaia parameters)')
            continue
        fitted = fit_star_residual(
            wave, flux[i] - spectrum, np.hypot(error[i], uncertainty),
            usable & valid[i] & ~emission_mask(i), star_parameters, library)
        if fitted is not None:
            model, model_error, pairs, chi_sq = fitted
            apply = valid[i] & np.isfinite(model) & np.isfinite(model_error)
        if fitted is None or not apply.any():
            insufficient_fit += 1
            print(f'# Gaia star subtract fiber {fiber}: not cleaned (no usable star fit)')
            continue
        compare = band & usable & apply
        ratio = None
        if compare.any():
            background = np.median(spectrum[compare])
            if background != 0:
                ratio = float(np.median(model[compare]) / background)
        flux[i, apply] -= model[apply]
        error[i, apply] = np.hypot(error[i, apply], model_error[apply])
        replaced[i] = True
        if verbose:
            print('# Gaia star fit ' + json.dumps(dict(
                fiberid=int(fiber), template_pairs=pairs, chi_sq_reduced=chi_sq,
                star_background_ratio=ratio)))
    pt['gaia_mw_star'] = contains_mw
    pt['cleaned'] = replaced
    warning = selected & ~replaced
    pt['gaia_clean_warning'] = warning.astype(np.int16)
    if subtract:
        print(f'# Gaia star cleaning: subtracted {replaced.sum()} fibers, '
              f'{warning.sum()} not cleaned ({missing_parameters} missing Gaia parameters, '
              f'{insufficient_fit} unusable fits, {insufficient_neighbors} with fewer than 6 eligible neighbors)')
    else:
        print(f'# Gaia star cleaning: replaced {replaced.sum()} fibers, '
              f'{warning.sum()} flagged without usable two-ring replacements')
    return replaced
