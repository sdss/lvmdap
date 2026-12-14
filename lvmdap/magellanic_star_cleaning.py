"""Clean Gaia foreground stars from selected Magellanic RSS fibers."""

import json
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from lvmdap import gaia_live, gaia_stars
from lvmdap.foreground_cleaning import neighbor_statistics
from lvmdap.gaia_velocity_lookup import cloud_map_region


def fiber_adjacency(lvm_file):
    """Find first-ring edges on the complete science slit map."""
    with fits.open(lvm_file) as hdus:
        slit = hdus['SLITMAP'].data
        science = slit['targettype'] == 'science'
        ids = np.asarray(slit['fiberid'][science])
        xy = np.column_stack((slit['xpmm'][science], slit['ypmm'][science]))
    if len(ids) < 2 or len(np.unique(ids)) != len(ids) or not np.isfinite(xy).all():
        raise ValueError('Invalid science-fiber geometry for Gaia cleaning')
    tree = cKDTree(xy)
    distance, _ = tree.query(xy, k=2)
    nearest = distance[:, 1]
    if np.any(nearest <= 0):
        raise ValueError('Duplicate science-fiber positions in SLITMAP')
    pitch = np.median(nearest)
    # The next hexagonal-lattice separation is sqrt(3) times the first.
    edges = tree.query_ball_point(xy, pitch * (1 + np.sqrt(3)) / 2)
    return {fiber: {ids[j] for j in adjacent if j != i}
            for i, (fiber, adjacent) in enumerate(zip(ids, edges))}


def fit_star_residual(wave, residual, error, usable, parameters, library):
    """Fit the annotation template shapes with linear wavelength multipliers."""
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
    """Clean MW-star fibers in place and flag the spectra that were changed."""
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

    catalog, _, _ = gaia_live.acquire(SimpleNamespace(**options), expnum, ra, dec, code_version)
    parallax, parallax_error = (gaia_stars.values(catalog, key)
                                for key in ('parallax', 'parallax_error'))
    mw = (np.isfinite(parallax) & np.isfinite(parallax_error) &
          (parallax_error > 0) & (parallax >= 5 * parallax_error))
    seeing = header.get('GDRCOADD FWHMMED')
    if not isinstance(seeing, (int, float)) or not np.isfinite(seeing) or seeing <= 0:
        seeing = float(options['gaia_star_seeing_arcsec'])
    foreground = catalog[mw]
    fiber_index, star_index, _, _ = gaia_stars.pairs(pt, foreground, 17.65, seeing)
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
    for i in np.flatnonzero(contains_mw):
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
        print('# Gaia star fit ' + json.dumps(dict(
            fiberid=int(fiber), template_pairs=pairs, chi_sq_reduced=chi_sq,
            star_background_ratio=ratio)))
    pt['gaia_mw_star'] = contains_mw
    pt['cleaned'] = replaced
    warning = contains_mw & ~replaced
    pt['gaia_clean_warning'] = warning.astype(np.int16)
    if subtract:
        print(f'# Gaia star cleaning: subtracted {replaced.sum()} fibers, '
              f'{warning.sum()} not cleaned ({missing_parameters} missing Gaia parameters, '
              f'{insufficient_fit} unusable fits, {insufficient_neighbors} with fewer than 6 eligible neighbors)')
    else:
        print(f'# Gaia star cleaning: replaced {replaced.sum()} fibers, '
              f'{warning.sum()} flagged without usable two-ring replacements')
    return replaced
