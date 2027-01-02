"""Post-process an LV DAP observation and refit the cleaned RSS.

The refit archives the subtracted component and maintains its provenance in the
official FITS products.
"""

import argparse
import csv
from fcntl import LOCK_EX, flock
from os.path import relpath
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from astropy.io import fits
from astropy.table import Table
import numpy as np
import yaml

from lvmdap import gaia_live, gaia_stars
from lvmdap.dap_core import (
    add_best_global_quality, add_emission_fit_quality, add_gas_sigma_kms,
    create_best_emission_model, create_elines_model_el, create_elines_model_pm,
    fit_rss_pm_clusters, reconstruct_pm_from_strong, select_best_emission_lines,
    select_pm_strong_clusters, split_fe_table, split_fits_emission_hdus, str_to_bool,
)
from lvmdap.component_scan import matched_line_grid
from lvmdap.dap_tools import (
    cluster_emission_lines, eline, map_plot_DAP, map_plot_DAP_rgb,
    read_DAP_file, read_tab_EL,
)
from lvmdap.fiber_parallel import fiber_results
from lvmdap.flux_elines_tools import flux_elines_RSS_EW_cl
from lvmdap.gas_width import (aperture_error, aperture_flux, blend_groups, correct_degenerate_best_groups,
                               gas_sigma_max_observed, group_window)
from lvmdap.foreground_cleaning import neighbor_statistics
from lvmdap.magellanic_star_cleaning import clean_gaia_star_fibers, fiber_adjacency
from lvmdap.multicomp_continuum import catalogue_prior_mask
from lvmdap.output_precision import cast_output_table, resolve_output_precision
from lvmdap.pek_tools import fit_pek_rss, interpolate_ha_kinematics
from lvmdap.production_products import MODEL_COMPONENT_NAMES, compact_extension_name, component_column
from lvmdap.random_seed import fiber_random_state, run_random_seed
from lvmdap.simbad_lookup import simbad_redshift_query
from lvmdap.strong_priority import line_keys
from lvmdap.table_accumulator import TableAccumulator


CATALOG = Path(__file__).resolve().parents[2] / '_legacy' / 'lvm_LV_galaxies.csv'
C_KMS = 299792.458


def galaxy_redshift(target, cache, seed_catalog):
    """Resolve and cache the Local Volume galaxy redshift.

    The Local Volume refit uses the target redshift to place the galaxy search window after
    foreground subtraction.

    Checks the supplied table and uses available SIMBAD or NED information for an uncached
    name.

    Parameters
    ----------
    target : str
        Target designation from the exposure header.
    cache : str or pathlib.Path
        Location of the catalogue cache or cached file.
    seed_catalog : str or pathlib.Path
        Local Volume catalogue used before querying remote services.

    Returns
    -------
    float
        Dimensionless galaxy redshift or None for a non-LV target.

    Raises
    ------
    ValueError
        Reported for ``f'No finite cached redshift for {target}'``, ``f'No SIMBAD or NED
        redshift for {target}'``.
    """
    from astroquery.ipac.ned import Ned

    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(cache.suffix + '.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        with (cache if cache.is_file() else seed_catalog).open(newline='') as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fields = list(reader.fieldnames)
        matching = [row for row in rows
                    if target.casefold() in (row['target'].casefold(), row['name'].casefold())]
        if matching:
            row = matching[0]
            if row.get('is_lv') == 'false':
                return None
            z = float(row['redshift'] or 'nan')
            if not np.isfinite(z):
                raise ValueError(f'No finite cached redshift for {target}')
            return z
        name_upper = target.upper()
        if any(token in name_upper for token in ('MW', 'THORN', 'ORION', 'LMC', 'SMC')):
            return None

        name = (target.replace('Fornax1', 'Fornax').replace('Fornax2', 'Fornax')
                .replace('low', '').replace('up', '').replace('SV_', '').replace('_dither', ''))
        ngc = 'NGC' in name.upper()
        result = simbad_redshift_query(
            'query_object', name, criteria="otype = 'Galaxy..'" if ngc else None,
        )
        is_lv = not ngc or (result is not None and len(result) > 0)
        z = np.nan
        if result is not None and len(result):
            name = str(result['main_id'][0])
            if not np.ma.is_masked(result['rvz_redshift'][0]):
                z = float(result['rvz_redshift'][0])
        if is_lv and not np.isfinite(z):
            ned = Ned.query_object(name)
            if len(ned) and not np.ma.is_masked(ned['Redshift'][0]):
                z = float(ned['Redshift'][0])
        if is_lv and not np.isfinite(z):
            raise ValueError(f'No SIMBAD or NED redshift for {target}')

        if 'is_lv' not in fields:
            fields.append('is_lv')
        rows.append(dict(target=target, name=name, redshift=z, is_lv=str(is_lv).lower()))

        def write(path):
            """Write the updated Local Volume catalogue rows.

            Called with a temporary path by the cache's atomic writer.

            Parameters
            ----------
            path : str or pathlib.Path
                File path read or written by this routine.
            """
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        gaia_live.atomic_write(cache, write)
        return z if is_lv else None


def mw_component(header, hdus, pt, measurements):
    """Identify the Milky Way component of the first-pass product.

    Uses the recorded Cloud marker or the relative Hα velocities for the Local Volume case.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    hdus : sequence
        FITS extensions to assemble in the product.
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    measurements : astropy.table.Table
        BEST line measurements from the first pass.

    Returns
    -------
    int
        Component number selected for Milky Way subtraction.

    Raises
    ------
    ValueError
        Reported for ``Cloud product has no unique MW component marker``, ``Cannot identify
        the MW component from the two BEST Hα velocities``.
    """
    if header.get('MWRULE') in ('LMC', 'SMC', 'MagBridge'):
        component = int(header.get('MWRESULT', 0))
        if component not in (1, 2):
            marked = {int(hdu.name[-2:]) for hdu in hdus
                      if hdu.name.startswith('BEST_ELINES_') and hdu.header.get('MW', False)}
            if len(marked) != 1:
                raise ValueError('Cloud product has no unique MW component marker')
            component = marked.pop()
        return component

    velocities = {}
    for component in (1, 2):
        suffix = f'_best_C{component:02d}'
        name = f'vel_Halpha_6562.85{suffix}'
        if name in measurements.colnames:
            values = np.ma.asarray(measurements[name], dtype=float).filled(np.nan)
            if component == 2 and 'second' in pt.colnames:
                values = values[np.asarray(pt['second']) == 1]
            finite = values[np.isfinite(values)]
            if finite.size:
                velocities[component] = abs(np.median(finite))
    if len(velocities) != 2 or velocities[1] == velocities[2]:
        raise ValueError('Cannot identify the MW component from the two BEST Hα velocities')
    return min(velocities, key=velocities.get)


def subtract_line_groups(wave, mw_model, base_error, variance, bad, measurements, component,
                         scale, model_rows, lsf, sigma_limits, n_resolution=3.0, n_width=3.0,
                         n_sigma=2.0):
    """Rebuild the subtracted foreground line model by blend groups and add its variance.

    BEST lines of each model row whose observed centres are within ``n_resolution``
    instrumental FWHM are one group.  Widths above the gas limit
    max(sqrt(LSF**2 + (lambda*sigma[3]/c)**2), sigma-gas) are clamped to it.  A group is
    subtracted when its line model summed within +-``n_width`` dispersions exceeds
    ``n_sigma`` times the aperture error of the same window, measured from
    ``base_error``; its variance is that aperture error spread over the group profile.
    Groups below the threshold are neither subtracted nor given variance.  Lines without a
    finite BEST flux error stay subtracted and their window is masked, as before.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,).
    mw_model : numpy.ndarray
        Foreground line model in frame flux units, shape (n_fiber, n_wave); model rows are
        replaced in place.
    base_error : numpy.ndarray
        1-sigma frame errors before any line-model variance, same shape and units.
    variance : numpy.ndarray
        Line-model variance updated in place, same shape and units squared.
    bad : ndarray of bool
        Pixel mask updated for the Local Volume refit.
    measurements : astropy.table.Table
        BEST line measurements from the first pass, in pointing-table order.
    component : int
        Gas component number identifying the associated measurements.
    scale : float
        Conversion between fitted and frame flux units.
    model_rows : array-like of bool
        Rows whose foreground model is rebuilt.
    lsf : numpy.ndarray
        Instrumental Gaussian sigma in Å, same shape as ``mw_model``.
    sigma_limits : tuple
        ``(sigma[3] [km/s], sigma-gas [Å])`` from the first-pass configuration.
    n_resolution, n_width, n_sigma : float
        Grouping separation in FWHM, window half-width in dispersions and subtraction
        threshold in aperture sigma.

    Returns
    -------
    tuple of int
        Numbers of subtracted and not subtracted groups.

    Notes
    -----
    May modify ``mw_model``, ``variance`` and ``bad`` in place.
    """
    suffix = f'_best_C{component:02d}'
    lines = []
    for name in measurements.colnames:
        if not (name.startswith('flux_') and name.endswith(suffix)):
            continue
        line = name[len('flux_'):-len(suffix)]
        rest = float(line.rsplit('_', 1)[-1])
        flux, velocity, dispersion = (
            np.ma.asarray(measurements[f'{field}_{line}{suffix}'], dtype=float).filled(np.nan)
            for field in ('flux', 'vel', 'disp')
        )
        error_column = f'e_flux_{line}{suffix}'
        error = (np.ma.asarray(measurements[error_column], dtype=float).filled(np.nan)
                 if error_column in measurements.colnames else np.full_like(flux, np.nan))
        lines.append((line, rest, flux, velocity, dispersion, error))
    kept = dropped = 0
    missing_count = {}
    for i in np.flatnonzero(model_rows):
        model = np.zeros(wave.shape, dtype=float)
        centers, widths, fluxes, rests, velocities = [], [], [], [], []
        for line, rest, flux, velocity, dispersion, error in lines:
            if not (np.isfinite(flux[i]) and np.isfinite(velocity[i]) and
                    np.isfinite(dispersion[i]) and dispersion[i] > 0):
                continue
            center = rest * (1.0 + velocity[i] / C_KMS)
            inst = float(np.interp(center, wave, lsf[i]))
            width = min(float(dispersion[i]),
                        float(gas_sigma_max_observed(center, inst, *sigma_limits)))
            if not (np.isfinite(error[i]) and error[i] >= 0):
                bad[i] |= np.abs(wave - center) <= 3.0 * width
                model += eline(wave, rest, flux[i] / scale, width, velocity[i], dap_fwhm=1.0)
                missing_count[line] = missing_count.get(line, 0) + 1
                continue
            centers.append(center)
            widths.append(width)
            fluxes.append(flux[i])
            rests.append(rest)
            velocities.append(velocity[i])
        if centers:
            centers = np.asarray(centers)
            inst = np.interp(centers, wave, lsf[i])
            for group in blend_groups(centers, inst, n_resolution):
                profile = np.zeros(wave.shape, dtype=float)
                for k in group:
                    profile += eline(wave, rests[k], fluxes[k] / scale, widths[k],
                                     velocities[k], dap_fwhm=1.0)
                window = group_window(wave, centers[group], np.asarray(widths)[group], n_width)
                group_flux = aperture_flux(wave, profile, np.zeros(wave.shape, bool), window)
                group_error = aperture_error(wave, base_error[i], bad[i], window)
                if (np.isfinite(group_flux) and np.isfinite(group_error)
                        and group_flux > n_sigma * group_error):
                    model += profile
                    variance[i] += (profile / group_flux * group_error)**2
                    kept += 1
                else:
                    dropped += 1
        mw_model[i] = model
    for line, count in missing_count.items():
        print(f'# LV refit: masked {line} in {count} fibers with missing BEST flux uncertainty')
    return kept, dropped


def galaxy_mask(wave, observed, stellar, residual, mw, error, bad, lsf, band, z, half_width):
    """Exclude fibers detected in either the continuum or galaxy Hα at S/N > 2."""
    continuum = np.ma.masked_invalid(np.ma.array(stellar[:, band], mask=bad[:, band]))
    joint_residual = np.ma.masked_invalid(np.ma.array(residual, mask=bad[:, band]))
    continuum_level = continuum.mean(axis=1).filled(np.nan)
    noise = abs(joint_residual).std(axis=1).filled(np.nan)
    continuum_detected = np.isfinite(noise) & (noise > 0) & (continuum_level > 2 * noise)

    halpha = np.array([6562.85])
    offsets = 5 * np.arange(-int(half_width / 5), int(half_width / 5) + 1)
    velocities = z * C_KMS + offsets
    halpha_velocity = np.full(len(observed), np.nan)
    for i, spectrum in enumerate(observed):
        signal = spectrum - stellar[i] - mw[i]
        valid = (~bad[i] & np.isfinite(signal) & np.isfinite(error[i]) &
                 (error[i] > 0) & np.isfinite(lsf[i]) & (lsf[i] > 0))
        flux, uncertainty = matched_line_grid(wave, signal, error[i], valid, lsf[i],
                                              halpha, velocities)
        sn = np.divide(flux[0], uncertainty[0], out=np.full(velocities.shape, -np.inf),
                       where=np.isfinite(flux[0]) & (uncertainty[0] > 0))
        peak = np.argmax(sn)
        if sn[peak] > 2:
            halpha_velocity[i] = velocities[peak]
    return continuum_detected | np.isfinite(halpha_velocity), halpha_velocity


def interpolate_mw_background(model, variance, bad, background, galaxy):
    """Interpolate along RSS row order and propagate the donor variance."""
    rows = np.arange(model.shape[0])
    interpolated = np.zeros(model.shape[0], dtype=bool)
    missing = 0
    for pixel in range(model.shape[1]):
        values = model[:, pixel]
        errors_squared = variance[:, pixel]
        good = background & ~bad[:, pixel] & np.isfinite(values) & np.isfinite(errors_squared)
        donors = rows[good]
        if not donors.size:
            missing += 1
            bad[galaxy, pixel] = True
            values[galaxy] = np.nan
            continue

        receivers = rows[~good]
        next_donor = np.searchsorted(donors, receivers)
        left = donors[np.clip(next_donor - 1, 0, donors.size - 1)]
        right = donors[np.clip(next_donor, 0, donors.size - 1)]
        span = right - left
        weight = np.divide(receivers - left, span, out=np.zeros(receivers.size),
                           where=span != 0)
        values[receivers] = (1 - weight) * values[left] + weight * values[right]
        errors_squared[receivers] = (
            (1 - weight)**2 * errors_squared[left] + weight**2 * errors_squared[right])
        bad[receivers, pixel] = False
        interpolated[receivers] = True
    return interpolated, missing


def write_clean_frame(original, destination, pt, flux, error, wave, nx_range, ny_range):
    """Write cleaned samples into the original lvmSFrame layout.

    The LV workflow feeds this cleaned frame to the second pass with the first-pass mask and
    instrumental resolution.

    Parameters
    ----------
    original : str or pathlib.Path
        Original exposure or DAP product used in the refit.
    destination : str or pathlib.Path
        File path read or written by this routine.
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    flux : array-like
        Sampled flux density on the input wavelength grid, in the input spectral units.
    error : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    nx_range : pair of int or None
        Lower and upper wavelength indices for slicing the input.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input.

    Raises
    ------
    ValueError
        Reported for ``Original FLUX and SLITMAP have different row counts``, ``Original
        lvmSFrame exposure does not match the DAP pointing table``, ``Original lvmSFrame
        fiber order does not match the DAP pointing table``, ``Original lvmSFrame
        wavelength selection does not match the DAP MODEL``, ``Original lvmSFrame has no
        IVAR or ERROR extension used by the DAP``.

    Notes
    -----
    Writes the cleaned lvmSFrame to the destination FITS file.
    """
    with fits.open(original, memmap=False) as hdus:
        slit = hdus['SLITMAP'].data
        image = hdus['FLUX'].data
        if len(slit) != image.shape[0]:
            raise ValueError('Original FLUX and SLITMAP have different row counts')
        exposure = hdus[0].header.get('EXPOSURE', hdus[0].header.get('EXPNUM'))
        if exposure is None or not np.all(np.asarray(pt['exposure']) == int(exposure)):
            raise ValueError('Original lvmSFrame exposure does not match the DAP pointing table')

        candidates = np.arange(len(slit))
        if ny_range is not None:
            candidates = candidates[slice(*ny_range)]
        science = (slit['targettype'][candidates] == 'science') & (slit['fibstatus'][candidates] == 0)
        rows = candidates[science]
        if not np.array_equal(slit['fiberid'][rows], np.asarray(pt['fiberid'])):
            raise ValueError('Original lvmSFrame fiber order does not match the DAP pointing table')

        columns = np.arange(image.shape[1])
        if nx_range is not None:
            columns = columns[slice(*nx_range)]
        header = hdus['FLUX'].header if 'CRVAL1' in hdus['FLUX'].header else hdus[0].header
        full_wave = header['CRVAL1'] + np.arange(image.shape[1]) * header['CDELT1']
        if np.median(full_wave[columns]) < 1:
            full_wave *= 10e9
        if (len(columns) != len(wave) or
                not np.allclose(full_wave[columns], wave, rtol=0,
                                atol=abs(full_wave[1] - full_wave[0]) * 1e-4)):
            raise ValueError('Original lvmSFrame wavelength selection does not match the DAP MODEL')
        if 'IVAR' not in hdus and 'ERROR' not in hdus:
            raise ValueError('Original lvmSFrame has no IVAR or ERROR extension used by the DAP')

        selected = np.ix_(rows, columns)
        image[selected] = flux
        if 'IVAR' in hdus:
            ivar = np.divide(1.0, error**2, out=np.zeros_like(error),
                             where=np.isfinite(error) & (error > 0))
            hdus['IVAR'].data[selected] = ivar
        for name in ('ERROR', 'ERR'):
            if name in hdus:
                hdus[name].data[selected] = error
        hdus.writeto(destination, overwrite=True)


def measure_mw_foreground(wave, model, variance, bad, lsf, stellar, pt, info):
    """Measure the MW plane using the cleaned spectrum's variance.

    Observed, interpolated MW model and Gaia-star errors are combined in
    quadrature where star subtraction was applied.
    """
    settings = SimpleNamespace(**info)
    scale = float(info.get('flux_scaling', 1e16))
    gas = np.asarray(model, dtype=float) * scale
    error = np.sqrt(variance) * scale
    valid_lsf = np.isfinite(lsf) & (lsf > 0)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        fit_bad = (bad | ~valid_lsf | ~np.isfinite(gas) | ~np.isfinite(error)
                   | (error <= 0) | ~np.isfinite(1.0 / error**2))
    gas[fit_bad] = error[fit_bad] = np.nan
    if valid_lsf.all():
        instrument = lsf
    else:
        mean_lsf = np.ma.median(np.ma.array(lsf, mask=~valid_lsf), axis=0).filled(np.nan)
        instrument = np.where(valid_lsf, lsf, mean_lsf)

    catalog = read_tab_EL(settings.emission_lines_file_long)
    rest = np.asarray(catalog['wl'], dtype=float)
    separated = np.abs(rest[:, None] - rest)
    separated[separated == 0] = np.inf
    catalog['blended'] = np.min(separated, axis=1) < 4 * float(settings.sigma_gas)
    span = float(info.get('max_cluster_span', 300.0))
    adjacent = float(info.get('max_adjacent_distance', 100.0))
    clusters, _ = cluster_emission_lines(catalog, max_cluster_span=span,
                                         max_adjacent_distance=adjacent)
    strong = select_pm_strong_clusters(
        catalog, read_tab_EL(settings.emission_lines_file), span, adjacent)
    z = info.get('gas_prior_redshift')
    z = float(settings.redshift[0] if z is None else z)
    half_width = float(info.get('gas_map_velocity_half_range_kms',
                                info.get('velocity_tolerance', 100.0)))
    fixed = str_to_bool(info.get('gas_map_fixed_velocity', False))
    workers = int(info.get('fiber_workers', 1))
    spectral_header = fits.Header({'CRVAL1': wave[0], 'CRPIX1': 1.0,
                                   'CDELT1': wave[1] - wave[0]})

    def measure_fiber(i):
        continuum = np.asarray(stellar[i], dtype=float) * scale
        pm = Table({'id': pt['id'][i:i + 1], 'id_fib': [i]})
        with fiber_random_state(2, i):
            fit_rss_pm_clusters(
                wave, gas[i], error[i], instrument[i], continuum,
                strong, pm, z, settings, i_fib=i,
                gas_fit_halfwidth=half_width, gas_velocity_fixed=fixed,
                z_gas_input=z, bad_pixel_mask=fit_bad[i])
            pm = reconstruct_pm_from_strong(
                wave, gas[i], error[i], instrument[i], fit_bad[i],
                catalog, clusters, pm, continuum)
            data, names = flux_elines_RSS_EW_cl(
                gas[i:i + 1], spectral_header, max(30, int(info.get('N_MC', 30))),
                catalog, z * C_KMS, 0.8, eflux__wyx=error[i:i + 1],
                flux_ssp__wyx=continuum[None, :], sigma_we=1.0,
                template_velocity_range=min(60.0, half_width), fixed_velocity=fixed,
                bad_pixel_mask=fit_bad[i:i + 1], _direct_names=True)
        if fixed:
            for name in pm.colnames:
                if name.startswith('e_vel_'):
                    pm[name][:] = np.nan
        np_lines = Table(data.T, names=names)
        np_lines['id'], np_lines['id_fib'] = pt['id'][i:i + 1], [i]
        add_emission_fit_quality(
            pm, wave, gas[i], create_elines_model_pm(wave, pm)[0],
            error[i], bad_pixel_mask=fit_bad[i], suffix='_pm')
        add_emission_fit_quality(
            np_lines, wave, gas[i], create_elines_model_el(wave, np_lines)[0],
            error[i], bad_pixel_mask=fit_bad[i])
        return np_lines, pm

    print(f'# Remeasuring the subtracted MW foreground in {len(pt)} fibers')
    np_rows, pm_rows = TableAccumulator(batch_size=64), TableAccumulator(batch_size=64)
    seed = info.get('random_seed')
    token = run_random_seed.set(None if seed is None else (int(seed), 0))
    try:
        for np_row, pm_row in fiber_results(measure_fiber, len(pt), workers, 'lv_c02'):
            np_rows.append(np_row)
            pm_rows.append(pm_row)
    finally:
        run_random_seed.reset(token)
    np_lines, pm = np_rows.finish(), pm_rows.finish()

    velocity, dispersion = interpolate_ha_kinematics(pt, pm, sn_cut=float(settings.SN_CUT))
    center = z * C_KMS
    velocity = np.where(np.isfinite(velocity), velocity, center)
    pek, pek_model = fit_pek_rss(
        gas, error, velocity, dispersion, catalog, pm, np_lines, wl=wave,
        lsf_spectrum=instrument, bad_pixel_mask=fit_bad,
        fixed_velocity=center if fixed else None,
        map_velocity_bounds=(center - half_width, center + half_width),
        restart_velocity=center if str_to_bool(info.get('pek_halpha_restart', False)) else None,
        velocity_tolerance=info.get('pek_velocity_tolerance'),
        dispersion_tolerance=info.get('pek_dispersion_tolerance'),
        velocity_start=info.get('pek_velocity_start', 'np_weighted'),
        np_weighted_halfwidth=float(info.get('pek_np_weighted_halfwidth', 20.0)),
        flux_lower_nsigma=info.get('pek_flux_lower_nsigma'),
        fit_padding=float(info.get('pek_fit_padding', 20.0)),
        max_cluster_span=float(info.get('pek_max_cluster_span', 75.0)),
        max_adjacent_distance=float(info.get('pek_max_adjacent_distance', 25.0)),
        fiber_workers=workers, sigma_max_kms=float(settings.sigma[3]),
        sigma_gas=float(settings.sigma_gas),
        line_window_n_sigma=float(info.get('line_group_window_n_sigma', 3.0)),
        fit_validity_n_sigma=float(info.get('best_degenerate_n_sigma', 2.0)))
    pek['id'] = pt['id']
    add_emission_fit_quality(pek, wave, gas, pek_model, error, fit_bad, suffix='_pek')
    del pek_model
    for table, suffix in ((np_lines, ''), (pm, '_pm'), (pek, '_pek')):
        add_gas_sigma_kms(table, wave, instrument, suffix=suffix)

    best = select_best_emission_lines(
        catalog, np_lines, pm, pek, wl=wave, gas_spectrum=gas, error_spectrum=error,
        bad_pixel_mask=fit_bad, el_clusters=clusters,
        retain_partial=str_to_bool(info.get('retain_partial', False)))
    anchor_name = 'vel_Halpha_6562.85_best'
    anchor = (np.ma.asarray(best[anchor_name], dtype=float).filled(np.nan)
              if anchor_name in best.colnames else np.full(len(pt), np.nan))
    correct_degenerate_best_groups(
        best, line_keys(catalog), wave, gas, error, fit_bad, instrument,
        np.where(np.isfinite(anchor), anchor, center),
        (float(settings.sigma[3]), float(settings.sigma_gas)),
        n_resolution=float(info.get('line_group_n_resolution', 3.0)),
        n_width=float(info.get('line_group_window_n_sigma', 3.0)),
        n_sigma=float(info.get('best_degenerate_n_sigma', 2.0)),
        min_visible=float(info.get('best_degenerate_min_visible', 0.1)))
    add_best_global_quality(best, wave, gas, create_best_emission_model(wave, best), error, fit_bad)
    return {'NP': np_lines, 'PM': pm, 'PEK': pek, 'BEST': best}


def subtract_star_guess(lvm_file, stars, pt, flux, stellar, seeing, min_neighbors=3,
                        min_catalogue_fraction=0.1, chi2=None):
    """Subtract the first-pass stellar guess of the Galactic Gaia stars in place.

    Owner 2026-12-20: Gaia only locates the Galactic stars (parallax at least five times its
    error, matched with the aperture radius). For each fiber with such a star, the guess is its
    first-pass stellar model minus the inverse-distance weighted mean of the first-pass stellar
    models of the star-free fibers in the two surrounding rings (at least ``min_neighbors``);
    negative values are set to zero. The guess is applied only where the catalogue ``gaia_frac``
    of the first pass exceeds ``min_catalogue_fraction`` (owner 2026-12-20: 10% of the flux);
    fibers below it are not cleaned and not flagged, and fibers without a catalogue value are
    flagged. ``gaia_frac`` is then replaced by the subtracted guess over the first-pass stellar
    model (sums over the finite samples); 0 where nothing is subtracted.

    Owner 2026-12-30: with ``chi2``, a fiber whose star-free neighbors have a bad first-pass fit
    (median above the threshold, or not finite) is left untouched for the template fit.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM frame with the SLITMAP used for the fiber rings and aperture radii.
    stars : astropy.table.Table
        Gaia catalogue of the exposure.
    pt : astropy.table.Table
        Pointing table in spectrum order; receives ``gaia_mw_star``, ``cleaned``,
        ``gaia_clean_warning`` and ``gaia_frac``.
    flux : numpy.ndarray, shape (n_fiber, n_wave)
        Spectra to clean, same units as ``stellar``; updated in place.
    stellar : numpy.ndarray, shape (n_fiber, n_wave)
        First-pass stellar models (MODEL ``model_spec``).
    seeing : float
        Seeing FWHM in arcsec for the Gaia match.
    min_neighbors : int
        Minimum number of star-free fibers in the two rings.
    min_catalogue_fraction : float
        Catalogue ``gaia_frac`` above which the guess is subtracted (YAML
        ``lv_star_min_gaia_frac``).
    chi2 : tuple of (numpy.ndarray, float), optional
        First-pass ``MIN_CHISQ`` per PT row and the largest accepted median of the neighbors.

    Returns
    -------
    guess : numpy.ndarray
        Subtracted guess, shape of ``flux``; zero outside the cleaned fibers.
    fallback : numpy.ndarray of bool
        Fibers left to the template fit; not cleaned and not flagged here.
    """
    parallax, parallax_error = (gaia_stars.values(stars, key) for key in ('parallax', 'parallax_error'))
    galactic = (np.isfinite(parallax) & np.isfinite(parallax_error) &
                (parallax_error > 0) & (parallax >= 5 * parallax_error))
    fiber_index, _, _, _ = gaia_stars.pairs(
        pt, stars[galactic], gaia_stars.fiber_radii(lvm_file, pt['fiberid']), seeing)
    contains = np.zeros(len(pt), dtype=bool)
    contains[fiber_index] = True
    catalogue = np.asarray(pt['gaia_frac'], dtype=float)
    unknown = contains & ~np.isfinite(catalogue)
    faint = contains & np.isfinite(catalogue) & (catalogue <= min_catalogue_fraction)
    stellar = np.asarray(stellar, dtype=float)
    finite = np.isfinite(stellar)
    coords = gaia_stars.unit_vectors(pt['ra'], pt['dec'])
    eligible = ~contains & finite.any(axis=1) & np.isfinite(coords).all(axis=1)
    fiber_ids = np.asarray(pt['fiberid'])
    row_by_id = {fiber: i for i, fiber in enumerate(fiber_ids)}
    guess = np.zeros(flux.shape, dtype=float)
    cleaned = np.zeros(len(pt), dtype=bool)
    fallback = np.zeros(len(pt), dtype=bool)
    adjacency = fiber_adjacency(lvm_file) if contains.any() else {}
    for i in np.flatnonzero(contains & ~unknown & ~faint):
        first = adjacency.get(fiber_ids[i], set())
        rings = first.union(*(adjacency.get(j, set()) for j in first)) - {fiber_ids[i]}
        neighbors = np.asarray(sorted(row_by_id[j] for j in rings
                                      if j in row_by_id and eligible[row_by_id[j]]), dtype=int)
        if neighbors.size < min_neighbors or not finite[i].any():
            continue
        if chi2 is not None and not np.median(chi2[0][neighbors]) <= chi2[1]:  # NaN also falls back
            fallback[i] = True
            continue
        distance = np.linalg.norm(coords[neighbors] - coords[i], axis=1)
        arc = np.rad2deg(2 * np.arcsin(np.clip(distance / 2, 0, 1)))
        around, _, _ = neighbor_statistics(stellar[neighbors], finite[neighbors], arc)
        with np.errstate(invalid='ignore'):
            guess[i] = np.nan_to_num(np.clip(stellar[i] - around, 0, None), nan=0.0)
        flux[i] -= guess[i]
        cleaned[i] = True
    total = np.nansum(np.where(finite, stellar, 0.0), axis=1)
    fraction = np.divide(guess.sum(axis=1), total, out=np.full(len(pt), np.nan), where=total > 0)
    fraction[~contains] = 0.0
    warning = contains & ~cleaned & ~faint & ~fallback
    pt['gaia_mw_star'] = contains
    pt['cleaned'] = cleaned
    pt['gaia_clean_warning'] = warning.astype(np.int16)
    pt['gaia_frac'] = fraction
    print(f'# Gaia star guess (first-pass stellar models): {cleaned.sum()} fibers subtracted; '
          f'{faint.sum()} with catalogue gaia_frac <= {min_catalogue_fraction:g} left as observed; '
          f'{warning.sum()} not cleaned ({unknown.sum()} without catalogue gaia_frac, '
          f'{warning.sum() - unknown.sum()} with fewer than {min_neighbors} star-free neighbors)')
    if chi2 is not None:
        print(f'# Gaia star guess: {fallback.sum()} fibers left to the template fit '
              f'(median first-pass chi2 of the neighbors > {chi2[1]:g})')
    return guess, fallback


def star_cleaning_settings(config):
    """Read the method and the chi2 factor of the Local Volume star cleaning.

    Parameters
    ----------
    config : dict
        YAML settings (``lv_star_cleaning_method``, ``lv_star_guess_chi2_factor``).

    Returns
    -------
    tuple of (str, float or None)
        ``guess`` or ``template``, and the factor; None (default) means no fallback to the template fit.

    Raises
    ------
    ValueError
        Reported for another method, or a factor that is not a positive finite number.
    """
    method = config.get('lv_star_cleaning_method')
    method = 'guess' if method is None else method
    if method not in ('guess', 'template'):
        raise ValueError(f'lv_star_cleaning_method must be guess or template, not {method}')
    factor = config.get('lv_star_guess_chi2_factor')
    if factor is not None:
        factor = float(factor)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError('lv_star_guess_chi2_factor must be a positive number or null')
    return method, factor


def neighbor_chi2_limit(rsp, ids, factor):
    """First-pass ``MIN_CHISQ`` in PT order and its limit, ``factor`` times the frame median.

    Parameters
    ----------
    rsp : astropy.table.Table
        RSP table of the first pass (``id``, ``MIN_CHISQ``).
    ids : array-like
        PT identifiers.
    factor : float
        Accepted ratio to the frame median.

    Returns
    -------
    tuple of (numpy.ndarray, float)
        Values (NaN for missing rows) and limit (NaN without finite values).
    """
    by_id = dict(zip(np.asarray(rsp['id']).astype(str), np.asarray(rsp['MIN_CHISQ'], dtype=float)))
    values = np.array([by_id.get(str(key), np.nan) for key in ids], dtype=float)
    finite = values[np.isfinite(values)]
    return values, factor * float(np.median(finite)) if finite.size else np.nan


def template_star_fallback(fit, fallback, pt, flux, stellar, star_model):
    """Clean the ``fallback`` fibers with the template fit and merge their flags in place.

    Adds ``gaia_clean_method`` to ``pt``: 0 not cleaned, 1 guess, 2 template.

    Parameters
    ----------
    fit : callable
        ``fit(pt_copy, only)`` runs the template cleaning on ``flux`` and its error in place.
    fallback : numpy.ndarray of bool
        Fibers left by :func:`subtract_star_guess`.
    pt : astropy.table.Table
        Pointing table with the flags of the guess.
    flux, stellar, star_model : numpy.ndarray, shape (n_fiber, n_wave)
        Spectra being cleaned, first-pass stellar models and subtracted stars.
    """
    method = np.asarray(pt['cleaned']).astype(np.int16)
    if fallback.any():
        before = flux[fallback].copy()
        flags = pt.copy()
        fit(flags, fallback)
        for row, i in enumerate(np.flatnonzero(fallback)):
            pt['cleaned'][i] = flags['cleaned'][i]
            pt['gaia_clean_warning'][i] = flags['gaia_clean_warning'][i]
            if flags['cleaned'][i]:
                method[i] = 2
                star_model[i] = np.nan_to_num(before[row] - flux[i], nan=0.0)
                total = np.nansum(np.where(np.isfinite(stellar[i]), stellar[i], 0.0))
                pt['gaia_frac'][i] = star_model[i].sum() / total if total > 0 else np.nan
    pt['gaia_clean_method'] = method


def archive_mw_component(source, dap_path, model_path, component, pt, observed, mw_model,
                         model_rows, source_model_header, foreground_tables, precision, scale,
                         star_model=None, star_error=False):
    """Append the subtracted first-pass MW data to the completed LV refit.

    After the LV refit the official product retains the original spectrum and the subtracted
    foreground model. The subtracted Gaia star spectra are added to the refit continuum model
    (``model_spec``, and ``mod_joint_spec`` when present), so that it describes the observed
    spectrum.

    Parameters
    ----------
    source : str or pathlib.Path
        Original exposure or DAP product used in the refit.
    dap_path : str or pathlib.Path
        Original exposure or DAP product used in the refit.
    model_path : str or pathlib.Path
        Companion MODEL FITS path.
    component : int
        Gas component number identifying the associated measurements.
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    observed : array-like
        Original or foreground model flux density by fiber and wavelength.
    mw_model : array-like
        Original or foreground model flux density by fiber and wavelength.
    model_rows : array-like
        Mapping of pointing rows to spectral model rows.
    source_model_header : astropy.io.fits.Header
        FITS metadata copied into the derived product.
    foreground_tables : dict
        Remeasured NP, PM, PEK, and BEST tables in first-pass PT order.
    precision : int
        Output table precision in bits.
    scale : float
        Multiplier from MODEL flux density to the DAP fit units.
    star_model : array-like, optional
        Subtracted Gaia star spectra in first-pass PT order, same units as ``observed``
        (zero outside the cleaned fibers). None with the template method, whose products
        keep the first-pass ``gaia_frac`` and do not include the stars in the model.
    star_error : bool
        The error of the template fit of the star was added in some fiber.

    Raises
    ------
    ValueError
        Reported for ``First-pass and LV refit PT must contain the same unique fiber IDs``,
        ``f'{hdu.name} has duplicate or unmatched fiber IDs'``, ``f'LV refit already
        contains {name}'``, ``First-pass and LV refit MODEL grids or units differ``, ``f'LV
        refit MODEL already contains {model_name}'``.

    Notes
    -----
    Stages the revised DAP and MODEL products with the archived foreground component.
    """
    component_suffix = f'_C{component:02d}'
    emission_extension = re.compile(r'((?:NP|PM|PEK|BEST)_ELINES_[BRI])(?:_(\d+))?(_C\d{2})')
    model_name = MODEL_COMPONENT_NAMES['gas_model_second']
    first_ids = np.asarray(pt['id'], dtype=str)
    with (fits.open(source) as first, fits.open(dap_path) as dap,
          fits.open(model_path, memmap=False) as model):
        refit_pt = dap['PT']
        refit_ids = np.asarray(refit_pt.data['id'], dtype=str)
        first_index = {key: i for i, key in enumerate(first_ids)}
        refit_index = {key: i for i, key in enumerate(refit_ids)}
        if (len(first_index) != len(first_ids) or len(refit_index) != len(refit_ids)
                or first_index.keys() != refit_index.keys()):
            raise ValueError('First-pass and LV refit PT must contain the same unique fiber IDs')
        order = np.array([first_index[key] for key in refit_ids], dtype=int)

        for hdu in first:
            match = emission_extension.fullmatch(hdu.name)
            if not match or match[3] != component_suffix:
                continue
            name = 'FIRSTPASS_' + compact_extension_name(match[1], int(match[2] or 1), 2)
            ids = np.asarray(hdu.data['id'], dtype=str)
            if len(set(ids)) != len(ids) or not set(ids).issubset(refit_index):
                raise ValueError(f'{hdu.name} has duplicate or unmatched fiber IDs')
            # Secondary tables can be sparse. Keep exactly their existing rows.
            rows = np.argsort([refit_index[key] for key in ids])
            if name in dap:
                raise ValueError(f'LV refit already contains {name}')
            copied = fits.BinTableHDU(data=hdu.data[rows], header=hdu.header.copy(), name=name)
            if component != 2:
                for column in tuple(copied.columns.names):
                    if column.endswith(component_suffix):
                        copied.columns.change_name(column, column.removesuffix(component_suffix) + '_C02')
            copied.header['MW'] = True
            copied.header['MWCOMP'] = component
            copied.header.add_history('First-pass measurements of the MW component.')
            dap.append(copied)

        for method, measurements in foreground_tables.items():
            if not np.array_equal(np.asarray(measurements['id'], dtype=str), first_ids):
                raise ValueError(f'{method} foreground measurements are out of PT order')
            aligned = measurements[order]
            aligned['id_fib'] = np.arange(len(refit_ids), dtype=np.int64)
            for band, table in zip('BRI', split_fe_table(aligned)):
                stem = f'{method}_ELINES_{band}'
                for name in table.colnames:
                    output_name = component_column(name, 2)
                    if output_name != name:
                        table.rename_column(name, output_name)
                for chunk, hdu in enumerate(split_fits_emission_hdus(table, stem), 1):
                    hdu.name = compact_extension_name(stem, chunk, 2)
                    if hdu.name in dap:
                        raise ValueError(f'LV refit already contains {hdu.name}')
                    hdu.header['MW'] = True
                    hdu.header['MWMETH'] = ('REMEASURED', 'Gas fit to the subtracted MW plane')
                    hdu.header['MWERR'] = (
                        ('OBS+FGVAR+STAR', 'Observed, MW and Gaia-star variance') if star_error
                        else ('OBS+FGVAR', 'Observed and MW-model variance'))
                    hdu.header['MWEWREF'] = ('FIRSTPASS', 'First-pass stellar model')
                    hdu.header['MWFSCALE'] = (scale, 'MODEL flux density to DAP fit units')
                    hdu.header.add_history('Fits use unmasked samples with positive cleaned variance.')
                    hdu.header.add_history(
                        'Observed, MW-model and Gaia-star errors added in quadrature.' if star_error
                        else 'Observed and MW-model errors added in quadrature.')
                    dap.append(cast_output_table(hdu, precision))

        second = model_rows[order].astype(np.uint8)
        if 'second' in refit_pt.columns.names:
            refit_pt.data['second'] = second
        else:
            flag = fits.Column(name='second', format='B', array=second)
            dap['PT'] = fits.BinTableHDU.from_columns(
                refit_pt.columns + fits.ColDefs([flag]), header=refit_pt.header, name='PT')

        refit_pt = dap['PT']
        flags = []
        columns = [('gaia_mw_star', 'L'), ('cleaned', 'L'), ('gaia_clean_warning', 'I')]
        if star_model is not None:
            columns += [('gaia_frac', 'D')]
            if 'gaia_clean_method' in pt.colnames:
                columns += [('gaia_clean_method', 'I')]
        for name, fmt in columns:
            if name in refit_pt.columns.names:
                refit_pt.data[name] = pt[name][order]
            else:
                flags.append(fits.Column(name=name, format=fmt, array=pt[name][order]))
        if flags:
            dap['PT'] = fits.BinTableHDU.from_columns(
                refit_pt.columns + fits.ColDefs(flags), header=refit_pt.header, name='PT')
        # Owner 2026-12-20: gaia_frac from the first-pass star guess, also in GAIA_FIBER.
        if star_model is not None and 'GAIA_FIBER' in dap and 'gaia_frac' in dap['GAIA_FIBER'].columns.names:
            guess_frac = dict(zip(np.asarray(pt['fiberid']), np.asarray(pt['gaia_frac'], float)))
            table = dap['GAIA_FIBER'].data
            table['gaia_frac'] = [guess_frac.get(fiber, np.nan) for fiber in table['fiberid']]

        image = model[0]
        if (image.data.shape[1:] != mw_model.shape or
                any(image.header.get(key) != source_model_header.get(key)
                    for key in ('CRVAL1', 'CRPIX1', 'CDELT1', 'CTYPE1', 'CUNIT1', 'BUNIT'))):
            raise ValueError('First-pass and LV refit MODEL grids or units differ')
        nplanes = len(image.data)
        planes = {image.header.get(f'NAME{i}'): i for i in range(nplanes)}
        if model_name in planes:
            raise ValueError(f'LV refit MODEL already contains {model_name}')
        data = np.concatenate((image.data, mw_model[order][None]), axis=0)
        data[planes['org_spec']] = observed[order]
        if star_model is not None:
            # Owner 2026-12-20: the refit continuum model plus the subtracted Gaia stars.
            for name in ('model_spec', 'mod_joint_spec'):
                if name in planes:
                    data[planes[name]] = data[planes[name]] + star_model[order]
        if 'res_joint_spec' in planes:
            data[planes['res_joint_spec']] = (
                data[planes['org_spec']] - data[planes['mod_joint_spec']] - data[nplanes])
        image.data = data
        image.header.add_history('Archived MW plane includes the interpolated foreground.')
        image.header[f'NAME{nplanes}'] = model_name
        image.header[f'CONTENT{nplanes}'] = (model_name, 'Contents of this MODEL plane')
        for product in (dap, model):
            product[0].header['MWRESULT'] = 2
            product[0].header['MWSRC'] = relpath(source.resolve(), dap_path.parent)
            product[0].header['MWCOMP'] = component
            product[0].header['MWMETH'] = ('REMEASURED', 'C02 gas fit to the subtracted MW plane')

        with TemporaryDirectory(dir=dap_path.parent) as tmp:
            staged_dap = Path(tmp) / dap_path.name
            staged_model = Path(tmp) / model_path.name
            dap.writeto(staged_dap)
            model.writeto(staged_model)
            staged_model.replace(model_path)
            staged_dap.replace(dap_path)


def main(argv=None):
    """The Local Volume command selects the foreground component, cleans the frame and starts the
    galaxy refit.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line tokens for this invocation. Defaults to ``None``.

    Returns
    -------
    int
        Command exit status, zero for success.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dap_file', type=Path)
    parser.add_argument('config_yaml', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--catalog-cache', type=Path, required=True)
    args = parser.parse_args(argv)
    yaml_config = yaml.safe_load(args.config_yaml.read_text())
    star_method, star_chi2_factor = star_cleaning_settings(yaml_config)
    with fits.open(args.dap_file) as hdus:
        header = hdus[0].header
        target = str(header.get('OBJECT', '')).strip()
        if not target:
            parser.error('Input DAP has no OBJECT name')
        seed_catalog = CATALOG
        if not seed_catalog.is_file() and yaml_config.get('lvmdap_dir'):
            seed_catalog = Path(yaml_config['lvmdap_dir']) / '_legacy' / CATALOG.name
        z = galaxy_redshift(target, args.catalog_cache, seed_catalog)
        if z is None:
            print(f'{target}: outside the Local Volume target selection')
            return 0
        pt = Table(hdus['PT'].data)
        info = {str(row['param']): yaml.safe_load(row['value_yaml'])
                if 'value_yaml' in hdus['INFO'].columns.names else str(row['value'])
                for row in hdus['INFO'].data}
        measurements = read_DAP_file(args.dap_file)
        index = {str(key): i for i, key in enumerate(measurements['id'])}
        measurements = measurements[[index[str(key)] for key in pt['id']]]
        component = mw_component(header, hdus, pt, measurements)
        star_chi2 = None
        if star_method == 'guess' and star_chi2_factor is not None:
            star_chi2 = neighbor_chi2_limit(Table(hdus['RSP'].data), pt['id'], star_chi2_factor)

    original = info.get('lvm_file')
    if not original:
        parser.error('Input DAP does not record its original lvmSFrame path')
    for key in ('nx_range', 'ny_range'):
        selected_range = info.get(key)
        if isinstance(selected_range, str):
            selected_range = None if selected_range == 'None' else yaml.safe_load(selected_range)
        yaml_config[key] = selected_range
    with fits.open(original) as hdus:
        input_header = hdus[0].header
        slit = hdus['SLITMAP'].data
        rows = np.arange(len(slit))[slice(*(yaml_config['ny_range'] or (None, None)))]
        rows = rows[(slit['targettype'][rows] == 'science') & (slit['fibstatus'][rows] == 0)]
        if not np.array_equal(slit['fiberid'][rows], np.asarray(pt['fiberid'])):
            parser.error('Original lvmSFrame fiber order does not match the DAP pointing table')
        columns = slice(*(yaml_config['nx_range'] or (None, None)))
        lsf = hdus['LSF'].data[rows, columns] / 2.354
        seeing = input_header.get('GDRCOADD FWHMMED')
        if not isinstance(seeing, (int, float)) or not np.isfinite(seeing) or seeing <= 0:
            seeing = float(info.get('gaia_star_seeing_arcsec', 2.0))

    label = re.sub(r'.dap.fits(?:.gz)?$', '', args.dap_file.name)
    suffix = '.fits.gz' if args.dap_file.name.endswith('.gz') else '.fits'
    model_path = args.dap_file.with_name(f'{label}.model{suffix}')
    with fits.open(model_path) as hdus:
        header = hdus[0].header.copy()
        planes = {header[f'NAME{i}']: i for i in range(len(hdus[0].data))}
        mw_plane = f'gas_model_best_C{component:02d}'
        if mw_plane not in planes:
            parser.error(f'Missing {mw_plane} in {model_path}')
        observed = np.asarray(hdus[0].data[planes['org_spec']], dtype=float)
        if observed.shape[0] != len(pt):
            parser.error('DAP pointing table and MODEL have different row counts')
        mw_model = hdus[0].data[planes[mw_plane]].copy()
        bad = np.asarray(hdus['MASK'].data, dtype=bool)
        variance = np.asarray(hdus['ERROR'].data, dtype=float)**2
        wave = header['CRVAL1'] + (np.arange(observed.shape[1]) + 1 - header['CRPIX1']) * header['CDELT1']
        stellar = hdus[0].data[planes['model_spec']]
        lo, hi = sorted((np.argmin(np.abs(wave - 6300.0)), np.argmin(np.abs(wave - 6800.0))))
        band = slice(lo, hi)
        if 'res_joint_spec' in planes:
            residual = hdus[0].data[planes['res_joint_spec'], :, band]
        else:
            residual = observed[:, band] - stellar[:, band]
            for name in ('gas_model_best_C01', 'gas_model_best_C02'):
                if name in planes:
                    residual -= hdus[0].data[planes[name], :, band]

    if lsf.shape != observed.shape:
        parser.error('Original lvmSFrame LSF shape does not match the DAP MODEL')
    model_rows = (np.asarray(pt['second']) == 1 if component == 2 and 'second' in pt.colnames
                  else np.ones(len(pt), dtype=bool))
    model_rows &= (~bad).any(axis=1)
    mw_variance = np.zeros_like(variance)
    mw_bad = bad.copy()
    first_sigma = info.get('sigma', yaml_config.get('sigma'))
    first_sigma_gas = info.get('sigma_gas', yaml_config.get('sigma-gas', np.nan))
    sigma_limits = (float(first_sigma[3]), float(first_sigma_gas))
    kept, dropped = subtract_line_groups(
        wave, mw_model, np.sqrt(variance), mw_variance, mw_bad, measurements, component,
        float(info.get('flux_scaling', 1e16)), model_rows, lsf, sigma_limits,
        n_resolution=float(yaml_config.get('line_group_n_resolution', 3.0)),
        n_width=float(yaml_config.get('line_group_window_n_sigma', 3.0)),
        n_sigma=float(yaml_config.get('lv_clean_subtract_n_sigma', 2.0)))
    print(f'# LV foreground line groups: {kept} subtracted, {dropped} below threshold')
    galaxy, halpha_velocity = galaxy_mask(
        wave, observed, stellar, residual, mw_model, np.sqrt(variance + mw_variance),
        mw_bad, lsf, band, z, float(info.get('velocity_tolerance', 100.0)))
    background = model_rows & ~galaxy
    if galaxy.any() and not background.any():
        parser.error('No MW background fibers outside the detected galaxy region')
    interpolated, missing = interpolate_mw_background(
        mw_model, mw_variance, mw_bad, background, galaxy)
    print(f'# LV foreground: {np.count_nonzero(galaxy)} galaxy fibers, '
          f'{np.count_nonzero(background)} MW donor fibers, '
          f'{missing} wavelength samples without donors')
    bad |= mw_bad
    model_rows |= interpolated
    flux = observed - mw_model
    variance += mw_variance
    error = np.sqrt(variance)
    cache_name = info.get('gaia_catalog_cache')
    cache_query = info.get('gaia_query')
    if not cache_name or not cache_query:
        parser.error('Input DAP has no recorded Gaia catalog')
    cache_dir = info.get('gaia_cache_dir')
    if cache_dir in (None, '', 'None'):
        cache_dir = '~/.cache/lvmdap/gaia/gaiadr4'
    cache_dir = Path(cache_dir).expanduser()
    stars = gaia_live.cached(cache_dir / cache_name, cache_query)
    if stars is None:
        parser.error(f'No matching Gaia catalog in {cache_dir / cache_name}')
    rest = np.asarray(read_tab_EL(info['emission_lines_file_long'])['wl'])
    mw_velocity_column = f'vel_Halpha_6562.85_best_C{component:02d}'
    mw_redshift = np.full(len(pt), np.nan)
    if mw_velocity_column in measurements.colnames:
        mw_redshift = np.ma.asarray(
            measurements[mw_velocity_column], dtype=float).filled(np.nan) / C_KMS
    mw_prior = info.get('gas_prior_redshift')
    if mw_prior is None:
        mw_prior = info['redshift'][0]

    def star_emission_mask(i):
        galaxy_z = halpha_velocity[i] / C_KMS if np.isfinite(halpha_velocity[i]) else z
        mask = catalogue_prior_mask(wave, lsf[i], rest, galaxy_z)
        mask |= catalogue_prior_mask(wave, lsf[i], rest, z)
        mw_z = mw_redshift[i] if np.isfinite(mw_redshift[i]) else mw_prior
        return mask | catalogue_prior_mask(wave, lsf[i], rest, mw_z)

    def template_fit(flags, only=None):
        clean_gaia_star_fibers(
            original, stars, flags, flux, error, bad, seeing, method='subtract',
            wave=wave, rsp_file=info['rsp_file'], emission_mask=star_emission_mask,
            verbose=bool(info.get('verbose', False)), only=only)

    # Owner 2026-12-30: both methods are available; the default is the star guess (owner 2026-12-20,
    # first-pass stellar models), optionally with the template for badly fitted neighbors.
    if star_method == 'template':
        star_model = None
        template_fit(pt)
        star_error = True
    else:
        star_model, fallback = subtract_star_guess(
            original, stars, pt, flux, stellar, seeing,
            min_catalogue_fraction=float(yaml_config.get('lv_star_min_gaia_frac', 0.1)),
            chi2=star_chi2)
        template_star_fallback(template_fit, fallback, pt, flux, stellar, star_model)
        star_error = bool((np.asarray(pt['gaia_clean_method']) == 2).any())
    flux[bad] = error[bad] = np.nan

    foreground_tables = measure_mw_foreground(
        wave, mw_model, error**2, bad, lsf, stellar, pt,
        {**info, 'sigma': first_sigma, 'sigma_gas': first_sigma_gas,
         'fiber_workers': yaml_config.get('fiber_workers', info.get('fiber_workers', 1))})

    out = args.output_dir.resolve()
    if out == args.dap_file.resolve().parent:
        parser.error('Output directory must differ from the first-pass DAP directory')
    out.mkdir(parents=True, exist_ok=True)
    clean_rss = out / f'{label}.clean{suffix}'
    run_yaml = out / f'{label}.yaml'
    half_width = 500.0 / C_KMS
    yaml_config['output_path'] = str(out)
    yaml_config['in_rss'] = False
    yaml_config.update(secondary=False, multicomp_refine=False, multicomp_forced=False)
    yaml_config.update(gas_prior_source='LV', gas_prior_redshift=z,
                       gas_map_velocity_half_range_kms=500.0,
                       auto_z_min=z - half_width, auto_z_max=z + half_width)
    # Owner 2027-01-01: the stellar velocities use the same range; a value already in the YAML is kept.
    if yaml_config.get('stellar_velocity_tolerance') is None:
        yaml_config['stellar_velocity_tolerance'] = 500.0
    yaml_config['redshift'] = [z, yaml_config['redshift'][1], z - half_width, z + half_width]
    yaml_config['sigma'] = [yaml_config['sigma'][0], 10.0, yaml_config['sigma'][2], 300.0]
    yaml_config['SN_CUT_ST'] = 0.5 * float(yaml_config['SN_CUT'])
    # The refit integrated spectrum is built from the galaxy fibers only.
    if galaxy.any():
        yaml_config['integrated_fiberids'] = [int(f) for f in np.asarray(pt['fiberid'])[galaxy]]
    # Fibers with a Gaia MW star that was not cleaned: excluded when the LV refit picks
    # the brightest continuum spectrum (owner 2026-12-19).
    if 'gaia_clean_warning' in pt.colnames:
        warning = np.asarray(pt['gaia_clean_warning']) != 0
        yaml_config['gaia_uncleaned_fiberids'] = [int(f) for f in np.asarray(pt['fiberid'])[warning]]
    footprint = info.get('gaia_footprint')
    yaml_config['gaia_footprint'] = original if footprint in (None, '', 'None') else footprint
    write_clean_frame(original, clean_rss, pt, flux, error, wave,
                      yaml_config['nx_range'], yaml_config['ny_range'])
    with run_yaml.open('w') as stream:
        yaml.safe_dump(yaml_config, stream, sort_keys=False)
    returncode = subprocess.run(['lvm-dap-conf', str(clean_rss), label, str(run_yaml)]).returncode
    if returncode:
        return returncode
    refit_suffix = '.fits.gz' if str_to_bool(yaml_config.get('gzip', False)) else '.fits'
    archive_mw_component(args.dap_file, out / f'{label}.dap{refit_suffix}',
                         out / f'{label}.model{refit_suffix}', component, pt,
                         observed, mw_model, model_rows, header, foreground_tables,
                         resolve_output_precision(yaml_config.get('output_float_precision', 64)),
                         float(info.get('flux_scaling', 1e16)), star_model=star_model,
                         star_error=star_error)
    if int(yaml_config.get('do_plots', 0)) == 1:
        # Use the same values published to the DAP tables, including storage precision.
        try:
            map_table = read_DAP_file(out / f'{label}.dap{refit_suffix}')
            keys = tuple(f'flux_{line}_best_C02' for line in
                         ('[NII]_6583.45', 'Halpha_6562.85', '[OIII]_5006.84'))
            bin_size = input_header.get('BINNED', 1) or 1
            map_plot_DAP(
                map_table, line=keys[1], title='Subtracted MW Hα flux (C02)',
                bin_size=bin_size, filename=f'{label}_{keys[1]}',
                cmap='plasma', fsize=8, figs_dir=out,
                fig_type=yaml_config.get('out_plot_format', 'png'), gamma=0.3,
                include_nonpositive=True)
            map_plot_DAP_rgb(
                map_table, rgb_key=keys, rgb_scale=(1, 1, 6), bin_size=bin_size,
                titles=('[NII] MW', r'H$\alpha$ MW', '[OIII] MW'),
                filename=f'{label}_C02', fsize=6, figs_dir=out, gamma=0.35,
                fs=15, include_nonpositive=True)
        except Exception as exc:
            print(f'# Unable to plot the remeasured MW foreground: {exc}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
