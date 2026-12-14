"""Strong-line priorities for staged gas measurements.

These helpers refit affected measurements and constrain weak amplitudes using local
kinematics.
"""

import numpy as np

from lvmdap.component_scan import C_KMS, HALPHA

def blend_flags(wave, lsf, weak_rest, strong_rest, primary, components):
    """Flag long-list lines coincident with strong lines of other components.

    Component fitting identifies weak transitions contaminated by the other system before
    assigning measurement priority.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    weak_rest : array-like
        Rest wavelengths in Å of weak or strong transitions.
    strong_rest : array-like
        Rest wavelengths in Å of weak or strong transitions.
    primary : float
        Primary component velocity in km/s.
    components : array-like
        Detected velocity components in km/s for each spectrum.

    Returns
    -------
    ndarray of bool
        Weak transitions overlapping strong emission across the supplied components.
    """
    flags = np.zeros(len(weak_rest), dtype=bool)
    if not np.isfinite(primary):
        return flags
    ha_center = HALPHA * (1 + primary / C_KMS)
    ha_width = np.hypot(np.interp(ha_center, wave, lsf), ha_center * 20 / C_KMS)
    components = np.asarray(components, dtype=float)
    distinct = np.isfinite(components) & (abs(components - primary) >
                                         2.5 * ha_width * C_KMS / ha_center)
    if not distinct.any():
        return flags
    strong_centers = (np.asarray(strong_rest)[:, None] *
                      (1 + components[distinct] / C_KMS)).ravel()
    weak_centers = np.asarray(weak_rest) * (1 + primary / C_KMS)
    s = np.hypot(np.interp(strong_centers, wave, lsf), strong_centers * 20 / C_KMS)
    w = np.hypot(np.interp(weak_centers, wave, lsf), weak_centers * 20 / C_KMS)
    return np.any(abs(weak_centers[:, None] - strong_centers) <
                  2 * np.hypot(w[:, None], s), axis=1)


def heii_ratio_limit(table, suffix, ratio):
    """Identify post-fit He II limit violations using the same method’s Halpha.

    Component selection checks the measured helium flux relative to Hα before retaining a
    candidate.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    suffix : str
        Measurement method suffix appended to line column names.
    ratio : float
        Maximum allowed line ratio for the helium constraint.

    Returns
    -------
    ndarray of bool
        Table rows affected by the line-ratio limit.
    """
    helium = f'flux_HeII_6560.10{suffix}'
    halpha = f'flux_Halpha_6562.85{suffix}'
    if helium not in table.colnames or halpha not in table.colnames:
        return np.zeros(len(table), dtype=bool)
    he = np.ma.asarray(table[helium], dtype=float).filled(np.nan)
    ha = np.ma.asarray(table[halpha], dtype=float).filled(np.nan)
    limited = np.isfinite(he) & np.isfinite(ha) & (he > ratio * ha)
    return limited


def line_keys(catalog):
    """Build wide-table lookup keys for the line catalogue.

    Combines the stored identifiers and rest wavelengths.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.

    Returns
    -------
    sequence
        Measurement column keys in line catalogue order.
    """
    return [f'{line["id"]}_{float(line["wl"]):.2f}' for line in catalog]


def catalog_membership(catalog, strong):
    """Match the full line list against the strong-line list.

    The membership mask controls the fitting branch for each line.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    strong : astropy.table.Table
        Catalogue rows defining the selected transitions.

    Returns
    -------
    ndarray of bool
        Strong-line membership for each catalogue entry.
    """
    return np.any(np.abs(np.asarray(catalog['wl'])[:, None] -
                         np.asarray(strong['wl'])[None, :]) < .05, axis=1)


def clear_lines(table, keys, flags, suffix):
    """Set fields for rejected lines to undefined with no invented measurement.

    Rejected transitions must be removed from every affected method field before rebuilding
    the model.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    keys : sequence
        Line identifiers in catalogue order.
    flags : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    suffix : str
        Measurement method suffix appended to line column names.
    """
    for key, mask in zip(keys, np.asarray(flags, dtype=bool).T):
        if not mask.any():
            continue
        ending = f'_{key}{suffix}'
        for name in table.colnames:
            if not name.endswith(ending):
                continue
            column = table[name]
            if column.dtype.kind == 'f':
                column[mask] = np.nan
            elif column.dtype.kind in 'US':
                column[mask] = ''
            elif column.dtype.kind == 'b':
                column[mask] = False


def set_ratio_flag(table, suffix, ratio):
    """Record the He II ratio validity diagnostic.

    Updates the measurement table for the specified method.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    suffix : str
        Measurement method suffix appended to line column names.
    ratio : float
        Maximum allowed line ratio for the helium constraint.

    Returns
    -------
    ndarray of bool
        Table rows affected by the line-ratio limit.

    Notes
    -----
    May modify ``table`` in place.
    """
    limited = heii_ratio_limit(table, suffix, ratio)
    clear_lines(table, ['HeII_6560.10'], limited[:, None], suffix)
    table[f'limit_HeII_6560.10{suffix}'] = limited
    return limited


def np_group_seed(strong, flags):
    """Choose lines that can seed an NP cluster velocity.

    The strong-line and blend flags select usable kinematic anchors.

    Parameters
    ----------
    strong : ndarray of bool
        Strong-line membership in catalogue order.
    flags : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.

    Returns
    -------
    ndarray of bool
        Unblended seed lines retained for the group.
    """
    if (strong.any() and not strong.all()) or flags.any():
        return (strong & ~flags) if strong.any() else ~flags
    return np.zeros_like(strong)


def measure_np(wave_header, gas, errors, stellar, bad, catalog, groups, strong,
               flags, primary, halfwidth, args, row, *, direct_names=True):
    """Refit only affected groups, retaining the NP moment definition.

    Sequential primary fitting remeasures blended groups after the strong transitions have
    established the velocity.

    Parameters
    ----------
    wave_header : astropy.io.fits.Header
        FITS metadata copied into the derived product.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    groups : sequence
        Groups of catalogue line indices fitted together.
    strong : ndarray of bool
        Strong-line membership in catalogue order.
    flags : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    primary : float
        Primary component velocity in km/s.
    halfwidth : float
        Velocity search half-width in km/s.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    row : astropy.table.Table
        Single-fiber line measurements for the current component.
    direct_names : bool
        Return column names directly for per-fiber table assembly. Defaults to ``True``.

    Returns
    -------
    astropy.table.Table
        Updated single-fiber measurements with strong-line constraints applied.

    Notes
    -----
    May modify ``row`` in place.
    """
    from astropy.table import Table
    from lvmdap.flux_elines_tools import flux_elines_RSS_EW_cl
    from lvmdap.pek_tools import weighted_np_velocity
    from lvmdap.dap_core import create_elines_model_el

    header = wave_header
    if not direct_names:
        header = wave_header.copy()
        header['NAXIS2'] = 1
    catalog_keys = line_keys(catalog)
    keys = {key: j for j, key in enumerate(catalog_keys)}

    def measure(lines, velocity, spectrum):
        """Measure a selected group of NP lines on one spectrum.

        Uses the trial velocity and the shared wavelength, error and mask inputs.

        Parameters
        ----------
        lines : astropy.table.Table
            Catalogue subset selected for this measurement.
        velocity : float
            Line-of-sight velocity in km/s.
        spectrum : array-like
            Sampled flux density on the input wavelength grid, in the input spectral units.

        Returns
        -------
        astropy.table.Table
            One NP measurement row with line fluxes, kinematics, equivalent widths and errors.
        """
        data, metadata = flux_elines_RSS_EW_cl(
            spectrum[None], header, max(30, int(args.N_MC)), lines,
            np.array([velocity]), .8, eflux__wyx=errors[None],
            flux_ssp__wyx=stellar[None], w_range=args.w_range_FE, sigma_we=1.,
            template_velocity_range=min(60., halfwidth), bad_pixel_mask=bad[None],
            fixed_velocity=False, _direct_names=direct_names)
        names = metadata if direct_names else [
            f'{metadata[f"NAME{k}"]}_{metadata[f"WAVE{k}"]}'.replace(' ', '_')
            for k in range(data.shape[0])
        ]
        return Table(data.T, names=names)

    for group in groups:
        idx = np.array([keys[key] for key in line_keys(group)])
        s = strong[idx]
        use = ~flags[idx]
        seed = np_group_seed(s, flags[idx])
        if not seed.any():
            continue
        # NP of unblended strong members defines the weak-line aperture.
        first = measure(group[seed], primary, gas)
        for name in first.colnames:
            row[name] = first[name]
        if s.any() and np.any(use & ~s):
            names = line_keys(group[seed])
            v, _ = weighted_np_velocity(first, names)
            if not np.isfinite(v[0]):
                clear_lines(row, line_keys(group[~s]), np.ones((1, np.count_nonzero(~s)),bool), '')
                continue
            step1_model = create_elines_model_el(
                wave_header['CRVAL1'] + (np.arange(gas.size)+1-wave_header.get('CRPIX1',1))*wave_header['CDELT1'],
                first, dap_fwhm=1.)[0]
            weak = measure(group[use & ~s], v[0], gas-step1_model)
            for name in weak.colnames:
                row[name] = weak[name]
    clear_lines(row, catalog_keys, flags[None], '')
    return row


def fixed_group_amplitudes(wave, gas, errors, lsf, bad, stellar, group, anchor,
                           row, suffix, *, flux_lower_nsigma=None):
    """Use existing PM conditional-amplitude solver at group-local kinematics.

    The primary and secondary passes use the anchor kinematics to constrain weaker amplitudes.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    group : astropy.table.Table
        Catalogue rows defining the selected transitions.
    anchor : astropy.table.Table
        Catalogue rows defining the selected transitions.
    row : astropy.table.Table
        Single-fiber line measurements for the current component.
    suffix : str
        Measurement method suffix appended to line column names.
    flux_lower_nsigma : float
        Noise multiplier setting the lower bound on fitted line flux. Defaults to ``None``.

    Returns
    -------
    None
        This routine returns no value.

    Notes
    -----
    May modify ``row`` in place.
    """
    from lvmdap.dap_core import reconstruct_pm_from_strong

    anchor_keys = line_keys(anchor)
    cols = [name for name in row.colnames
            if any(name.endswith(f'_{key}{suffix}') for key in anchor_keys)]
    if not cols:
        return
    first = row[cols].copy()
    if suffix != '_pm':
        for name in first.colnames:
            first.rename_column(name, name.removesuffix(suffix) + '_pm')
    result = reconstruct_pm_from_strong(
        wave, gas, errors, lsf, bad, group, [group], first, stellar,
        flux_lower_nsigma=flux_lower_nsigma)
    for name in result.colnames:
        target = name.removesuffix('_pm') + suffix
        if name not in first.colnames:
            row[target] = result[name]


def fit_primary_pm(wave, gas, errors, lsf, stellar, bad, catalog, groups,
                   strong, flags, primary, width, args, row, index, *, fixed=False):
    """Refit strong lines independently, then solve weak amplitudes.

    Sequential fitting isolates strong transitions before measuring the remaining PM lines.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    errors : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    groups : sequence
        Groups of catalogue line indices fitted together.
    strong : ndarray of bool
        Strong-line membership in catalogue order.
    flags : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    primary : float
        Primary component velocity in km/s.
    width : float
        Allowed velocity excursion in km/s.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    row : astropy.table.Table
        Single-fiber line measurements for the current component.
    index : int
        Zero-based row or element selected for processing.
    fixed : bool
        Hold the primary velocity fixed during PM fitting. Defaults to ``False``.

    Returns
    -------
    astropy.table.Table
        Updated single-fiber measurements with strong-line constraints applied.

    Notes
    -----
    May modify ``row`` in place.
    """
    from lvmdap.dap_core import fit_rss_pm_clusters

    keys = {key: j for j, key in enumerate(line_keys(catalog))}
    z = primary/C_KMS
    for group in groups:
        idx = np.array([keys[k] for k in line_keys(group)])
        s = strong[idx]
        use = ~flags[idx]
        if not s.any() or s.all():
            continue
        anchors = group[s]
        first = row[['id', 'id_fib']].copy()
        fit_rss_pm_clusters(
            wave, gas, errors, lsf, stellar, [anchors], first, z, args,
            i_fib=int(index), gas_fit_halfwidth=width, gas_velocity_fixed=fixed,
            z_gas_input=z if fixed else None, bad_pixel_mask=bad)
        for name in first.colnames:
            row[name] = first[name]
        fixed_group_amplitudes(wave, gas, errors, lsf, bad, stellar,
                               group[use], anchors, row, '_pm',
                               flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None))
    clear_lines(row, line_keys(catalog), flags[None], '_pm')
    return row


def rebuild_model(wave, table, suffix):
    """Rebuild a staged model after removing rejected line templates.

    Product assembly regenerates the gas spectrum from the line measurements that survived
    selection.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    suffix : str
        Measurement method suffix appended to line column names.

    Returns
    -------
    array-like
        Reconstructed emission flux density on the observed grid.
    """
    from lvmdap.dap_core import create_elines_model_el, create_elines_model_pm

    if not suffix:
        return create_elines_model_el(wave, table)
    columns = [name for name in table.colnames
               if name.startswith(('flux_', 'vel_', 'disp_')) and name.endswith(suffix)]
    model_table = table[columns].copy()
    if suffix != '_pm':
        for name in columns:
            model_table.rename_column(name, name.removesuffix(suffix)+'_pm')
    return create_elines_model_pm(wave, model_table)
