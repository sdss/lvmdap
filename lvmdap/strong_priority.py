"""Strong-line priorities for staged gas measurements."""

import numpy as np

from lvmdap.component_scan import C_KMS, HALPHA

def blend_flags(wave, lsf, weak_rest, strong_rest, primary, components):
    """Flag long-list lines coincident with strong lines of other components."""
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
    """Identify post-fit He II limit violations using the same method’s Halpha."""
    helium = f'flux_HeII_6560.10{suffix}'
    halpha = f'flux_Halpha_6562.85{suffix}'
    if helium not in table.colnames or halpha not in table.colnames:
        return np.zeros(len(table), dtype=bool)
    he = np.ma.asarray(table[helium], dtype=float).filled(np.nan)
    ha = np.ma.asarray(table[halpha], dtype=float).filled(np.nan)
    limited = np.isfinite(he) & np.isfinite(ha) & (he > ratio * ha)
    return limited


def line_keys(catalog):
    return [f'{line["id"]}_{float(line["wl"]):.2f}' for line in catalog]


def catalog_membership(catalog, strong):
    return np.any(np.abs(np.asarray(catalog['wl'])[:, None] -
                         np.asarray(strong['wl'])[None, :]) < .05, axis=1)


def clear_lines(table, keys, flags, suffix):
    """Set fields for rejected lines to undefined with no invented measurement."""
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
    limited = heii_ratio_limit(table, suffix, ratio)
    clear_lines(table, ['HeII_6560.10'], limited[:, None], suffix)
    table[f'limit_HeII_6560.10{suffix}'] = limited
    return limited


def np_group_seed(strong, flags):
    if (strong.any() and not strong.all()) or flags.any():
        return (strong & ~flags) if strong.any() else ~flags
    return np.zeros_like(strong)


def measure_np(wave_header, gas, errors, stellar, bad, catalog, groups, strong,
               flags, primary, halfwidth, args, row, *, direct_names=True):
    """Refit only affected groups, retaining the NP moment definition."""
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
    """Use existing PM conditional-amplitude solver at group-local kinematics."""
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
    """Refit strong lines independently, then solve weak amplitudes."""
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
    """Rebuild a staged model after removing rejected line templates."""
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
