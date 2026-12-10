"""FITS serialization for full and compact DAP products."""

import re

from astropy.io import fits
from astropy.table import Table, vstack
import numpy as np


PRODUCT_VERSION = '1.0'
IDENTIFIERS = ('id', 'id_fib', 'fiberid', 'ID')
EMISSION_EXTENSION = re.compile(r'(NP|PEK|BEST)_ELINES_[BRI](_SEC)?(\d*)')
MEASUREMENT = re.compile(
    r'(?:e_)?(?:flux|vel|disp|EW|sigma_kms)_|(?:best_method|valid|blend|fbound|X_sq|RMS)_',
    re.IGNORECASE,
)
COMPACT_MODEL_PLANES = (
    ('org_spec', 'observed'),
    ('model_spec', 'stellar'),
    ('gas_model_best', 'gas_c01'),
    ('gas_model_second', 'gas_c02'),
)


def combined_secondary_best(direct, forced, pointing):
    """Add forced measurements to the serialized BEST table only."""
    indices = np.flatnonzero(
        np.isin(forced['forced_status'], (2, 3)) & ~np.asarray(pointing['second'], bool))
    if not len(indices):
        return direct
    rows = Table({'id': pointing['id'][indices], 'id_fib': indices})
    if 'fiberid' in pointing.colnames:
        rows['fiberid'] = pointing['fiberid'][indices]
    for name in forced.colnames:
        if not name.startswith('flux_') or not name.endswith('_forced'):
            continue
        line = name.removeprefix('flux_').removesuffix('_forced')
        for field in ('flux', 'e_flux', 'vel', 'disp'):
            source = (f'{field}_{line}_forced' if field in ('flux', 'e_flux')
                      else f'forced_{field}')
            rows[f'{field}_{line}_best'] = forced[source][indices]
    if direct is None:
        return rows
    # FITS integer, logical and text columns need explicit missing values.
    fills = {'i': -1, 'u': 0, 'b': False, 'S': '', 'U': ''}
    for name in direct.colnames:
        dtype = direct[name].dtype
        if name not in rows.colnames and dtype.kind in fills:
            rows[name] = np.full(len(rows), fills[dtype.kind], dtype=dtype)
    return vstack([direct, rows], metadata_conflicts='silent')


def resolve_output_profile(value, debug):
    if value is None:
        return 'full' if debug else 'compact'
    if value not in ('full', 'compact'):
        raise ValueError('output_profile must be full or compact')
    return value


def stamp_product(header, profile):
    header['PRODVER'] = (PRODUCT_VERSION, 'DAP FITS product schema version')
    header['OUTPROF'] = (profile, 'Effective DAP output profile')


def compact_measurement(name):
    primary_name = name.removesuffix('_sec')
    return name in IDENTIFIERS or (
        MEASUREMENT.match(name)
        and primary_name.upper() not in {
            'X_SQ_NP', 'RMS_NP', 'X_SQ_PM', 'RMS_PM', 'X_SQ_PEK', 'RMS_PEK',
        }
        and not primary_name.startswith(('vel_w_', 'e_vel_w_'))
        and not primary_name.endswith(('_seq', '_raw'))
    )


def component_column(name, component):
    if name in IDENTIFIERS:
        return name
    return f"{name.removesuffix('_sec') if component == 2 else name}_c{component:02d}"


def legacy_component_column(name):
    if name.endswith('_c01'):
        return name[:-4]
    if name.endswith('_c02'):
        return name[:-4] + '_sec'
    return name


def compact_extension_name(stem, chunk, component):
    return f'{stem}_{chunk}_C{component:02d}'


def component_extension(name, match):
    component = 2 if match[2] else 1
    stem = name[:match.start(2)] if match[2] else name[:match.start(3)]
    return compact_extension_name(stem, int(match[3] or 1), component), component


def compact_parameter_tables(tables):
    result = {}
    for name, table in tables.items():
        match = EMISSION_EXTENSION.fullmatch(name)
        if match:
            name, component = component_extension(name, match)
            table = table[[col for col in table.colnames if compact_measurement(col)]]
            for col in list(table.colnames):
                table.rename_column(col, component_column(col, component))
        elif name not in ('PT_MAP', 'RSP', 'COEFFS'):
            continue
        result[name] = table
    return result


def compact_average_rows(sources, parameters):
    source = np.char.strip(sources.astype(str))
    parameter = np.char.strip(parameters.astype(str))
    return ((source != 'PM') & ~np.char.startswith(parameter, 'X_sq')
            & ~np.char.startswith(parameter, 'RMS') & ~np.char.endswith(parameter, '_seq'))


def dap_product_hdus(hdus, profile):
    """Select the serialized product without mutating its measurement tables."""
    stamp_product(hdus[0].header, profile)
    if profile == 'full':
        return hdus
    result = [hdus[0]]
    keep = {'PT', 'RSP', 'COEFFS', 'INFO', 'GAIA_FIBER', 'GAIA_PT', 'NVALID', 'BADPIX', 'FORCED_SEC'}
    for hdu in hdus[1:]:
        match = EMISSION_EXTENSION.fullmatch(hdu.name)
        if match:
            name, component = component_extension(hdu.name, match)
            if component == 2 and len(hdu.data) == 0:
                continue
            attributes = (
                'format', 'unit', 'null', 'bscale', 'bzero', 'disp', 'dim',
                'coord_type', 'coord_unit', 'coord_ref_point', 'coord_ref_value',
                'coord_inc', 'time_ref_pos',
            )
            columns = [
                fits.Column(name=component_column(col.name, component),
                            array=hdu.data[col.name],
                            **{key: getattr(col, key) for key in attributes})
                for col in hdu.columns if compact_measurement(col.name)
            ]
            compact = fits.BinTableHDU.from_columns(
                columns, header=hdu.header.copy(), name=name)
            if 'MWRESULT' in hdus[0].header:
                compact.header['MW'] = int(hdus[0].header['MWRESULT']) == component
            result.append(compact)
        elif hdu.name == 'AVG_PARAM_STATS':
            rows = compact_average_rows(hdu.data['source'], hdu.data['parameter'])
            result.append(fits.BinTableHDU(hdu.data[rows], header=hdu.header.copy()))
        elif hdu.name in keep:
            result.append(hdu)
    return fits.HDUList(result)


def model_product_hdus(data, header, error, mask, profile, *, secondary_accepted=True):
    stamp_product(header, profile)
    error_hdu = fits.ImageHDU(error, name='ERROR')
    if profile == 'full':
        return fits.HDUList([fits.PrimaryHDU(data=data, header=header), error_hdu])
    names = {header[f'NAME{i}']: i for i in range(len(data)) if f'NAME{i}' in header}
    required = [name for name, _ in COMPACT_MODEL_PLANES[:3]]
    if any(name not in names for name in required):
        raise ValueError('Compact MODEL needs observed, stellar, and primary BEST planes')
    components = COMPACT_MODEL_PLANES if secondary_accepted else COMPACT_MODEL_PLANES[:3]
    if 'gas_model_forced' in names:
        components += (('gas_model_forced', 'gas_forced_secondary'),)
    planes = [(names[name], name, content) for name, content in components if name in names]
    header = header.copy()
    for key in list(header):
        if re.fullmatch(r'NAME\d+', key):
            del header[key]
    for index, (_, name, content) in enumerate(planes):
        header[f'NAME{index}'] = name
        header[f'CONTENT{index}'] = (content, 'Contents of this MODEL plane')
    if 'BUNIT' in header:
        error_hdu.header['BUNIT'] = header['BUNIT']
    error_hdu.header['CONTENT'] = 'observed_1sigma_error'
    mask_hdu = fits.ImageHDU(np.asarray(mask, dtype=np.uint8), name='MASK')
    mask_hdu.header['CONTENT'] = 'effective_bad_pixel_mask'
    return fits.HDUList([
        fits.PrimaryHDU(data=data[[index for index, _, _ in planes]], header=header),
        error_hdu, mask_hdu,
    ])


COMPACT_DERIVED = ('mod_joint_spec', 'res_joint_spec', 'no_gas_spec')


def compact_model_derived(data, names):
    """Calculate full-compatible channels for the selected compact MODEL samples."""
    observed = data[names.index('org_spec')]
    stellar = data[names.index('model_spec')]
    primary = data[names.index('gas_model_best')]
    total = stellar + primary
    gas_subtracted = observed - primary
    if 'gas_model_second' in names:
        secondary = data[names.index('gas_model_second')]
        # Match the full writer's signed-zero behavior on primary-only samples.
        affected = secondary != 0
        total = np.where(affected, total + secondary, total)
        gas_subtracted = np.where(affected, gas_subtracted - secondary, gas_subtracted)
    return total, observed - total, gas_subtracted
