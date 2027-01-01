"""FITS serialization for full and compact DAP products.

The writers assign component suffixes, select columns and planes, and label the FITS
product version.
"""

import re

from astropy.io import fits
from astropy.table import Table, vstack
import numpy as np


from lvmdap import __version__


PRODUCT_VERSION = '2.1.7'
COMPONENT_PRODUCT_VERSIONS = frozenset(('2.0', '2.1.3', '2.1.5', PRODUCT_VERSION))
IDENTIFIERS = ('id', 'id_fib', 'fiberid', 'ID')
EMISSION_EXTENSION = re.compile(r'(NP|PM|PEK|BEST)_ELINES_[BRI](_SEC)?(\d*)')
MEASUREMENT = re.compile(
    r'(?:e_)?(?:flux|vel|disp|EW|sigma_kms)_|(?:best_method|valid|blend|degen|fbound|rbound|X_sq|RMS)_',
    re.IGNORECASE,
)
COMPACT_MODEL_PLANES = ('org_spec', 'model_spec', 'gas_model_best', 'gas_model_second')
MODEL_COMPONENT_NAMES = {
    'gas_model_NP': 'gas_model_NP_C01',
    'gas_model_PM': 'gas_model_PM_C01',
    'gas_model_PEK': 'gas_model_PEK_C01',
    'gas_model_best': 'gas_model_best_C01',
    'gas_model_second': 'gas_model_best_C02',
    'gas_model_forced': 'gas_model_forced_C02',
    'gas_model_best_seq': 'gas_model_best_seq_C01',
    'gas_model_second_seq': 'gas_model_best_seq_C02',
    'mod_primary_best': 'mod_primary_best_C01',
}
MODEL_INTERNAL_NAMES = {new: old for old, new in MODEL_COMPONENT_NAMES.items()}
MODEL_CONTENT = {'org_spec': 'observed', 'model_spec': 'stellar'}


def combined_secondary_best(direct, forced, pointing):
    """Add forced measurements to the serialized BEST table only.

    During product assembly, align detected and forced measurements with their parent fibers.

    Parameters
    ----------
    direct : astropy.table.Table
        Detected or forced secondary measurements to merge in pointing order.
    forced : astropy.table.Table
        Detected or forced secondary measurements to merge in pointing order.
    pointing : astropy.table.Table
        Pointing table defining fiber order.

    Returns
    -------
    astropy.table.Table
        Secondary measurements in pointing order combining direct and forced rows.
    """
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
    """Resolve the requested FITS product profile.

    Uses the explicit compact or full choice when present and applies the existing
    debug-dependent default.

    Parameters
    ----------
    value : str
        Requested output profile, compact or full.
    debug : bool
        Select full diagnostics when the profile is unspecified.

    Returns
    -------
    str
        Resolved full or compact product profile.

    Raises
    ------
    ValueError
        Reported for ``output_profile must be full or compact``.
    """
    if value is None:
        return 'full' if debug else 'compact'
    if value not in ('full', 'compact'):
        raise ValueError('output_profile must be full or compact')
    return value


def stamp_product(header, profile):
    """Stamp the schema version and effective profile into a FITS header.

    The output reader uses these cards to identify the layout.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    profile : str
        Named product profile used when selecting the written fields.

    Notes
    -----
    May modify ``header`` in place.
    """
    header['PRODVER'] = (PRODUCT_VERSION, 'DAP FITS product schema version')
    header['OUTPROF'] = (profile, 'Effective DAP output profile')


def compact_measurement(name):
    """Decide whether a measurement column belongs in a compact table.

    Uses the supported field categories and compact-product exclusions.

    Parameters
    ----------
    name : str
        Field or extension identifier used to label the output.

    Returns
    -------
    bool
        Whether the measurement belongs in compact output.
    """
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
    """Form the serialized column name for a component measurement.

    Identifier fields retain their original names while measurements receive a component
    suffix.

    Parameters
    ----------
    name : str
        Field or extension identifier used to label the output.
    component : int
        Gas component number identifying the associated measurements.

    Returns
    -------
    str
        Column or extension name in the requested product naming convention.
    """
    if name in IDENTIFIERS:
        return name
    return f"{name.removesuffix('_sec') if component == 2 else name}_C{component:02d}"


def legacy_component_column(name):
    """Map a component-tagged column to its legacy name.

    This conversion restores the earlier secondary column suffix. Not called within lvmdap.

    This translation is used for consumers of the earlier column layout.

    Parameters
    ----------
    name : str
        Field or extension identifier used to label the output.

    Returns
    -------
    str
        Column or extension name in the requested product naming convention.
    """
    if name.endswith('_c01'):
        return name[:-4]
    if name.endswith('_c02'):
        return name[:-4] + '_sec'
    return name


def compact_extension_name(stem, chunk, component):
    """Build a FITS name for an emission-band extension chunk.

    The name identifies the method, chunk number and component.

    Parameters
    ----------
    stem : str
        Extension family before chunk and component numbering.
    chunk : int
        Sequence number within the split table.
    component : int
        Gas component number identifying the associated measurements.

    Returns
    -------
    str
        Column or extension name in the requested product naming convention.
    """
    return f'{stem}_{chunk}_C{component:02d}'


def component_extension(name, match):
    """Resolve the serialized extension name and component number.

    Uses the parsed legacy extension name to identify the component and the chunk.

    Parameters
    ----------
    name : str
        Original measurement extension name.
    match : re.Match
        Parsed extension name with band and component information.

    Returns
    -------
    tuple
        Component-tagged extension name and associated component information.
    """
    component = 2 if match[2] else 1
    stem = name[:match.start(2)] if match[2] else name[:match.start(3)]
    return compact_extension_name(stem, int(match[3] or 1), component), component


def product_parameter_tables(tables, profile):
    """Select and name tables for the requested parameter product.

    Applies compact column selection and split FITS extension rules.

    Parameters
    ----------
    tables : dict
        Parameter tables keyed by product extension.
    profile : str
        Named product profile used when selecting the written fields.

    Returns
    -------
    dict
        Parameter tables organized by output extension.
    """
    result = {}
    for name, table in tables.items():
        match = EMISSION_EXTENSION.fullmatch(name)
        if match:
            name, component = component_extension(name, match)
            if profile == 'compact' and (match[1] == 'PM' or (component == 2 and not len(table))):
                continue
            identifiers = [col for col in IDENTIFIERS if col in table.colnames]
            columns = [col for col in table.colnames if col not in identifiers]
            capacity = 999 - len(identifiers)
            for offset in range(0, max(1, len(columns)), capacity):
                measurements = columns[offset:offset + capacity]
                if profile == 'compact':
                    measurements = [col for col in measurements if compact_measurement(col)]
                subset = table[identifiers + measurements]
                for col in measurements:
                    subset.rename_column(col, component_column(col, component))
                stem = name.rsplit('_', 2)[0]
                result[compact_extension_name(stem, offset // capacity + 1, component)] = subset
            continue
        elif profile == 'compact' and name not in ('PT_MAP', 'RSP', 'COEFFS'):
            continue
        result[name] = table
    return result


def compact_average_rows(sources, parameters):
    """Select the summary statistics included in compact products.

    Uses the source and parameter names to exclude verbose diagnostics.

    Parameters
    ----------
    sources : sequence
        Source extensions or parameter identifiers retained in compact statistics.
    parameters : sequence
        Source extensions or parameter identifiers retained in compact statistics.

    Returns
    -------
    ndarray of bool
        Statistics rows retained in the compact product.
    """
    source = np.char.strip(sources.astype(str))
    parameter = np.char.strip(parameters.astype(str))
    return ((source != 'PM') & ~np.char.startswith(parameter, 'X_sq')
            & ~np.char.startswith(parameter, 'RMS') & ~np.char.endswith(parameter, '_seq'))


def dap_product_hdus(hdus, profile):
    """Select the serialized product without mutating its measurement tables.

    The exposure writer applies component naming and output-profile selection before FITS
    serialization.

    Parameters
    ----------
    hdus : sequence
        FITS extensions to assemble in the product.
    profile : str
        Named product profile used when selecting the written fields.

    Returns
    -------
    fits.HDUList
        Ordered extensions ready to serialize as the DAP product.
    """
    stamp_product(hdus[0].header, profile)
    result = [hdus[0]]
    keep = {'PT', 'RSP', 'COEFFS', 'INFO', 'GAIA_FIBER', 'GAIA_PT', 'GAIA_STARS', 'NVALID', 'BADPIX', 'FORCED_SEC'}
    for hdu in hdus[1:]:
        match = EMISSION_EXTENSION.fullmatch(hdu.name)
        if match:
            name, component = component_extension(hdu.name, match)
            if profile == 'compact' and (match[1] == 'PM' or (component == 2 and not len(hdu.data))):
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
                for col in hdu.columns if profile == 'full' or compact_measurement(col.name)
            ]
            compact = fits.BinTableHDU.from_columns(
                columns, header=hdu.header.copy(), name=name)
            if 'MWRESULT' in hdus[0].header:
                compact.header['MW'] = int(hdus[0].header['MWRESULT']) == component
            result.append(compact)
        elif profile == 'compact' and hdu.name == 'AVG_PARAM_STATS':
            rows = compact_average_rows(hdu.data['source'], hdu.data['parameter'])
            result.append(fits.BinTableHDU(hdu.data[rows], header=hdu.header.copy()))
        elif profile == 'full' or hdu.name in keep:
            result.append(hdu)
    return fits.HDUList(result)


def model_product_hdus(data, header, error, mask, profile, *, secondary_accepted=True):
    """Create a full or compact MODEL FITS product.

    Selects the profile-specific planes, labels component names, and adds the error and
    pixel-mask images.

    Parameters
    ----------
    data : array-like
        Spectral model planes with fiber and wavelength axes.
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    error : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    mask : ndarray of bool
        Invalid spectral samples, aligned with the flux array.
    profile : str
        Named product profile used when selecting the written fields.
    secondary_accepted : bool
        Include the secondary gas plane when selecting compact channels. Defaults to ``True``.

    Returns
    -------
    astropy.io.fits.HDUList
        Primary spectral model image plus ERROR and MASK extensions for the selected
        profile.

    Raises
    ------
    ValueError
        Reported for ``Compact MODEL needs observed, stellar, and primary BEST planes``.

    Notes
    -----
    May modify ``header`` in place.
    """
    header = header.copy()
    stamp_product(header, profile)
    error_hdu = fits.ImageHDU(error, name='ERROR')
    names = {header[f'NAME{i}']: i for i in range(len(data)) if f'NAME{i}' in header}
    if profile == 'compact':
        required = COMPACT_MODEL_PLANES[:3]
        if any(name not in names for name in required):
            raise ValueError('Compact MODEL needs observed, stellar, and primary BEST planes')
        selected = COMPACT_MODEL_PLANES if secondary_accepted else required
        selected += ('gas_model_forced',)
        planes = [(names[name], name) for name in selected if name in names]
        data = data[[index for index, _ in planes]]
    else:
        planes = [(index, name) for name, index in names.items()]
    for key in list(header):
        if re.fullmatch(r'(?:NAME|CONTENT)\d+', key):
            del header[key]
    for output_index, (input_index, name) in enumerate(planes):
        index = output_index if profile == 'compact' else input_index
        serialized = MODEL_COMPONENT_NAMES.get(name, name)
        header[f'NAME{index}'] = serialized
        header[f'CONTENT{index}'] = (MODEL_CONTENT.get(name, serialized),
                                     'Contents of this MODEL plane')
    if 'BUNIT' in header:
        error_hdu.header['BUNIT'] = header['BUNIT']
    error_hdu.header['CONTENT'] = 'observed_1sigma_error'
    mask_hdu = fits.ImageHDU(np.asarray(mask, dtype=np.uint8), name='MASK')
    mask_hdu.header['CONTENT'] = 'effective_bad_pixel_mask'
    return fits.HDUList([
        fits.PrimaryHDU(data=data, header=header),
        error_hdu, mask_hdu,
    ])


COMPACT_DERIVED = ('mod_joint_spec', 'res_joint_spec', 'no_gas_spec')


def compact_model_derived(data, names):
    """Calculate full-compatible channels for the selected compact MODEL samples.

    Not called within lvmdap.

    Parameters
    ----------
    data : array-like
        Spectral model planes with fiber and wavelength axes.
    names : sequence
        Plane names in storage order.

    Returns
    -------
    tuple
        Combined model, residual and gas-subtracted flux density on the original spectral
        grid.
    """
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
