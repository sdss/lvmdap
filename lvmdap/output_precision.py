"""Optional FITS binary-table storage precision for DAP products."""

import re

from astropy.io import fits
import numpy as np


def resolve_output_precision(value):
    if value in (32, '32'):
        return 32
    if value in (64, '64'):
        return 64
    raise ValueError('output_float_precision must be 32 or 64')


def keep_double(name):
    """Retain absolute positions, wavelength coordinates, epochs and redshifts."""
    key = name.lower()
    tokens = set(key.split('_'))
    return (
        bool(tokens & {'ra', 'dec', 'wl', 'wave', 'wavelength', 'lambda',
                       'mjd', 'jd', 'time', 'epoch', 'redshift', 'z'})
        or key.startswith(('wavelength', 'redshift', 'mjd'))
        or bool(re.search(r'_z(?![a-z]{2})', key))
    )


def cast_output_table(hdu, precision):
    """Return a writable table HDU at the requested storage precision."""
    if precision == 64 or not isinstance(hdu, fits.BinTableHDU):
        return hdu
    columns = []
    changed = False
    for column in hdu.columns:
        match = re.fullmatch(r'(\d*)D', str(column.format))
        if match and not keep_double(column.name):
            replacement = column.copy()
            replacement.format = fits.Column(format=match[1] + 'E').format
            replacement.array = np.asarray(hdu.data[column.name], dtype=np.float32)
            columns.append(replacement)
            changed = True
        else:
            columns.append(column)
    if not changed:
        return hdu
    return fits.BinTableHDU.from_columns(columns, header=hdu.header.copy())


def write_dap_tables(hdus, path, precision):
    """Cast at the output boundary, without mutating the fitting tables."""
    if precision == 32:
        hdus = fits.HDUList([cast_output_table(hdu, precision) for hdu in hdus])
    hdus.writeto(path, overwrite=True)
