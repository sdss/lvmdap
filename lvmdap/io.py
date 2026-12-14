
"""Read tabular output from stellar population fitting.

The reader translates the fit summary text into the format used by analysis scripts.
"""

import gzip
import pandas as pd

def read_iso(filename):
    """Read isochrone values from a text model file.

    This file reader exposes the tabulated data to external analysis. Not called within
    lvmdap.

    The reader skips the fixed header and assigns labels to the tabulated model columns.

    Parameters
    ----------
    filename : str or pathlib.Path
        File path read or written by this routine.

    Returns
    -------
    pandas.DataFrame
        Table of isochrone model values with column names derived from the text header.
    """
    with gzip.open(filename, "r") as f:
        line = f.readline().decode("utf-8")
        while line.startswith("#"):
            hdr = line.replace("#","").split()
            line = f.readline().decode("utf-8")
    df = pd.read_csv(filename, sep="\s+", header=None, skiprows=31)
    df.columns = hdr
    return df
