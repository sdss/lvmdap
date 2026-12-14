"""Bin an lvmSFrame into hexagonal apertures of 19 science fibers."""

import argparse

from lvmdap.bin_frame import bin_sframe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', metavar='lvmSFrame-EXPNUM.fits')
    parser.add_argument('outdir', metavar='OUTPUT_DIR')
    args = parser.parse_args(argv)
    bin_sframe(args.source, args.outdir)
