"""Bin an lvmSFrame into hexagonal apertures of science fibers."""

import argparse

from lvmdap.bin_frame import DEFAULT_HEX_RADIUS, bin_sframe


def main(argv=None):
    """The bin-frame command combines adjacent science fibers and writes the binned frame with
    the original field center.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line tokens for this invocation. Defaults to ``None``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', metavar='lvmSFrame-EXPNUM.fits')
    parser.add_argument('outdir', metavar='OUTPUT_DIR')
    parser.add_argument(
        '--hex-radius', type=int, default=DEFAULT_HEX_RADIUS, metavar='RINGS',
        help='Rings around each bin centre: 1 = 7 fibers, 2 = 19 (default), 3 = 37',
    )
    args = parser.parse_args(argv)
    if args.hex_radius < 1:
        parser.error('--hex-radius must be a positive integer')
    bin_sframe(args.source, args.outdir, hex_radius=args.hex_radius)
