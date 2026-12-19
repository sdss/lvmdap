"""Bin an LVM frame into hexagonal or square apertures using its SLITMAP."""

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
    parser.add_argument('source', metavar='INPUT.fits')
    parser.add_argument('outdir', metavar='OUTPUT_DIR')
    parser.add_argument(
        '--hex-radius', type=int, default=DEFAULT_HEX_RADIUS, metavar='RINGS',
        help=('Rings around each bin centre. Radius 1 gives 7 hex or 9 square members. '
              'Radius 2 gives 19 hex or 25 square members (default).'),
    )
    args = parser.parse_args(argv)
    if args.hex_radius < 1:
        parser.error('--hex-radius must be a positive integer')
    try:
        bin_sframe(args.source, args.outdir, hex_radius=args.hex_radius)
    except ValueError as exc:
        parser.error(str(exc))
