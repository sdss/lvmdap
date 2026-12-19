#!/usr/bin/env python
"""Run lvm-dap-bin-frame with the same arguments.

Usage: python make_binned_sframe.py INPUT.fits OUTPUT_DIR [--hex-radius RINGS]

The shared binner detects hexagonal and square layouts from the FITS file and
scales incomplete bins to a full-aperture flux after the minimum coverage cut.
"""

from lvmdap._cmdline.bin_frame import main


if __name__ == '__main__':
    main()
