"""Build the example data of the notebooks from the public DR20 frame of the Rosette nebula (exposure 30873).

The frame is lvmSFrame-00030873.fits of DRP 1.2.0, from the SDSS Data Release 20:
https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/1041XX/1041904/60653/lvmSFrame-00030873.fits

The script writes in ``_examples/rosette``:

* ``lvmSFrame-bin-00030873.fits.gz``: hexagonal apertures of radius 3 (up to 37 fibers), with ``lvm-dap-bin-frame``.
* ``lvmCube-00030873.fits.gz``: cube with spaxels of 240 arcsec, with ``lvm-dap-3dcube-gen``.
* ``products/``: products of ``lvm-dap-conf`` for both files, with the configuration of ``notebooks/nbtools.py``.

Usage: python tools/make_example_rosette.py FRAME [--data-only]
"""
import gzip
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import nbtools as nb  # noqa: E402


def compress(source, target):
    """Write a gzip copy without name and time, so that the same data give the same file."""
    with open(source, 'rb') as data, open(target, 'wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9) as packed:
            shutil.copyfileobj(data, packed)


def fit(frame, label, *options, prior=()):
    """Run the standard chain of the DAP on one example and copy the products.

    ``prior`` contains more options of ``lvm-dap-yaml-set-z``.
    """
    run = nb.OUTPUT / 'example' / label
    generic = nb.write_config(run / 'generic.yaml', output_path=str(run), gaia_offline=False)   # only if it is not in the cache
    print(nb.set_velocity_prior(frame, generic, run / 'fit.yaml', *prior))
    text = nb.run_command('lvmdap._cmdline.dap:_dap_yaml', frame, label, run / 'fit.yaml',
                          '--output-profile', 'compact', '--fiber-workers', '8', *options)
    print(text[-1500:])
    nb.PRODUCTS.mkdir(parents=True, exist_ok=True)
    for product in run.glob(f'*{label}*.fits.gz'):
        if not product.name.startswith('avg_'):
            shutil.copy(product, nb.PRODUCTS / product.name)


def main():
    """Create the binned frame and the cube, and fit them."""
    frame = Path(sys.argv[1]).resolve()
    nb.EXAMPLE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        print(nb.run_command('lvmdap._cmdline.bin_frame:main', frame, work, '--hex-radius', '3'))
        compress(Path(work) / 'lvmSFrame-bin-00030873.fits', nb.FRAME)
        print(nb.run_command('lvmdap._cmdline.cube_gen:main', frame, '--output', f'{work}/cube.fits',
                             '--spaxel-size', '240', '--fiber-workers', '4'))
        compress(f'{work}/cube.fits', nb.CUBE)
    if '--data-only' not in sys.argv:
        fit(nb.FRAME, 'rosette-bin')
        fit(nb.CUBE, 'rosette-cube', '--in-cube', prior=('--hvcor', '0'))   # cubes are heliocentric


if __name__ == '__main__':
    main()
