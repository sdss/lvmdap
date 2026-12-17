Quickstart
==========

Example 1: two bundled RSS spectra
----------------------------------

The repository includes two spectra of exposure 6109 and their errors
(``_examples/data/``) and a configuration file
(``_examples/lvm-dap_6109_end_to_end.yaml``). Run from the root of the checkout:

.. code-block:: bash

    lvmdap_checkout="$(pwd -P)"
    mkdir -p ../lvmdap-example/run/rsp
    cp _examples/lvm-dap_6109_end_to_end.yaml ../lvmdap-example/run/fit.yaml
    cd ../lvmdap-example/run

Download the two DESI RSP libraries into ``run/rsp/`` (see :doc:`Installation`)
and edit ``fit.yaml``:

* ``lvmdap_dir``: the absolute path of the checkout (``$lvmdap_checkout``);
* ``rsp-file``, ``rsp-nl-file``: the paths of the two libraries (keep the example
  values if they are in ``./rsp/``);
* ``output_path``, ``gaia_cache_dir``: ``./results`` and ``./gaia_cache`` by
  default.

Write the flux and the errors into one generic RSS file with an ``ERR``
extension, and fit it with both output profiles:

.. code-block:: bash

    python - "$lvmdap_checkout" <<'PYTHON'
    from pathlib import Path
    import sys
    from astropy.io import fits

    data = Path(sys.argv[1]) / "_examples" / "data"
    flux_path = data / "m_lvmSCFrame-00006109.fits"
    err_path = data / "e_m_lvmSCFrame-00006109.fits"
    flux = fits.PrimaryHDU(fits.getdata(flux_path), header=fits.getheader(flux_path))
    error = fits.ImageHDU(fits.getdata(err_path), name="ERR")
    fits.HDUList([flux, error]).writeto("example-6109-rss.fits")
    PYTHON

    lvm-dap-conf --in_rss example-6109-rss.fits rss-compact fit.yaml --output-profile compact
    lvm-dap-conf --in_rss example-6109-rss.fits rss-full fit.yaml --output-profile full

Each run writes a DAP file and a MODEL file in ``results/``, plus the integrated
(``m_``) and averaged (``avg_``) pairs (see :doc:`Products`). To inspect them:

.. code-block:: bash

    python "$lvmdap_checkout/cmdline_tools/LVMview_DAP_model.py" \
      results/rss-full.dap.fits.gz results/rss-full.model.fits.gz

The example configuration includes PEK, the sequential two-component fit, the
joint refinement and the forced second component. A run can finish with no
second component detected. The pilot fit is off unless ``do_pilot_fit: true``.

Example 2: a native LVM SFrame with Gaia
----------------------------------------

The bundled spectra have no sky positions. For the Gaia steps, use a native LVM
SFrame with a ``SLITMAP``, for example the public DR20 exposure 4297:

.. code-block:: bash

    curl --fail --location --output lvmSFrame-00004297.fits \
      'https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/0011XX/11111/60191/lvmSFrame-00004297.fits'
    cp fit.yaml fit-gaia.yaml

In ``fit-gaia.yaml`` set ``flux_scaling: 1.0e+16`` (native LVM flux units) and
``gaia_foreground: true`` (Gaia DR4 foreground annotation). Keep
``gaia_offline: false`` for the first query; with ``gaia_offline: true`` an
existing cache is used without network access. ``ny_range: [0, 2]`` still limits
the fit to two rows.

Write the velocity priors of the pointing from the Gaia velocity map, then fit:

.. code-block:: bash

    lvm-dap-yaml-set-z --dry-run lvmSFrame-00004297.fits "$lvmdap_checkout/_legacy/gaia_rv_map.fits" fit-gaia.yaml fit-gaia-prior.yaml
    lvm-dap-yaml-set-z lvmSFrame-00004297.fits "$lvmdap_checkout/_legacy/gaia_rv_map.fits" fit-gaia.yaml fit-gaia-prior.yaml
    lvm-dap-conf lvmSFrame-00004297.fits gaia-compact fit-gaia-prior.yaml --output-profile compact

``GAIASTAT`` in the primary header of the DAP file gives the status of the query
or cache. When the annotation succeeds, both profiles include the ``GAIA_STARS``
and ``GAIA_FIBER`` extensions and the Gaia columns of the ``PT`` table. The
annotation does not change the stellar fit.

Example 3: a 3DCubeGen cube
---------------------------

.. code-block:: bash

    lvm-dap-conf --in-cube reconstructed.fits run-cube cube-fit.yaml
    python "$lvmdap_checkout/cmdline_tools/LVMview_DAP_cube.py" run-cube.cube.dap.fits --list-planes

See :doc:`InputFormat` for the cube format and keys.
