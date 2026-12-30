Input RSS File Format
=====================

LVM-DAP expects input spectra in FITS Row-Stacked Spectra (RSS) format. The pipeline reads
this file via ``load_LVM_rss()`` in ``lvmdap/dap_tools.py``. Below are the required and
optional FITS extensions (HDUs).

Required Extensions
-------------------

``FLUX``
~~~~~~~~

The primary science data extension.

* **Type**: ImageHDU, 2D float array of shape ``(n_fibers, n_wavelengths)``
* **Units**: erg/s/cm²/Å, multiplied by ``flux_scaling`` (default 10\ :sup:`16`)
  so that the fit works in units of 10\ :sup:`-16` erg/s/cm²/Å. If the median
  flux of pixels 5000–6000 is above 10\ :sup:`-3`, the data are assumed to be
  already in these units and no factor is applied. Errors are scaled by the same
  factor.
* **Required header keywords**:

  * ``CRVAL1`` — wavelength of the first pixel (Å)
  * ``CDELT1`` — wavelength step per pixel (Å/pixel)

  .. note::

     If ``CRVAL1`` is missing from the ``FLUX`` header, the pipeline falls back to
     reading these keywords from the primary HDU (index 0).

``MASK``
~~~~~~~~

Bad-pixel / quality mask.

* **Type**: ImageHDU, 2D integer array of same shape as ``FLUX``
* **Convention**: ``1`` = bad/masked pixel, ``0`` = good pixel

``SLITMAP``
~~~~~~~~~~~

Fiber position and status table. Required for spatial mapping of fibers.

* **Type**: BinTableHDU
* **Required columns**:

  * ``targettype`` — fiber target classification (science fibers identified by value ``'science'``)
  * ``fibstatus`` — fiber status flag (``0`` = good science fiber)
  * ``fiberid`` — unique fiber identifier

* **Positional columns** (one set required):

  +---------------------+-------------------------------------------+
  | Columns             | Description                               |
  +=====================+===========================================+
  | ``ra``, ``dec``     | Fiber sky coordinates (degrees)           |
  +---------------------+-------------------------------------------+
  | ``fib_ra``,         | Alternative fiber sky coordinates         |
  | ``fib_dec``         |                                           |
  +---------------------+-------------------------------------------+
  | ``xpmm``, ``ypmm``  | Focal-plane positions (mm); RA/Dec        |
  |                     | computed from field centre keywords       |
  +---------------------+-------------------------------------------+

  When ``xpmm``/``ypmm`` are used, the primary header must contain ``POSCIRA`` and
  ``POSCIDE`` (field centre RA/Dec in degrees). ``POSCIPA`` (position angle) is
  optional and defaults to ``0.0`` if absent.

Optional Extensions
-------------------

Error Arrays
~~~~~~~~~~~~

The pipeline searches for an error spectrum in the following priority order.
Only one is needed; if none is present, errors are auto-estimated from the
spectral noise.

+-------------+------------------------------------------------------+
| Extension   | Description                                          |
+=============+======================================================+
| ``IVAR``    | Inverse variance. Converted internally to            |
|             | :math:`\sigma = 1/\sqrt{\mathrm{IVAR}}`.             |
+-------------+------------------------------------------------------+
| ``ERR``     | Direct per-pixel error (same units as ``FLUX``).     |
+-------------+------------------------------------------------------+
| ``ERROR``   | Alternative name for direct error array.             |
+-------------+------------------------------------------------------+

.. note::

   If no error extension is found, the pipeline auto-computes per-fiber noise from
   the high-frequency residuals of a median-filtered version of each spectrum (kernel
   width 51 pixels).

``LSF``
~~~~~~~

Line Spread Function (LSF) profile widths.

* **Type**: ImageHDU, 2D float array of same shape as ``FLUX``
* **Units**: FWHM in Å (divided by 2.354 internally to convert to Gaussian :math:`\sigma`)
* **Usage**: Read by ``lvm-dap-conf`` for native LVM frames. If absent, a zero
  LSF is assumed.
* Samples with a non-finite or non-positive LSF are masked. Their LSF is
  replaced by interpolation for numerical purposes only, with zero weight in all
  fits.

``SKY``
~~~~~~~

Sky background spectrum.

* **Type**: ImageHDU, 2D float array of same shape as ``FLUX``
* **Usage**: Only with ``sky-hack: true`` (default false), a sky re-evaluation
  step is applied to the flux before fitting. Not needed for current DRP
  reductions.

Primary HDU Header Keywords
----------------------------

The primary HDU (index 0) header is read for the following keywords:

+-------------+-----------------------------------------------------------+
| Keyword     | Description                                               |
+=============+===========================================================+
| ``POSCIRA`` | Field centre Right Ascension (degrees). Used when         |
|             | ``SLITMAP`` lacks ``ra``/``dec`` columns.                 |
+-------------+-----------------------------------------------------------+
| ``POSCIDE`` | Field centre Declination (degrees).                       |
+-------------+-----------------------------------------------------------+
| ``POSCIPA`` | Position angle (degrees). Defaults to ``0.0`` if absent.  |
+-------------+-----------------------------------------------------------+
| ``CRVAL1``  | Fallback wavelength origin if missing from ``FLUX`` HDU.  |
+-------------+-----------------------------------------------------------+
| ``CDELT1``  | Fallback wavelength step if missing from ``FLUX`` HDU.    |
+-------------+-----------------------------------------------------------+
| ``exposure``| Exposure identifier used for fiber ID labelling.          |
+-------------+-----------------------------------------------------------+

Minimal Valid File
------------------

The minimum set of extensions required to run ``lvm-dap-conf`` is:

.. code-block:: text

    HDU 0  — Primary (header with POSCIRA/POSCIDE if xpmm/ypmm used for positions)
    HDU 1  — FLUX    [ImageHDU, (n_fibers, n_wavelengths), headers: CRVAL1, CDELT1]
    HDU 2  — MASK    [ImageHDU, (n_fibers, n_wavelengths)]
    HDU 3  — SLITMAP [BinTableHDU, columns: targettype, fibstatus, fiberid, ra, dec]

A typical full LVM SFrame file additionally includes ``IVAR``, ``SKY``, and ``LSF``.

Supported Input Formats
-----------------------

The pipeline natively supports several survey formats by selecting the appropriate
pre-processing script:

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - Format
     - Reader or program
     - Notes
   * - LVM SFrame
     - ``load_LVM_rss()``
     - default format
   * - Generic RSS
     - ``load_in_rss()``
     - ``--in_rss``
   * - Reconstructed cube
     - ``lvmdap.cube_io``
     - ``--in-cube``
   * - LVMSIM
     - ``load_LVMSIM_rss()``
     - ``--lvmsim``; ``TARGET`` instead of ``FLUX``
   * - MaNGA
     - ``lvm-dap-preprocess-manga``
     - converts to RSS first
   * - MUSE
     - ``lvm-dap-preprocess-muse``
     - converts to RSS first

Heliocentric correction
-----------------------

``lvm-dap-yaml-set-z`` reads the heliocentric correction of the DRP from the
primary-header keyword ``HIERARCH WAVE HELIORV_SCI`` (``HVCOR``), to convert the
Gaia velocities to the observed frame. All DAP velocities are in the observed
frame.

Generic RSS (``--in_rss``)
--------------------------

The flux is read from HDU 0 (with ``CRVAL1`` and ``CDELT1``) and the 1σ errors
from an ``ERR`` extension. If ``ERR`` is absent, a constant error per spectrum is
estimated from the high-frequency residuals of a 51-pixel median filter. There
are no sky positions, so the spatial steps and the Gaia annotation that need
them are not available. See :doc:`Quickstart` for an example.

Reconstructed cubes (``--in-cube``)
-----------------------------------

Run ``lvm-dap-conf --in-cube CUBE.fits LABEL cube-fit.yaml`` with a configuration
prepared for the target. The original 3DCubeGen format stores flux in HDU 0
and matching **1σ errors in HDU 1**, both in
Python array order ``(wavelength, y, x)``, with spectral and celestial WCS. The
errors are in the same units as the flux and are converted with the same factor,
derived from the ``BUNIT`` of the flux HDU (or ``cube_input_scale``). The usable
spaxels are fitted through the RSS workflow. Keys: ``cube_x_range``,
``cube_y_range``, ``create_cube_mask`` (mask invalid samples and their 3×3
spatial neighbours; default true), ``cube_input_scale``, ``cube_lsf_sigma``
(the reconstructed cube has no instrumental LSF; give a value only when it is
independently known). The products are described in :doc:`Products`.

Cubes generated by ``lvm-dap-3dcube-gen`` use named SFrame-style extensions.
The reader uses their stored ``IVAR``, ``MASK``, ``LSF``, and ``SLITMAP``.
Leave ``cube_input_scale`` and ``cube_lsf_sigma`` unset to use the stored flux
units and instrumental resolution.

The reconstruction preserves the surface brightness. ``FLUX`` is the flux in
each spaxel: the kernel-weighted mean of the fiber fluxes multiplied by the
ratio between the spaxel and fiber areas, ``PIXSCALE**2 / (pi * 17.65**2)``.
Divide by this ratio to compare a spaxel with a fiber (35.3 arcsec diameter).

The flux summed over a cube is larger than the sum of the fibers, because the
fibers cover only about 83% of the field (35.3 arcsec fibers separated by
37.0 arcsec). For a single exposure the expected ratio is 1.21 within the area
sampled by the fibers. The kernel also extends the cube slightly beyond the
edge of the bundle, which adds about 2-3% in the exposure tested (61739).
Line ratios are not affected.
