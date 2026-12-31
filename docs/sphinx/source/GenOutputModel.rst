Pipeline Workflow: lvm-dap-gen-out-mod
========================================

``lvm-dap-gen-out-mod`` reconstructs spectral model components from the results
of a previous ``lvm-dap-conf`` run. It reads the fitted coefficients, kinematics,
and emission line parameters stored in a DAP FITS file and re-synthesises each
spectral component so that the full observed-minus-model decomposition can be
inspected or replotted.

Entry point: ``lvmdap/_cmdline/gen_output_model.py``, function ``_main``.

With ``dump_model: true``, ``lvm-dap-conf`` writes the MODEL file directly. This command is useful when only the
DAP file is available, since it is much smaller.

The products of version 2.1.3 or later are recognized by the names of their extensions, and the result has the format of
the MODEL file of ``lvm-dap-conf`` (see :doc:`Products`). The older products follow the procedure of version 1, described
at the end of this page.

Syntax
------

.. code-block:: bash

   lvm-dap-gen-out-mod [-h] [-d] [-output_path OUTPUT_PATH] [--in_rss]
                       [--plot {0,1,2}] [--flux-scale min max]
                       lvm_file DAP_table_in label config_yaml

Arguments
---------

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Argument
     - Type
     - Description
   * - ``lvm_file``
     - string
     - Input file that was fitted by ``lvm-dap-conf``: frame, RSS (with
       ``--in_rss``) or cube. The cubes are recognized from the DAP file.
   * - ``DAP_table_in``
     - string
     - DAP FITS file produced by ``lvm-dap-conf`` (``{label}.dap.fits.gz``).
       Provides the per-fiber fitted parameters.
   * - ``label``
     - string
     - Output file label. The result is written to
       ``{output_path}/{label}.output.fits.gz``.
   * - ``config_yaml``
     - string
     - YAML configuration file used in the fit. The stellar library
       (``rsp-file``) must be the same.

Options
~~~~~~~

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``-output_path``
     - ``./``
     - Directory where the output file is written.
   * - ``--plot``
     - ``0``
     - ``0`` = no plot, ``1`` = display interactively, ``2`` = save to file.
   * - ``--flux-scale min max``
     - ``-1 1``
     - Flux range of the plot, in the units of the file. Automatic when it is
       not given.
   * - ``-d / --debug``
     -
     - Print full Python traceback on error instead of a short message.

Products of version 2.1.3 or later
----------------------------------

1. **Input.** The spectra are read with the configuration and the functions of ``lvm-dap-conf``. The bad pixels are those
   of the extension ``BADPIX``. The files of the cubes do not have this extension, and the mask is calculated again from the
   input and the configuration.
2. **Tables.** The rows of all the tables are matched by ``id``. The tables of the second component can have fewer rows or
   another order, so their row number must not be used.
3. **Emission lines.** Each line is a Gaussian with the flux, velocity and observed dispersion of the table. The lines with a
   negative flux are included, as in the fit.
4. **Second component.** ``gas_model_best_C02`` contains the direct detections (``second`` in ``PT``).
   ``gas_model_forced_C02`` contains the forced fits of ``FORCED_SEC``, which also exist in the spectra with a direct
   detection. Their width is ``forced_disp``, or the instrumental one if it is larger.
5. **Stars.** The templates are combined with the coefficients of ``COEFFS``, broadened and shifted
   (``shift_convolve``), attenuated (``spec_apply_dust``) and normalized to ``med_flux`` in the window of the fit. When
   ``med_flux`` is negative the smooth trend is adopted, as in the fit.
6. **Smooth correction.** It is not stored in the tables. It is measured again with the method of the configuration
   (``smooth_method``) on the residual of the stars and the lines. The fit uses the lines of the first PM model, which are
   not in the compact products, and the BEST ones are used instead.

The output is ``{output_path}/{label}.output.fits.gz``, with the planes of the profile of the DAP file (``compact`` or
``full``) and the extensions ``ERROR`` and ``MASK``. The keyword ``REBUILT`` indicates that it is not the original file.

**Precision.** We compared the result with the MODEL file for a frame with the full profile (exposure 6109, 1754 spectra) and
for the compact frame and cube of ``_examples/rosette``. The emission lines, the observed spectra, the errors and the masks
agree with a difference below one thousandth of the error. ``model_spec`` differs because of the smooth correction, with a median of 0.02 times the
error in the first case, and of 0.07 and 0.05 in the others. The difference is larger, up to several times the error, in a
few samples, most of them at the blue end. The planes calculated from ``model_spec`` have the same differences.

A frame with 1754 spectra requires 4 minutes and about 5 GB of memory.

Products of version 1
---------------------

The rest of the page describes the procedure of the older products, with nine planes (``NAME0``–``NAME8``) and the names of
the columns of version 1 (``_pe_``).

Processing Flow
---------------

.. _genmod-step1:

Step 1 — Load input files
~~~~~~~~~~~~~~~~~~~~~~~~~~

The original LVM FITS file is opened via ``astropy.io.fits.open()``.
The DAP results table is loaded by ``read_DAP_file()`` (``dap_tools.py``) and
sorted by ``fiberid``.

The ``SLITMAP`` table is read by ``read_PT()`` to reconstruct the science-fiber
mask. Only fibers with ``targettype == 'science'`` and ``fibstatus == 0`` are
retained. The ``FLUX`` array is then trimmed to those fibers and any NaN or Inf
values are replaced by the local interpolated average
(``replace_nan_inf_with_adjacent_avg()``).

.. note::

   The wavelength axis is read from the ``WAVE`` extension of the input FITS
   file (not reconstructed from header keywords as in ``lvm-dap-conf``). This
   gives the pixel-exact wavelength grid used during the original fit.

.. _genmod-step2:

Step 2 — Read fitted parameters from the DAP table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each fiber the following columns are extracted from the DAP table:

* ``redshift_st`` — best-fit stellar redshift
* ``disp_st`` — best-fit stellar velocity dispersion (km/s)
* ``Av_st`` — best-fit dust extinction A\ :sub:`V`
* ``med_flux_st`` — median fitted flux (used as overall normalisation)
* ``W_rsp_0 … W_rsp_N`` — SSP coefficient vector (one entry per template)

.. _genmod-step3:

Step 3 — Build emission line model planes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two emission line model cubes are synthesised from the DAP table using the
local ``eline()`` function, which evaluates a normalised Gaussian:

.. math::

   f(\lambda) = \frac{F}{\sigma\sqrt{2\pi}}
       \exp\!\left[-\frac{1}{2}\left(\frac{\lambda - \lambda_0}{\sigma}\right)^2\right]

where :math:`\lambda_0 = \lambda_\mathrm{rest}(1 + V/c)` and
:math:`\sigma = D / 2.354` (``D`` being the dispersion in Å as stored in the
DAP table).

* **Non-parametric (NP) model** — built from DAP columns whose names match
  ``e_flux_*`` but do *not* contain ``_pe_`` or ``_pek_``. Stored in plane 6.
* **Parametric (PE) model** — built from columns matching ``e_flux_*_pe_*``.
  Stored in plane 7.

.. _genmod-step4:

Step 4 — Reconstruct the stellar continuum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each fiber the stellar model spectrum is computed from the RSP template
basis (``rsp-file`` from the YAML config, ``SPECTRA`` HDU):

.. code-block:: python

   model_rsp = nansum(rsp_data.T * coeffs, axis=1)
   model_rsp = shift_convolve(wave, rsp_wave, model_rsp,
                              redshift, sigma, sigma_inst)
   dusty     = spec_apply_dust(wave, model_rsp, AV, R_V=3.1, extlaw='CCM')
   window    = abs(wave - wavenorm * (1 + redshift)) <= 45
   model_st  = scale_to_observed_flux(dusty, window, med_flux / f_scale)
   if med_flux < 0:
       model_st = trend(model_st)   # spline of the medians in nsp_width bins

The operations are:

1. **Linear combination** of templates weighted by the fitted coefficient vector.
2. **Kinematic broadening and redshift** via ``shift_convolve()``, which
   convolves the model with a Gaussian of width
   :math:`\sigma_\mathrm{tot} = \sqrt{\sigma_\mathrm{disp}^2 + \sigma_\mathrm{inst}^2}`
   and shifts it to the best-fit redshift.
3. **Dust reddening** via the Cardelli–Clayton–Mathis (CCM) extinction law
   with :math:`R_V = 3.1`.
4. **Flux scaling.** ``med_flux`` is measured on the observed spectrum and already
   includes the dust. The attenuated model is therefore normalized in the same window
   (the template normalization wavelength ± 45 Å, at the stellar redshift) before the
   scaling.
5. **Negative continuum.** A negative ``med_flux`` would invert the absorption features
   of the model. In that case the model is replaced by its smooth trend: the cubic
   spline of its medians in bins of ``nsp_width`` (51 Å by default), constant beyond the
   outermost bins.

The result is stored in plane 1 of the output cube.

.. _genmod-step5:

Step 5 — Assemble and refine the combined model planes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A residual spectrum is formed from the difference between the observed flux
and the sum of the stellar and NP emission models. A smooth continuum
correction is derived from this residual by:

1. Median-filtering with a window of ``smooth_size`` pixels (default 21).
2. Fitting a Legendre polynomial of degree ``n_leg`` (default 11) to the
   median-filtered residual.

The nine output planes are then assembled:

.. list-table::
   :widths: 10 20 70
   :header-rows: 1

   * - Plane
     - ``NAME`` keyword
     - Content
   * - 0
     - ``org_spec``
     - Original observed spectrum
   * - 1
     - ``model_spec``
     - Stellar continuum model (after model-patch refinement; see below)
   * - 2
     - ``mod_joint_spec``
     - Stellar + NP emission + smooth continuum correction
   * - 3
     - ``gas_spec``
     - Observed minus stellar model minus smooth correction
       (net gas emission)
   * - 4
     - ``res_joint_spec``
     - Observed minus combined model (full residual)
   * - 5
     - ``no_gas_spec``
     - Observed minus NP emission model
   * - 6
     - ``np_mod_spec``
     - Non-parametric emission line model (positive component only,
       after patch)
   * - 7
     - ``pe_mod_spec``
     - Parametric emission line model (columns with ``_pe_``)
   * - 8
     - ``pk_mod_spec``
     - Stellar + PE emission + smooth continuum correction

**Model-patch step** — after the initial assembly, a second median filter
pass is run on the residual (plane 0 − plane 8). Negative components of the
NP emission model (plane 6) are moved into the stellar model (plane 1) and
the joint model (plane 2) so that plane 6 contains only positive emission.
This prevents negative residuals from being mistaken for absorption features.

.. _genmod-step6:

Step 6 — Write output
~~~~~~~~~~~~~~~~~~~~~~

The 9-plane cube is written to ``{output_path}/{label}.output.fits.gz`` via
``array_to_fits()``. The header is populated with wavelength calibration
keywords (``CRPIX1``, ``CRVAL1``, ``CDELT1``) and ``NAME0``–``NAME8``
descriptors for each plane.

FITS Extension Usage
---------------------

.. list-table::
   :widths: 15 15 70
   :header-rows: 1

   * - Extension
     - Used?
     - How
   * - ``FLUX``
     - Yes
     - Stored as plane 0; science-fiber rows selected via ``SLITMAP`` mask.
   * - ``WAVE``
     - Yes
     - Provides the pixel-exact wavelength array for model synthesis.
   * - ``SLITMAP``
     - Yes
     - Science-fiber mask applied to ``FLUX`` before processing.
   * - ``IVAR`` / ``ERR`` / ``ERROR``
     - No
     - Error information is not needed for deterministic model reconstruction.
   * - ``LSF``
     - No
     - Instrumental broadening is applied via ``sigma_inst`` from the YAML
       config, not from the per-pixel LSF array.
   * - ``SKY``
     - No
     - Sky subtraction was already applied by ``lvm-dap-conf``; the DAP
       table holds the sky-subtracted fitted results.
   * - ``MASK``
     - No
     - Pixel masks are not re-applied during reconstruction.

Output Files
------------

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - File
     - Content
   * - ``{label}.output.fits.gz``
     - 9-plane FITS cube of shape ``(9, n_fibers, n_wavelengths)`` containing
       the full spectral decomposition (planes described in Step 5 above).

Data Flow Diagram
-----------------

.. code-block:: text

   lvm_file (FITS)
   ├─ FLUX    ──→ plane 0 (observed spectra)
   └─ WAVE    ──→ wavelength array
   SLITMAP    ──→ read_PT() → science-fiber mask

   DAP table (dap.fits.gz)
   ├─ redshift_st, disp_st, Av_st, med_flux_st  → per-fiber kinematics
   ├─ W_rsp_0 … W_rsp_N                         → SSP coefficients
   ├─ flux/disp/vel (NP elines)                  → NP emission model → plane 6
   └─ flux/disp/vel (PE elines, _pe_ columns)    → PE emission model → plane 7

   rsp-file (FITS, SPECTRA HDU)
   └─ template basis
      → nansum(templates * coeffs)
      → shift_convolve (redshift + sigma broadening)
      → spec_apply_dust (CCM, R_V=3.1)
      → plane 1 (stellar model)

   Residual (plane 0 − plane 1 − plane 6)
   → median filter + Legendre polynomial
   → smooth continuum correction
   → planes 2, 3, 4, 5, 8

   → {label}.output.fits.gz
