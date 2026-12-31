Pipeline Workflow: lvm-dap-sim
================================

``lvm-dap-sim`` creates simulated LVM spectra with known parameters, from a frame and its analysis with
``lvm-dap-conf``. Each spectrum has random stars, the emission lines measured in one of the spectra of the frame, and noise.
The result is a frame that can be analyzed with ``lvm-dap-conf``, to compare the output with the input.

Entry point: ``lvmdap/_cmdline/sim_spec_rsp.py``, function ``_main``.

The products of version 2.1.3 or later are recognized by the names of their extensions. The older products follow the
procedure of version 1, described at the end of this page.

Syntax
------

.. code-block:: bash

   lvm-dap-sim [-h] [-n_sim N] [-n_st N] [-f_st F] [-f_el F] [-v_st V]
               [-dap_fwhm F] [--dap-table FILE] [--dap-model FILE]
               [--noise {residual,gaussian}] [--seed SEED]
               [-output_path OUTPUT_PATH] [-d]
               lvm_file label config_yaml

Example:

.. code-block:: bash

   lvm-dap-sim lvmSFrame-00006109.fits test fit.yaml -n_sim 100 -f_st 50 -v_st 20 --seed 1 \
               --dap-table run.dap.fits.gz --dap-model run.model.fits.gz

Arguments
---------

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Argument
     - Default
     - Description
   * - ``lvm_file``
     -
     - Frame analyzed by the DAP. It provides the errors, masks, resolution
       and positions.
   * - ``label``
     -
     - Label of the run. That of the output is
       ``sim_{label}_{n_sim}_{n_st}_{f_st}_{f_el}``.
   * - ``config_yaml``
     -
     - Configuration of the DAP. It provides the library (``rsp-file``), the
       ranges of the parameters and ``output_path``. It can include
       ``DAP_table_in`` and ``DAP_output_in``.
   * - ``--dap-table``
     - ``DAP_table_in``
     - DAP file of the frame (``{label}.dap.fits.gz``).
   * - ``--dap-model``
     - ``DAP_output_in``
     - Its MODEL file, or that of ``lvm-dap-gen-out-mod``. Not required with
       ``--noise gaussian``.
   * - ``-n_sim``
     - ``10``
     - Number of spectra. The first ones of the DAP file are used, so it cannot
       be larger than their number.
   * - ``-n_st``
     - ``10``
     - Number of templates in each spectrum.
   * - ``-f_st``
     - ``10``
     - Flux density of the stars before the dust attenuation, at the
       wavelength of the normalization of the templates, in
       10\ :sup:`-16` erg/s/cm\ :sup:`2`/Å. It fixes the S/N of the continuum.
   * - ``-f_el``
     - ``1``
     - Factor applied to the fluxes of the lines.
   * - ``-v_st``
     -
     - Dispersion (km/s) of the velocities of the stars around that of Hα. By
       default the velocities are within the ``redshift`` range of the
       configuration, which can be much wider than that of a real object.
   * - ``-dap_fwhm``
     - ``1``
     - Factor between the width of the lines in the table and the Gaussian
       sigma. It is 2.354 for the products of version 1.
   * - ``--noise``
     - ``residual``
     - Type of noise (see below).
   * - ``--seed``
     -
     - Seed of the random numbers, to repeat the same simulation.
   * - ``-d``
     -
     - Show the complete error messages.

Products of version 2.1.3 or later
----------------------------------

1. **Stars.** For each spectrum, ``n_st`` different templates are selected, with random coefficients. The redshift, velocity
   dispersion and dust attenuation follow a Gaussian distribution centered in the range of the configuration, with a
   dispersion of 0.33 times its width. The values out of the range are drawn again. The model is calculated with the functions of the fit.
2. **Lines.** All the lines with a positive ``best_C01`` flux are included, with the flux, velocity and dispersion of the
   table. The second component is not included.
3. **Noise.** It follows the errors of the frame in both options. With ``gaussian`` it is Gaussian. With ``residual`` each
   sample is the residual of the MODEL file divided by its error, from a random spectrum. Where the
   lines of the reference are brighter than the error, this residual depends on the shape of the lines, and Gaussian noise is
   adopted. In both cases the noise of adjacent samples is independent.
4. **Output.** The frame is copied with the simulated ``FLUX`` and only the selected spectra. ``IVAR``, ``MASK``, ``LSF`` and the
   other extensions are not modified. The primary header includes ``SIMUL``.

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Content
   * - ``sim_{label}.fits``
     - Simulated frame, valid input of ``lvm-dap-conf``. ``{label}`` is the
       complete one, that starts with ``sim_``.
   * - ``{label}.dap.ecsv``
     - Parameters of each spectrum, with the names of ``read_DAP_file``. The
       rows are identified by ``id``.

The errors of the frame do not change with the simulated flux, so the S/N depends on ``-f_st`` and ``-f_el``.

Products of version 1
---------------------

The rest of the page describes the procedure of the older products. It requires ``DAP_output_in`` and ``DAP_table_in`` in the
configuration, and frames with the extensions ``ERROR``, ``FWHM`` and ``SKY_ERROR``.

Processing Flow
---------------

.. _sim-step1:

Step 1 — Load reference files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three files are opened simultaneously:

1. **``lvm_file``** — the original LVM RSS FITS. This is the *carrier* for
   the simulation: its full HDU structure (dimensions, header, fiber table)
   is cloned into the output. The following extensions are read and filtered
   to good science fibers (via ``read_PT()`` / ``SLITMAP`` mask), then
   further trimmed to the first ``n_sim`` rows:

   * ``FLUX``, ``ERROR``, ``MASK``, ``FWHM``, ``SKY``, ``SKY_ERROR``,
     ``SLITMAP``

2. **``DAP_output_in``** — the 9-plane model FITS from ``lvm-dap-gen-out-mod``.
   Plane 4 (``res_joint_spec``, the full residual) is used as the noise
   template for all ``n_sim`` realisations.

3. **``DAP_table_in``** — the DAP FITS from ``lvm-dap-conf``. Emission line
   parameters (flux, dispersion, velocity) are read from this table to
   construct the reference emission line model.

.. _sim-step2:

Step 2 — Build the reference emission line model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A 2D emission line spectrum (shape ``n_sim × n_wavelengths``) is synthesised
once from the DAP table before the per-simulation loop. For each non-parametric
emission line (columns matching ``e_flux_*`` without ``_pe_``), the flux,
dispersion, and velocity of each fiber are used to evaluate a Gaussian profile
via the local ``eline()`` function:

.. math::

   f(\lambda) = \frac{F}{\sigma\sqrt{2\pi}}
       \exp\!\left[-\frac{1}{2}
           \left(\frac{\lambda - \lambda_\mathrm{rest}(1+V/c)}{\sigma}\right)^2
       \right], \quad \sigma = D / \mathrm{dap\_fwhm}

The resulting ``spec2D_elines`` array is held in memory and added to all
simulated spectra at the end of the loop (see Step 4).

.. _sim-step3:

Step 3 — Per-simulation loop (×n_sim)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each simulation index ``i_sim``:

**Random parameter generation**
  Non-linear parameters are drawn independently from normal distributions
  centred on the midpoint of the allowed range, with standard deviation
  equal to one-third of the full range:

  .. code-block:: python

     z     = normal(0.5*(z_max + z_min),     0.33*(z_max - z_min))
     sigma = normal(0.5*(sig_max + sig_min), 0.33*(sig_max - sig_min))
     AV    = normal(0.5*(AV_max + AV_min),   0.33*(AV_max - AV_min))

  where ``[z_min, z_max]``, ``[sig_min, sig_max]``, and ``[AV_min, AV_max]``
  come from the ``redshift``, ``sigma``, and ``AV`` entries in the YAML config.

**Random stellar population**
  ``n_st`` template indices are chosen without replacement from the RSP basis
  (``rsp-file``). Random weights are assigned, normalised to sum to one:

  .. code-block:: python

     choice = random.choice(n_templates, n_st, replace=False)
     coeffs[choice] = random.rand(n_st)
     coeffs /= sum(coeffs)

**Model fitting via** ``model_rsp_elines_single_main()``
  The randomly drawn parameters and coefficients are passed as fixed inputs to
  ``model_rsp_elines_single_main()`` (``modelling/auto_rsp_tools.py``). This
  function performs a *single* fitting pass with the supplied starting values
  rather than a full non-linear search, producing a best-fit model spectrum
  ``SPS.spectra['model_min']``.

**Noise realisation**
  A noise spectrum is constructed by randomly sampling rows of the reference
  residual cube (plane 4 of ``DAP_output_in``):

  .. code-block:: python

     random_index = (n_fibers * rand(n_wavelengths)).astype(int)
     err_spec_t[i] = residual_cube[random_index[i], i]

  The simulated spectrum for this realisation is:

  .. code-block:: python

     FLUX[i_sim] = SPS.spectra['model_min'] + err_spec_t / f_st

  where ``f_st`` is the ``-f_st`` scaling factor.

The per-realisation fitting outputs (emission lines, coefficients, RSP
summary) are appended to intermediate text files.

.. _sim-step4:

Step 4 — Apply emission lines, rescale, and update errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After the loop, the emission line model and flux scaling are applied to
the entire simulated flux array in one step:

.. code-block:: python

   FLUX = (f_st * FLUX + f_el * spec2D_elines) / f_scale

where ``f_scale = 1e16``. This combines the stellar signal (amplified by
``f_st``) with the emission line model (amplified by ``f_el``) and rescales
to physical units.

The ``ERROR`` array is updated to be consistent with the new flux level:

.. code-block:: python

   ERROR = nan_to_num(ERROR, nan=mean_error)
   ERROR += 0.7 * |FLUX| + 0.3 * mean_flux
   ERROR *= mean_flux / mean_error / f_st

This gives errors that scale with both the observed flux (Poisson-like) and
a floor set by the mean background level.

.. _sim-step5:

Step 5 — Write simulated RSS FITS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The modified HDU (with updated ``FLUX``, ``ERROR``, ``MASK``, ``FWHM``,
``SKY``, ``SKY_ERROR``, and ``SLITMAP`` entries trimmed to ``n_sim`` fibers)
is written to ``sim_{label}.fits`` using ``hdu_org.writeto()``. Because the
HDU structure of the original ``lvm_file`` is preserved, this file can be
passed directly to ``lvm-dap-conf`` as a normal LVM input.

.. _sim-step6:

Step 6 — Assemble output DAP table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The intermediate text output files written during the loop are read back,
columns are renamed to match DAP conventions (e.g. ``Av`` → ``Av_st``,
``disp`` → ``disp_st``), and the RSP, coefficient, and emission line tables
are merged into a single ``{label}.dap.ecsv`` file. This records the *true*
input parameters for each simulation, enabling recovery accuracy tests.

FITS Extension Usage
---------------------

.. list-table::
   :widths: 20 15 65
   :header-rows: 1

   * - Extension (from ``lvm_file``)
     - Used?
     - How
   * - ``FLUX``
     - Yes
     - Rows filtered to science fibers then trimmed to ``n_sim``. Each
       row is overwritten with the simulated spectrum in Step 4.
   * - ``ERROR``
     - Yes
     - Rows filtered and trimmed. Replaced with a physically motivated
       error array in Step 4.
   * - ``MASK``
     - Yes
     - Rows filtered and trimmed. Carried through into the output FITS
       unchanged (preserves the fiber quality flags).
   * - ``FWHM``
     - Yes
     - Rows filtered and trimmed. Written to output as-is; provides the
       LSF information for downstream analysis.
   * - ``SKY``
     - Yes
     - Rows filtered and trimmed. Written to output unchanged.
   * - ``SKY_ERROR``
     - Yes
     - Rows filtered and trimmed. Written to output unchanged.
   * - ``SLITMAP``
     - Yes
     - Read by ``read_PT()`` to derive the science-fiber mask; rows
       filtered and trimmed. Written to output so the simulated file is
       a valid LVM RSS file.
   * - ``IVAR``
     - No
     - Not referenced. Errors are taken from ``ERROR`` and re-synthesised.
   * - ``LSF``
     - No
     - Instrumental broadening is handled by ``sigma_inst`` during
       ``model_rsp_elines_single_main()``.

Output Files
------------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Content
   * - ``sim_{label}.fits``
     - LVM RSS FITS with ``n_sim`` simulated spectra. Valid input for
       ``lvm-dap-conf``.
   * - ``{label}.dap.ecsv``
     - Combined DAP table with the *true* RSP parameters, SSP coefficients,
       and emission line values used to generate each spectrum. Used to
       assess parameter recovery accuracy.
   * - ``elines_{label}``
     - Intermediate emission line table (text).
   * - ``coeffs_{label}``
     - Intermediate SSP coefficient table (text).
   * - ``{label}`` (RSP text file)
     - Intermediate stellar population summary (text).

Data Flow Diagram
-----------------

.. code-block:: text

   lvm_file (FITS)
   ├─ FLUX, ERROR, MASK, FWHM, SKY, SKY_ERROR, SLITMAP
   └─ SLITMAP → read_PT() → science-fiber mask
      → trim all arrays to n_sim fibers

   DAP_output_in (9-plane FITS from lvm-dap-gen-out-mod)
   └─ plane 4 (res_joint_spec) → noise template

   DAP_table_in (dap.fits.gz from lvm-dap-conf)
   └─ flux/disp/vel (NP elines) → spec2D_elines

   rsp-file (FITS, SPECTRA HDU)
   └─ n_templates stellar spectra

   For each i_sim in 0…n_sim:
     random z, sigma, AV  ← normal(mid, 0.33*range)
     random coeffs         ← n_st templates from RSP basis
     model_rsp_elines_single_main() → SPS.spectra['model_min']
     noise ← random rows of plane 4 residuals
     FLUX[i_sim] = model_min + noise / f_st

   After loop:
   FLUX = (f_st * FLUX + f_el * spec2D_elines) / f_scale
   ERROR rescaled to match new FLUX level

   → sim_{label}.fits       (simulated LVM RSS, valid lvm-dap-conf input)
   → {label}.dap.ecsv       (true input parameters for recovery tests)
