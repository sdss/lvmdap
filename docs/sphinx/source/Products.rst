Data products
=============

For each exposure ``lvm-dap-conf`` writes two multi-extension FITS files:

* the **DAP file** ``LABEL.dap.fits[.gz]``, with all the measurements;
* the **MODEL file** ``LABEL.model.fits[.gz]``, with the model spectra.

The same pair is written for the integrated spectrum of the pointing
(``m_LABEL``) and for the average of the per-fiber results (``avg_LABEL``).
The products are described in detail in Section 9 of the 2.1 article; this page
summarises them.

Output profiles
---------------

``--output-profile`` (or ``output_profile`` in the YAML file) selects:

* ``compact``: the default for production. It keeps the measurements needed for
  scientific use.
* ``full``: the default with ``-d``. It adds all the intermediate results.

Both profiles use the same names; the full profile only adds extensions, planes
and columns.

The primary header records the profile (``OUTPROF``), the version of the DAP
(``DAP_VER``, ``DAP_DATE``) and of the product format (``PRODVER``, equal to
``DAP_VER``), the arm limits of the line tables (``SPLITBR``, ``SPLITRI``: 4940
and 7350 Å), the pilot fit (``PILOTFIT``, ``NPILOT``) and, when a second
component is analysed, which of the two is the Galactic one (``MWRESULT``). It
also records the commit of the installed code (``DAP_SHA``; ``-dirty`` when the
installation had uncommitted changes) and, when the pointing could not be
classified because SIMBAD/NED were unavailable, the note ``PNTNOTE``
(:doc:`LocalRunner`). Local Volume products add ``MWSRC`` and ``MWCOMP``
(:doc:`LocalVolume`).

Kinematic components
--------------------

Emission-line tables are named ``METHOD_ELINES_ARM_n_Cnn``:

* ``METHOD``: ``NP``, ``PM``, ``PEK`` or ``BEST``;
* ``ARM``: ``B`` (λ < 4940 Å), ``R`` (4940–7350 Å) or ``I`` (λ > 7350 Å), by the
  rest wavelength of the line;
* ``n``: continuation tables of an arm (FITS allows at most 999 columns);
* ``Cnn``: the component, ``C01`` (primary) or ``C02`` (second).

The header of each table records whether it holds the Galactic component
(``MW``). The NP and PEK tables of the second component contain only the fibers
where it is detected. Its BEST tables contain all the fibers: direct
measurements where it is detected, forced ones elsewhere. In the rows added for
the forced fit, the columns without a value are NaN (floating point), −1
(integer), false (logical) or an empty string (text).

The DAP file
------------

Every per-fiber table has the column ``id`` = ``EXPNUM.FIBERID`` (for example
``6109.3``), used to join tables and to combine exposures.

.. list-table::
   :header-rows: 1
   :widths: 25 10 65

   * - Extension
     - Profile
     - Content
   * - ``PRIMARY``
     - both
     - header of the input frame plus the keywords above
   * - ``PT``
     - both
     - ``id``, ``ra``, ``dec``, ``mask``, ``fiberid``, ``exposure``; component scan
       (``ncomp_scan``, ``vcomp_scan_1..3``), ``primary_seed_fallback``; second
       component (``second``, ``second_vel_det``, ``second_halpha_only``,
       ``second_nlines``); joint refinement (``refined``, ``refine_*``);
       ``forced_status``; Gaia columns (below)
   * - ``RSP``
     - both
     - stellar non-linear parameters, luminosity- and mass-weighted (``_MW``)
       stellar properties, attenuation, redshift, dispersion, median continuum,
       mass-to-light ratio and stellar mass, with errors
   * - ``COEFFS``
     - both
     - weight of each RSP template for the fibers with an individual stellar fit,
       with the parameters of the templates
   * - ``NP_ELINES_*``
     - both
     - non-parametric measurements (no estimator suffix)
   * - ``PM_ELINES_*``
     - full
     - parametric measurements (suffix ``_pm``)
   * - ``PEK_ELINES_*``
     - both
     - linked-Gaussian measurements (suffix ``_pek``)
   * - ``BEST_ELINES_*``
     - both
     - selected measurements (suffix ``_best``) and the selected method
   * - ``AVG_EL_FIT_QA``
     - full
     - field-averaged χ²\ :sub:`ν`, rms and residual fraction per line and estimator
   * - ``AVG_PARAM_STATS``
     - both
     - number of valid fibers, mean, dispersion and error of every parameter
   * - ``MASK``
     - full
     - input mask (DRP and configured ranges)
   * - ``BADPIX``
     - both
     - effective mask used in all the fits
   * - ``GAS_SPATIAL_SEED``
     - full
     - gas-velocity prepass diagnostics; header keyword ``GASZINT``
   * - ``REFINE_QA``
     - full
     - joint refinement: one row per fiber and group of lines
   * - ``FORCED_SEC``
     - both
     - forced fit of the second component (``forced_status``, velocity,
       dispersion, anchors, and flux, error and pixels of seven strong lines)
   * - ``INFO``
     - both
     - configuration of the run (``param``, ``value``; since 2.1.5 also
       ``value_yaml`` and the ``REPLAY`` header keyword; see below)
   * - ``GAIA_STARS``, ``GAIA_FIBER``
     - both
     - Gaia DR4 foreground annotation (2.1.4; below)

Extensions of the second component, the joint refinement and the forced fit are
written only when those options are used.

Emission-line columns
~~~~~~~~~~~~~~~~~~~~~

Columns follow ``<quantity>_<line>_<wavelength>[_estimator]_Cnn``, for example
``flux_Halpha_6562.85_best_C01``. For each line:

* ``flux``: integrated flux, in 10\ :sup:`-16` erg s\ :sup:`-1` cm\ :sup:`-2`
  per fiber;
* ``vel``: velocity in km/s, in the observed frame;
* ``disp``: observed Gaussian dispersion in Å, not corrected for the
  instrumental resolution;
* ``sigma_kms``: intrinsic velocity dispersion in km/s (the LSF of the fiber at
  the observed wavelength subtracted in quadrature);
* ``EW``: equivalent width in Å;
* ``e_*``: the errors of all of them;
* ``X_sq``, ``RMS``, ``fr``: reduced χ², rms of the residual, and ratio of the
  absolute residuals to the absolute gas flux, within ±3 times the observed
  dispersion of the line, with the complete model of its group.

Additional columns:

* global ``X_sq_<estimator>`` and ``RMS_<estimator>`` per fiber;
* BEST: ``best_method`` (``NP``, ``PM`` or ``PEK``);
* NP (full profile): ``vel_w``, ``e_vel_w``, the flux-weighted velocity of the
  group;
* PEK: ``vel_w_conflict``, set when the starting interval of the group did not
  overlap the seed window;
* PEK and BEST, [O II] 3726,3729 and [S II] 6716,6731: ``rbound`` (0 free,
  1 lower bound, 2 upper bound, −1 not a bounded doublet). A ratio on a bound is
  a limit;
* ``fbound``: flux-bound flag;
* BEST: ``degen``, for blended lines whose fitted fluxes have opposite signs. The
  group is replaced by the flux in an aperture, assigned to its brightest line
  (1), and the other lines are NaN (2). With 3, masked pixels of the line were
  filled with its Gaussian profile. With 4, the group was not replaced, because
  less than ``best_degenerate_min_visible`` of the profile is unmasked: its fluxes
  should not be used without inspecting the spectrum. It is 0 in the rest of the
  lines. The ``disp`` of 1 and 3 is the instrumental one, not a measurement.

The compact profile omits the intermediate columns of the joint refinement
(``_seq``, ``_raw``, ``_analytic_seq``), the global quality columns of the
individual estimators and ``vel_w``.

Missing values
~~~~~~~~~~~~~~

A quantity that cannot be measured (no line, masked window, invalid errors) is
NaN, together with its quality columns. It is never written as zero.

Gaia DR4 foreground (2.1.4)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``gaia_foreground: true`` (the code default), the products contain:

* in ``PT``: ``gaia_star`` (a Gaia star contributes light to the fiber),
  ``gaia_star_scat`` (one above the scattered-light limit), ``gaia_frac`` (the
  fraction of the fitted stellar continuum predicted from the Gaia stars) and
  ``gaia_fg_dominated`` (``gaia_frac`` ≥ ``gaia_frac_dominated``, 0.5 by
  default, and a Milky Way weight ≥ 0.5). The flags are −1 when the annotation
  failed;
* ``GAIA_STARS``: the star–fiber pairs;
* ``GAIA_FIBER``: per-fiber values (``n_gaia``, ``gaia_flux_pred``,
  ``gaia_frac``, ``mw_weight_frac``, ...);
* primary-header keywords ``GAIASTAT`` (status of the query or cache),
  ``GAIAINC``, ``GAIATRNC``, ``GLIMSTAT``, ``GLIMSCAT``, ``GAIASEE``,
  ``GAIASEES``, ``GAIATAP``, ``GAIAREL``, ``GAIADATE``, ``GAIACAT``,
  ``GAIACSHA``.

The integrated file (``m_LABEL``) also carries ``GAIA_PT``. The annotation
does not change any fit.

The MODEL file
--------------

The primary extension is an image of ``N_planes × N_fibers × N_wavelengths``
with the wavelength solution of the input (``CRVAL1``, ``CDELT1``) and the name
of each plane in ``NAME0``, ``NAME1``, .... The ``ERROR`` extension holds the
1σ error of the observed spectrum. Spectra are in the flux-density units of the
input. Row *i* of each plane matches row *i* of the DAP tables.

.. list-table:: Full profile
   :header-rows: 1
   :widths: 10 35 55

   * - Plane
     - Name
     - Content
   * - 0
     - ``org_spec``
     - observed spectrum
   * - 1
     - ``model_spec``
     - stellar model
   * - 2
     - ``mod_joint_spec``
     - stellar model plus the emission-line model of all the components
   * - 3
     - ``gas_spec``
     - gas-only spectrum
   * - 4
     - ``res_joint_spec``
     - observed minus joint model
   * - 5
     - ``no_gas_spec``
     - observed minus emission-line model
   * - 6–8
     - ``gas_model_NP_C01``, ``gas_model_PEK_C01``, ``gas_model_best_C01``
     - emission-line models of the primary component
   * - 9–13
     - ``gas_model_best_C02``, ``gas_model_best_seq_C01``,
       ``gas_model_best_seq_C02``, ``gas_model_forced_C02``,
       ``mod_primary_best_C01``
     - only with the second component, the joint refinement or the forced fit;
       the order is given by the ``NAME`` keywords

The forced model is not included in ``mod_joint_spec`` or ``res_joint_spec``.

The compact profile stores ``org_spec``, ``model_spec``, ``gas_model_best_C01``
and, when present, ``gas_model_best_C02`` and ``gas_model_forced_C02``, with a
``CONTENTn`` keyword per plane, plus the ``ERROR`` and ``MASK`` (effective mask)
extensions. The reader rebuilds the total model, the residual and the gas-only
spectrum with the same rule as the full writer.

Integrated, averaged and cube products
--------------------------------------

* ``m_LABEL``: the integrated spectrum, with the same extensions (one row).
* ``avg_LABEL``: the field-averaged statistics and the average model spectra.
* Cubes (``--in-cube``): ``LABEL.cube.dap.fits`` stores each quantity as a plane
  with the WCS of the input, with ``PLANE_INDEX`` (one row per plane) and
  ``SPAXEL_INDEX`` (RSS row to spaxel). The MODEL file keeps the RSS layout.

Reading the products
--------------------

``lvmdap.dap_tools.read_DAP_file`` builds one table per fiber from all the
extensions, joined by ``id``. It returns the ``_C01``/``_C02`` names for files
of 2.1.3 or later and still reads earlier files (2.0.x and 2.1.0–2.1.2) with the
names stored in them (``_SEC``/``_sec`` in the full profile, ``_c01``/``_c02``
in the compact one). The version is recognised from ``DAP_VER``.

The INFO extension
------------------

``INFO`` lists the parameters of the run, one per row: ``param`` (name) and
``value`` (the value as text). Rows are added during the run for the integrated
fit, the two-component analysis and the Gaia annotation, so ``INFO`` also contains
diagnostics that are not configuration keys.

Since 2.1.5:

* the column ``value_yaml`` gives each value with its type (true/false, number,
  list or text), written as YAML;
* the row ``random_seed`` gives the seed of the run (see :doc:`DapConf`);
* the Gaia options (``gaia_foreground`` and the ``gaia_*`` settings) are listed
  also when the annotation is off;
* the header keyword ``REPLAY`` stores the configuration of the run exactly as
  given, before defaults are applied and before any fit: the YAML file plus the
  command-line options, the seed and the Gaia options. It is YAML text encoded in
  Base64. ``lvm-dap-info-yaml`` decodes it (see :doc:`CLI`).

``REPLAY`` is written in the integrated (``m_``), per-fiber and averaged
(``avg_``) DAP files.
