YAML configuration
==================

``lvm-dap-conf`` reads all its parameters from a YAML file. Start from the
general configuration of the repository (``_legacy/lvm-dap_SN5_general.yaml``,
the *Repository YAML* column below) or from the example of :doc:`Quickstart`
(``_examples/lvm-dap_6109_end_to_end.yaml``, which enables the two-component
analysis), and
process it with ``lvm-dap-yaml-set-z`` for each exposure (see
:doc:`PipelineWorkflow`). The configuration of each run is stored in the
``INFO`` extension of its products.

Rules
-----

* **Paths.** Every ``..`` in a string value is replaced by ``lvmdap_dir``, so
  ``../_legacy/...`` points to the files of the checkout. A leading ``../`` in
  the paths inside the auto-SSP configuration file (``config-file``) is resolved
  in the same way.
* **Spelling.** Hyphens and underscores are equivalent (``sky-hack`` and
  ``sky_hack``). If a file contains both spellings of a key, the one written
  first is used.
* **Defaults.** The *Default* column gives the value used when the key is
  absent. "—" means that the code has no default and the key must be set.
  "varies" means that different steps use different fallbacks, so the key
  should be set explicitly.
* **Command line.** Options given on the command line (see :doc:`CLI`)
  override the YAML file.
* **Booleans.** Use ``true`` and ``false``.

.. note::

   ``lvm-dap-yaml-set-z`` writes the step of the redshift grid as
   ``auto_z_del``, but ``lvm-dap-conf`` reads ``auto_z_d`` (default 1e-5). The
   step written by ``lvm-dap-yaml-set-z`` is therefore not used.

.. note::

   The residual-continuum scale is 25 Å only when ``smooth_method`` is omitted
   (as in the repository YAML). With ``smooth_method: wspline`` written
   explicitly, the scale is ``n_medium`` Å (for example, 15 Å with
   ``n_medium: 15``).

Paths and files
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``output_path``
     - —
     - (local path)
     - Directory of the products.
   * - ``lvmdap_dir``
     - —
     - (local path)
     - Absolute path of the LVM-DAP checkout. Every ``..`` in a string value is replaced by it.
   * - ``rsp-file``
     - —
     - desi-d48ts-obs-cl-342.fits
     - RSP library of the stellar decomposition.
   * - ``rsp-nl-file``
     - —
     - desi-d48ts-obs-cl-36.fits
     - RSP library of the non-linear fit (velocity, dispersion, attenuation).
   * - ``emission-lines-file``
     - —
     - emission_lines_strong.LVM
     - Strong-line list: parametric fit of the integrated spectrum and search identities of the gas prepass.
   * - ``emission-lines-file-long``
     - —
     - emission_lines_long_list.LVM
     - Full line catalogue: NP, PEK and BEST, the pool of PM lines and the emission-line mask of the continuum fit.
   * - ``emission-lines-file-sky``
     - none
     - emission_lines_sky.LVM
     - Sky lines masked in all the fits.
   * - ``config-file``
     - —
     - auto_ssp_LVM.config
     - Auto-SSP configuration of the strong-line systems. Leading ``../`` in the paths inside it are resolved from ``lvmdap_dir``.
   * - ``mask-file``, ``mask_file``
     - none
     - mask_bands_LVM.txt
     - Wavelength bands masked in all the fits. If both spellings are present, the first one in the file is used.
   * - ``gaia_vel_map``
     - —
     - gaia_rv_map.fits
     - Gaia velocity map, read when ``use_gaia_vel`` is true.

Input and output
----------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``input-fmt``
     - —
     - rss
     - Input format (``rss``).
   * - ``flux_scaling``
     - 1e16
     - (not set)
     - Factor applied to the input flux and errors. Use 1.0e+16 for native LVM flux units.
   * - ``ny_range``, ``nx_range``
     - all
     - (not set)
     - Optional row (fiber) and column ranges ``[start, end]``.
   * - ``only-integrated``
     - false
     - false
     - Stop after the integrated spectrum.
   * - ``random_seed``
     - clock
     - (not set)
     - Since 2.1.5. Integer seed (0 to 4294967295) of the run; without it the
       seed is taken from the clock. The seed used is written to ``INFO`` (see
       :doc:`DapConf`).
   * - ``output_profile``
     - compact (full with -d)
     - (not set)
     - Product profile, see :doc:`Products`.
   * - ``output_float_precision``
     - 64
     - 64
     - Precision of the floating-point columns.
   * - ``gzip``
     - false
     - true
     - Write ``.fits.gz``.
   * - ``dump_model``
     - false
     - true
     - Write the MODEL file.
   * - ``clear_outputs``
     - —
     - true
     - Remove earlier products with the same label.
   * - ``retain_partial``
     - true
     - true
     - Keep partial results of a fiber when a later step fails.
   * - ``best_degenerate_n_sigma``
     - 2.0
     - 2.0
     - A blend is degenerate when Σ\|f\| − \|Σf\| is larger than this number of
       aperture errors. BEST adopts then the flux in the aperture.
   * - ``best_degenerate_min_visible``
     - 0.1
     - 0.1
     - Minimum unmasked fraction of the profile of the line to measure a
       degenerate blend. The masked pixels are filled with the Gaussian
       profile; below this limit the lines are NaN.
   * - ``do_plots``
     - —
     - 1
     - Diagnostic plots (0 none, 1 save).
   * - ``out-plot-format``
     - png
     - png
     - Plot format (``png`` or ``pdf``).
   * - ``flux-scale-org``
     - [-1, 1]
     - [-1, 1]
     - Flux range of the plots; ``[-1, 1]`` for automatic scaling.
   * - ``verbose``, ``full_verbose``
     - false
     - false
     - Console output.

Stellar component
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``redshift``
     - —
     - [0.0, 5e-05, -0.0003, 0.0003]
     - Stellar redshift: guess, step, lower and upper bound. Written by ``lvm-dap-yaml-set-z``.
   * - ``sigma``
     - —
     - [1, 5, 0.1, 30]
     - Stellar velocity dispersion (km/s): guess, step, bounds.
   * - ``AV``
     - —
     - [0, 0.1, 0.0, 2.5]
     - Dust attenuation (mag): guess, step, bounds.
   * - ``sigma-inst``
     - 0.001
     - 0.01
     - Gaussian dispersion (Å) used to convolve the RSP templates. Keep it as narrow as possible; 0.01 is recommended.
   * - ``w-range``
     - —
     - [3500, 10000]
     - Wavelength range of the stellar decomposition (Å).
   * - ``w-range-nl``
     - —
     - [3890, 4050]
     - Wavelength range of the non-linear fit (Å, rest frame).
   * - ``bin-nl``, ``bin-AV``
     - —
     - 1, 50
     - Spectral binning in the non-linear fit and in the attenuation fit.
   * - ``SN_CUT``
     - 3
     - 5
     - Fibers whose continuum in the non-linear window exceeds SN_CUT times its error are fitted individually; the others are interpolated.
   * - ``SN_CUT_INT``
     - 3
     - 0.1
     - S/N threshold of the stellar fit of the integrated spectrum.
   * - ``kin_fixed``
     - 2
     - 0
     - Kinematic fixing mode inherited from version 1.
   * - ``N_MC``
     - 20
     - 30
     - Monte Carlo realisations for the errors.
   * - ``n_loops``
     - 5
     - 5
     - Iterations of the fit.
   * - ``single_rsp``
     - —
     - false
     - Fit only the best single template.
   * - ``sky-hack``
     - false
     - false
     - Sky re-evaluation with the ``SKY`` extension (not for current DRP data).
   * - ``use_gaia_vel``
     - —
     - true
     - Use the Gaia velocity map for the prior.

Stellar kinematics method (2.1.7)
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``stellar_kinematics_method``
     - ``fourier``
     - ``fourier``
     - How v\* and σ\* of each directly fitted spectrum are measured: ``fit3d`` (FIT3D
       search only), ``nnls``, ``grid`` (template of a previous fit, wide grid),
       ``grid_self`` (FIT3D search followed by a narrow grid with the RSP mixture of the
       spectrum itself), ``fourier`` (FIT3D search followed by a direct fit of the templates
       of ``rsp-nl-file`` convolved with a Gaussian velocity distribution) or ``fourier_grid``
       (v\* of ``fourier`` and σ\* of a narrow grid centred on it). The Local Volume refit
       uses ``grid`` when this is ``grid_self``, and the same method in the other cases.
   * - ``stellar_fourier_mdegree``
     - None
     - ``null``
     - ``fourier``, ``fourier_grid``: degree of the multiplicative Legendre polynomial;
       ``null`` = 4.
   * - ``stellar_hybrid_vel_range``
     - None
     - ``null``
     - ``fourier_grid``: half width of the v\* axis of the σ\* grid (km/s); ``null`` = 5.
   * - ``stellar_kinematics_mask_lines``
     - None
     - ``null``
     - ``grid_self``, ``fourier``, ``fourier_grid``: rest wavelengths (Å) of additional gas lines
       masked only in the measurement of v\* and σ\* (±3 instrumental σ, at the redshift of the
       line mask and at that of the gas); ``null`` = none. The configuration file includes an
       optional list of 17 lines in a comment.
   * - ``stellar_velocity_tolerance``
     - None
     - ``null``
     - Half width (km/s) of the window of v\* around the integrated stellar and gas velocities;
       ``null`` = ``velocity_tolerance``, and 500 km/s in the Local Volume refit. It does not affect the gas.
   * - ``stellar_grid_self_vel_range``
     - None
     - ``null``
     - ``grid_self``: half width of the v\* grid (km/s); ``null`` = ``velocity_tolerance`` / 5.
   * - ``stellar_grid_self_sigma_range``
     - None
     - ``null``
     - ``grid_self``, ``fourier_grid``: half width of the σ\* grid (km/s); ``null`` = ``velocity_tolerance`` / 5.
   * - ``stellar_sigma``
     - None
     - ``null``
     - ``[start, step, min, max]`` (km/s) of the σ\* search of the stars only; ``null`` =
       ``sigma``.
   * - ``stellar_sigma_cloud``
     - None
     - ``[30, 10, 0.1, 90]``
     - ``stellar_sigma`` of the pointings in the LMC, SMC and Magellanic Bridge.
       ``lvm-dap-yaml-set-z`` writes it when ``stellar_sigma`` is ``null``, and sets
       ``stellar_grid_self_sigma_range`` to its maximum when that is ``null``.

Integrated spectrum and systemic velocity
-----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``auto-redshift``
     - false
     - true
     - Estimate the systemic gas redshift from the emission peaks of the integrated spectrum, matched to the reference lines.
   * - ``auto_z_min``, ``auto_z_max``
     - -0.003, 0.005
     - -0.005, 0.01
     - Redshift range of that search. Written by ``lvm-dap-yaml-set-z``.
   * - ``auto_z_d``
     - 1e-5
     - (not set)
     - Step of the redshift grid. ``lvm-dap-yaml-set-z`` writes ``auto_z_del``, which is **not** read by ``lvm-dap-conf``.
   * - ``auto_z_bg``, ``auto_z_sc``
     - true, true
     - true
     - Continuum subtraction and sky-line masking before the search.
   * - ``min_matches``
     - 3
     - 3
     - Minimum number of matched lines for a systemic gas velocity.
   * - ``peak_threshold``, ``n_cut_peaks``
     - varies
     - 2, 1
     - Peak detection in the integrated spectrum.
   * - ``velocity_tolerance``
     - varies
     - 150
     - Velocity tolerance v_tol (km/s): Ca II start ±v_tol/3, and the fitting window of the lines (``gas_map_spatial_fit_fraction`` × v_tol).
   * - ``max_cluster_span``, ``max_adjacent_distance``
     - 300, 100
     - (not set)
     - Grouping of lines in the integrated fit (Å).

Gas-velocity prepass
--------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``gas_map_enabled``
     - true
     - true
     - Run the prepass.
   * - ``gas_map_fixed_velocity``
     - false
     - false
     - Fix the line velocities at the seed.
   * - ``gas_map_wave_min``, ``gas_map_wave_max``
     - 6548.05, 6730.82
     - 6400, 6800
     - Rest-frame interval of the peak search (Å).
   * - ``gas_map_padding``
     - 60
     - 60.0
     - Padding of the interval (Å).
   * - ``gas_map_velocity_half_range_kms``
     - 300
     - (not set)
     - Half-range of the search (km/s).
   * - ``gas_prior_redshift``, ``gas_prior_source``
     - (stellar prior)
     - (not set)
     - Gas prior and its origin, written by ``lvm-dap-yaml-set-z``.
   * - ``gas_map_sn_cut``
     - 5
     - 3.0
     - Minimum S/N of the Hα candidates.
   * - ``gas_map_min_matches``, ``gas_map_peak_threshold``
     - 2, 2.0
     - 2, 2.0
     - Matched lines and peak threshold.
   * - ``gas_map_halpha_weighted_seed``
     - false
     - true
     - Hα-anchored identification weighted by the integrated line ratios.
   * - ``gas_map_halpha_only_fallback``
     - false
     - true
     - Accept an Hα-only seed when no multi-line solution exists.
   * - ``gas_map_spatial_peak_seed``
     - false
     - true
     - Spatial regularisation of the seeds.
   * - ``gas_map_spatial_peak_sn_cut``
     - none
     - 5
     - Minimum S/N of the seeds used as neighbours.
   * - ``gas_map_spatial_neighbors``
     - 6
     - 12
     - Number of neighbours.
   * - ``gas_map_spatial_velocity_n_sigma``, ``gas_map_spatial_flux_n_sigma``
     - none
     - 3, 4
     - Rejection thresholds in velocity and flux.
   * - ``gas_map_spatial_iterations``
     - 1
     - 3
     - Iterations of the filter.
   * - ``gas_map_spatial_fit_fraction``
     - 0.25
     - 0.33
     - Half-width of the line-fit window as a fraction of ``velocity_tolerance``.
   * - ``gas_map_compare_halpha``
     - true
     - (not set)
     - Fixed-versus-refined Hα diagnostic.
   * - ``n_narrow``, ``n_medium``, ``n_broad``, ``n_iter``
     - 3, varies, 21, 5
     - 5, 15, 21, 5
     - Smoothing widths (pixels) and iterations of the continuum decomposition of the prepass.

Emission-line estimators
------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``pm_fit_engine``
     - fit3d
     - fit3d
     - PM engine.
   * - ``pm_fit3d_recovery``
     - false
     - false
     - Compare a second FIT3D candidate fit per cluster.
   * - ``ignore_gas``
     - —
     - false
     - Skip the emission lines.
   * - ``single-gas-fit``
     - —
     - true
     - One pass of the gas fit.
   * - ``sigma-gas``
     - —
     - 0.8
     - Starting dispersion of the gas lines (Å).
   * - ``fit_PEK``
     - true
     - (not set)
     - Run PEK.
   * - ``pek_velocity_start``
     - np_weighted
     - (not set)
     - PEK starting velocity: flux-weighted NP group velocity (``pm`` for the PM start).
   * - ``pek_np_weighted_halfwidth``
     - 20
     - (not set)
     - Minimum half-width (km/s) around the NP start.
   * - ``pek_velocity_tolerance``, ``pek_dispersion_tolerance``
     - none
     - 150.0, 3.0
     - Optional PEK tolerances.
   * - ``pek_fit_padding``, ``pek_max_cluster_span``, ``pek_max_adjacent_distance``
     - 20, 75, 25
     - 20.0, 75.0, 25.0
     - PEK groups (Å).
   * - ``pek_halpha_restart``
     - false
     - true
     - Hα-seeded alternative PEK fit where eligible.
   * - ``pek_flux_lower_nsigma``
     - none
     - (not set)
     - Lower flux bound in units of the flux error (Step 3 uses 1 when unset).
   * - ``smooth_method``
     - (25 Å spline)
     - (not set)
     - Residual continuum: omitted, a weighted spline of 25 Å; ``wspline``, a weighted spline of ``n_medium`` Å; ``spline``, the earlier method.
   * - ``smooth_size``, ``n_leg``
     - 21, 11
     - (not set)
     - Earlier residual-continuum parameters.
   * - ``remask``
     - false
     - (not set)
     - Additional LSF-aware masking.

Two kinematic components
------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``multicomp_continuum_mask``
     - false
     - false
     - Exclude the lines of all detected components from the stellar fit. Required by ``secondary``.
   * - ``secondary``
     - false
     - false
     - Scan and measure a second component.
   * - ``strong_priority``
     - false
     - (not set)
     - Strong-line priority rules of the scan.
   * - ``multicomp_fit_mode``
     - sequential
     - sequential
     - ``sequential`` or ``joint``.
   * - ``multicomp_refine``
     - false
     - false
     - Joint refinement of close components (Step 3).
   * - ``multicomp_scipy_experiment``
     - varies
     - true
     - SciPy bounded least squares in the joint refinement.
   * - ``multicomp_forced``
     - = secondary
     - false
     - Forced fit of the second component in all fibers.
   * - ``do_pilot_fit``
     - false
     - false
     - Fit the second component once before the primary.
   * - ``heii6560_max_ratio``
     - 0.1
     - (not set)
     - Maximum He II 6560/Hα ratio accepted by the scan.

Gaia DR4 foreground (2.1.4)
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``gaia_foreground``
     - true
     - true
     - Annotate the fibers with the light of the Gaia stars.
   * - ``gaia_cache_dir``
     - none
     - (not set)
     - Catalogue cache directory.
   * - ``gaia_offline``, ``gaia_refresh``
     - false, false
     - (not set)
     - Use only the cache; force a new query.
   * - ``gaia_star_gmax``, ``gaia_star_nmax``
     - 16.0, 20000
     - (not set)
     - Magnitude limit and maximum number of stars.
   * - ``gaia_star_seeing_arcsec``
     - 2.0
     - (not set)
     - Seeing fallback (arcsec).
   * - ``gaia_frac_dominated``
     - 0.5
     - (not set)
     - Light-fraction threshold of ``gaia_fg_dominated``.
   * - ``gaia_radius``
     - 0.268
     - (not set)
     - Query radius (deg).
   * - ``gaia_tap_url``, ``gaia_timeout``
     - ESA TAP, 300
     - (not set)
     - Gaia TAP service and timeout (s).
   * - ``gaia_footprint``
     - none
     - (not set)
     - Optional footprint.

Gaia star cleaning (2.1.5, Magellanic Clouds only)
--------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``gaia_star_cleaning``
     - false
     - (not set)
     - Remove Milky Way Gaia stars from the fibers (:doc:`GaiaStarCleaning`).
   * - ``gaia_star_cleaning_method``
     - subtract
     - (not set)
     - ``subtract`` or ``interpolate``.

Star cleaning of the Local Volume refit (2.1.6)
-----------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``lv_star_min_gaia_frac``
     - 0.1
     - 0.1
     - ``lvm-dap-clean-st-mw`` subtracts a Milky Way star only where the first-pass
       ``gaia_frac`` is above this value (:doc:`LocalVolume`).
   * - ``lv_star_cleaning_method``
     - ``guess``
     - ``guess``
     - Star spectrum of ``lvm-dap-clean-st-mw``: ``guess`` (first-pass stellar models) or
       ``template`` (RSP template fit with the Gaia parameters).
   * - ``lv_star_guess_chi2_factor``
     - None
     - ``null``
     - With ``guess``, fibers whose neighbours have a median first-pass ``MIN_CHISQ`` above
       this factor times the frame median take the template fit; ``null`` = never.

Cubes
-----

.. list-table::
   :header-rows: 1
   :widths: 28 14 18 40

   * - Key
     - Default
     - Repository YAML
     - Meaning
   * - ``cube_x_range``, ``cube_y_range``
     - full axis
     - —
     - Crop ``[start, stop)`` of the cube.
   * - ``create_cube_mask``
     - true
     - —
     - Mask invalid samples and their 3×3 neighbours in original 3DCubeGen files.
       SFrame-style cubes use their stored ``MASK``.
   * - ``cube_input_scale``
     - from BUNIT
     - —
     - Factor into DAP flux units (flux and errors).
   * - ``cube_lsf_sigma``
     - none
     - —
     - Optional instrumental Gaussian sigma (Å). Leave unset to use a stored LSF.
