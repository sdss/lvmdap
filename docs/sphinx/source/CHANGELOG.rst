Changelog
=========

The version is written in the ``DAP_VER`` keyword of the primary header of every
product. Since 2.1.3 the product-format version ``PRODVER`` is the same.

2.1.7, additional line mask off in the survey configuration
-------------------------------------------------------------

Tag ``2.1.7.270101.3``. The code is that of ``2.1.7.270101.2``, and only the configuration file changes.

* ``stellar_kinematics_mask_lines`` is now ``null``. The option and its definition do not change, and the 17 lines are kept in a
  comment of the configuration file.
* **Reason.** The fluxes injected in the simulations come from the analysis of a real exposure, and they include residuals of the
  stellar subtraction, such as Ca II K in emission. In 211 spectra with σ\* between 10 and 200 km/s, the median offset of σ\* decreases
  from +24 to +13 km/s when this line is not injected, and the additional mask then changes it to -5 km/s. The rms of v\* is 13
  and 12 km/s without and with the mask. Thus, the values of the previous tag overestimate the gain.
* **Observed binned frames.** The effect is not conclusive. The scatter of v\* decreases from 21 to 16 km/s in the Rosette, and that of
  the difference between the stars and the gas from 45 to 26 km/s in NGC 1365 (5 apertures). In IC 1613 (5 apertures) v\* changes by
  up to several hundred km/s, without a better agreement with the galaxy, where the high-order Balmer and He I lines can be in absorption.

2.1.7, mask of the stellar kinematics and velocity range of the Local Volume
------------------------------------------------------------------------------

Tag ``2.1.7.270101.2``.

* **Additional gas lines masked in the measurement of v\* and σ\*** (``stellar_kinematics_mask_lines``; methods ``grid_self``,
  ``fourier`` and ``fourier_grid``). The line mask contained only the strong lines and the detected peaks. In bright nebulae the
  other lines of the fitted window biased v\* and σ\*. The survey configuration lists 17 lines of H I, He I, [Ne III] and [S II].
  They are masked only in this step, and not in the stellar decomposition. Without the entry, the mask does not change.
* **Recovery in simulations** (complete analyses). In 108 binned spectra with bright emission lines, the rms of the errors of v\*
  decreases from 77 to 37 km/s, and the fraction of errors above 100 km/s from 18 per cent to zero. In 211 spectra with σ\* between 10
  and 200 km/s, the rms of v\* decreases from 15 to 14 km/s, and the median offset of σ\* from +24 to +3 km/s, with a scatter of
  26 km/s. Masking the complete list of lines, or wider windows, does not improve these results.
* **Real data.** In a binned frame of the Rosette the median fluxes of the bright lines change by less than 0.1 per cent. In
  NGC 1365, the scatter of the difference between the velocities of the stars and the gas decreases from 45 to 26 km/s (5 apertures).
* **Local Volume refit:** new entry ``stellar_velocity_tolerance``, the half width of the window of the stellar velocity. When it is not
  set, it is ``velocity_tolerance`` (150 km/s), and 500 km/s in the refit, as for the gas. In the previous tags the refit limited
  v\* to ±150 km/s around the integrated velocities. The five directly fitted apertures of NGC 1365 do not change.
* **Limitation.** If the systemic velocity of the galaxy is below about 500 km/s, or close to it, the new window includes that of the
  Milky Way. In M 83 (513 km/s), the seven apertures (of 24) that stopped at the lower limit now have velocities between -15
  and 184 km/s, five of them within 20 km/s of zero, most probably from foreground stars. These values do not correspond to the galaxy.

2.1.7, direct fit of the stellar velocity and dispersion
---------------------------------------------------------

* **New methods of the stellar kinematics**, selected with ``stellar_kinematics_method`` (module ``lvmdap/stellar_fourier.py``):

  * ``fourier``: direct fit of the templates of ``rsp-nl-file``, convolved with a Gaussian velocity distribution through its
    analytic Fourier transform, with non-negative weights and a multiplicative Legendre polynomial. The method was published by
    Cappellari & Emsellem (2004) and Cappellari (2017). The implementation is independent, without code of pPXF.
  * ``fourier_grid``: v\* of ``fourier``, and σ\* of the grid of ``grid_self`` centred on that velocity.

* **The survey configuration uses** ``fourier`` (``_legacy/lvm-dap_SN5_general_2.1.7.yaml``, which replaces the file of 2.1.6).
  To recover the results of 2.1.6, set ``stellar_kinematics_method: grid_self``. Since the tag ``2.1.7.270101``, ``fourier`` is
  also the method when the entry is missing or ``null`` (``grid_self`` in the tag ``2.1.7``). New optional entries: ``stellar_fourier_mdegree`` (4) and ``stellar_hybrid_vel_range`` (5 km/s).
* **Only the spectra with a direct stellar fit change.** FIT3D derives the stellar population with v\* and σ\* fixed, as before.
  If the fit fails, the first loop (FIT3D search) is kept. The Local Volume refit uses the same method.
* **Recovery in simulations.** Complete analyses of 215 simulated spectra with 25 templates, a S/N of 20 and
  σ\* between 10 and 200 km/s: the rms of the errors of v\* is 15 km/s with both new methods and 71 km/s with ``grid_self``, and
  the fraction of errors above 100 km/s decreases from 19 per cent to zero. The correlation between the recovered and injected
  σ\* is 0.87 (``fourier``), 0.84 (``fourier_grid``) and 0.78 (``grid_self``), with a scatter of 32 to 44 km/s. Therefore, σ\* of
  individual fibers is still uncertain. The same fit applied to the 1499 bright spectra of the simulation of the article, with 5
  templates, gives an rms of 18 km/s in v\*, instead of 73 km/s.
* **Agreement with the Rust version.** In 211 simulated spectra with a direct fit, both implementations of ``fourier`` agree within
  0.06 km/s in v\* and 0.5 km/s in σ\*. For ``fourier_grid`` v\* agrees in the same way, and the median difference in σ\* is
  0.9 km/s, with a maximum of 41 km/s.
* **Real data.** In binned frames of the Rosette, the LMC and IC 1613, the median change of the Hα flux is 0.00, 0.02 and 1 per
  cent, respectively, with respect to 2.1.6. In the binned frames of M 83 and NGC 1365 it is 0.5 and 0.4 per cent. Hδ in M 83
  decreases by 7 per cent (median of 4 apertures).
* **Limitation.** A velocity or a dispersion at the limit of its range is not a measurement. In M 83, 7 of the 24 directly fitted
  apertures stop at the lower limit of the velocity, and 6 of them also at the limit of σ\* (300 km/s).

2.1.6, final documentation
--------------------------

* Version 2.1.6 is the final one of the 2.1.x series. The tag ``2.1.6.261231`` contains the final code. The changes of this
  section are later than the tag, and they do not modify the pipeline.
* **New directory** ``_examples/paper_2.1.6``, with the script that creates the simulated frames of the article on this
  version, and the revision of the code used for each of its results (see :doc:`PaperSimulations`).

2.1.6, commands lvm-dap-gen-out-mod and lvm-dap-sim
---------------------------------------------------

* **Both commands work now with the products of version 2.1.3 or later.** They stopped with an error, because they searched
  for the names of the columns and extensions of version 1. The older products follow the same procedure as before.
* ``lvm-dap-gen-out-mod`` writes a file with the format of the MODEL file, for frames, RSS files and cubes (see
  :doc:`GenOutputModel`).
* ``lvm-dap-sim`` has new options for the reference files, the noise, the velocity of the stars and the seed (see
  :doc:`SimSpecRSP`).
* Corrected an undefined variable (``full_verbose``) in ``model_rsp_elines_single_main``, used by the old procedure.
* The new module ``lvmdap/table_models.py`` calculates the models from the tables.
* These changes do not modify the results of ``lvm-dap-conf``.
* Tag ``2.1.6.261231``. It also includes the changes of the next two sections.

2.1.6, masked pixels in the degenerate blends of BEST
-----------------------------------------------------

* When the fluxes of two blended lines have opposite signs, BEST adopts the flux in an aperture.
  The masked pixels were not included, so part of the flux was lost when a mask was within the
  line. They are now filled with the Gaussian profile of the line, scaled to the unmasked pixels,
  and the error includes at least 20 per cent of the filled flux.
* **New YAML entry** ``best_degenerate_min_visible: 0.1``. With a lower unmasked fraction of the
  profile, the group is not measured (NaN).
* The columns ``degen_<line>_best`` are now also in the compact products, with two new values: 3
  (masked pixels filled) and 4 (not measured because of the mask). They are written as integers.
  Before, the full products contained them as logical values, so 1 and 2 could not be separated.
* The fluxes without masked pixels within the line do not change. In exposure 6109 the effect was
  relevant (more than 5 per cent of the profile masked) in 4 of the 2489 replaced lines with
  S/N > 10, without counting Hα and [N II].

2.1.6, notebooks and cleaning of the repository
------------------------------------------------

* **New notebooks for 2.1.6**, in Jupyter and marimo versions, with their own example data (see :doc:`Notebooks`).
  ``lvm-dap-conf`` follows the complete procedure with the code of the script. The old versions of ``lvm-dap-conf`` and
  ``lvm-dap-gen-out-mod`` have now the suffix ``_v1.1.0``. The rest of the old notebooks are in ``notebooks/archive``,
  without outputs.
* **New small templates** in ``_rsp``: ``rsp-4.fits`` and ``rsp-36.fits`` are now the empirical DESI templates of
  version 57 (`doi:10.5281/zenodo.25768488 <https://doi.org/10.5281/zenodo.25768488>`_). They were model templates of
  version 41. The survey run of 2.1.6 used version 48, and version 57 is now the recommended one.
* **New example data** in ``_examples/rosette``: binned frame, cube and products of the DR20 exposure 30873.
* **Removed files, not used by any command, module, test or document:** editor backups, ``build/``, ``dist/``,
  ``lvm_dap.egg-info/``, ``setup.py`` and ``setup.OLD.py`` (the package is built from ``pyproject.toml``),
  ``README.231115.md``, the old scripts ``dap.231118.py``, ``dap.231124.py``, ``dap.back.py``, ``dap_joshua.py`` and
  ``mwm_dap.231025.py``, and ``pek_tools_PM_dependent.py``. The commands of version 1.2.0 (``lvm-dap-outdate`` and
  ``lvm-dap-conf-v120``) and the files they need are kept.
* All the notebooks were executed from beginning to end without errors with the example data. The tables of ``lvm-dap-conf``
  agree with those of the command within one part in a million (15211 columns).
* These changes do not modify the results.

2.1.6, σ\* limit of the Magellanic Clouds
-----------------------------------------

* The ``PEK_ELINES_*`` tables of two-component runs are written after the component loop. They held
  the preliminary PEK values before; BEST, NP, PM and the MODEL planes were correct.
* A cached Gaia catalogue is reused when its centre is within 5 arcsec of the requested one (the rest
  of the query must be identical). Before, any change of the centre after a new reduction of the
  frame required a new query.
* **New YAML entry** ``stellar_sigma_cloud: [30, 10, 0.1, 90]``. For pointings in the LMC, SMC
  and Magellanic Bridge, ``lvm-dap-yaml-set-z`` writes it to ``stellar_sigma``, and its maximum
  to ``stellar_grid_self_sigma_range``, unless they are already set. It affects only the stars:
  the width of the gas lines keeps the limit of ``sigma`` (30 km/s). ``null`` gives the previous
  behaviour. The same rule and values are used by the Rust version since 3.2.0.
* Tag ``2.1.6.261230.1``.

2.1.6, choice of the star cleaning of the Local Volume
------------------------------------------------------

* **Two methods.** ``lv_star_cleaning_method: guess`` (default) subtracts the star from the
  first-pass stellar models; ``template`` is the RSP template fit used before.
* **Optional fallback.** With ``guess`` and ``lv_star_guess_chi2_factor`` set (e.g. 2.0),
  fibers whose star-free neighbours have a median first-pass ``MIN_CHISQ`` above that
  factor times the frame median take the template fit. Off by default (``null``): the
  results do not change.
* **New column** ``PT['gaia_clean_method']``: 0 not cleaned, 1 guess, 2 template.
* This state of the code, with all the corrections of December 2026 listed below, has the
  tag ``2.1.6.261230``. The tag ``2.1.6`` is the first release (2026-12-16).

2.1.6, stellar kinematics of 2026-12-30
---------------------------------------

* **Narrow grid for the bright spectra outside the Local Volume.** ``grid_self`` now
  works in all the fits and is the default of ``stellar_kinematics_method``. After the
  FIT3D search, each directly fitted spectrum is compared with its own RSP mixture on a
  grid of v\* and σ\* around the values of that search, and FIT3D is repeated with both
  fixed. A velocity at the edge moves the grid, at most three times. The half widths are
  ``stellar_grid_self_vel_range`` and ``stellar_grid_self_sigma_range``; when they are
  not set, ``velocity_tolerance`` / 5. The Local Volume refit is not changed.
* **Optional σ\* limits for the stars only.** ``stellar_sigma: [start, step, min, max]``
  replaces ``sigma`` in the stellar fits. When it is not set, nothing changes. The maximum
  of ``sigma`` (30 km/s) still limits the width of the gas lines.

2.1.6, correction of 2026-12-29
-------------------------------

The version number does not change. The corrected installation is identified by the
source revision written to the products (see :doc:`Products`).

* **Level of the adopted stellar model.** In the final pass, each fiber adopts the
  earlier stellar fit and its model is rebuilt from the normalized coefficients. The
  model was attenuated by A\ :sub:`V` and then multiplied by the observed flux of the
  normalization window, which already includes the dust, so its level was low by
  10\ :sup:`-0.4 A_V`. The residual continuum, which is additive, filled the
  difference and diluted all the stellar absorption features. The attenuated model is
  now normalized in the same samples before the scaling
  (``scale_to_observed_flux``). The same correction is applied in
  ``lvm-dap-gen-out-mod``.
* **Affected results.** Products of 2.0.1 to 2.1.6 computed before this correction,
  in fibers with A\ :sub:`V` > 0. The Balmer lines are the most affected, mainly
  Hδ, Hγ and Hβ, followed by the Paschen lines: their fluxes are too low when the
  stellar continuum is bright compared with the line. The planes ``model_spec`` and
  ``gas_spec`` of the full model file change as well. The stellar parameters and the
  coefficients come from the earlier pass and are not changed by this step. In 1.2 and
  2.0.0 only the stellar plane written by ``lvm-dap-gen-out-mod`` is affected.
* **Fibers with a negative median continuum.** After the sky subtraction, the median
  stellar flux (``med_flux``) of faint fibers can be negative. The adopted model was
  then inverted: its absorption features became false emission, which was subtracted
  from the gas, mainly in Hδ, Hγ and Hβ. In these fibers only the smooth trend of the
  scaled model is now subtracted: the cubic spline of its medians in bins of
  ``nsp_width`` (51 Å by default), as in the ``nspline`` residual correction
  (``stellar_model_for_negative_flux``). Fibers with zero or positive ``med_flux`` are
  not changed. ``med_flux`` and the stellar parameters keep their values. The same rule
  is applied in ``lvm-dap-gen-out-mod``.

2.1.6, star cleaning of Local Volume galaxies
---------------------------------------------

In use in the survey installations since 2026-12-20, and in this repository since
2026-12-30. The version number does not change.

* **Star spectrum from the first pass.** In ``lvm-dap-clean-st-mw``, the spectrum of a
  Milky Way star is now the first-pass stellar model of the fiber minus the
  distance-weighted mean of the stellar models of at least 3 star-free neighbours
  (``subtract_star_guess``), instead of the fit of a template with the Gaia parameters
  of the star. Gaia is used only to locate the stars.
* **Faint stars.** New key ``lv_star_min_gaia_frac`` (default 0.1): stars that give
  that fraction of the flux or less are not subtracted.
* **Products.** The subtracted stars are added to ``model_spec`` and
  ``mod_joint_spec``; ``gaia_frac`` is the subtracted fraction. The errors do not
  include a term for the star (``MWERR = OBS+FGVAR``).
* The cleaning of the Magellanic Clouds is not changed (:doc:`GaiaStarCleaning`).

2.1.5 (2026-12-14)
------------------

* **NumPy 2 and recent matplotlib.** The DAP runs with NumPy 1.26.4 to 2.4.6 and
  matplotlib 3.7.3 to 3.11.2, with the same dependency ranges for every Python
  from 3.11 on; tested on Python 3.11 and 3.12 (:doc:`Installation`). The only
  code change is the integration function (``numpy.trapezoid`` where available,
  ``numpy.trapz`` otherwise). Results agree with 2.1.4 to the rounding level.
* **Reproducible runs.** New optional YAML key ``random_seed``; the seed used is
  written to ``INFO``. Each fitting step gets its own seed derived from it
  (:doc:`DapConf`).
* **Replay from INFO.** ``INFO`` gains the column ``value_yaml`` and the header
  keyword ``REPLAY`` with the configuration of the run. New command
  ``lvm-dap-info-yaml`` writes it as a YAML file, which reproduces the run
  (:doc:`Products`, :doc:`CLI`).
* **Removed commands.** ``lvm-dap-clean-outputs`` and ``lvm-dap-coadd-cubes``,
  which did not work (:doc:`CLI`).
* **Gas regions distributed.** ``_legacy/gas_regions.yaml``, the region file of
  the survey runs, is part of the repository (:doc:`SetZ`).
* **Gaia star cleaning in the Magellanic Clouds.** Optional YAML key
  ``gaia_star_cleaning`` (default false), only for LMC, SMC and Magellanic Bridge
  pointings: fibers containing a Milky Way Gaia star (parallax) are cleaned before
  the per-fiber analysis, by subtracting a fitted star
  (``gaia_star_cleaning_method: subtract``, default) or by the interpolation of the
  two neighbour rings (``interpolate``). New ``PT`` columns ``gaia_mw_star``,
  ``cleaned`` and ``gaia_clean_warning`` (:doc:`GaiaStarCleaning`).
* **Local Volume galaxies.** The command ``lvm-dap-clean-st-mw`` now runs the new
  Local Volume tool: it removes
  the Milky Way emission lines and the foreground stars from the products of a
  Local Volume exposure and refits the galaxy (``C01``), keeping the Milky Way
  measurements as ``C02`` (:doc:`LocalVolume`).
* **Sky lines.** New ``_legacy/emission_lines_sky.LVM`` (203 lines), selected from
  the sky spectra of v1.4.0-alpha exposures (S/N > 5 in at least 4 of 7), without
  lines within two resolution elements of a science line at z = 0. It adds the OH
  line at 6553.59 Å.
* **Parallel fibers.** ``--fiber-workers N`` (or YAML ``fiber_workers``; default
  ``SLURM_CPUS_PER_TASK``, otherwise 1) analyses the fibers in N processes, each with
  one numerical-library thread; results are returned in fiber order. Each fiber has
  its own random seed, so the results do not depend on N (:doc:`CLI`). For 276
  fibers of exposure 3489, eight processes reduced the time from 2309 to 780 s.
* **NP Monte Carlo errors** are computed only for the delivered measurements, not
  for intermediate fits; the errors change only within their statistics.
* **Reader.** ``read_DAP_file`` and the viewer read the component products of every
  version from 2.1.3 on (``PRODVER`` ≥ 2.1.3, compact or ``2.0``), so 2.1.5 reads
  2.1.4 products.
* **Gaia retry.** A failed Gaia query is retried as intended (an undefined
  exception name stopped the run).
* **Recorded version.** ``DAP_SHA`` and ``INFO`` ``dap_git_sha`` record the commit of
  the installed code, also for non-editable installations, with ``-dirty`` when it
  had uncommitted changes.
* **Local runner and pointing types.** New commands ``lvm-dap-run`` (set-z and the
  analysis of one exposure with the survey configuration) and
  ``lvm-dap-pointing-type`` (Cloud, Local Volume or ordinary pointing). Generic
  configuration ``_legacy/lvm-dap_SN5_general_2.1.5.yaml`` (the survey configuration,
  ``gaia_star_cleaning: false``). Cloud pointings get ``gaia_star_cleaning: true``;
  Local Volume pointings (galaxy within the field with \|z\| < 0.0129, from the
  look-up table or SIMBAD/NED) are analysed twice, the first pass kept as
  ``preliminar_*`` and the refit as the official product. If SIMBAD/NED are
  unavailable and the table has no match, the pointing is analysed as ordinary
  with the header note ``PNTNOTE`` (:doc:`LocalRunner`). NGC 6388 (a globular
  cluster) was removed from the Local Volume table (812 exposures).
* **Local Volume MODEL.** ``org_spec`` of the official Local Volume MODEL is the
  observed spectrum and ``res_joint_spec`` its residual with respect to the galaxy
  model plus ``gas_model_best_C02``; ``lvm-dap-clean-st-mw`` overwrites an existing
  output directory (:doc:`LocalVolume`).

2.1.4 (2026-12-12)
------------------

* **Gaia DR4 Cloud priors.** ``lvm-dap-yaml-set-z`` uses the merged Gaia DR4
  velocity map (``_legacy/gaia_rv_map.fits``, with a ``prior_source`` column).
  For pointings in the LMC, SMC or Magellanic Bridge footprints it writes two gas
  windows: the Cloud component (C01), at the Gaia velocity ± clip(2σ, 40, 100)
  km/s, and the Milky Way component (C02), from −60 to +80 km/s. Both are
  converted to the observed frame with ``HVCOR``. The C01 prior is kept when the
  scan finds only Milky Way gas.
* **Gaia DR4 foreground annotation** (``gaia_foreground``). A cached query of the
  Gaia stars (G < 16 by default) in each exposure is matched to the fibers. After
  the fiber fits, each fiber gets:

  * ``gaia_frac``, the fraction of its fitted stellar continuum predicted from
    those stars;
  * ``mw_weight_frac``, the Milky Way weight of that light;
  * ``gaia_fg_dominated``, a flag.

  The star spectra are matched to the fitted RSP templates and scaled with the
  BP and RP photometry. Stars without Gaia Teff and log g use the field means of
  the stars that have them. The annotation does not change the fit.
* **Configuration paths.** A leading ``../`` in the paths inside the auto-SSP
  configuration file (``config-file``) is resolved from ``lvmdap_dir``, as for
  the paths in the YAML file.
* **Sky mask.** Updated sky-mask ranges.
* **Viewer.** ``LVMview_DAP_model.py`` opens the Hα BEST C01 map by default.

2.1.3
-----

* **Overlapping lines of two components.** In the sequential fits each component
  is fitted on the observed spectrum minus the BEST model of the other, with the
  uncertainty of that model added to the errors. Coincident lines are refitted
  jointly, with the [O II] and [S II] doublet ratios bounded to their physical
  ranges (``rbound`` flags a ratio on a bound). The second component can
  optionally be fitted once before the primary (``do_pilot_fit``, off by
  default).
* **Product names.** Both output profiles use the same names: tables
  ``METHOD_ELINES_ARM_n_Cnn``, and columns and MODEL planes with the suffixes
  ``_C01`` and ``_C02``. The full profile only adds extensions and planes.
  ``read_DAP_file`` returns the new names and still reads earlier files.
* **Maps.** Final Hα and [N II]/Hα/[O III] maps for each component, plus one
  stellar map.
* **Version.** ``lvm-dap-conf --version``. NumPy is pinned to 1.26.4 for
  Python ≥ 3.10.

2.1.0 – 2.1.2
-------------

* **Two kinematic components.** The gas window of the primary component depends
  on the location: the Gaia prior, or the systemic velocity in the LMC, SMC and
  Magellanic Bridge. The residuals can optionally be scanned for a second
  component, which is measured with the same estimators. Both components are
  refined jointly when they are closer than 250 km/s (Step 3). The second
  component is force-fitted in all fibers (``FORCED_SEC``). The components are
  stored separately, with a keyword identifying the Galactic one.
* **Multi-velocity continuum mask** (``multicomp_continuum_mask``).
* **Residual continuum.** An inverse-variance weighted smoothing spline (25 Å
  when ``smooth_method`` is omitted; see :doc:`PipelineWorkflow`).
* **Output profiles.** ``compact`` and ``full`` (``--output-profile``).
* **Memory.** The memory of the two-component analysis no longer grows with the
  number of fibers that have a second component.
* 2.1.2 differs from 2.1.1 only in the console summary of the two-component
  analysis and in the names shown by the MODEL viewer.

2.0.1 and the changes leading to 2.1
------------------------------------

* **Velocity priors.** A stellar prior per pointing from the Gaia radial-velocity
  map, converted to the observed frame with the DRP heliocentric correction
  (``lvm-dap-yaml-set-z``).
* **Integrated spectrum.** Ca II H&K is always fitted. The redshift search is
  restricted to the configured strong lines, excluding He II 6560 (an alias of
  Hα) and [O I] 6300 (a sky residual).
* **Stellar continuum.** RSP libraries derived from DESI DR1 (342 and 36
  templates). Individual fits above a S/N threshold, and spatial interpolation
  for the remaining fibers.
* **Gas velocity prepass.** An Hα-anchored seed weighted by the integrated line
  ratios, spatial filtering and interpolation of unreliable seeds. Fixed-velocity
  mode is off by default.
* **Emission lines.** Revised PM and NP estimators. A new PEK estimator with a
  common velocity and intrinsic dispersion per group, started from the
  flux-weighted NP velocity. BEST selection per group by reduced χ².
* **Masks.** DRP bad pixels, an LSF-scaled sky-line mask and the general masks
  are applied to every fit and statistic. Unmeasurable quantities are NaN.
* **Line catalogues.** Revised strong, long and sky lists.
* **Products.** An ``INFO`` extension with the adopted configuration, plus
  ``BADPIX``, ``GAS_SPATIAL_SEED`` and quality-assessment extensions. A MODEL file
  with the gas planes. NP flux-weighted group velocities (``vel_w``).
* **Input.** Reconstructed cubes (3DCubeGen) in addition to RSS frames.
* **Tools.** Interactive viewers for RSS and cube products, a fiber-by-fiber
  comparison of two DAP files, and the version 1.2 program
  (``lvm-dap-conf-v120``).
* **Performance.** Batched per-fiber tables and fewer array copies. The
  processing time per exposure dropped from about three hours to about 30
  minutes.

1.2.0
-----

The version used for the SDSS DR20 LVM DAP products (archive version
``1.2.0.251218``).

1.1.0
-----

* Bug fixes in the ``get-mod`` script.
* New χ² derivation for the average spectrum.
* Corrected the emission-line model (``np.abs``).
* Model output in float32.
* RSP PDF plotting enhancements.

1.0.0
-----

Initial release: YAML configuration, LVM RSS input, RSP stellar decomposition,
emission-line fitting, non-linear fitting of redshift, velocity dispersion and
A\ :sub:`V`, DAP FITS and text outputs, and diagnostic plots.
