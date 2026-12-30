Local Volume galaxies (2.1.5)
=============================

.. note::

   New in 2.1.5. Run automatically by ``lvm-dap-run`` and the survey scheduler for
   Local Volume pointings (:doc:`LocalRunner`), or by hand as described here.

The DRP keeps the Milky Way foreground in every spectrum: foreground stars and the
diffuse emission of the Milky Way ISM, which is a science target of LVM. For the
galaxies of the Local Volume (about 1–2% of the LVM tiles) this foreground is
superposed on the galaxy. The tool described here removes it and re-analyses the
galaxy, keeping the Milky Way measurements.

The DR20 procedure
------------------

DR20 (Section 7) describes an experimental procedure, applied to NGC 4945 and
NGC 598:

1. mask the galaxy;
2. model the Milky Way emission lines from the DAP analysis of the unmasked
   fibers, with an interpolation scheme;
3. detect and subtract the foreground stars, by cross-match with Gaia DR3;
4. re-run the standard DAP with the redshift range of the galaxy.

DR20 distributes the results as ``LV_dap-rsp108-sn20-EXPNUM.fits`` next to the
standard products.

The 2.1.5 implementation
------------------------

The tool runs on the products of the standard analysis of one exposure
(``lvm-dap-conf``, two components)::

   lvm-dap-clean-st-mw DAP_FILE CONFIG_YAML OUTPUT_DIR --catalog-cache CACHE.csv

* ``DAP_FILE``: the first-pass ``LABEL.dap.fits[.gz]``; the ``LABEL.model``
  file must be next to it (compact or full).
* ``CONFIG_YAML``: the YAML of the first pass.
* ``OUTPUT_DIR``: where the cleaned frame and the new products are written. It
  must differ from the directory of the first pass.
* ``--catalog-cache``: the target/redshift cache (see below).

Steps:

1. **Target selection, from the** ``OBJECT`` **name.** The cache starts as a copy
   of ``_legacy/lvm_LV_galaxies.csv`` (812 exposures of 76 galaxies). When run by
   ``lvm-dap-run`` or the scheduler, the galaxy found by ``lvm-dap-pointing-type``
   (by position, :doc:`LocalRunner`) is passed to the tool as the only entry. A name found there uses its
   cached redshift. Other names are not Local Volume targets when they contain
   ``MW``, ``THORN``, ``ORION``, ``LMC`` or ``SMC``; a name with ``NGC`` must be
   classified as a galaxy by SIMBAD. The redshift comes from SIMBAD, or from NED
   when SIMBAD has none. Each new name is added to the cache, so it is queried
   once. For a non-target the tool stops with a message and does nothing.
2. **Milky Way component.** The whole ``C01`` or ``C02`` component, not fiber by
   fiber: in Cloud products, the component marked ``MWRESULT``; otherwise the
   component at the lower redshift (smaller median \|BEST Hα velocity\|).
3. **Milky Way emission removed.** Each fiber's own BEST emission-line model of
   that component (plane ``gas_model_best_Cnn``) is subtracted from the observed
   spectrum; no stellar or continuum model is removed, and no interpolation
   between fibers is used. The error of each subtracted line is added:
   σ\ :sub:`clean`\ ² = σ\ ² + Σ\ :sub:`lines` (e\ :sub:`flux` × profile)\ ².
4. **Foreground stars** (2.1.6). Gaia only locates the Milky Way stars: those with a
   parallax of at least 5 times its error. The Gaia DR4 catalogue recorded by the
   first pass (Gaia cache) is used; without it the tool stops. The stars are matched
   with the aperture radius (17.65″, times √\ ``nmember`` in binned frames). In each
   fiber with such a star:

   * the star spectrum is the first-pass stellar model of the fiber (``model_spec``)
     minus the inverse-distance weighted mean of the first-pass stellar models of the
     star-free fibers of the two surrounding rings (at least 3); negative values are
     set to zero;
   * it is subtracted only when the catalogue ``gaia_frac`` of the first pass is above
     ``lv_star_min_gaia_frac`` (default 0.1, 10% of the flux). Fainter stars are left
     in the spectrum, without a warning;
   * no error is added for the subtracted star;
   * fibers without a catalogue ``gaia_frac`` or with fewer than 3 star-free neighbours
     are not cleaned and get ``gaia_clean_warning = 1``;
   * optionally, when the first-pass fits of the neighbours are bad (median ``MIN_CHISQ``
     above ``lv_star_guess_chi2_factor`` times the median of the frame), the fiber takes
     the template fit, which adds the error of the star. The key is ``null`` by default
     (never): in the binned frame of IC 1613 the template left larger residuals in 24 of
     26 fibers, by a factor 2.4 for the brightest star.

   ``PT['gaia_clean_method']`` records the method: 0 not cleaned, 1 first-pass models,
   2 template.
   ``lv_star_cleaning_method: template`` uses the template fit in all the fibers; the
   products then keep the first-pass ``gaia_frac``, the stars are not added to the MODEL
   planes and ``gaia_clean_method`` is not written. In both cases ``MWERR`` is
   ``OBS+FGVAR+STAR`` when the error of a star was added.

   The default is not the cleaning of the Magellanic Clouds (:doc:`GaiaStarCleaning`), which
   fits an RSP template with the Gaia parameters of the star.
5. **Cleaned frame.** ``OUTPUT_DIR/LABEL.clean.fits[.gz]`` is a copy of the
   original lvmSFrame with the cleaned flux and error; LSF, MASK, SLITMAP and
   headers are kept, so the refit uses the same per-fiber LSF, mask and
   heliocentric correction as the first pass.
6. **Refit.** ``lvm-dap-conf`` is run on the cleaned frame with the first-pass YAML
   plus:

   * one component (``secondary``, ``multicomp_refine`` and
     ``multicomp_forced`` false);
   * ``gas_prior_source: LV`` and the galaxy redshift as prior;
   * velocity range ±500 km/s around the galaxy (``redshift``, ``auto_z_min``,
     ``auto_z_max``, ``gas_map_velocity_half_range_kms``);
   * stellar dispersion up to 300 km/s in steps of 10 km/s;
   * the fiber selection (``nx_range``, ``ny_range``) of the first pass.

   The YAML is written as ``OUTPUT_DIR/LABEL.yaml``.
7. **Milky Way kept as** ``C02``. After the refit, the emission-line tables of the
   Milky Way component of the first pass (NP, PM, PEK, BEST, as present) are copied
   into the new DAP file as ``C02``, with unchanged values and ``MW = True``. The
   subtracted model is added to the MODEL file as ``gas_model_best_C02``.

Products
--------

``OUTPUT_DIR/LABEL.dap.fits[.gz]`` and ``LABEL.model.fits[.gz]``, with the usual
names (no ``LV_`` prefix):

* ``C01``: the galaxy (refit of the cleaned spectra);
* ``C02``: the Milky Way, measured in the first pass;
* primary header: ``MWRESULT = 2``, ``MWSRC`` (first-pass DAP file), ``MWCOMP``
  (its Milky Way component number);
* ``PT['second']`` = 1 for the fibers where the Milky Way model was subtracted.

``org_spec`` of the new MODEL file is the observed spectrum (the ``org_spec`` of
the first pass), so that the galaxy model plus ``gas_model_best_C02`` can be
compared with the data. The subtracted stars are added to ``model_spec`` and
``mod_joint_spec``, so that these planes describe the observed spectrum.
``res_joint_spec`` (full profile) is
``org_spec`` − ``mod_joint_spec`` − ``gas_model_best_C02``. The other planes
(``model_spec``, ``mod_joint_spec``, ``gas_spec``, ``no_gas_spec``, the ``C01``
models) describe the refit of the galaxy. The cleaned spectrum that was refitted is
``LABEL.clean.fits[.gz]``.

``PT`` has the columns ``gaia_mw_star``, ``cleaned`` and ``gaia_clean_warning``.
``gaia_frac`` (``PT`` and ``GAIA_FIBER``) is the subtracted star over the first-pass
stellar model, and 0 where nothing was subtracted.

When run by ``lvm-dap-run`` or the scheduler, the first pass is kept next to the
official products with the prefix ``preliminar_`` (:doc:`LocalRunner`).

Differences from DR20
---------------------

* The Milky Way emission is each fiber's own BEST model, not an interpolation
  over the unmasked fibers; the galaxy is not masked.
* Gaia DR4 (cache of the first pass) instead of Gaia DR3.
* The Milky Way measurements are kept as ``C02`` of the new products.
* Product names are not changed.

Sky lines
---------

The ±500 km/s refit window can include residuals of night-sky lines. In the test
on IC 1613 (exposure 3489) the OH line at 6553.59 Å was fitted as Hα at about
−430 km/s in 25 fibers. In 2.1.5 this line is in the sky list
(``_legacy/emission_lines_sky.LVM``, :doc:`YAMLConfig`), and the final test has no
such detections. The list also masks the OH lines at 6544.07 and 6577.32 Å, which
coincide with [N II] 6548 and 6583 at about −200 and −280 km/s; for IC 1613
(−253 km/s) part of [N II] 6583 is masked, and the fit uses the remaining pixels.

Test
----

IC 1613 (exposure 3489, 276 fibers), with the 2.1.5 test build. First pass: Milky Way
Hα at −8 km/s (274 fibers) and IC 1613 at −254 km/s (28 fibers with S/N > 3). After
the Milky Way removal and the refit, IC 1613 Hα is detected in 35 fibers; 9 star
fibers were replaced by the median of their neighbours, the rule of that build. The test of the final 2.1.5 version (single-component refit,
``C02`` archive, new sky list) is pending.
