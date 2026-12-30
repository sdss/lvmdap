Pipeline workflow: overview
===========================

This page describes the analysis of one exposure by ``lvm-dap-conf`` in
version 2.1.X. The methods are described in detail in the 2.1 article
(sections given in brackets); the configuration keys are listed in
:doc:`YAMLConfig`. The programs have their own pages: :doc:`SetZ` (step 0),
:doc:`DapConf` (steps 1–8), :doc:`GenOutputModel` and :doc:`SimSpecRSP`.

The per-fiber core is unchanged with respect to Paper I:

#. the non-linear stellar parameters (velocity, dispersion, attenuation) are
   derived with a small RSP library;
#. a first parametric model of the strongest emission lines is subtracted;
#. the stellar continuum is decomposed with a larger RSP library at fixed
   non-linear parameters;
#. the emission lines are measured on the gas-only spectrum.

Version 2 adds the steps before and after this core described below.

0. Velocity priors (before the run)
-----------------------------------

``lvm-dap-yaml-set-z`` writes the priors of the pointing into the YAML file
(§4.2). It reads the Gaia radial-velocity map (``_legacy/gaia_rv_map.fits``,
HEALPix N\ :sub:`side` = 128) at the pointing centre and converts the
heliocentric velocity to the observed frame:

.. math::

   z_0 = (\bar v_{\rm Gaia} - v_{\rm hel}) / c ,

with v\ :sub:`hel` the DRP heliocentric correction (``HVCOR``, keyword
``HIERARCH WAVE HELIORV_SCI``). The stellar redshift range is
z\ :sub:`0` ± n\ :sub:`σ` max(σ\ :sub:`Gaia`, 20 km/s)/c.

The gas window depends on the location:

* Milky Way and Local Group galaxies other than the Magellanic Clouds: centred
  on the Gaia velocity, with a half-range of 2σ\ :sub:`Gaia` limited to
  40–100 km/s (``gas_regions.yaml``);
* LMC, SMC and Magellanic Bridge (2.1.4): two windows from the merged Gaia DR4
  map. The Cloud component (C01) is at the map velocity ± clip(2σ, 40, 100)
  km/s and the Milky Way component (C02) at −60 to +80 km/s, both converted to
  the observed frame.

The gas prior and window are written as ``gas_prior_redshift``,
``gas_map_velocity_half_range_kms`` and ``gas_prior_source``. Without them, the
gas window falls back to ±300 km/s around the stellar prior; every production
configuration should therefore be processed with ``lvm-dap-yaml-set-z``.

1. Reading the input and the mask
---------------------------------

The input (LVM SFrame, generic RSS, LVM simulation or 3DCubeGen cube; see
:doc:`InputFormat`) is read and one mask per fiber and wavelength is built from
(§8.1):

* the DRP pixel mask;
* the configured wavelength ranges (for example, the arm junctions);
* windows around the sky lines, optionally scaled with the local LSF;
* samples with a non-finite or non-positive LSF.

The same mask is applied in every later step. Masked samples that are repaired
by interpolation to keep the numerical routines finite carry zero weight in
every fit. The products store the input mask (``MASK``) and the effective mask
(``BADPIX``).

2. Integrated spectrum
----------------------

The valid fibers are co-added with inverse-variance weights and the result is
analysed with the full procedure (§4). It gives:

* the stellar systemic velocity, anchored on Ca II H and K: a linked Gaussian
  fit gives the starting value, and the RSP fit leaves the velocity free within
  ±``velocity_tolerance``/3;
* the gas systemic velocity, from the emission peaks between [N II] 6548 and
  [S II] 6731 matched to the reference lines (``GASZINT``). Without enough
  matched lines it falls back to the prior;
* the integrated line ratios used to weight the line identification in the
  fibers.

He II 6560 (126 km/s from Hα) and [O I] 6300 (sky) are never used in the
redshift searches. The results are written to the ``m_LABEL`` products.

3. Stellar component
--------------------

Fibers whose mean flux in the window of the non-linear fit (3890–4050 Å,
redshifted) exceeds ``SN_CUT`` times its mean error are fitted individually
(§5). For the other fibers, the stellar parameters and RSP coefficients are
interpolated on the sky with a two-dimensional spline, and the stellar model is
rebuilt from them. In the final pass every fiber adopts these parameters. The
combined template is attenuated by A\ :sub:`V`, normalized to one in the
normalization window, and multiplied by the observed median flux of that window,
which already includes the dust. When that median is negative, only the smooth trend
of the model is used, so the absorption features are not inverted. The production RSP libraries are derived from DESI DR1 (342
templates for the decomposition and 36 for the non-linear fit; §5.3).

4. Gas-velocity prepass
-----------------------

Each fiber receives a velocity seed for the line fits (§6;
``gas_map_enabled``):

#. **Peaks.** Emission peaks are detected in the continuum-subtracted spectrum
   within ``gas_map_wave_min``–``gas_map_wave_max`` (rest frame), extended by
   the search range (``gas_map_velocity_half_range_kms``, 300 km/s by default).
#. **Identification.** Every peak is an Hα candidate (S/N ≥ ``gas_map_sn_cut``)
   whose score is supported by the other strong lines, weighted by the
   integrated line ratios. Only the configured strong lines can define a
   velocity; He II 6560 and [O I] 6300 never do.
#. **Spatial regularisation.** A seed that differs from those of its
   ``gas_map_spatial_neighbors`` nearest neighbours both in velocity and in flux
   is rejected and replaced by interpolation; the stellar velocity is the last
   fallback.

The line fits explore ±``gas_map_spatial_fit_fraction`` × ``velocity_tolerance``
around the seed. A seed offset from the true velocity by more than this
half-width cannot be recovered. The diagnostics of each fiber are written to
``GAS_SPATIAL_SEED``. ``gas_map_fixed_velocity`` (false by default) fixes the
velocity at the seed.

5. Emission lines
-----------------

The lines are measured on the gas-only spectrum, computed with the stellar
model of the fiber itself (§7):

* **PM**: Gaussian fits of the strongest lines of the pointing (up to ten lines
  with S/N > 10 in the integrated fit), initialised at the seed; the other lines
  of each group are solved with linear amplitudes at fixed kinematics.
* **NP**: non-parametric moments of every line of the catalogue, plus the
  flux-weighted velocity of each group (``vel_w``).
* **PEK** (``fit_PEK``): groups of lines (span ≤ ``pek_max_cluster_span``,
  adjacent lines closer than ``pek_max_adjacent_distance``) fitted with a common
  velocity and intrinsic dispersion and LSF-convolved Gaussians. By default the
  fit starts at the NP group velocity (``pek_velocity_start: np_weighted``).
* **BEST**: for each fiber and group, the estimator with the lowest reduced χ²
  on a common set of pixels.

The residual continuum left in the gas-only spectrum is modelled with an
inverse-variance weighted smoothing spline. Its scale is 25 Å when
``smooth_method`` is omitted from the YAML file. When ``smooth_method: wspline``
is written explicitly, the scale is ``n_medium`` (in Å). ``smooth_method: spline`` restores the earlier continuum.
Unmeasurable quantities are NaN, and fluxes keep their sign.

6. Two kinematic components (optional)
--------------------------------------

With ``secondary: true`` (which requires ``multicomp_continuum_mask: true``)
(article appendix "Strategy for fields with several kinematic components"):

#. Before the stellar fit, the spectra are scanned for the strong lines with a
   matched filter within ±400 km/s of the prior. The primary component is the
   candidate closest to the gas seed within the primary window; the secondary is
   the best-scoring candidate separated from it by more than 2.5 times the line
   width. The lines of all detected components are excluded from the stellar
   fit.
#. In the fibers with a second component, each component is fitted on the
   observed spectrum minus the BEST model of the other (with its uncertainty
   added to the errors), within ±33 km/s of its scan velocity. Coincident lines
   are refitted jointly with the [O II] and [S II] doublet ratios bounded to
   their physical ranges (``rbound``).
#. When the components are closer than 250 km/s, a bounded joint fit of both
   refines them (Step 3; ``REFINE_QA``).
#. The second component is also force-fitted in all fibers
   (``multicomp_forced``, on with ``secondary``) at the median kinematics of the
   nearby detections (``FORCED_SEC``).
#. Optionally (``do_pilot_fit``, off by default) the second component is fitted
   once before the primary.

The components are stored as ``C01`` and ``C02``; the header keyword
``MWRESULT`` and the table keyword ``MW`` identify the Galactic one. The
sequential treatment is valid for components separated by more than about
150–200 km/s; more than two components are not considered.

7. Gaia foreground annotation (optional, 2.1.4)
-----------------------------------------------

With ``gaia_foreground: true``, the Gaia DR4 stars of the field
(G < ``gaia_star_gmax``) are read from a cache or queried and matched to the
fibers. Their spectra are predicted from the fitted RSP templates and scaled
with the BP and RP photometry, giving for each fiber the fraction of the fitted
stellar continuum due to these stars (``gaia_frac``) and its Milky Way weight.
The annotation is written to the products and does not change any fit.

8. Products
-----------

The DAP and MODEL files of the fibers, the integrated spectrum (``m_``) and the
average (``avg_``) are written in the selected output profile (see
:doc:`Products`). The ``INFO`` extension records the configuration of the run.
