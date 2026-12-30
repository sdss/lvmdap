Gaia star cleaning in the Magellanic Clouds (2.1.5)
===================================================

.. note::

   New in 2.1.5 (in development). Optional; off by default.

Fields in the LMC, SMC and Magellanic Bridge contain bright Milky Way stars. Their
light changes the continuum and the Balmer absorption of the fibers they fall in,
and therefore the emission-line measurements. With ``gaia_star_cleaning: true``,
``lvm-dap-conf`` removes those stars from the fibers before the per-fiber
analysis. Only the stars are removed; the Milky Way ISM is fitted as usual
(component ``C02``, :doc:`DapConf`).

Background
----------

The DR20 procedure for Local Volume galaxies (:doc:`LocalVolume`) detects and
subtracts foreground stars by cross-matching with Gaia DR3. In the Clouds the
problem is the same, but the stars are mixed with Cloud members, so only the
stars that are Milky Way members are removed.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Key
     - Default
     - Meaning
   * - ``gaia_star_cleaning``
     - false
     - Remove Milky Way Gaia stars from the fibers.
   * - ``gaia_star_cleaning_method``
     - subtract
     - ``subtract``: fit and subtract the star. ``interpolate``: replace the
       fiber by its neighbours.

The Gaia options of the foreground annotation (``gaia_cache_dir``,
``gaia_offline``, ``gaia_star_gmax``, ``gaia_star_seeing_arcsec``, …,
:doc:`YAMLConfig`) apply.

A minimal YAML entry::

   gaia_star_cleaning: true            # method: subtract (default)

The cleaning acts only when the field centre is inside the LMC, SMC or Magellanic
Bridge footprints used by ``lvm-dap-yaml-set-z`` (:doc:`SetZ`). Elsewhere the key
is ignored and the log says so.

Method
------

The cleaning runs after the fit of the integrated spectrum and before the
per-fiber analysis.

1. **Stars.** The Gaia DR4 catalogue of the exposure is taken from the Gaia cache,
   or queried when it is not cached (``gaia_offline`` is honoured). A cached
   catalogue is valid when its centre is within 5 arcsec of the field centre. A star is a
   Milky Way member when its parallax is at least 5 times its error. Proper motions
   and radial velocities are not used.
2. **Star fibers.** A fiber contains a star when at least 1% of the star's light
   falls in the fiber (fiber radius 17.65″, seeing from ``GDRCOADD FWHMMED`` or
   ``gaia_star_seeing_arcsec``). There is no brightness threshold.
3. **Background.** For each star fiber, the spectrum expected without the star is
   the inverse-distance weighted mean of the valid fibers of the two rings around
   it (6 + 12 fibers), excluding fibers that contain a Milky Way star or are masked.
   At least 6 valid neighbours are required. Its error at each wavelength is
   1.4826 × MAD of the neighbours / √N.
4. **Removal.**

   * ``subtract`` (default): the difference *fiber − background* is fitted with
     the RSP template of the star's Gaia T\ :sub:`eff` and log g (blend of the two
     nearest templates), reddened with its Gaia A\ :sub:`0`, times a linear function
     of wavelength. Bad pixels and the emission-line windows are excluded from the
     fit. The fitted star is subtracted from the fiber; its error (from the fit
     covariance) is added in quadrature to the fiber error. The fiber keeps its own
     emission lines and noise.
   * ``interpolate``: the fiber is replaced by the background spectrum and its
     error. The emission lines are then those of the neighbours.

5. **Fibers that cannot be cleaned** (fewer than 6 valid neighbours; with
   ``subtract`` also missing Gaia T\ :sub:`eff`, log g or A\ :sub:`0`, or no usable
   fit) keep their original spectrum and error and get a warning.

The fitted star has no velocity shift and is not matched to the LSF, and its
amplitude is not constrained to be positive. For very bright stars the residuals
of the star (mainly at the Balmer lines) can be fitted as emission lines; these
fibers are not treated differently.

Products
--------

Columns of the ``PT`` extension:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Column
     - Meaning
   * - ``gaia_mw_star``
     - The fiber contains a Milky Way Gaia star.
   * - ``cleaned``
     - The star was removed from the fiber.
   * - ``gaia_clean_warning``
     - 1 when the fiber contains a Milky Way star but could not be cleaned.

Cleaned fibers are excluded from the ``avg_`` products. The 2.1.4 foreground
annotation (``gaia_frac``, ``mw_weight_frac``, ``gaia_fg_dominated``) is unchanged.

Test
----

Exposure 52296 (LMC, 276 fibers, ``few`` configuration, 4 fiber workers): 18
fibers contain a Milky Way star; all 18 were subtracted. With subtraction the
noise of the cleaned fibers stays at the level of the original fiber, and their
lines are their own; with interpolation the noise is about 3–4 times lower and the
lines are those of the neighbours. Faint stars (fitted star below 0.3 of the
background at 6000–6400 Å) give results close to no cleaning. For the brightest
star (42 times the background) the Milky Way Hα is recovered (445 ± 36 against 73
without cleaning). From about 6 times the background, residuals of the star appear
as broad or negative lines in ``C01``.
