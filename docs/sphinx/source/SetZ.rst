Pipeline workflow: lvm-dap-yaml-set-z
=====================================

``lvm-dap-yaml-set-z`` writes the velocity priors of one exposure into a copy of
the YAML configuration. It is run once per exposure, before ``lvm-dap-conf``.

Entry point: ``lvmdap/_cmdline/set_dap_redshift.py``, function ``_main``.

Syntax
------

.. code-block:: bash

   lvm-dap-yaml-set-z [options] LVM_FILE GAIA_RV_MAP CONFIG_IN.yaml CONFIG_OUT.yaml

* ``LVM_FILE``: the input exposure (for the pointing and the heliocentric
  correction).
* ``GAIA_RV_MAP``: the Gaia velocity map (FITS or ECSV); the package provides
  ``_legacy/gaia_rv_map.fits``.
* ``CONFIG_IN.yaml``: the configuration to start from; ``CONFIG_OUT.yaml``: the
  configuration written.

Procedure
---------

#. **Heliocentric correction.** ``HVCOR`` is read from the primary-header keyword
   ``HIERARCH WAVE HELIORV_SCI`` (``--hvcor`` overrides it). The run stops if the
   keyword is missing. A zero value is accepted with a warning and recorded as
   ``hvcor_zero``.
#. **Pointing.** The mean RA and Dec of the good fibers of the ``SLITMAP``
   (``--ra``/``--dec`` override it).
#. **Gaia cell.** The map cell containing the pointing, or the nearest populated
   one (``--max-sep``, ``--min-stars``), gives the mean heliocentric velocity
   v\ :sub:`Gaia` and the dispersion of the stellar velocities σ\ :sub:`Gaia`
   (``--weighted`` uses the inverse-variance weighted mean and the intrinsic
   dispersion). σ\ :sub:`Gaia` is raised to ``--sigma-floor`` and optionally
   capped at ``--sigma-max``.
#. **Stellar prior.** In the observed frame,

   .. math::

      z_0 = (v_{\rm Gaia} - {\rm HVCOR}) / c ,
      \qquad z_0 \pm n_\sigma\,\sigma_{\rm Gaia}/c ,

   with ``--nsigma`` = n\ :sub:`σ` and a step of the range divided by
   ``--n-steps`` (or ``--z-del``). These values are written to ``redshift``
   (guess, step, lower, upper), ``auto-redshift: true``, ``auto_z_min``,
   ``auto_z_max`` and ``auto_z_del``.
#. **Gas prior.** One of the following, in this order:

   * **Magellanic Clouds** (pointing within 12° of the LMC, 6° of the SMC or 7° of
     the Magellanic Bridge, with the merged Gaia DR4 map of 2.1.4): the Cloud
     component at v\ :sub:`Gaia` ± clip(2σ, 40, 100) km/s and the Milky Way
     component at −60 to +80 km/s (``gas_prior_secondary_min_kms``,
     ``gas_prior_secondary_max_kms``), both in the observed frame;
   * **``--gas-regions FILE``**: the first region of the file that contains the
     pointing, or the ``default`` rule: v\ :sub:`Gaia` ± clip(2 σ\ :sub:`Gaia`,
     40, 100) km/s, flagged ``gaia-mixed`` when σ\ :sub:`Gaia` > 60 km/s;
   * **``--gas-velocity-scale S --gas-half-range-kms H``**: S·v\ :sub:`Gaia` ± H
     km/s, for targets beyond the Local Group.

   The gas prior is written to ``gas_prior_redshift``,
   ``gas_map_velocity_half_range_kms`` and ``gas_prior_source``, and it
   replaces ``auto_z_min`` and ``auto_z_max``. Without a gas prior,
   ``lvm-dap-conf`` uses a ±300 km/s window around the stellar prior.

   In the LMC, SMC and Magellanic Bridge, ``stellar_sigma_cloud`` of the input YAML is
   written to ``stellar_sigma`` (see :doc:`YAMLConfig`).

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Option
     - Default
     - Meaning
   * - ``--nsigma``
     - 3
     - Half-width of the stellar range in units of σ\ :sub:`Gaia`.
   * - ``--sigma-floor``
     - 20
     - Minimum σ\ :sub:`Gaia` (km/s).
   * - ``--sigma-max``
     - none
     - Maximum σ\ :sub:`Gaia` (km/s).
   * - ``--n-steps``, ``--z-del``
     - 40, none
     - Steps across the range, or an explicit redshift step.
   * - ``--auto-z-del``
     - = step
     - Step written to ``auto_z_del`` (not read by ``lvm-dap-conf``; see
       :doc:`YAMLConfig`).
   * - ``--weighted``
     - off
     - Weighted mean and intrinsic dispersion of the cell.
   * - ``--min-stars``, ``--max-sep``
     - 1, none
     - Minimum stars per cell; maximum distance (deg) to the nearest cell.
   * - ``--ra``, ``--dec``, ``--ny-range``
     - from the file
     - Pointing, or the rows used to compute it.
   * - ``--hvcor``, ``--hvcor-sign``
     - header, −1
     - Heliocentric correction and its sign.
   * - ``--gas-regions``
     - none
     - Region rules for the gas window.
   * - ``--gas-velocity-scale``, ``--gas-half-range-kms``
     - none
     - Explicit gas prior (exclusive with ``--gas-regions``).
   * - ``--create-missing``
     - off
     - Add the YAML keys that are absent.
   * - ``--dry-run``
     - off
     - Print the values without writing the YAML.

Production settings
-------------------

The survey runs of 2.1.4 use ``--nsigma 1 --sigma-floor 1000 --gas-regions
_legacy/gas_regions.yaml``. This explores the stellar redshift within ±1000 km/s
of the Gaia prior in steps of 50 km/s. The region file of the survey is
distributed as ``_legacy/gas_regions.yaml``. Outside the Magellanic Clouds, a run
without ``--gas-regions`` gets no gas prior and falls back to the ±300 km/s
window.

Example
-------

.. code-block:: bash

   lvm-dap-yaml-set-z --dry-run lvmSFrame-00006109.fits _legacy/gaia_rv_map.fits fit.yaml fit-6109.yaml
   lvm-dap-yaml-set-z lvmSFrame-00006109.fits _legacy/gaia_rv_map.fits fit.yaml fit-6109.yaml \
       --nsigma 1 --sigma-floor 1000 --gas-regions _legacy/gas_regions.yaml

The console lists every YAML entry with its old and new value.
