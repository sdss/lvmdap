Running one exposure: lvm-dap-run (2.1.5)
=========================================

``lvm-dap-run`` runs the whole analysis of one exposure on a local machine, with the
same steps and configuration as the survey runs, and without any scheduler::

   lvm-dap-run LVM_FILE LABEL --rsp-file F --rsp-nl-file F --output-path DIR
               [--gaia-cache-dir DIR] [--yaml GENERIC.yaml]
               [--output-profile compact|full] [--fiber-workers N]
               [--catalog-cache CSV]

The survey scheduler (``run_lvm_dap_v132_slurm_storage_v216.pl``) applies the same
rules to every exposure; both use the same code.

The runner accepts lvmSFrame exposures. Analyze a reconstructed cube directly
with ``lvm-dap-conf --in-cube`` and a fit YAML prepared for the target
(see :doc:`InputFormat`).

``--catalog-cache`` takes a Local Volume catalogue CSV path.
``--gaia-cache-dir`` takes the directory for cached Gaia queries.

Steps
-----

1. **Generic configuration.** The survey configuration
   ``_legacy/lvm-dap_SN5_general_2.1.6.yaml`` (or ``--yaml``) is copied to
   ``DIR/LABEL.generic.yaml`` with the local ``lvmdap_dir``, ``rsp-file``,
   ``rsp-nl-file``, ``output_path`` and, if given, ``gaia_cache_dir``. No other key
   changes.
2. **Exposure configuration.** ``lvm-dap-yaml-set-z`` writes ``DIR/LABEL.yaml``
   with the survey options (``--nsigma 1 --sigma-floor 1000``, the packaged
   ``gas_regions.yaml`` and ``gaia_rv_map.fits``; :doc:`SetZ`).
3. **Pointing type** (below): ordinary, Magellanic Cloud or Local Volume.
4. **Analysis** with ``lvm-dap-conf`` and ``--fiber-workers N`` (default 1); for a
   Local Volume pointing, followed by ``lvm-dap-clean-st-mw``.

The tools are called from the environment of ``lvm-dap-run`` itself (its ``bin``
directory first on ``PATH``), so another installed version is never used by mistake.

Pointing types
--------------

**Magellanic Clouds.** When ``lvm-dap-yaml-set-z`` places the pointing in the LMC,
SMC or Magellanic Bridge footprint (``gas_prior_source`` = ``LMC``, ``SMC`` or
``MagBridge``), the exposure YAML gets ``gaia_star_cleaning: true``
(:doc:`GaiaStarCleaning`). The generic YAML has ``gaia_star_cleaning: false``, so
no other pointing is cleaned. Cloud pointings are never tested for Local Volume
galaxies.

**Local Volume galaxies.** ``lvm-dap-pointing-type`` decides whether the pointing
contains a Local Volume galaxy::

   lvm-dap-pointing-type LVM_FILE --catalog-cache CSV [--z-max 0.0129] [--radius-deg R]

It prints one line of JSON (``type`` = ``cloud``, ``lv`` or ``other``, the galaxy
name, its redshift and the source of the decision). The pointing is
``POSCIRA``/``POSCIDE`` of the frame header; the radius is ``gaia_radius`` of the
generic YAML (0.268°). In order:

1. inside a Cloud footprint: ``cloud`` (no look-up, no query);
2. the exposure number is in the look-up table: that row;
3. a table entry with a valid position within the radius and \|z\| < z\ :sub:`max`:
   the one with the lowest \|z\|;
4. otherwise a SIMBAD cone search of galaxies with \|z\| < z\ :sub:`max` (NED for a
   galaxy without SIMBAD redshift): the one with the lowest \|z\|;
5. nothing found: ``other``.

z\ :sub:`max` = 0.0129 is the highest redshift of the look-up table (PGC 32369,
z = 0.010747) plus 20%. A galaxy found in 3 or 4 is added to the table, so the
next exposure of the same field does not query again. The table is
``_legacy/lvm_LV_galaxies.csv`` (812 exposures of 76 galaxies; the globular
cluster NGC 6388 was removed in 2.1.5); ``--catalog-cache`` is the working copy
(default ``~/.cache/lvmdap/lvm_LV_galaxies.csv``, created from the packaged table).

When SIMBAD or NED cannot be reached and the table has no match, the pointing is
analysed as an ordinary (Milky Way) pointing and the note
``No LV table match; SIMBAD/NED unavailable; run as MW`` is written to the
exposure YAML (``pointing_note``), to ``INFO`` and to the primary header of the DAP
file (``PNTNOTE``). These exposures can be found by that keyword and analysed again.

A pointing without ``POSCIRA``/``POSCIDE``, or a Local Volume pointing without
``OBJECT``, is analysed as an ordinary pointing.

Products
--------

**Ordinary and Cloud pointings:** ``DIR/LABEL.dap.fits.gz``, ``LABEL.model.fits.gz``
and the usual files (:doc:`Products`).

**Local Volume pointings:** two analyses (:doc:`LocalVolume`).

* The first pass runs in ``DIR/preliminar_tmp_LABEL/``; after the refit its files
  are moved to ``DIR`` with the prefix ``preliminar_`` (e.g.
  ``preliminar_LABEL.dap.fits.gz``).
* The official products ``DIR/LABEL.dap.fits.gz`` and ``LABEL.model.fits.gz`` are
  the refit: ``C01`` the galaxy, ``C02`` the Milky Way of the first pass.
* The refit uses the same ``--fiber-workers`` and output profile as the first pass.
* If the refit fails, the first pass stays in ``preliminar_tmp_LABEL/``; a new run
  in the same directory reuses and overwrites it.

In the survey runs, the official DAP file is the completion marker of the
exposure.
