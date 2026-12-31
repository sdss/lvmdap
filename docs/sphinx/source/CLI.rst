Command-line programs
=====================

The package installs the following programs (``[tool.poetry.scripts]`` in
``pyproject.toml``). Every program prints its options with ``-h``.

Analysis
--------

``lvm-dap-conf LVM_FILE LABEL CONFIG.yaml [options]``
    The main program. It fits every fiber (or spaxel) of one exposure with the
    parameters of the YAML file (see :doc:`YAMLConfig`) and writes the DAP and
    MODEL products (see :doc:`Products`). Full description: :doc:`DapConf`.
    Options:

    * ``--in_rss``: generic RSS input; ``--lvmsim``: LVM simulator input;
      ``--in-cube``: 3DCubeGen or SFrame-style cube (see :doc:`InputFormat`);
    * ``--create-cube-mask``: original 3DCubeGen cubes, mask invalid flux or error samples and
      their 3×3 spatial neighbours (default true);
    * ``--output-profile compact|full``: product profile (default ``full`` with
      ``-d``, otherwise ``compact``);
    * ``--fiber-workers N``: number of processes for the per-fiber fits (default
      ``SLURM_CPUS_PER_TASK``, otherwise 1; also YAML ``fiber_workers``). Since
      2.1.5 the results do not depend on N;
    * ``--gzip``, ``--plot 0|1|2``, ``--verbose``, ``--remask``, ``-d``;
    * ``lvm-dap-conf --version`` prints the version and the installation path.

``lvm-dap-run LVM_FILE LABEL --rsp-file F --rsp-nl-file F --output-path DIR [options]``
    Runs set-z and the analysis of one exposure locally, with the survey
    configuration and the Cloud and Local Volume rules (see :doc:`LocalRunner`).
    Options: ``--gaia-cache-dir``, ``--yaml``, ``--output-profile``,
    ``--fiber-workers``, ``--catalog-cache``. Since 2.1.5.

``lvm-dap-pointing-type LVM_FILE --catalog-cache CSV [--z-max 0.0129] [--radius-deg R]``
    Classifies a pointing as ``cloud``, ``lv`` or ``other`` (see :doc:`LocalRunner`).
    Since 2.1.5.

``lvm-dap-yaml-set-z LVM_FILE GAIA_RV_MAP.fits CONFIG_IN.yaml CONFIG_OUT.yaml``
    Writes the velocity priors of one pointing into a copy of the YAML file. It
    reads the Gaia velocity map (``_legacy/gaia_rv_map.fits``) at the position of
    the pointing and converts the heliocentric velocity to the observed frame with
    the heliocentric correction of the DRP (``HVCOR``). It sets the stellar
    redshift range (the Gaia velocity ± ``--nsigma`` times the cell dispersion,
    with a floor of ``--sigma-floor`` km/s), the ``auto_z`` grid and the gas
    windows (``--gas-regions``, including the Cloud windows of 2.1.4). Other
    options: ``--ra``, ``--dec``, ``--hvcor``, ``--z-del``, ``--n-steps``,
    ``--weighted``, ``--max-sep``, ``--create-missing``, ``--dry-run``.
    Full description: :doc:`SetZ`.

    .. note::
       ``lvm-dap-yaml-set-z`` writes the step of the ``auto_z`` grid as
       ``auto_z_del``, but ``lvm-dap-conf`` reads ``auto_z_d`` (default 1e-5).
       The step written by ``lvm-dap-yaml-set-z`` is therefore not used by the
       fit.

``lvm-dap-info-yaml DAP_FILE OUT.yaml``
    Since 2.1.5. Writes the configuration of a run, stored in the ``INFO``
    extension of its DAP file, as a YAML file. Running ``lvm-dap-conf`` with that
    YAML on the same input reproduces the run (see :doc:`DapConf`). Files written
    before 2.1.5 have no stored configuration; the program then stops with a
    message and writes nothing.

``lvm-dap-yaml-edit INPUT.yaml OUTPUT.yaml key=value ...``
    Overrides existing YAML keys from the command line (``--create-missing`` to
    add new ones).

``lvm-dap-gaia-stars prefetch PATHS ...``
    Fills the shared Gaia DR4 cache for a list of exposures without running a
    fit (``--jobs``, ``--gaia-cache-dir``, ``--gaia-star-gmax``,
    ``--gaia-radius``, ``--gaia-offline``, ``--retry-failed``).

Products and models
-------------------

``lvm-dap-gen-out-mod LVM_FILE DAP_FILE LABEL CONFIG.yaml``
    Rebuilds the MODEL file from a DAP file (see :doc:`GenOutputModel`).

``lvm-dap-sim LVM_FILE LABEL CONFIG.yaml``
    Creates a frame with simulated spectra of known parameters, from a frame and its
    analysis (see :doc:`SimSpecRSP`).

``lvm-dap-clean-st-mw DAP_FILE CONFIG_YAML OUTPUT_DIR --catalog-cache CACHE.csv``
    Local Volume galaxies: removes the Milky Way emission lines and the
    foreground stars and refits the galaxy (see :doc:`LocalVolume`). Run
    automatically by ``lvm-dap-run`` and the survey scheduler for Local Volume
    pointings. A run into an existing output directory overwrites it. Since 2.1.5;
    up to 2.1.4 this command ran an older Gaia star tool.

Cubes and other instruments
---------------------------

``lvm-dap-cube2map CUBE``
    Map of a cube within a spectral range.

``lvm-dap-gas-cube-extractor``
    Cube utility; see ``-h``.

``lvm-dap-preprocess-muse``, ``lvm-dap-preprocess-manga``
    Convert MUSE or MaNGA data into RSS input.

``lvm-dap-mwm-dap INPUT RSP_FILE``
    Analysis of a Milky Way Mapper stellar spectrum with the DAP.

Earlier versions
----------------

``lvm-dap-conf-v120``, ``lvm-dap-outdate``
    The version 1.2 program. The DR20 products were made with DAP version
    1.2.0.251218.

Viewers
-------

Scripts in ``cmdline_tools/`` (not installed as programs):

* ``LVMview_DAP_model.py``: interactive viewer of a DAP and MODEL pair (opens the
  Hα BEST C01 map);
* ``LVMview_DAP_cube.py``: viewer of cube products;
* ``LVMcompare_two_DAP_files.py``: fiber-by-fiber comparison of two DAP files.

Removed in 2.1.5
----------------

``lvm-dap-clean-outputs`` and ``lvm-dap-coadd-cubes`` were removed in 2.1.5.
Neither worked: ``lvm-dap-clean-outputs`` had failed on import since March 2025
(it used a function of the external pyFIT3D package that the package's own copy
of pyFIT3D does not have), and ``lvm-dap-coadd-cubes`` was an unfinished draft
that needed the undeclared ``reproject`` package.
