Pipeline workflow: lvm-dap-conf
===============================

``lvm-dap-conf`` analyses one exposure (all its fibers, or the spaxels of a
cube) with the parameters of a YAML file, and writes the DAP and MODEL products.

Entry point: ``lvmdap/_cmdline/dap.py``, function ``_dap_yaml``.

Syntax
------

.. code-block:: bash

   lvm-dap-conf [options] LVM_FILE LABEL CONFIG.yaml
   lvm-dap-conf --version

* ``LVM_FILE``: the input (see :doc:`InputFormat`).
* ``LABEL``: the name of the run; the products are ``LABEL.dap.fits``,
  ``LABEL.model.fits`` and their ``m_`` and ``avg_`` versions in ``output_path``.
* ``CONFIG.yaml``: the configuration (see :doc:`YAMLConfig`), normally the output
  of :doc:`SetZ`.

``--version`` prints the version and the location of the installed package.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Option
     - Meaning
   * - ``--in_rss``, ``--lvmsim``, ``--in-cube``
     - Generic RSS, LVM simulator or 3DCubeGen cube input (default: LVM SFrame).
   * - ``--create-cube-mask``
     - Cubes only: mask invalid samples and their 3×3 neighbours (default true).
   * - ``--output-profile compact|full``
     - Product profile (default ``full`` with ``-d``, otherwise ``compact``).
   * - ``--gzip``
     - Write ``.fits.gz``.
   * - ``--plot 0|1|2``
     - No plots, interactive plots, or plots saved to files.
   * - ``--remask``
     - Additional LSF-aware masking.
   * - ``--verbose``, ``--full_verbose``
     - Console output.
   * - ``-d``, ``--debug``
     - Debug mode (full tracebacks, full profile).
   * - ``--flux-scale MIN MAX``
     - Flux range of the plots.
   * - ``--<key> VALUE``
     - Any YAML key can be given on the command line, and overrides the file.

Stages
------

The console reports each stage. The methods are described in
:doc:`PipelineWorkflow`.

#. **Configuration.** The YAML file is read, ``..`` is replaced by ``lvmdap_dir``
   and the defaults of absent keys are applied. The configuration is stored in
   the ``INFO`` extension.
#. **Input** (``# Reading input data``): flux, errors, mask, LSF and fiber table,
   for the rows in ``ny_range``.
#. **Component scan** (with ``multicomp_continuum_mask: true``): the velocity
   candidates of each fiber (``ncomp_scan``, ``vcomp_scan_n``) and the continuum
   mask of all components.
#. **Integrated spectrum** (``# Integrated fit``, ``# Integrated gas redshift``,
   ``# Integrated stellar redshift``): the systemic velocities and the integrated
   line ratios. With ``only-integrated: true`` the run stops here.
#. **Stellar fits** (``# Start fitting the RSS spectra of bright stellar
   components``): fibers above ``SN_CUT`` individually, the others by spatial
   interpolation (``# Interpolated RSP and coefficients tables``).
#. **Gas-velocity prepass** (``# Gas-velocity prepass``): the seed of each fiber
   and the spatial interpolation of unreliable seeds.
#. **Emission lines**: PM, NP, PEK and BEST of the primary component.
#. **Two components** (``# Stage 1 ...``, Step 3, forced fit): only with
   ``secondary: true``.
#. **Gaia annotation** (with ``gaia_foreground: true``).
#. **Products** (``# Writing output DAP file``, ``# Writing output model``),
   plots and a summary of the run.

A line or fiber that cannot be measured is written as NaN and does not stop the
run (``retain_partial``).

Threads and memory
------------------

Each numerical library (BLAS, OpenMP) uses one thread unless its environment
variable is set; ``LVMDAP_NUM_THREADS=N`` sets all of them to N. The package is
designed to run one exposure per core. A full exposure with the two-component
analysis has needed more than 6 GB of memory.

Reproducibility
---------------

Up to 2.1.4, the random seed of the fits is taken from the clock, so two runs of
the same input are not bit-identical. The differences between runs are within the
errors in most fibers but can be larger in fibers where the fit is poorly
constrained.

Since 2.1.5:

* the optional YAML key ``random_seed`` (an integer from 0 to 4294967295) sets
  the seed of the run. Without it, the seed is taken from the clock, as before;
* the seed used is always written to ``INFO`` (row ``random_seed``);
* each fitting step that draws random numbers (stellar fits, emission-line fits
  and their Monte-Carlo errors) gets its own seed, the run seed plus the number of
  the step in the run. The draws therefore differ from fiber to fiber, as with
  the clock seeds, but the whole run is fixed by one number;
* the configuration of the run is stored in ``INFO`` (see :doc:`Products`).

To reproduce a run:

.. code-block:: bash

   lvm-dap-info-yaml dap-6109.dap.fits replay-6109.yaml
   lvm-dap-conf lvmSFrame-00006109.fits dap-6109-replay replay-6109.yaml

The replayed products are identical to the original ones, apart from file paths
and time stamps (tested on 20 fibers of exposure 6109). To write the replay in
another folder, change ``output_path`` in the YAML. The diagnostic figures can
differ slightly between identical runs; the values in the FITS files do not.

Example
-------

.. code-block:: bash

   lvm-dap-yaml-set-z lvmSFrame-00006109.fits _legacy/gaia_rv_map.fits fit.yaml fit-6109.yaml
   lvm-dap-conf lvmSFrame-00006109.fits dap-6109 fit-6109.yaml --output-profile compact

See :doc:`Quickstart` for complete examples.
