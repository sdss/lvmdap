Simulations of the article on version 2.1.6
===========================================

The directory ``_examples/paper_2.1.6`` contains the script that creates the simulated frames used in the article on
version 2.1.6 to test the reliability of the method, and a list of the revisions of the code (``DAP_SHA``) used for each
result. It is not an installed command.

The simulated frames keep the inverse variance, the mask, the LSF and the positions of a real exposure. The flux of each
science fiber is replaced by the sum of:

* a combination of RSP templates selected randomly, with random dust attenuation, velocity and velocity dispersion,
  scaled to the required S/N of the continuum;
* the emission lines measured in the real exposure, all with the same velocity and intrinsic dispersion in each fiber,
  broadened with the LSF;
* Gaussian noise that follows the errors of the exposure.

.. code-block:: bash

   python _examples/paper_2.1.6/make_simulations.py FRAME DAP RSP OUTDIR [--n-stars N] [--sn SN] [--lines FACTOR]
          [--rings N] [--sigma-stars MIN MAX]

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Argument
     - Default
     - Description
   * - ``FRAME``
     -
     - native ``lvmSFrame`` of the exposure
   * - ``DAP``
     -
     - DAP file of the same exposure (``.dap.fits.gz``, version 2.1.3 or later)
   * - ``RSP``
     -
     - RSP library, sampled at 3600 + 0.5 *i* Å
   * - ``OUTDIR``
     -
     - output directory
   * - ``--n-stars``
     - 5
     - templates combined in each fiber
   * - ``--sn``
     - 20
     - S/N of the continuum at 5500 Å
   * - ``--lines``
     - 1
     - factor applied to the fluxes of the lines (0: no lines)
   * - ``--rings``
     - 0
     - simulate only the inner rings of the IFU (0: all the fibers)
   * - ``--sigma-stars``
     - 3 28
     - range of the velocity dispersion of the stars (km/s)

The output is ``lvmSFrame-LABEL.fits``, an input of ``lvm-dap-run`` or ``lvm-dap-conf``, and ``truth_LABEL.npz``, with the
injected values. The random seeds are fixed. For other simulations see :doc:`SimSpecRSP`.

The exposure used in the article (6109) was reduced with an internal version of the DRP, and it is not part of DR20. The
``README.md`` of the directory lists the options of each simulation and the revisions of the code.
