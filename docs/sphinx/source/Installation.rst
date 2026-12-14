Installation
============

Version 2.1.4 is tested with Python 3.11, NumPy 1.26.4 and matplotlib 3.7.3
(the versions pinned in ``pyproject.toml``). NumPy 2 is not supported by 2.1.4.

Since 2.1.5, every Python from 3.11 on uses the same dependency ranges:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Python ≥ 3.11
   * - NumPy
     - 1.26.4 to 2.4.6
   * - matplotlib
     - 3.7.3 to 3.11.2
   * - Astropy
     - 7.2.0
   * - seaborn
     - 0.13.2

2.1.5 was run with NumPy 2.4.6 and matplotlib 3.11.2 on Python 3.11 and 3.12;
with NumPy 1.26.4 and matplotlib 3.7.3 its modules were import-checked only. On
three test frames (20 fibers each, same random seed), Python 3.11 and 3.12 give
identical products, and the results agree with 2.1.4 (NumPy 1.26.4) to the
rounding level: relative differences of 10\ :sup:`-8` or less in the spectral
models, line fluxes and velocities within 0.0015 of their errors. Line
dispersions at the instrumental limit can change between a value and NaN, because
the quadrature subtraction of the instrumental width is then close to zero.
Python 3.13 has not been tested.

Install from source
-------------------

Use an isolated environment and install all the packages with one installer:

.. code-block:: bash

    conda create -n lvmdap python=3.11
    conda activate lvmdap
    git clone https://github.com/sdss/lvmdap.git
    cd lvmdap
    python -m pip install .
    lvm-dap-conf --version

``lvm-dap-conf --version`` prints the installed version and its location.
The dependencies, including pyPipe3D, are installed by ``pip``. A copy of
pyFIT3D is included in the package (``lvmdap/pyFIT3D``).

.. warning::

   Do not mix the packages of an existing conda environment with packages
   installed later with ``pip`` (for example, by cloning an environment and
   upgrading it with ``pip``). A NumPy 2 installed by ``pip`` under the
   matplotlib 3.7.3 of conda breaks the plots of the DAP. Check that packages
   from ``~/.local`` are not used (``PYTHONNOUSERSITE=1``).

Check the environment
---------------------

The following command checks the versions and makes one plot without a display:

.. code-block:: bash

    PYTHONNOUSERSITE=1 python - <<'EOF_PY'
    import numpy, matplotlib, astropy, lvmdap
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    print(lvmdap.__version__, numpy.__version__, matplotlib.__version__, astropy.__version__)
    fig, ax = plt.subplots(); ax.plot(numpy.arange(3)); fig.savefig('/tmp/lvmdap_check.png')
    EOF_PY

Stellar templates
-----------------

The production RSP libraries are derived from DESI DR1 (342 and 36 templates).
Download ``desi-d48ts-obs-cl-342.fits`` and ``desi-d48ts-obs-cl-36.fits``
(about 255 MB) from Zenodo (`doi:10.5281/zenodo.24582771
<https://doi.org/10.5281/zenodo.24582771>`_) and give their paths in the
``rsp-file`` and ``rsp-nl-file`` keys of the YAML file. Small libraries for tests
are included in ``_rsp/`` and ``_fitting-data/``.

Configuration paths
-------------------

Set ``lvmdap_dir`` in the YAML file to the absolute path of the checkout.
Every ``..`` in a string value of the YAML file, and a leading ``../`` in the
paths of the auto-SSP configuration file (``config-file``), are replaced by this
directory. No environment variables are needed.

Memory
------

Full LVM exposures with the two-component analysis have needed more than 6 GB.
Reserve more memory than that for each exposure that runs in parallel.

Next step
---------

Run the example of :doc:`Quickstart`.
