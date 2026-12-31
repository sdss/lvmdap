Notebooks
=========

The directory ``notebooks/`` contains one notebook for each task, in two versions: Jupyter (``NAME.ipynb``, with the
results) and marimo (``marimo/NAME.py``). They run with the files in ``_examples/rosette``: a binned frame, a cube and
their products, from the DR20 exposure 30873 of the Rosette nebula.

``lvm-dap-conf``
    The complete procedure of the DAP. The main function of ``lvm-dap-conf`` is divided into 20 stages, and each cell runs
    the code of one stage, with its explanation and plots. The last section compares the product with that of the command.
``lvm-dap-gen-out-mod``
    Reconstruction of the model spectra from the tables, compared with the MODEL file.
``datamodel_DAP``
    Extensions, columns, units and keywords of the products.
``plot_DAP_maps``
    Maps of the emission lines, kinematics and line ratios, and RGB images.
``plot_fitting_output_spectra``
    Observed and model spectra.
``LVMview``
    Interactive viewer of the frame and of the products.
``DAP_cube``
    Creation of a cube, fit with ``--in-cube`` and maps.
``Plot_PDF_from_DAP``
    Distribution of the stellar parameters.
``sim_spec_rsp``
    Simulated spectra, with the input and recovered parameters.

.. code-block:: bash

    jupyter lab notebooks/lvm-dap-conf.ipynb
    marimo edit notebooks/marimo/lvm_dap_conf.py

Jupyter and marimo are not dependencies of the DAP; install them in the same environment. The notebooks use the code of the
checkout in which they are. They are built from ``notebooks/source/NAME.py`` with ``tools/build_notebooks.py``, so the
``.ipynb`` files should not be edited. See ``notebooks/README.md`` for more details, and for the notebooks of version 1.x.
