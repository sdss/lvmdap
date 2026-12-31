Directory structure
===================

Repository layout (version 2.1.4). Only the directories and modules a user or
developer needs are listed.

.. code-block:: text

    lvmdap/
    ├── lvmdap/                  Python package
    │   ├── _cmdline/            entry points (see the CLI page)
    │   ├── dap_core.py          main analysis flow, YAML defaults, product writing
    │   ├── dap_tools.py         I/O (load_LVM_rss, read_DAP_file), plotting helpers
    │   ├── cube_io.py           3DCubeGen cube input
    │   ├── flux_elines_tools.py non-parametric (NP) line measurements
    │   ├── pek_tools.py         linked Gaussian fits (PEK)
    │   ├── linked_line_fitter.py
    │   ├── spatial_gas_seed.py  spatial regularisation of the gas-velocity seed
    │   ├── strong_priority.py   strong-line identification rules
    │   ├── component_scan.py    scan of the residuals for a second component
    │   ├── two_component.py     two-component analysis
    │   ├── step3_refine.py      joint refinement of both components
    │   ├── joint_uncertainty.py
    │   ├── multicomp_continuum.py  multi-velocity continuum mask
    │   ├── residual_continuum.py   residual continuum (wspline)
    │   ├── dap_masking.py       general, sky and DRP masks
    │   ├── gaia_live.py, gaia_stars.py, gaia_photometry.py,
    │   │   gaia_velocity_lookup.py   Gaia priors and foreground annotation
    │   ├── production_products.py   compact and full output profiles
    │   ├── table_accumulator.py, memory_diagnostics.py, output_precision.py
    │   ├── yaml_edit.py         YAML editing helpers
    │   ├── config.py            configuration readers
    │   ├── modelling/           RSP synthesis (auto_rsp_tools.py, synthesis.py)
    │   └── pyFIT3D/             vendored pyFIT3D (common/, modelling/)
    ├── _legacy/                 configuration files used by the YAML:
    │                            auto-SSP and emission-line .config files,
    │                            line catalogues (emission_lines_*.LVM),
    │                            mask bands, example YAMLs, gaia_rv_map.fits,
    │                            gas_regions.yaml (gas windows for set-z)
    ├── _rsp/                    small DESI RSP libraries, version 57
    │                            (rsp-4, rsp-36)
    ├── _fitting-data/           small MaStar bases (the production DESI RSP
    │                            library is downloaded separately)
    ├── _examples/               end-to-end example on exposure 6109
    │                            (data/, lvm-dap_6109_end_to_end.yaml);
    │                            rosette/: binned frame, cube and products of
    │                            the Rosette nebula (DR20)
    ├── cmdline_tools/           viewers and comparison tool
    │                            (LVMview_DAP_model.py, LVMview_DAP_cube.py,
    │                            LVMcompare_two_DAP_files.py)
    ├── datamodel/               HTML data model of the DAP file
    ├── notebooks/               notebooks, Jupyter and marimo (see :doc:`Notebooks`)
    ├── tools/                   notebooks, example data and Gaia map
    ├── tests/                   pytest suite
    ├── docs/sphinx/             this documentation
    └── pyproject.toml           package metadata and entry points

Every ``..`` in a string value of the YAML file, and a leading ``../`` in the
paths of the auto-SSP configuration file, are replaced by ``lvmdap_dir``, so the
``_legacy/`` files are found wherever the code runs.
