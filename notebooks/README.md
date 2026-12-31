# Notebooks of LVM-DAP 2.1.6

All the notebooks run with the data included in the repository (`_examples/rosette`, the Rosette nebula from the SDSS DR20).
Each one has two versions: Jupyter (`NAME.ipynb`, with the results) and [marimo](https://marimo.io) (`marimo/NAME.py`).

| Notebook | Content |
|---|---|
| `lvm-dap-conf` | **The complete procedure of the DAP, step by step**, with the code of the script and the plots of each stage |
| `lvm-dap-gen-out-mod` | How the model spectra are created from the tables, compared with the MODEL file |
| `datamodel_DAP` | Extensions, columns, units and keywords of the products |
| `plot_DAP_maps` | Maps of the emission lines, kinematics, line ratios and RGB images |
| `plot_fitting_output_spectra` | Observed and model spectra |
| `LVMview` | Interactive viewer of the frame and of the products |
| `DAP_cube` | Cubes: creation, fit and maps |
| `Plot_PDF_from_DAP` | Distribution of the stellar parameters from the coefficients of the templates |
| `sim_spec_rsp` | Simulated spectra: input and recovered parameters |

## How to run them

Install the DAP (`docs/sphinx/source/Installation.rst`) and, in the same environment:

```sh
pip install jupyterlab ipywidgets          # Jupyter
jupyter lab notebooks/lvm-dap-conf.ipynb

pip install marimo                         # marimo
marimo edit notebooks/marimo/lvm_dap_conf.py
```

The notebooks always use the code of the checkout in which they are, and they write in `notebooks/output/` (not in git).
`lvm-dap-conf` needs about four minutes with eight processes; the rest, less than that.

## How to change them

Do not edit the `.ipynb` or marimo files. Both are created from `source/NAME.py`:

```sh
python tools/build_notebooks.py --execute NAME    # without NAME, all of them
```

The format of the sources is explained in `tools/build_notebooks.py`. The cells with the stages of `lvm-dap-conf` are taken from
`lvmdap/_cmdline/dap.py`. If the script changes, the test `tests/test_notebooks.py` fails until the notebook is built again.
`nbtools.py` contains the functions shared by the notebooks.

## Notebooks of version 1.x

| Notebook | Content |
|---|---|
| `lvm-dap-conf_v1.1.0.ipynb` | Algorithm of version 1.1.0 (250507), adapted only to run with the current package |
| `lvm-dap-gen-out-mod_v1.1.0.ipynb` | Models from the products of version 1.1.0, adapted in the same way |

They are kept as a record. Do not use them for new analyses. The command of version 1.2.0 is `lvm-dap-conf-v120` (`README.v120.md`).

## Other directories

* `archive/`: old notebooks, without outputs. They are historical and do not run with version 2.1.6. `MaStar_*.ipynb`,
  `dap-testing/rsp-vs-*.ipynb` and `prototypes/_prototype-{cluster,stars}*.ipynb` are the generation and validation of the old
  MaStar templates; the modules they need are in `archive/flux_elines/`.

The notebooks on the generation and validation of the DESI templates are in the
[repository of the templates](https://github.com/sfsanchez72/desi_lvm_rsp/tree/main/notebooks).
