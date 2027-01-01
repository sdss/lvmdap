# Material of the article on version 2.1.6

This directory complements the article *SDSS-V Local Volume Mapper (LVM): the Data Analysis Pipeline version 2.1.6* (Sánchez et al., in preparation). It was added after the tag `2.1.6.261231`. The pipeline itself is the same.

## Simulated frames

`make_simulations.py` generates the simulated frames of the section "Reliability of the method". It needs a native frame (`lvmSFrame`), the DAP products of the same frame, and an RSP library:

```sh
python make_simulations.py lvmSFrame-00006109.fits dap-rsp342-sn5-00006109.dap.fits.gz \
    desi-d48ts-obs-cl-342.fits simulations --n-stars 5 --sn 20
```

| Simulation | Options |
| --- | --- |
| Main simulation (1754 fibers) | `--n-stars 5 --sn 20` |
| Grid (215 fibers) | `--n-stars` 1, 5, 25, 125; `--sn` 1, 5, 20; `--rings 9` |
| Grid, without emission lines | `--lines 0 --rings 9 --sn 20` |
| Dispersion of the stars between 10 and 200 km/s | `--n-stars 5 --sn 20 --sigma-stars 10 200` |

For each case it writes a frame, which is analyzed as any other one (`lvm-dap-run` or `lvm-dap-conf`), and a file `truth_LABEL.npz` with the injected values. The random seeds are fixed. The script is a clean version of the one used for the article: for three cases (two complete frames and one of the grid) the frames are identical to those of the article.

The article uses exposure 6109, reduced with an internal version of the DRP (1.4.0-alpha), and its DAP products of version 2.1.5. Neither of them is part of DR20. The script also accepts other exposures, but the results will be different. The command `lvm-dap-sim` and the notebook `sim_spec_rsp` create simpler simulations.

## Revisions of the code

The products of the article were obtained during the preparation of version 2.1.6. This table lists the keyword `DAP_SHA` of their headers, i.e., the revision of this repository. The suffix `dirty` is added when the directory from which the code was installed contained files different from those of the revision.

| Products | `DAP_SHA` |
| --- | --- |
| Main simulation and grid of simulations | `fdc7660-dirty` |
| Simulation with dispersions up to 200 km/s, first loop and `grid_self` | `c5c79ca` |
| The same simulation and the main one, with `fourier` (version 2.1.7) | `d188f34` |
| Test of the limit of the dispersion | `bcdc8cc` |
| 6109 and 61739, fibers | `ab624ab-dirty` (6109 with the correction of the PEK tables of `68e67f5`) |
| 3489, fibers, first analysis and re-analysis | `ab624ab-dirty` |
| 9018, fibers | `673851d` |
| Binned frames without / with the grid of the stellar kinematics | `ab624ab` / `c5c79ca` |
| 6101, binned frame | `2c1ccd2` |
| 35145, binned frame | `673851d` |
| All the cubes | `2c1ccd2` |

The tag `2.1.6.261231` corresponds to `a005fab`. The revision `d188f34` belongs to version 2.1.7, and its code is the same as that of the tag `2.1.7`; the tag `2.1.7.270101` differs only in the default of `stellar_kinematics_method` when the entry is not set. The differences between these revisions are described in the [changelog](../../docs/sphinx/source/CHANGELOG.rst).
