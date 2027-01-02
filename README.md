# Local Volume Mapper Data Analysis Pipeline (LVM-DAP)

LVM-DAP analyzes spectra from the SDSS-V Local Volume Mapper. It fits the integrated spectrum, models the stellar continuum, measures emission lines, and writes spectral models and fit diagnostics. The YAML-driven pipeline accepts LVM exposures, generic row-stacked spectra (RSS), LVM simulations, and reconstructed FITS cubes in the original 3DCubeGen or named-extension LVM format.

## Version 2.1.7

This is the production version, described in the article *SDSS-V Local Volume Mapper (LVM): Data Analysis Pipeline version 2* (in preparation). It corresponds to the tag [`2.1.7.270101.2`](https://github.com/sdss/lvmdap/tree/2.1.7.270101.2). It differs from 2.1.6 (tag [`2.1.6.261231`](https://github.com/sdss/lvmdap/tree/2.1.6.261231)) only in the measurement of the stellar velocity and dispersion of the directly fitted spectra, including their line mask and their velocity range in the Local Volume refit. The complete list of changes is in the [changelog](docs/sphinx/source/CHANGELOG.rst). Main changes:

- Bin native LVM SFrames into hexagonal apertures with `lvm-dap-bin-frame` and reconstruct spatial cubes from one or more SFrames with `lvm-dap-3dcube-gen`.
- Fit reconstructed cubes with the shared stellar and emission-line workflow. Named-extension LVM cubes carry their own mask, inverse variance, and instrumental line-spread function (LSF).
- The survey configuration uses the masked `nspline` continuum correction (`nsp_width: 51` Å), enables forced secondary measurements, and disables joint refinement.
- SIMBAD lookups can try alternate mirrors after a connection or service error. A TAP query error such as a busy-service response can still stop classification. Magellanic Cloud runs continue without star cleaning if the Gaia catalogue cannot be obtained.
- In the Local Volume refit, an unusable BEST flux error for a Milky Way line triggers masking of that line's fitted ±3σ window in the affected spectrum.
- DAP and MODEL products record the version (2.1.7) and the source commit (`DAP_SHA`).
- Stellar kinematics (see [Stellar velocity and dispersion](#stellar-velocity-and-dispersion)): a cross-correlation (CCF) guess precedes each direct stellar fit, which now uses the observed spectrum with only the detected emission lines masked. The `RSP` table gains `ccf_*` columns, and the integrated CCF is saved as `ccf_integrated.LABEL.png`.
- The per-fiber `# Gaia star fit` log lines are printed only with `verbose: true`.
- Stellar kinematics method (`stellar_kinematics_method`): `fit3d`, `nnls`, `grid`, `grid_self`, `fourier` or `fourier_grid`. The survey configuration uses `fourier` since 2.1.7: after the FIT3D search, v\* and σ\* of each bright spectrum are measured by a direct fit of the templates convolved with a Gaussian velocity distribution (see [Stellar kinematics method](#stellar-kinematics-method)).
- The RSP templates are not convolved with the instrumental LSF in the NNLS and grid methods: they already have the LVM resolution.
- Gaia foreground matching on binned frames uses the size of each aperture: an equal-area radius of 17.65″ × √`nmember` instead of one native fiber at the bin centre. The same radius is used by the Gaia star cleaning.
- BEST in degenerate blends (two blended lines with fluxes of opposite signs): the masked pixels within the line are filled with its Gaussian profile, scaled to the unmasked pixels. If less than 10% of the profile is not masked (`best_degenerate_min_visible: 0.1`), the group is not measured. The `degen_<line>_best` columns record these cases.
- Local Volume refit: the spectrum of a Milky Way star is the first-pass stellar model of its fiber minus that of its star-free neighbours (at least 3). Only stars above 10% of the flux are subtracted (`lv_star_min_gaia_frac: 0.1`). The stellar template fit can be selected instead (`lv_star_cleaning_method: template`), or used only where the neighbours have a bad first-pass fit (`lv_star_guess_chi2_factor`, off by default). The Magellanic Cloud cleaning still fits a stellar template.
- `lvm-dap-gen-out-mod` and `lvm-dap-sim` work with the products of version 2.1.3 or later.

[Reconstruction and fitting details](docs/reconstruction-and-fitting.md)

## Install from source

Use an isolated Python environment with Python 3.11 or newer. Version 2.1.5 was tested on Python 3.11 and 3.12, and the deployments of 2.1.6 and 2.1.7 use Python 3.12. `pip` installs the declared dependencies, including NumPy, Astropy, astroquery and pyPipe3D.

```sh
conda create -n lvmdap -c conda-forge python=3.12
conda activate lvmdap
git clone https://github.com/sdss/lvmdap.git
cd lvmdap
python -m pip install .
lvm-dap-conf --help
```

## Directory structure

| Path | Contents |
| --- | --- |
| [`lvmdap/`](lvmdap/) | Python package, fitting routines, and command entry points |
| [`_examples/`](_examples/) | Example scripts and analysis files. [`rosette/`](_examples/rosette/): binned frame, cube and products of the Rosette nebula (DR20). [`paper_2.1.6/`](_examples/paper_2.1.6/): simulations of the article on version 2.1.6 and revisions of the code used in it |
| [`_legacy/`](_legacy/) | YAML configurations, emission-line catalogues, wavelength masks, and Gaia velocity map |
| [`_rsp/`](_rsp/) | Bundled small DESI resolved stellar population (RSP) libraries, version 57, for the examples ([details](_rsp/README.md)) |
| [`_fitting-data/`](_fitting-data/) | Bundled MaStar templates for earlier examples |
| [`cmdline_tools/`](cmdline_tools/) | Standalone viewers and comparison tools |
| [`notebooks/`](notebooks/) | Notebooks (Jupyter and marimo): the complete procedure of the DAP step by step, products, maps, spectra, cubes and simulations. See [`notebooks/README.md`](notebooks/README.md) |
| [`datamodel/`](datamodel/) | Repository data-model examples |
| [`docs/`](docs/) and [`tests/`](tests/) | Documentation source and regression tests |

## DR20 data access and visualization

**Use LVMvis first to explore the public DAP results.** It lets you select an exposure and fiber, inspect the observed spectrum, and compare the model components and residuals in the browser. For files produced by your own run, use the local viewer in the quickstart. [Open LVMvis](https://dr20.sdss.org/lvmvis/) · [LVMvis guide](https://www.sdss.org/dr20/data_access/lvmvis/)

- Start with the DR20 LVM data-access page for product descriptions, FITS data models, and links to the archive. Use `drpall` and `dapall` to identify exposures and products, and consult `qcall` for quality flags. [SDSS DR20](https://www.sdss.org/dr20/) · [DR20 LVM data access](https://www.sdss.org/dr20/lvm/data/)
- Download reduced spectra such as the quickstart `lvmSFrame` from the DRP archive. [DR20 LVM DRP archive](https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/)
- Download the released DAP measurement tables and their companion spectral models from the DAP archive. The DR20 archive uses DAP version `1.2.0.251218`. [DR20 LVM DAP archive](https://dr20.sdss.org/sas/dr20/spectro/lvm/analysis/1.2.0/1.2.0.251218/)

## Quickstart with two bundled RSS spectra

Install LVM-DAP using the steps above. This example uses the two spectra and their uncertainties already in `_examples/data/`. Run the following setup commands from the root of your checkout.

```sh
lvmdap_checkout="$(pwd -P)"
mkdir -p ../lvmdap-example/run/rsp
cp _examples/lvm-dap_6109_end_to_end.yaml ../lvmdap-example/run/fit.yaml
cd ../lvmdap-example/run
```

Download `desi-d48ts-obs-cl-342.fits` and `desi-d48ts-obs-cl-36.fits` into `run/rsp/` (about 255 MB combined). [DESI RSP library on Zenodo](https://doi.org/10.5281/zenodo.24582771)

In [`fit.yaml`](_examples/lvm-dap_6109_end_to_end.yaml), edit these paths:

| Key | What to set |
| --- | --- |
| `lvmdap_dir` | Absolute path to your checkout, the value printed by `printf '%s\n' "$lvmdap_checkout"`. LVM-DAP resolves `../_legacy/` paths in both the YAML and the strong-line configuration from this directory. |
| `rsp-file`, `rsp-nl-file` | Paths to the two Zenodo files. Keep the example values if both downloads are in `./rsp/`. |
| `output_path`, `gaia_cache_dir` | Defaults are `./results` and `./gaia_cache`, relative to your run directory. Change them if you want to write elsewhere. |

### Prepare and fit the RSS

Put the two existing FITS arrays in one generic RSS with an `ERR` extension so both runs use the supplied uncertainties. Generic RSS also accepts `ERROR` for 1σ uncertainties and uses the supplied `MASK` and per-spectrum `LSF` extensions when present.

```sh
python - "$lvmdap_checkout" <<'PYTHON'
from pathlib import Path
import sys
from astropy.io import fits

data = Path(sys.argv[1]) / "_examples" / "data"
flux_path = data / "m_lvmSCFrame-00006109.fits"
err_path = data / "e_m_lvmSCFrame-00006109.fits"
flux = fits.PrimaryHDU(fits.getdata(flux_path), header=fits.getheader(flux_path))
error = fits.ImageHDU(fits.getdata(err_path), name="ERR")
fits.HDUList([flux, error]).writeto("example-6109-rss.fits")
PYTHON

lvm-dap-conf --in_rss example-6109-rss.fits rss-compact fit.yaml --output-profile compact
lvm-dap-conf --in_rss example-6109-rss.fits rss-full fit.yaml --output-profile full
```

Each run writes a DAP measurement table and a companion MODEL file under `results/`, plus the integrated (`m_`) and averaged (`avg_`) pairs. For example, open `results/rss-full.dap.fits.gz` and `results/rss-full.model.fits.gz` in the viewer.

```sh
python "$lvmdap_checkout/cmdline_tools/LVMview_DAP_model.py" \
  results/rss-full.dap.fits.gz results/rss-full.model.fits.gz
```

The example YAML includes PEK, sequential two-component fitting, refinement and forced secondary measurements. A run can finish with zero detected secondary components. The optional pilot fit stays off unless you set `do_pilot_fit: true`.

### Run Gaia foreground matching with a native LVM SFrame

The bundled RSS arrays contain flux and errors without fiber sky positions. For a spatial Gaia match, use a native LVM SFrame with a `SLITMAP`. You can use your own file or download the public DR20 exposure below.

```sh
curl --fail --location --output lvmSFrame-00004297.fits \
  'https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/0011XX/11111/60191/lvmSFrame-00004297.fits'
cp fit.yaml fit-gaia.yaml
```

In `fit-gaia.yaml`, set `flux_scaling: 1.0e+16` for the native LVM flux units, `ny_range: [2, 4]` to fit the first two science fibers (rows 0 and 1 of an SFrame are a sky and a standard-star fiber, so `[0, 2]` leaves no spectrum to fit), and `gaia_foreground: true` for Gaia DR4 foreground annotation. Set `use_gaia_vel: true` if you also want the Gaia velocity-map prior. These are separate settings. Keep `gaia_offline: false` for the first query. To reuse an existing catalog without a network connection, set `gaia_offline: true` and retain the same cache directory and query settings.

```sh
lvm-dap-conf lvmSFrame-00004297.fits gaia-compact fit-gaia.yaml --output-profile compact
lvm-dap-conf lvmSFrame-00004297.fits gaia-full fit-gaia.yaml --output-profile full
```

Check `GAIASTAT` in the DAP primary header for the query or cache status. If the Gaia archive cannot be reached, the run still completes with `GAIASTAT = failed` and no Gaia annotation. Both profiles include `GAIA_STARS`, `GAIA_FIBER` and the Gaia columns in `PT` when annotation succeeds. The foreground annotation measures contamination without changing the stellar fit. For a binned frame (`SLITMAP` column `nmember`), each aperture is matched with an equal-area radius of 17.65″ × √`nmember`; unbinned frames use the native fiber radius of 17.65″.

### Common YAML settings

The following keys supplement a working fit configuration. Keep the existing template and wavelength settings for your dataset.

```yaml
output_path: /path/to/results
gzip: false
out-plot-format: png
flux-scale-org: [-1, 1]
only-integrated: false
```

| Key | Purpose |
| --- | --- |
| `rsp-file`, `rsp-nl-file` | Libraries for stellar decomposition and nonlinear fitting |
| `redshift`, `sigma`, `AV` | Four values in the order guess, step, lower bound, upper bound. Redshift is dimensionless, stellar dispersion is in km/s, and attenuation is in magnitudes. |
| `w-range`, `w-range-nl` | Wavelength ranges for stellar decomposition and nonlinear fitting |
| `emission-lines-file`, `emission-lines-file-long`, `config-file` | Line catalogues and strong-line fit configuration |
| `ny_range` | Optional RSS row selection. Review sample configurations before running a full exposure. |
| `only-integrated` | Stop after the integrated fit when true |
| `gzip` | Write compressed `.fits.gz` when true. Default is uncompressed `.fits`. You can also pass `--gzip`. |
| `out-plot-format` | PNG by default. Choose `pdf` for plots that support it. Plot generation is controlled separately. |
| `flux-scale-org` | Plot flux range `[min, max]`. Use `[-1, 1]` for automatic scaling. Supply this YAML key when `--flux-scale` is omitted or left at its default. |
| `remask` | Opt-in supplemental LSF-aware masking |
| `SN_CUT`, `SN_CUT_INT` | S/N settings for the fiber and integrated stellar analysis |

Keep hyphens and underscores as shown. Use YAML booleans such as `true` and `false`.

## Optional: match the pointing to a Gaia redshift prior

The direct quickstart runs with the redshift settings in the example YAML. For a Gaia-based prior, run these commands from the same work directory after preparing the native-SFrame `fit-gaia.yaml` above. `lvm-dap-yaml-set-z` finds the nearest populated cell in a Gaia radial-velocity map (FITS or ECSV). It uses the good-fiber pointing from the input LVM exposure unless RA and Dec are overridden. For standard LVM SFrames, the default conversion to the observed spectral frame is `v_Gaia - HVCOR`, with HVCOR read from the primary header keyword `HIERARCH WAVE HELIORV_SCI`. The command derives the redshift prior and bounds from the cell velocity and dispersion.

```sh
lvm-dap-yaml-set-z --dry-run lvmSFrame-00004297.fits "$lvmdap_checkout/_legacy/gaia_rv_map.fits" fit-gaia.yaml fit-gaia-prior.yaml
lvm-dap-yaml-set-z lvmSFrame-00004297.fits "$lvmdap_checkout/_legacy/gaia_rv_map.fits" fit-gaia.yaml fit-gaia-prior.yaml
lvm-dap-conf lvmSFrame-00004297.fits run-4297-gaia fit-gaia-prior.yaml
```

This writes the four-element `redshift` array, sets `auto-redshift: true`, and updates `auto_z_min`, `auto_z_max` and `auto_z_del`. Use `--create-missing` if the base configuration lacks those entries. The helper computes a suggested step by dividing the range into 40 intervals. The default bounds span ±3 cell dispersions, with a dispersion floor of 20 km/s. Options include `--min-stars`, `--max-sep` (degrees), `--weighted`, `--nsigma`, and `--sigma-max`. Use `--hvcor` or `--hvcor-sign` only after verifying the wavelength frame.

**Grid-step compatibility:** This checkout's main DAP command reads `auto_z_d`, while the matching helper writes `auto_z_del`. The current integrated peak matcher uses the configured bounds and measured peak wavelengths. It does not scan a grid at the helper's suggested step. The Gaia match provides a prior for the spectral fit.

## Reconstruct and analyze a cube

Generate a cube from one or more native LVM SFrames. The generator aligns
the spectra onto a common heliocentric wavelength grid and combines the
fibers with spatial Gaussian weights, using the input masks and inverse
variances.

```sh
lvm-dap-3dcube-gen lvmSFrame-00004297.fits --output reconstructed.fits --fiber-workers 4
```

Use `lvm-dap-conf --in-cube` with a fit YAML prepared for the target. The
automatic runner, `lvm-dap-run`, accepts lvmSFrame exposures.

```sh
lvm-dap-conf --in-cube reconstructed.fits run-cube cube-fit.yaml --fiber-workers 4
```

Adjust the YAML for the cube's wavelength coverage and templates. Original
3DCubeGen files store flux in HDU 0 and matching **1σ errors** in HDU 1. Cubes
from `lvm-dap-3dcube-gen` store `FLUX`, `IVAR`, `MASK`, `WAVE`, `LSF`, `SKY`,
and `SLITMAP` in named extensions. For the new format, leave `cube_input_scale`
and `cube_lsf_sigma` unset to use the flux units and LSF stored in the file.
Both formats store spectral images in Python order `(wavelength, y, x)`.

| Cube key | Default | Purpose |
| --- | --- | --- |
| `cube_x_range`, `cube_y_range` | Full axis | Optional crop as zero-based `[start, stop)` indices in the original cube |
| `create_cube_mask` | `true` | Expand invalid-sample masks in original 3DCubeGen files over a 3×3 spatial footprint at each wavelength. SFrame-style cubes use their stored `MASK`. |
| `cube_input_scale` | From flux `BUNIT` | Explicit positive multiplier into DAP fit units when needed |
| `cube_lsf_sigma` | Unset | Explicit instrumental Gaussian sigma in Å. Supply it when independently known for an original 3DCubeGen cube or to override the stored LSF. |

Cube mode uses its own input path. Keep `--in_rss` and `--lvmsim` off. The full cube product is `LABEL.cube.dap.fits` (or `.fits.gz`), with WCS-registered parameter planes, a `PLANE_INDEX` catalogue, and a `SPAXEL_INDEX` table. The companion `LABEL.model.fits` stores spectra indexed by the fitted RSS rows. The integrated and averaged products keep their usual layouts.

```sh
python cmdline_tools/LVMview_DAP_cube.py run-cube.cube.dap.fits --list-planes
```

## Stellar velocity and dispersion

Each directly fitted spectrum is processed in this order:

1. Ca H+K absorption fit within ±`velocity_tolerance`/5 of the starting redshift.
2. Cross-correlation with the RSP template over ±3.5 × `velocity_tolerance`, using the observed spectrum. The line mask is the same for the CCF and the stellar fit: the strong catalogue lines (±3σ of the observed line width) at the stellar and gas redshifts and at the detected gas components, plus the unidentified emission peaks of the continuum mask; without a continuum mask, the strong catalogue lines at the stellar and gas redshifts.
   - A CCF is valid if its peak is at least 0.2 and its velocity lies within the `redshift` bounds.
   - A valid CCF restricts the stellar fit to a narrow range around its velocity.
3. Otherwise the stellar fit searches the redshift over ±`velocity_tolerance` around the starting value, within the `redshift` bounds. A velocity that stops at that limit is reported in the log.

In the Local Volume refit, the brightest continuum spectrum among the galaxy fibers (excluding fibers with an uncleaned Gaia star) is fitted first:

- **Integrated spectrum:** its stellar velocity is restricted to ±`velocity_tolerance` around the brightest spectrum's velocity, and its stellar dispersion stays free.
- **Individual spectra:** the brightest spectrum's velocity is their starting value and its RSP mixture is their CCF template. With the FIT3D and NNLS methods their stellar dispersion is limited to 1.2 times its dispersion; the grid method uses the full `sigma` range.

| YAML key | Survey value | Role |
| --- | --- | --- |
| `velocity_tolerance` | 150 km/s | Sets the Ca H+K range (/5), the CCF search (×3.5) and the fallback redshift search (×1) |
| `sigma` | guess, step, min, max (km/s) | Stellar dispersion search when the CCF does not constrain it |
| `w-range-nl` | Å | Wavelength range of the nonlinear stellar fit and of the CCF |
| `n_narrow` | 5 Å | Continuum smoothing used to flatten the spectrum for the CCF |

### Stellar kinematics method

`stellar_kinematics_method` selects how the stellar velocity (v\*) and dispersion (σ\*) of each directly fitted spectrum are measured. With all the methods except `fit3d`, FIT3D then fits the stellar population with v\* and σ\* fixed; if the method fails for a spectrum, the FIT3D search above is kept.

- **`fit3d`:** the FIT3D search described above.
- **`nnls`:** non-negative least squares of the `rsp-nl-file` templates on a velocity grid and then a dispersion grid (10 km/s steps), each minimum refined with a parabola.
- **`grid`:** one fixed template, the RSP mixture of a previous fit (Local Volume refit: the brightest spectrum; otherwise the integrated spectrum), dust-attenuated with that fit's A_V. The template is broadened by σ\* only and shifted to v\* on a 2D grid with 5 km/s steps: v\* over ±`velocity_tolerance` around the starting value (within the `redshift` bounds) and σ\* over the `sigma` range. Only the shape is compared: the model is multiplied by a weighted least-squares cubic spline with knots every `stellar_ratio_smooth_dw` Å (5 Å when unset). The χ² minimum is refined with a 2D quadratic. A minimum at the edge of an axis is reported at the edge, flagged in the log, with half of that axis's range as its error.
- **`grid_self`:** the Local Volume refit turns it into `grid`. In the other fits, each directly fitted (bright) spectrum first gets the FIT3D search (first loop). Its own RSP mixture and A_V then give the template of a narrow 2D grid (5 km/s steps) within ±`stellar_grid_self_vel_range` and ±`stellar_grid_self_sigma_range` of the first-loop v\* and σ\*, and FIT3D is repeated with both fixed. σ\* stays within the `sigma` limits. If v\* falls at the edge, the grid is moved there, at most three times and within the `redshift` bounds. The integrated spectrum keeps the FIT3D search. If the grid fails, the first loop is kept. This was the survey method of 2.1.6, and the default until the tag `2.1.7`.
- **`fourier`** (2.1.7, survey method and default): the FIT3D search is the first loop. The spectrum and the templates of `rsp-nl-file` are then rebinned to a uniform ln λ grid, and the templates are convolved with a Gaussian line-of-sight velocity distribution through its analytic Fourier transform, which is valid also for σ\* below one pixel. At each step the weights of the templates are non-negative, and a multiplicative Legendre polynomial absorbs the differences in the shape of the continuum. v\* and σ\* are free within the `redshift` bounds and the limits of σ\*, and FIT3D is repeated with both fixed. If the fit fails, the first loop is kept. The Local Volume refit uses this method too. The method follows [Cappellari & Emsellem (2004)](https://doi.org/10.1086/381875) and [Cappellari (2017)](https://doi.org/10.1093/mnras/stw3020); the implementation (`lvmdap/stellar_fourier.py`) is independent and does not use pPXF.
- **`fourier_grid`** (2.1.7): v\* of `fourier`, and σ\* of the `grid_self` grid centred on that fit, with v\* limited to ±`stellar_hybrid_vel_range`.

The RSP templates already have the LVM instrumental resolution, so all these methods broaden them by σ\* only. The line mask is the one described above.

| YAML key | Survey value | Role |
| --- | --- | --- |
| `stellar_kinematics_method` | `fourier` | `fit3d`, `nnls`, `grid`, `grid_self`, `fourier` or `fourier_grid`; unset or `null` = `fourier` |
| `stellar_fourier_mdegree` | `null` | `fourier` and `fourier_grid`: degree of the multiplicative Legendre polynomial; unset or `null` = 4 |
| `stellar_hybrid_vel_range` | `null` | `fourier_grid`: half width (km/s) of the v\* axis of the σ\* grid; unset or `null` = 5 |
| `stellar_kinematics_mask_lines` | 17 lines | `grid_self`, `fourier` and `fourier_grid`: rest wavelengths (Å) of additional gas lines masked only in the measurement of v\* and σ\*, within ±3 instrumental σ, at the redshift of the line mask and at that of the gas; unset or `null` = none. The survey list contains the H I, He I, [Ne III] and [S II] lines of the fitted window that are not in the list of strong lines |
| `stellar_velocity_tolerance` | `null` | Half width (km/s) of the window of v\* around the integrated stellar and gas velocities; unset or `null` = `velocity_tolerance`, and 500 km/s in the Local Volume refit. It does not affect the gas |
| `stellar_grid_self_vel_range` | `null` | `grid_self` only: half width (km/s) of the v\* grid around the first-loop value; unset or `null` = `velocity_tolerance`/5 (30 km/s) |
| `stellar_grid_self_sigma_range` | `null` | `grid_self` and `fourier_grid`: half width (km/s) of the σ\* grid; unset or `null` = `velocity_tolerance`/5 (30 km/s) |
| `stellar_sigma` | `null` | σ\* search of the stars only, `[start, step, min, max]` in km/s; unset or `null` = `sigma`, whose maximum (30 km/s) also limits the width of the gas lines |
| `stellar_sigma_cloud` | `[30, 10, 0.1, 90]` | `stellar_sigma` of the pointings in the LMC, SMC and Magellanic Bridge, set by `lvm-dap-yaml-set-z`, which also sets `stellar_grid_self_sigma_range` to its maximum; an explicit `stellar_sigma` is kept |
| `stellar_ratio_smooth_dw` | 5 Å | Width of the spline that matches the data/model shape in the grid, the NNLS fit and the FIT3D nonlinear fit (direct fits only); `null` keeps the FIT3D median-ratio smoothing |
| `stellar_grid_two_pass` | `false` | `grid` only: a second pass subtracts the pass-1 model, detects emission lines in the residual, and refits masking only bad pixels and those lines |
| `stellar_grid_detect_nsigma` | 5 | Second pass only: detection threshold in units of the residual's robust RMS over a running 21 Å window |

## Gas discovery and emission-line fits

The gas velocity prepass seeds parametric (PM), nonparametric (NP), and constrained Gaussian (PEK) measurements. BEST records the selected method per line. The integrated redshift, per-fiber peak discovery and final fit width are separate stages.

| YAML key | Default | Role |
| --- | --- | --- |
| `gas_map_enabled` | `true` | Run the gas-velocity prepass |
| `gas_map_fixed_velocity` | `false` | Use the fixed-velocity gas fitting mode when the prepass supplies a velocity |
| `gas_map_wave_min`, `gas_map_wave_max`, `gas_map_padding` | `6548.05`, `6730.82`, `60.0` Å | Configure the prepass wavelength interval and padding |
| `gas_map_velocity_half_range_kms` | `300.0` | Discovery half-range in km/s |
| `gas_map_sn_cut`, `gas_map_min_matches`, `gas_map_peak_threshold` | `5.0`, `2`, `2.0` | Control matched-line significance, count, and peak finding |
| `gas_map_halpha_only_fallback` | `false` | Allow an Hα-only seed when the standard multiline prepass has no accepted solution |
| `gas_map_compare_halpha` | `true` | Run the fixed-versus-refined Hα diagnostic where applicable |
| `velocity_tolerance` | Stage-specific fallback | Explicit value in km/s. Several discovery and fitting stages read it, so changing it can affect more than the final fit window. |
| `pm_fit_engine` | `fit3d` | PM engine. Alternate engines are opt-in. |
| `pm_fit3d_recovery` | `false` | Compare a second FIT3D candidate fit for each strong-line cluster |
| `fit_PEK` | `true` | Run the PEK stage |
| `pek_velocity_tolerance` | Unset | Optional PEK velocity tolerance in km/s |
| `pek_fit_padding`, `pek_max_cluster_span`, `pek_max_adjacent_distance` | `20.0`, `75.0`, `25.0` Å | Control PEK cluster fitting windows and grouping |
| `pek_velocity_start` | `np_weighted` | Start per-fiber PEK at the flux-weighted NP cluster velocity. Use `pm` for the legacy PM start. |
| `pek_np_weighted_halfwidth` | 20 km/s | Minimum NP-centred half-width. PEK uses the larger of this value and three times the propagated uncertainty, intersected with the gas-map window when available. |
| `pek_halpha_restart` | `false` | Opt in to the Hα-seeded alternate PEK fit where eligible |

### Experimental spatial peak seeds

Enable `gas_map_spatial_peak_seed: true` with the gas map enabled. Supply a positive `gas_map_spatial_peak_sn_cut` and choose the spatial filter configuration for your test:

- **Velocity difference:** Set a positive `gas_map_spatial_difference_kms`.
- **Joint velocity and Hα flux:** Set both `gas_map_spatial_velocity_n_sigma` and `gas_map_spatial_flux_n_sigma`, or use `gas_map_spatial_n_sigma` as a common value. `gas_map_spatial_neighbors` defaults to 6 spatial neighbors, and `gas_map_spatial_iterations` defaults to 1.
- **Optional Hα identity guard:** `gas_map_spatial_halpha_identity_guard` defaults to `false`.
- **Optional weighted ranking:** `gas_map_halpha_weighted_seed` defaults to `false` and requires joint spatial settings. The peak finder supplies Hα candidates. Eligible supporting lines are ranked using flux ratios from the integrated BEST fit by line identity. A supporting line whose search window overlaps Hα is excluded. The weights are reported in the run log.
- **Fit window:** `gas_map_spatial_fit_fraction` defaults to `0.25` and must be greater than 0 and at most 1. It scales the configured `velocity_tolerance` for the spatial-seed fit half-width where used. This fraction does not change the prepass discovery half-range.

A narrow fit interval can limit recovery from an incorrect seed. Check the seed map and line residuals when testing these options.

## FITS products and utilities

NP emission-line bands include `vel_w_<line>` and `e_vel_w_<line>` in km/s.
They repeat the group's flux-weighted velocity and propagated uncertainty for
each member, using positive NP measurements with flux S/N ≥ 3. Lines
flagged as blended by the catalogue are excluded from the weighted seed.
A group with no eligible unblended measurement has NaN weighted NP fields
and PEK uses the PM start. The original
per-line NP measurements remain available. PEK marks disjoint or zero-width NP
and map intersections with `vel_w_conflict_<line>_pek` and uses the map
window in those cases. Explicitly fixed velocities take precedence. The
integrated PEK fit uses its PM start because integrated BEST can supply the
line weights used by the upstream gas prepass. BEST uses
the selected estimator's measurements and its existing common-pixel scoring.


- `LABEL.dap.fits` contains PT, stellar results, emission-line tables by method and arm, fit diagnostics and masks. Wide tables can span several extensions. When spatial-seed diagnostics are written in RSS mode, `GAS_SPATIAL_SEED` appears before the final `INFO` extension. Access extensions by name and use `lvmdap.dap_tools.read_DAP_file` for version-aware RSS table reading.
- `LABEL.model.fits` contains the observed spectra and model components. Inspect the plane metadata before indexing the arrays.
- `m_LABEL.dap.fits` contains integrated products. `avg_LABEL.dap.fits` contains averaged-fiber products from full runs. Each can have a companion model product.
- `lvm-dap-yaml-edit` edits configuration keys and can create missing keys with `--create-missing`. Example: `lvm-dap-yaml-edit --create-missing fit.yaml fit-gzip.yaml --gzip=true`.
- `lvm-dap-gen-out-mod FRAME DAP_FILE LABEL CONFIG` rebuilds the MODEL file from the DAP file and the input spectra (frame, RSS or cube). `lvm-dap-sim FRAME LABEL CONFIG --dap-table DAP_FILE --dap-model MODEL_FILE` creates a frame with simulated spectra and the table with their parameters. Both work with the products of version 2.1.3 or later, and keep the procedure of version 1 for the older ones.
- `lvm-dap-clean-st-mw DAP_FILE CONFIG_YAML OUTPUT_DIR --catalog-cache CSV` (since 2.1.5) is the Local Volume tool: it removes the Milky Way emission lines and foreground stars from a first-pass analysis and refits the galaxy (see below). `lvm-dap-run` calls it automatically.
- `lvm-dap-info-yaml DAP_FILE OUT.yaml` writes the configuration recorded in `INFO`, which reproduces the run (with the optional YAML key `random_seed`).
- The scripts in `cmdline_tools/` are installed in the active environment's `bin/` with their original file names. They include `LVMview_DAP_model.py` for model spectra and `LVMcompare_two_DAP_files.py` for product comparisons. Run each script with `--help` for usage.
- `lvm-dap-conf-v120` and `lvm-dap-outdate` are legacy entry points. Auxiliary commands include `lvm-dap-cube2map`, `lvm-dap-gas-cube-extractor`, `lvm-dap-preprocess-muse`, `lvm-dap-preprocess-manga`, and `lvm-dap-mwm-dap`. `lvm-dap-coadd-cubes` and `lvm-dap-clean-outputs` were removed in 2.1.5. See their command-specific help.

## Bin an exposure and run the 2.1.7 survey configuration

From the root of your checkout, place the native DR20 frame
`lvmSFrame-00004297.fits` in the working directory and bin it:

```sh
lvm-dap-bin-frame lvmSFrame-00004297.fits bin_v1.2.0 --hex-radius 2
```

Radius 2 is the default and gives 19 fibers per complete hexagonal aperture.
Edge apertures can contain fewer fibers. The binner sums flux and sky, adds
variances, and flags an output sample if an eligible member is masked or
invalid. It records the original pointing center in `BINRA` and `BINDEC` so
Gaia can reuse the original field's catalogue. You can also place the
separately distributed `lvmSFrame-bin-00004297.fits` in `bin_v1.2.0/`.

Put the two [DESI RSP templates](https://doi.org/10.5281/zenodo.24582771) in `desi_rsp_48/`. If you already downloaded them for the RSS quickstart, replace `desi_rsp_48/` with `../lvmdap-example/run/rsp/` in both paths.

```bash
lvm-dap-run bin_v1.2.0/lvmSFrame-bin-00004297.fits bin216-00004297 \
    --rsp-file desi_rsp_48/desi-d48ts-obs-cl-342.fits \
    --rsp-nl-file desi_rsp_48/desi-d48ts-obs-cl-36.fits \
    --gaia-cache-dir gaia_cache \
    --output-path knox/run_216_bin/00004297 \
    --fiber-workers 4 --output-profile compact
```

The compact DAP and MODEL files go into `knox/run_216_bin/00004297/`. The runner looks for a matching Gaia catalogue in `gaia_cache/` and queries the Gaia archive on a cache miss.

`lvm-dap-run` copies the survey configuration `_legacy/lvm-dap_SN5_general_2.1.7.yaml` (or `--yaml FILE`) with the local paths, runs `lvm-dap-yaml-set-z`, classifies the pointing with `lvm-dap-pointing-type`, and runs `lvm-dap-conf`:

- **Magellanic Clouds** (LMC, SMC, Magellanic Bridge footprints): Gaia star cleaning is switched on (`gaia_star_cleaning: true`); fibers with a Milky Way Gaia star are cleaned before the fiber fits when the Gaia catalogue is available.
- **Local Volume galaxies:** a galaxy with |z| < 0.0129 within the field, from the look-up table `_legacy/lvm_LV_galaxies.csv` or from SIMBAD/NED (lowest |z|; new galaxies are added to the table). The exposure is analysed twice: the first pass is kept as `preliminar_*`, and the official `LABEL.dap.fits.gz` is the refit of the galaxy (`C01`) with the Milky Way of the first pass as `C02` (`MWRESULT = 2`). In the official MODEL file the original spectrum is the observed one.
- **Other pointings:** standard analysis. If SIMBAD/NED cannot be reached and the table has no match, the pointing is analysed as an ordinary one and the DAP header records `PNTNOTE`.

`lvm-dap-run` defaults to one worker. Use `--fiber-workers N` to fit fibers in N processes. The Local Volume tools need `astroquery`.

Other 2.1.5 changes: NumPy 2 support; NP Monte Carlo errors only for the delivered measurements (formula errors in the first pass); products of 2.1.3 and later read by `read_DAP_file`; the code commit recorded in `DAP_SHA`; a sky-line list derived from v1.4.0-alpha sky spectra (`_legacy/emission_lines_sky.LVM`); the region file `_legacy/gas_regions.yaml`.

## Notebooks

The directory [`notebooks/`](notebooks/) contains nine notebooks, written and executed with version 2.1.6 and valid for 2.1.7, each one in two versions: Jupyter (`NAME.ipynb`, with the results) and [marimo](https://marimo.io) (`marimo/NAME.py`).

| Notebook | Content |
| --- | --- |
| [`lvm-dap-conf`](notebooks/lvm-dap-conf.ipynb) | The complete procedure of the DAP, step by step, with the plots of each stage |
| [`lvm-dap-gen-out-mod`](notebooks/lvm-dap-gen-out-mod.ipynb) | Model spectra from the tables, compared with the MODEL file |
| [`datamodel_DAP`](notebooks/datamodel_DAP.ipynb) | Extensions, columns, units and keywords of the products |
| [`plot_DAP_maps`](notebooks/plot_DAP_maps.ipynb) | Maps of the emission lines, kinematics and line ratios |
| [`plot_fitting_output_spectra`](notebooks/plot_fitting_output_spectra.ipynb) | Observed spectra, models and residuals |
| [`LVMview`](notebooks/LVMview.ipynb) | Interactive viewer of a frame and its products |
| [`DAP_cube`](notebooks/DAP_cube.ipynb) | Reconstruction of a cube, its analysis and maps |
| [`Plot_PDF_from_DAP`](notebooks/Plot_PDF_from_DAP.ipynb) | Distribution of the stellar parameters from the coefficients of the templates |
| [`sim_spec_rsp`](notebooks/sim_spec_rsp.ipynb) | Simulated spectra: input and recovered parameters |

They run with the files in [`_examples/rosette/`](_examples/rosette/): a binned frame and a cube of the public DR20 exposure 30873 (Rosette nebula), and their products. No other data are needed.

```sh
pip install jupyterlab ipywidgets marimo      # in the environment of the DAP
jupyter lab notebooks/lvm-dap-conf.ipynb
marimo edit notebooks/marimo/lvm_dap_conf.py
```

Tests: all the notebooks, in both versions, were executed from beginning to end without errors with the example data. `lvm-dap-conf` compares its tables with those written by the command `lvm-dap-conf` for the same input: none of the 15211 columns compared differs by more than one part in a million. `tests/test_notebooks.py` checks that the notebooks correspond to their sources and that the stages of `lvm-dap-conf` contain the current code of the script:

```sh
python -m unittest discover -s tests -p test_notebooks.py
```

The two notebooks with the suffix `_v1.1.0` reproduce the algorithm of that version and are kept as a record. [`notebooks/README.md`](notebooks/README.md) explains how to modify the notebooks.

## References

Cite the pipeline paper when using LVM-DAP. The survey overview describes LVM's scientific motivation and design, and the Helix paper explains the public Helix data and DAP products. The article on versions 2.1.6 and 2.1.7 is in preparation; meanwhile, give the tag used in your analysis.

- Sánchez et al. (2025), *The SDSS-V Local Volume Mapper: Data Analysis Pipeline*, AJ **169**, 52. [SciXplorer](https://scixplorer.org/abs/2025AJ....169...52S/abstract) · [Journal article](https://doi.org/10.3847/1538-3881/ad93bb)
- Drory et al. (2024), *The SDSS-V Local Volume Mapper (LVM): Scientific Motivation and Project Overview*, AJ **168**, 198. [SciXplorer](https://scixplorer.org/abs/2024AJ....168..198D/abstract) · [Journal article](https://doi.org/10.3847/1538-3881/ad6de9)
- Sánchez et al. (2026), *SDSS-V Local Volume Mapper (LVM): Helix Nebula public data, Data Analysis Pipeline data products*, RMxAA **62**, 87. [SciXplorer](https://scixplorer.org/abs/2026RMxAA..62a..87S/abstract) · [arXiv](https://arxiv.org/abs/2602.10072)

## LVM-DAP video tutorials

These YouTube tutorials cover the workflow and data products. Use the quickstart above for current commands and example settings.

1. [Introduction to LVM-DAP](https://youtu.be/vSBJbKHStoE)
2. [Installing LVM-DAP](https://www.youtube.com/watch?v=NfZtoQMA8xA)
3. [LVM SFrame format and visualization](https://www.youtube.com/watch?v=QaNu5cUktgg)
4. [Running LVM-DAP with scripts and notebooks](https://youtu.be/ZkkZU96XWbQ)
5. [Exploring DAP FITS tables with TOPCAT](https://www.youtube.com/watch?v=wikAIyVp2j8)
6. [Reading DAP products in Python](https://www.youtube.com/watch?v=phUuCq2syKM)
7. [LVM-DAP YAML and configuration files](https://www.youtube.com/watch?v=qoudb9Th7WA)
8. [Generating a spectral model from DAP outputs](https://www.youtube.com/watch?v=8QoLYO2F0VY)
9. [RSP template format, use, and construction](https://www.youtube.com/watch?v=d5CtkOs3-qE)

### Residual continuum

The residual continuum uses a 25 Å inverse-variance weighted spline by
default, with upward 3σ clipping and up to three clipping passes. Omit
`smooth_method` to use this default. In that case, `n_medium` still controls
the emission-line prepass decomposition width in pixels.

An explicit `smooth_method: wspline` uses `n_medium` as the residual spline
scale in Å when supplied. Explicit `smooth_method: spline` and
`smooth_method: legendre` select the previous residual-continuum methods.
The weighted spline requires SciPy 1.10 or newer, which `pip install .` provides.

### Two-component RSS fitting

For a two-component run, enable `multicomp_continuum_mask`, `secondary`,
and `multicomp_refine` and use `multicomp_fit_mode: sequential`.
The last step uses bounded SciPy joint refinement by default for eligible
pairs. The flux floor is −1 times the local noise-based line-flux scale.
Set `multicomp_scipy_experiment: false` to select the grid optimizer.
Sequential measurements remain available in the `_seq` fields.

BEST keeps the complete-group winner when available. `retain_partial: true`
allows local scoring of measurements when the group has no winner. This
setting is independent of joint refinement. Set it to false for legacy BEST
selection. The effective value is in INFO and the FITS `RETPART` header.

### Joint-fit errors

For refined lines, the reported joint errors use the analytic Gaussian
expressions with noise scaled by the measured cluster residual. For
overlapping lines they also account for the free-width joint linearisation.
The `_raw` flux error is the original conditional covariance error.
The `_raw` velocity and width errors are the unscaled free-width linearised
values when identifiable. The `_analytic_seq` columns are diagnostics for
the sequential inputs of refined groups. The sequential values and
errors remain in `_seq` fields.
