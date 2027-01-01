import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LVM-DAP 2.1.7 step by step: `lvm-dap-conf`

    This notebook follows the standard procedure of the LVM Data Analysis Pipeline (LVM-DAP), version 2.1.7, for one
    exposure. **It runs the same code as the command `lvm-dap-conf`.** The main function of the script
    (`_run_dap_yaml`, in `lvmdap/_cmdline/dap.py`) is divided into 20 stages. Each stage is one cell, taken directly from
    the source code, with an explanation before it and the most relevant plots after it. The last section compares the
    product with that of the command.

    The cells with the code of a stage start with a line like `# Input data and masks: code of lvmdap/_cmdline/dap.py`.
    In the marimo version, the code is in a folded panel. They are long, and it is not needed to read them to follow the analysis. Do not edit them: they are updated with
    `python tools/build_notebooks.py lvm-dap-conf` when the script changes.

    **Outline**

    | Part | Stages |
    |---|---|
    | 1. Preparation | configuration of the run, velocity priors |
    | 2. Input | configuration, input data and masks, line lists |
    | 3. Integrated spectrum | scan of components, gas redshift, stellar redshift, stellar population, emission lines, products |
    | 4. Individual spectra | star cleaning, stellar fit of the bright spectra, velocity seeds, continuum + NP + PM |
    | 5. Emission lines | kinematics map, PEK, BEST, two components, forced fit |
    | 6. Products | tables, DAP file, MODEL file, comparison with the command |

    **Example.** The Rosette nebula, exposure 30873, from the SDSS Data Release 20
    ([DRP 1.2.0](https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/1041XX/1041904/60653/)). The frame was binned in
    hexagonal apertures of up to 37 fibers with `lvm-dap-bin-frame`, and it is included in `_examples/rosette`. The run
    takes about four minutes with eight processes. For the analysis of the Rosette with the LVM see
    [Villa-Durango et al. 2025](https://doi.org/10.1093/mnras/staf1530).

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb). Paper I below.
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027), the code of the FIT3D fits.
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Sánchez 2026: [stellar templates based on DESI, version 57](https://doi.org/10.5281/zenodo.25768488).
    * Documentation: `docs/sphinx/source/PipelineWorkflow.rst`, `DapConf.rst`, `YAMLConfig.rst` and `Products.rst`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Preparation

    ### 1.1 Modules and example files

    The numerical libraries are limited to one thread, because the DAP uses one process for each spectrum. `nbtools.py`,
    in this directory, contains the paths of the examples and the functions for the plots.
    """)


@app.cell
def _(mo):
    def _cell():
        import os

        for _name in ('OMP', 'OPENBLAS', 'MKL', 'VECLIB_MAXIMUM', 'NUMEXPR'):
            os.environ[f'{_name}_NUM_THREADS'] = '1'

        import matplotlib.pyplot as plt
        import numpy as np

        __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
        import nbtools as nb

        nb.set_style()
        label = 'rosette-notebook'
        run_directory = nb.OUTPUT / label
        workers = min(8, os.cpu_count() or 1)
        print('Input frame:', nb.FRAME.name)
        return label, nb, np, plt, run_directory, workers

    label, nb, np, plt, run_directory, workers = _cell()
    return label, nb, np, plt, run_directory, workers


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Configuration file

    The DAP reads its parameters from a YAML file. We start from the configuration of the survey,
    `_legacy/lvm-dap_SN5_general_2.1.7.yaml`, and we change only:

    * the paths;
    * the stellar templates: the repository includes the libraries of 36 (`rsp-file`, for the decomposition) and 4 spectra
      (`rsp-nl-file`, for the velocity, dispersion and dust). They are the version 57 of the DESI
      templates. For science use the library of 342 of the [same record](https://doi.org/10.5281/zenodo.25768488). The survey run of 2.1.6 used
      the version 48, with [342 and 36 templates](https://doi.org/10.5281/zenodo.24582771);
    * the Gaia catalog, which is read from `_examples/rosette/gaia_cache`, so no internet connection is needed;
    * `random_seed`, to obtain always the same Monte Carlo errors.

    ### 1.3 Velocity priors: `lvm-dap-yaml-set-z`

    The systemic velocity is searched around the mean velocity of the Gaia stars in the direction of the pointing
    (`_legacy/gaia_rv_map.fits`), moved to the observed frame with the heliocentric correction of the frame. The command
    writes the ranges in `redshift` and `auto_z_*`, and the window for the gas in `gas_map_velocity_half_range_kms`.
    The options are those of `lvm-dap-run`, the program that runs the whole chain in the survey.
    """)


@app.cell
def _(nb, run_directory):
    def _cell():
        generic_yaml = nb.write_config(run_directory / 'generic.yaml', output_path=str(run_directory))
        fit_yaml = run_directory / 'fit.yaml'
        print(nb.set_velocity_prior(nb.FRAME, generic_yaml, fit_yaml))
        return fit_yaml

    fit_yaml = _cell()
    return (fit_yaml,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.4 Start of the script

    The next cell defines the arguments of the command. It is equivalent to write in the terminal

    ```sh
    lvm-dap-conf lvmSFrame-bin-00030873.fits.gz rosette-notebook fit.yaml --output-profile compact --fiber-workers 8
    ```

    and it loads the names of the module `lvmdap/_cmdline/dap.py`, which the stages need.
    """)


@app.cell
def _(fit_yaml, label, nb, workers):
    command = [nb.FRAME, label, fit_yaml, '--output-profile', 'compact', '--fiber-workers', workers]
    return (command,)


@app.cell
def _(command, nb):
    def run_stage(key, names):
        """Run one stage of the script with the names left by the previous one, and return them."""
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()):
            exec(compile(stages[key][1], f'<stage {key}>', 'exec'), names)
        return names


    stages = nb.dap_stages()
    dap_start = nb.dap_namespace(command)
    return dap_start, run_stage, stages


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Input

    ### 2.1 Configuration

    The script joins the command line and the YAML file in `args`, checks the options that depend on others (for example,
    the second component, `secondary`, requires the scan `multicomp_continuum_mask`), and starts the random numbers. The
    configuration is stored in the `INFO` extension of the products.
    """)


@app.cell
def _(dap_start, mo, run_stage, stages):
    dap_configuration = run_stage('configuration', dap_start)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['configuration'][1] + "\n```")})
    return (dap_configuration,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Input data and masks

    `load_input_data` reads the frame. The fluxes are multiplied by `flux_scaling` ($10^{16}$), the errors are obtained from
    `IVAR`, and the instrumental resolution from `LSF` (transformed from FWHM to $\sigma$). The sky, standard and broken
    fibers are removed with the `SLITMAP`.

    **There is only one mask for the whole analysis** (`bad_pixels`): the pixels masked by the DRP, those with invalid flux or
    error, and the wavelength ranges of `mask-file`. The masked pixels are replaced by an interpolation with a very large
    error, only to have continuous spectra for the convolutions. They have no weight in the fits, and they are NaN in the
    products.
    """)


@app.cell
def _(dap_configuration, mo, run_stage, stages):
    dap_input = run_stage('input', dap_configuration)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['input'][1] + "\n```")})
    return (dap_input,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 1.** Left: map of the median flux of the input spectra. The symbols are the hexagonal apertures. Right: median
    spectrum of the field, with the general mask of wavelengths in grey.
    """)


@app.cell
def _(dap_input, nb, np, plt):
    def _cell(bad_pixels, general_wave_mask, rss_flux, tab_PT, wl__w):
        fig, axes = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={'width_ratios': [1, 1.9]})
        nb.field_map(axes[0], tab_PT, np.nanmedian(np.where(bad_pixels, np.nan, rss_flux), axis=1), label='Median flux')
        axes[1].plot(wl__w, np.nanmedian(np.where(bad_pixels, np.nan, rss_flux), axis=0), color=nb.BLUE)
        axes[1].fill_between(wl__w, 0, 1, where=general_wave_mask, color=nb.GREY, alpha=0.6, transform=axes[1].get_xaxis_transform())
        axes[1].set(yscale='log', xlim=(3600, 9800), ylim=(300, 2e6), xlabel=r'Wavelength ($\AA$)', ylabel=r'Flux ($10^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$)')
        plt.show()
        print(f'{len(tab_PT)} spectra, {len(wl__w)} pixels, {100 * bad_pixels.mean():.1f}% masked')

    _cell(*(dap_input[name] for name in ['bad_pixels', 'general_wave_mask', 'rss_flux', 'tab_PT', 'wl__w']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Line lists and clusters

    Two lists are used: the long one (`emission-lines-file-long`), with all the lines to be measured, and the strong one
    (`emission-lines-file`), for the kinematics and the mask of the continuum. Then, the lines are grouped in clusters that
    are fitted together with the same velocity and dispersion. The limits are the total length of a cluster
    (`max_cluster_span`) and the distance between consecutive lines (`max_adjacent_distance`).
    """)


@app.cell
def _(dap_input, mo, run_stage, stages):
    dap_lines = run_stage('lines', dap_input)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['lines'][1] + "\n```")})
    return (dap_lines,)


@app.cell
def _(dap_lines):
    def _cell(configured_strong_lines, pm_strong_clusters, tab_el):
        print(f'{len(tab_el)} lines in the long list and {len(configured_strong_lines)} in the strong list')
        for cluster in pm_strong_clusters:
            print('  fitted together:', ', '.join(f"{row['id']} {row['wl']:.2f}" for row in cluster))

    _cell(*(dap_lines[name] for name in ['configured_strong_lines', 'pm_strong_clusters', 'tab_el']))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Integrated spectrum

    ### 3.1 Integrated spectrum and scan of kinematic components

    First, each spectrum is scanned to look for peaks at the wavelengths of the strong lines, for all the velocities in the
    window of the prior. Up to three candidate velocities are stored (`ncomp_scan`, `vcomp_scan_1..3`). They define the mask of the emission
    lines for the stellar fit: all the velocities found are masked, not only the main one.

    Then, four averages of the spectra are created: the mean spectrum, used for the fit and the products; one weighted by the emission lines, for the
    gas redshift; one weighted by the continuum, for the stellar redshift; and one with the spectra of high S/N.
    """)


@app.cell
def _(dap_lines, mo, run_stage, stages):
    dap_integrated = run_stage('integrated', dap_lines)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['integrated'][1] + "\n```")})
    return (dap_integrated,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 2.** Left: number of velocity candidates of each spectrum. Right: the integrated spectra weighted in different ways,
    normalized at 6400-6500 Å, around H$\alpha$. In this field all the apertures are bright, and the three spectra are almost equal. The
    weights are important in fields where only some fibers have emission lines or stars. In the map, 0 means that no velocity fulfilled the
    criteria of the scan, not that there is no gas.
    """)


@app.cell
def _(dap_integrated, nb, np, plt):
    def _cell(int_flux_mean, int_flux_we, integrated, tab_PT, wl__w):
        fig, axes = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={'width_ratios': [1, 1.9]})
        nb.field_map(axes[0], tab_PT, tab_PT['ncomp_scan'], label='Velocity candidates', vmin=0, vmax=3)
        norm = (wl__w > 6400) & (wl__w < 6500)
        for text, spectrum, colour in (('mean', int_flux_mean, 'black'), ('weighted by lines', int_flux_we, nb.CORAL),
                                       ('weighted by continuum', integrated['int_flux_cw'], nb.BLUE)):
            axes[1].plot(wl__w, spectrum / np.nanmedian(spectrum[norm]), color=colour, label=text, drawstyle='steps-mid')
        axes[1].set(xlim=(6500, 6760), ylim=(0.5, 500), yscale='log', xlabel=r'Wavelength ($\AA$)', ylabel='Normalized flux')
        axes[1].legend()
        plt.show()

    _cell(*(dap_integrated[name] for name in ['int_flux_mean', 'int_flux_we', 'integrated', 'tab_PT', 'wl__w']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 Systemic velocity of the gas

    The peaks between [N II] 6548 and [S II] 6731 are identified in the spectrum weighted by the lines. The redshift is
    that for which more peaks agree with the lines of the list (Paper I, Sect. 3). It is only a first estimate: each spectrum has its own
    velocity later.
    """)


@app.cell
def _(dap_integrated, mo, run_stage, stages):
    dap_redshift = run_stage('redshift', dap_integrated)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['redshift'][1] + "\n```")})
    return (dap_redshift,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 3.** The spectrum weighted by the emission lines, with the expected position of the lines at the redshift found.
    """)


@app.cell
def _(dap_redshift, nb, plt):
    def _cell(int_flux_we, wl__w, z_gas):
        fig, ax = plt.subplots(figsize=(20, 6))
        ax.plot(wl__w, int_flux_we, color='black', drawstyle='steps-mid')
        for name, rest in (('[NII]', 6548.05), (r'H$\alpha$', 6562.85), ('[NII]', 6583.45), ('HeI', 6678.15), ('[SII]', 6716.44), ('[SII]', 6730.82)):
            ax.axvline(rest * (1 + z_gas), color=nb.CORAL, ls='--')
            ax.text(rest * (1 + z_gas) + 1, 0.9, name, transform=ax.get_xaxis_transform(), color=nb.CORAL)
        ax.set(xlim=(6530, 6750), ylim=(1000, 2e6), yscale='log', xlabel=r'Wavelength ($\AA$)', ylabel='Weighted flux',
               title=f'Gas velocity: {z_gas * nb.C_KMS:.1f} km/s (observed frame)')
        plt.show()

    _cell(*(dap_redshift[name] for name in ['int_flux_we', 'wl__w', 'z_gas']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Stellar redshift of the integrated spectrum

    The stellar velocity is not forced to be that of the gas. The emission lines are masked and the spectrum weighted by the continuum is
    fitted to obtain only the stellar redshift. In the second pass of the Local Volume galaxies this stage also fits first the
    brightest spectrum of the galaxy, to be used as template (it is not the case here).
    """)


@app.cell
def _(dap_redshift, mo, run_stage, stages):
    dap_stellar_redshift = run_stage('stellar_redshift', dap_redshift)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['stellar_redshift'][1] + "\n```")})
    return (dap_stellar_redshift,)


@app.cell
def _(dap_stellar_redshift, nb, np):
    def _cell(integrated_continuum_mask, wl__w, z_gas, z_stars):
        print(f'Stellar velocity {z_stars * nb.C_KMS:.1f} km/s, gas velocity {z_gas * nb.C_KMS:.1f} km/s (observed frame)')
        print(f'Pixels masked for the stellar fit: {np.count_nonzero(integrated_continuum_mask)} of {len(wl__w)}')

    _cell(*(dap_stellar_redshift[name] for name in ['integrated_continuum_mask', 'wl__w', 'z_gas', 'z_stars']))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.4 Fit of the integrated spectrum

    The stellar spectrum is modelled with a combination of Resolved Stellar Population (RSP) templates,

    $$ S(\lambda) = \left[\sum_i c_i\, T_i(\lambda)\right] 10^{-0.4 A_V E(\lambda)} * G(v_\star, \sigma_\star), $$

    with $c_i \geq 0$. The velocity $v_\star$, dispersion $\sigma_\star$ and dust $A_V$ are obtained with the small library, and the coefficients $c_i$
    with the large one, repeated for `n_loops` realizations of the noise. The gas is then measured in the spectrum after subtracting the stellar model and
    a smooth residual (`smooth_method: nspline`):

    * **PM** (parametric): one Gaussian for each line, with the same velocity and dispersion in a cluster (FIT3D).
    * **NP** (non-parametric): moments of the flux in a window around the line, with Monte Carlo errors.
    """)


@app.cell
def _(dap_stellar_redshift, mo, run_stage, stages):
    dap_integrated_fit = run_stage('integrated_fit', dap_stellar_redshift)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['integrated_fit'][1] + "\n```")})
    return (dap_integrated_fit,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.5 Emission lines of the integrated spectrum: PEK and BEST

    * **PEK**: the clusters are fitted again with SciPy. The width of each line is the quadratic sum of the instrumental
      resolution at its wavelength and the intrinsic dispersion, which is common to the cluster.
    * **BEST**: for each line, the method (NP, PM or PEK) with the best $\chi^2$ in the same pixels. The lines of
      one blended group take always the same method.

    If the scan found a second component in the integrated spectrum, both components are fitted here.
    """)


@app.cell
def _(dap_integrated_fit, mo, run_stage, stages):
    dap_integrated_lines = run_stage('integrated_lines', dap_integrated_fit)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['integrated_lines'][1] + "\n```")})
    return (dap_integrated_lines,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 4.** The integrated spectrum and its model. Top: the whole range. The model of the stars is only a small part of the flux in this nebula.
    Bottom: some of the emission lines, with the residual.
    """)


@app.cell
def _(dap_integrated_lines, nb, np, plt):
    def _cell(hdu_m_sps, wl__w):
        planes = hdu_m_sps[0].data
        fig = plt.figure(figsize=(20, 12))
        grid = fig.add_gridspec(2, 4)
        ax = fig.add_subplot(grid[0, :])
        ax.plot(wl__w, planes[0], color='black', lw=1, label='Integrated spectrum')
        ax.plot(wl__w, planes[1], color=nb.CORAL, lw=3, label='Stellar model')
        ax.plot(wl__w, planes[0] - planes[2], color=nb.GREEN, lw=1, label='Residual')
        top = np.nanpercentile(planes[0], 97)
        ax.set(xlim=(3600, 9800), ylim=(-0.25 * top, 1.6 * top), xlabel=r'Wavelength ($\AA$)', ylabel='Flux')
        ax.legend(ncol=3)
        bottom = [fig.add_subplot(grid[1, i]) for i in range(4)]
        nb.windows(bottom, wl__w, {'data': (planes[0], 'black'), 'model': (planes[2], nb.CORAL), 'residual': (planes[0] - planes[2], nb.GREEN)},
                   [(3715, 3742), (4845, 4878), (6535, 6600), (6705, 6745)], ['[OII]', r'H$\beta$', r'H$\alpha$ + [NII]', '[SII]'])
        bottom[0].legend()
        plt.show()

    _cell(*(dap_integrated_lines[name] for name in ['hdu_m_sps', 'wl__w']))
    plt.gcf()


@app.cell
def _(dap_integrated_lines, np):
    def _cell(tab_m_PEK, tab_m_PM, tab_m_best, tab_m_fe):
        print('Line                 NP          PM         PEK        BEST   method')
        for name in ('Hbeta_4861.36', '[OIII]_5006.84', 'Halpha_6562.85', '[NII]_6583.45', '[SII]_6716.44'):
            row = [float(table[f'flux_{name}{suffix}'][0]) if f'flux_{name}{suffix}' in table.colnames else np.nan
                   for table, suffix in ((tab_m_fe, ''), (tab_m_PM, '_pm'), (tab_m_PEK, '_pek'), (tab_m_best, '_best'))]
            print(f'{name:15s}', *(f'{value:11.1f}' for value in row), '  ', tab_m_best[f'best_method_{name}_best'][0])

    _cell(*(dap_integrated_lines[name] for name in ['tab_m_PEK', 'tab_m_PM', 'tab_m_best', 'tab_m_fe']))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.6 Products of the integrated spectrum

    The tables of the integrated spectrum are written in `m_LABEL.dap.fits.gz`, and its spectra in `m_LABEL.model.fits.gz`.
    With `only-integrated: true` the script finishes here.

    This stage also defines the function that adds the Gaia stars of the field to the products. They are only a warning for the users: they do not change the fits.
    """)


@app.cell
def _(dap_integrated_lines, mo, run_stage, stages):
    dap_integrated_products = run_stage('integrated_products', dap_integrated_lines)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['integrated_products'][1] + "\n```")})
    return (dap_integrated_products,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Individual spectra

    ### 4.1 Cleaning of Milky Way stars

    With `gaia_star_cleaning: true` the light of the Galactic stars is subtracted before the fits. It is used only for the
    Magellanic Clouds and the Magellanic Bridge. The galaxies of the Local Volume have their own program, `lvm-dap-clean-st-mw`,
    run after a first pass of the DAP. For the Rosette this stage does nothing.
    """)


@app.cell
def _(dap_integrated_products, mo, run_stage, stages):
    dap_star_cleaning = run_stage('star_cleaning', dap_integrated_products)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['star_cleaning'][1] + "\n```")})
    return (dap_star_cleaning,)


@app.cell
def _(dap_star_cleaning, np):
    def _cell(cleaned):
        print('Spectra cleaned:', 0 if cleaned is None else int(np.sum(cleaned)))

    _cell(*(dap_star_cleaning[name] for name in ['cleaned']))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 Stellar fit of the bright spectra and interpolation

    Most of the LVM spectra have a faint continuum. **The stellar population is fitted only in the spectra with S/N > `SN_CUT`
    (5)** in the range of `w-range-nl` (3750-4200 Å). For each one:

    1. FIT3D gives a first estimate of $v_\star$, $\sigma_\star$ and $A_V$.
    2. A direct fit that starts at these values (`stellar_kinematics_method: fourier`) measures $v_\star$ and $\sigma_\star$ with
       the templates of `rsp-nl-file` convolved with a Gaussian velocity distribution.
    3. The coefficients of the templates are obtained with both values fixed.

    The parameters and coefficients are then interpolated in the sky, and assigned to the spectra without a fit. Therefore, the stellar parameters
    of those spectra are not measurements. The LVM resolution ($\sigma \sim 60$ km/s at 4000 Å) does not allow to
    measure the small dispersions of the Galactic stars.

    In this example all the apertures are brighter than the limit, because each one is the sum of many fibers. Then, nothing is interpolated.
    """)


@app.cell
def _(dap_star_cleaning, mo, run_stage, stages):
    dap_bright = run_stage('bright', dap_star_cleaning)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['bright'][1] + "\n```")})
    return (dap_bright,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 5.** Left: S/N of the continuum, with a black dot in the spectra that were fitted. Center and right: stellar velocity
    and dust attenuation adopted for each spectrum.
    """)


@app.cell
def _(dap_bright, nb, np, plt):
    def _cell(flux_c, flux_e, len_mask_st, mask_st, tab_PT, tab_rsp_interp):
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        nb.field_map(axes[0], tab_PT, flux_c / flux_e, label='Continuum S/N (3750-4200 $\\AA$)')
        shift = [(np.asarray(tab_PT[c], float) - np.nanmean(np.asarray(tab_PT[c], float))) * 60 for c in ('ra', 'dec')]
        axes[0].plot((shift[0] * np.cos(np.radians(np.nanmean(tab_PT['dec']))))[mask_st], shift[1][mask_st], 'o', color='black', ms=8)
        velocity = np.asarray(tab_rsp_interp['z'], float) * nb.C_KMS
        half = np.nanpercentile(abs(velocity - np.nanmedian(velocity)), 95)
        nb.field_map(axes[1], tab_PT, velocity, label=r'$v_\star$ (km/s)', cmap=nb.DIV, vmin=np.nanmedian(velocity) - half, vmax=np.nanmedian(velocity) + half)
        nb.field_map(axes[2], tab_PT, tab_rsp_interp['Av'], label=r'$A_{V,\star}$ (mag)')
        plt.show()
        print(f'{int(len_mask_st)} of {len(tab_PT)} spectra have a stellar fit')

    _cell(*(dap_bright[name] for name in ['flux_c', 'flux_e', 'len_mask_st', 'mask_st', 'tab_PT', 'tab_rsp_interp']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Velocity seeds of the gas

    Before the fits, the velocity of the gas in each spectrum is estimated from the peaks between [N II] 6548 and [S II] 6731. H$\alpha$ is the
    reference line. Each velocity is compared with those of the closest neighbors (`gas_map_spatial_neighbors`), and the
    discrepant ones are replaced by the velocity of the neighbors. The result is a map of seeds, and a window around them
    (`gas_map_spatial_fit_fraction` $\times$ `velocity_tolerance`) in which the fits are done.
    """)


@app.cell
def _(dap_bright, mo, run_stage, stages):
    dap_gas_seeds = run_stage('gas_seeds', dap_bright)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['gas_seeds'][1] + "\n```")})
    return (dap_gas_seeds,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 6.** Left: velocity measured in the peaks. Center: seeds after comparing with the neighbors. Right: S/N of the
    H$\alpha$ peak.
    """)


@app.cell
def _(dap_gas_seeds, nb, np, plt):
    def _cell(gas_map, tab_PT):
        seeds_kms = gas_map['z_gas_interpolated'] * nb.C_KMS
        middle, half = np.nanmedian(seeds_kms), max(3, np.nanpercentile(abs(seeds_kms - np.nanmedian(seeds_kms)), 95))
        limits = {'cmap': nb.DIV, 'vmin': middle - half, 'vmax': middle + half}
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        nb.field_map(axes[0], tab_PT, gas_map['z_gas_measured'] * nb.C_KMS, label='Peak velocity (km/s)', **limits)
        nb.field_map(axes[1], tab_PT, seeds_kms, label='Seed velocity (km/s)', **limits)
        nb.field_map(axes[2], tab_PT, gas_map['sn_gas'], label=r'S/N of the H$\alpha$ peak', log=False)
        plt.show()

    _cell(*(dap_gas_seeds[name] for name in ['gas_map', 'tab_PT']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Continuum, NP and PM of all the spectra

    Now all the spectra are fitted, with the stellar parameters of 4.2 and the velocity seeds of 4.3. For each spectrum:

    1. The stellar model is scaled to the continuum. If the median continuum is negative, only the smooth trend of the model is subtracted, because
       a negative stellar spectrum would create false emission lines.
    2. The remaining smooth residual is subtracted.
    3. The strong lines are fitted with Gaussians (PM), and all the lines are measured with the NP analysis.
    """)


@app.cell
def _(dap_gas_seeds, mo, run_stage, stages):
    dap_full_fit = run_stage('full_fit', dap_gas_seeds)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['full_fit'][1] + "\n```")})
    return (dap_full_fit,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 7.** The spectrum with the brightest H$\alpha$ (top) and one with a faint H$\alpha$ (bottom): data, stellar model, and gas spectrum used to
    measure the lines. The first planes of `output_model` are the data (0), the stellar model (1) and the joint model (2).
    """)


@app.cell
def _(dap_full_fit, nb, np, plt):
    def _cell(output_model, tab_PT, tab_fe, wl__w):
        order = np.argsort(np.ma.filled(tab_fe['flux_Halpha_6562.85'], np.nan))
        fig, axes = plt.subplots(2, 1, figsize=(20, 12), sharex=True)
        for ax, row, text in zip(axes, (order[np.isfinite(np.ma.filled(tab_fe['flux_Halpha_6562.85'], np.nan)[order])][-1], order[1]), ('Brightest in H$\\alpha$', 'Faint in H$\\alpha$')):
            data, stars = output_model[0, row], output_model[1, row]
            ax.plot(wl__w, data, color='black', lw=1, label='Data')
            ax.plot(wl__w, stars, color=nb.CORAL, lw=3, label='Stellar model')
            ax.plot(wl__w, data - stars, color=nb.BLUE, lw=1, alpha=0.8, label='Data - stars')
            top = np.nanpercentile(data, 98)
            ax.set(ylim=(-0.4 * top, 1.6 * top), xlim=(3600, 9800), ylabel='Flux', title=f"{text}: {tab_PT['id'][row]}")
        axes[0].legend(ncol=3)
        axes[1].set_xlabel(r'Wavelength ($\AA$)')
        plt.show()

    _cell(*(dap_full_fit[name] for name in ['output_model', 'tab_PT', 'tab_fe', 'wl__w']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Emission lines

    ### 5.1 Map of the gas kinematics

    The velocity and dispersion of the strongest line (H$\alpha$) in the spectra with S/N > `SN_CUT` are interpolated in the sky. The
    result is the first guess for the PEK fits of all the spectra. It is not a product.
    """)


@app.cell
def _(dap_full_fit, mo, run_stage, stages):
    dap_gas_kinematics = run_stage('gas_kinematics', dap_full_fit)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['gas_kinematics'][1] + "\n```")})
    return (dap_gas_kinematics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2 PEK analysis

    The clusters of lines are fitted again in the gas spectra, with bounds for the velocity (the window of the seeds) and the
    dispersion. If the fit of the H$\alpha$ cluster ends at the limit of the window it is repeated from the seed
    (`pek_halpha_restart`).
    """)


@app.cell
def _(dap_gas_kinematics, mo, run_stage, stages):
    dap_pek = run_stage('pek', dap_gas_kinematics)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['pek'][1] + "\n```")})
    return (dap_pek,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 8.** H$\alpha$ flux with the three methods, relative to the NP one. They should agree for the bright lines. The
    differences show the size of the systematic errors.
    """)


@app.cell
def _(dap_pek, nb, np, plt):
    def _cell(tab_PEK, tab_PM, tab_fe):
        flux_np = np.ma.filled(tab_fe['flux_Halpha_6562.85'], np.nan)
        fig, axes = plt.subplots(1, 2, figsize=(20, 7))
        for column, table, text, colour in (('flux_Halpha_6562.85_pm', tab_PM, 'PM', nb.CORAL), ('flux_Halpha_6562.85_pek', tab_PEK, 'PEK', nb.BLUE)):
            axes[0].plot(flux_np, np.ma.filled(table[column], np.nan) / flux_np, 'o', ms=10, color=colour, label=f'{text} / NP')
            axes[1].plot(np.ma.filled(tab_fe['vel_Halpha_6562.85'], np.nan), np.ma.filled(table[column.replace('flux', 'vel')], np.nan)
                         - np.ma.filled(tab_fe['vel_Halpha_6562.85'], np.nan), 'o', ms=10, color=colour, label=f'{text} - NP')
        axes[0].set(xscale='log', ylim=(0.8, 1.2), xlabel=r'NP H$\alpha$ flux ($10^{-16}$ erg s$^{-1}$ cm$^{-2}$)', ylabel='Flux ratio')
        axes[1].set(ylim=(-15, 15), xlabel='NP velocity (km/s)', ylabel='Velocity difference (km/s)')
        for ax, zero in zip(axes, (1, 0)):
            ax.axhline(zero, color=nb.GREY)
            ax.legend()
        plt.show()

    _cell(*(dap_pek[name] for name in ['tab_PEK', 'tab_PM', 'tab_fe']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.3 BEST selection and two components

    First, the BEST method is selected for each line and spectrum. Then, for the spectra with more than one velocity candidate in the
    scan:

    1. The primary component is that closest to the prior and the seed.
    2. The lines of the primary are fitted and subtracted, and the second component is fitted in the residual.
    3. The second component is accepted only if it improves the model significantly. In that case `second = 1` in the `PT` extension, and its lines are
       in the extensions with the suffix `_C02`.

    As a control, the same scan is applied to the spectra with the opposite sign, where there are no emission lines. The number of
    spectra with a second candidate is stored in `INFO` (`secondary_negative_count`). These are candidates **before** the criteria of point 3,
    so they should not be compared with the number of accepted components. The binned spectra have a very high S/N, and then any
    small residual of the stellar model is a candidate.
    """)


@app.cell
def _(dap_pek, mo, run_stage, stages):
    dap_components = run_stage('components', dap_pek)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['components'][1] + "\n```")})
    return (dap_components,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 9.** Left: BEST H$\alpha$ flux of the first component. Center: its velocity. Right: the spectra with an accepted second
    component, with the velocity difference between both.
    """)


@app.cell
def _(dap_components, nb, np, plt):
    def _cell(args, second_tables, tab_PT, tab_best):
        velocity_1 = np.ma.filled(tab_best['vel_Halpha_6562.85_best'], np.nan)
        difference = np.full(len(tab_PT), np.nan)
        if second_tables.get('BEST') is not None and 'vel_Halpha_6562.85_best' in second_tables['BEST'].colnames:
            rows = np.asarray(second_tables['BEST']['id_fib'], int)
            difference[rows] = np.ma.filled(second_tables['BEST']['vel_Halpha_6562.85_best'], np.nan) - velocity_1[rows]
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        nb.field_map(axes[0], tab_PT, tab_best['flux_Halpha_6562.85_best'], label=r'log H$\alpha$ flux', log=True)
        middle, half = np.nanmedian(velocity_1), np.nanpercentile(abs(velocity_1 - np.nanmedian(velocity_1)), 95)
        nb.field_map(axes[1], tab_PT, velocity_1, label=r'H$\alpha$ velocity (km/s)', cmap=nb.DIV, vmin=middle - half, vmax=middle + half)
        limit = np.nanmax(abs(difference)) if np.isfinite(difference).any() else 1
        nb.field_map(axes[2], tab_PT, difference, label='Second - first (km/s)', cmap=nb.DIV, vmin=-limit, vmax=limit)
        plt.show()
        print(f"{int(np.sum(np.asarray(tab_PT['second']) == 1))} spectra with a second component; "
              f'{args.secondary_negative_count} candidates, before the selection, in the control with the opposite sign')

    _cell(*(dap_components[name] for name in ['args', 'second_tables', 'tab_PT', 'tab_best']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.4 Forced fit of the second component

    In the spectra without a detected second component, its flux is measured at the velocity and dispersion interpolated from the neighbors that
    have it (`multicomp_forced`). The result is a flux or an upper limit in the extension `FORCED_SEC`. The column `forced_status` of `PT`
    indicates the kind of measurement. With `multicomp_refine: true` both components would also be fitted together, but this is not in the standard configuration.
    """)


@app.cell
def _(dap_components, mo, run_stage, stages):
    dap_forced = run_stage('forced', dap_components)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['forced'][1] + "\n```")})
    return (dap_forced,)


@app.cell
def _(dap_forced, np):
    def _cell(tab_PT):
        from collections import Counter

        print('forced_status:', dict(Counter(np.asarray(tab_PT['forced_status']).tolist())) if 'forced_status' in tab_PT.colnames else 'not needed')
        return Counter

    Counter = _cell(*(dap_forced[name] for name in ['tab_PT']))
    return (Counter,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Products

    ### 6.1 Final tables and averages

    When the lines of a blended group have fluxes of opposite sign that cancel each other, the group is replaced by the flux in an
    aperture. The masked pixels are filled with the profile of the line. If less than 10% of it is visible, the value is NaN. The columns `degen` contain a flag for these
    cases. Then, the tables are divided in the B, R and I arms, and in chunks of up to 999 columns (the limit of a FITS table), and the averages of the
    field are calculated.
    """)


@app.cell
def _(dap_forced, mo, run_stage, stages):
    dap_final_tables = run_stage('final_tables', dap_forced)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['final_tables'][1] + "\n```")})
    return (dap_final_tables,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 10.** Methods selected by BEST. Left: number of measurements of each method, for the lines of the whole catalog.
    Right: the [N II]/H$\alpha$ and [O III]/H$\beta$ ratios of the spectra, not corrected by dust.

    **The highest [O III]/H$\beta$ ratios should be inspected.** Below the figure we print the H$\beta$ fluxes of the aperture with the highest one, and the
    number of masked pixels in the center of the line. When they are masked, the methods extrapolate the flux from the wings, and their
    differences are a better estimate of the uncertainty than the formal errors. `degen` is 3 or 4 when the mask affects a degenerate blend.
    """)


@app.cell
def _(Counter, dap_final_tables, nb, np, plt):
    def _cell(bad_pixels, tab_PEK, tab_PM, tab_PT, tab_best, tab_fe, wl__w, z_gas):
        def best_flux(name):
            """Return the BEST flux of one line, or NaN where its S/N is lower than 3."""
            flux, error = (np.ma.filled(tab_best[f'{kind}_{name}_best'], np.nan) for kind in ('flux', 'e_flux'))
            return np.where(flux > 3 * error, flux, np.nan)


        methods = Counter(np.concatenate([np.asarray(tab_best[c]).astype(str) for c in tab_best.colnames if c.startswith('best_method_')]))
        fig, axes = plt.subplots(1, 2, figsize=(20, 7))
        axes[0].bar(['NP', 'PM', 'PEK'], [methods[m] for m in ('NP', 'PM', 'PEK')], color=[nb.GOLD, nb.CORAL, nb.BLUE])
        axes[0].set_ylabel('Number of measurements')
        points = axes[1].scatter(np.log10(best_flux('[NII]_6583.45') / best_flux('Halpha_6562.85')), np.log10(best_flux('[OIII]_5006.84') / best_flux('Hbeta_4861.36')),
                                 c=np.log10(best_flux('Halpha_6562.85')), s=150, cmap=nb.SEQ)
        fig.colorbar(points, ax=axes[1], label=r'log H$\alpha$ flux')
        axes[1].set(xlabel=r'log [NII]/H$\alpha$', ylabel=r'log [OIII]/H$\beta$')
        plt.show()
        odd = int(np.nanargmax(best_flux('[OIII]_5006.84') / best_flux('Hbeta_4861.36')))
        core = abs(wl__w - 4861.36 * (1 + z_gas)) < 1.5
        print(f"Aperture {tab_PT['id'][odd]}: {np.count_nonzero(bad_pixels[odd, core])} of {np.count_nonzero(core)} pixels masked in the center of Hbeta")
        print(f"  Hbeta flux: NP {tab_fe['flux_Hbeta_4861.36'][odd]:.0f}, PM {tab_PM['flux_Hbeta_4861.36_pm'][odd]:.0f}, "
              f"PEK {tab_PEK['flux_Hbeta_4861.36_pek'][odd]:.0f}, BEST {tab_best['flux_Hbeta_4861.36_best'][odd]:.0f}, degen {tab_best['degen_Hbeta_4861.36_best'][odd]}")

    _cell(*(dap_final_tables[name] for name in ['bad_pixels', 'tab_PEK', 'tab_PM', 'tab_PT', 'tab_best', 'tab_fe', 'wl__w', 'z_gas']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.2 DAP file

    `LABEL.dap.fits.gz` contains one table for each analysis: `PT` (positions and flags), `RSP` and `COEFFS` (stars), `NP_`, `PEK_`
    and `BEST_ELINES_[BRI]_1_C01` (lines; `_C02` for the second component), `INFO` (configuration) and the Gaia tables. The PM tables are only in the `full` profile. The
    notebook `datamodel_DAP` lists all of them.
    """)


@app.cell
def _(dap_final_tables, mo, run_stage, stages):
    dap_write_dap = run_stage('write_dap', dap_final_tables)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['write_dap'][1] + "\n```")})
    return (dap_write_dap,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.3 MODEL file

    `LABEL.model.fits.gz` contains, for each spectrum, the data (`org_spec`), the stellar model (`model_spec`) and the model of the emission lines of
    each component (`gas_model_best_C01`, `gas_model_best_C02`), with the error and the mask. The fluxes are in the units of the input frame.
    """)


@app.cell
def _(dap_write_dap, mo, run_stage, stages):
    dap_write_model = run_stage('write_model', dap_write_dap)
    mo.accordion({"Code of this stage": mo.md("```python\n" + stages['write_model'][1] + "\n```")})
    return (dap_write_model,)


@app.cell
def _(run_directory):
    def _cell():
        for path in sorted(run_directory.glob('*.fits.gz')):
            print(f'{path.stat().st_size / 1e6:8.2f} MB  {path.name}')

    _cell()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.4 Final model

    **Figure 11.** Data and final model of one spectrum, read from the MODEL file, in four windows. The final model is the sum of the stars and of the
    emission lines of the components. The residual is the data minus the model.
    """)


@app.cell
def _(dap_write_model, label, nb, np, plt, run_directory):
    def _cell(tab_best):
        wave, model = nb.read_model(run_directory / f'{label}.model.fits.gz')
        row = int(np.nanargmax(np.ma.filled(tab_best['flux_Halpha_6562.85_best'], np.nan)))
        total = model['model_spec'][row] + sum(np.nan_to_num(model[plane][row]) for plane in ('gas_model_best_C01', 'gas_model_best_C02') if plane in model)
        fig, axes = plt.subplots(1, 4, figsize=(24, 6))
        nb.windows(axes, wave, {'data': (model['org_spec'][row], 'black'), 'model': (total, nb.CORAL),
                                'residual': (model['org_spec'][row] - total, nb.GREEN)},
                   [(3715, 3742), (4940, 5025), (6535, 6600), (6705, 6745)], ['[OII]', '[OIII]', r'H$\alpha$ + [NII]', '[SII]'])
        axes[0].legend()
        axes[0].set_ylabel(r'Flux ($10^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$)')
        plt.show()

    _cell(*(dap_write_model[name] for name in ['tab_best']))
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.5 Comparison with the command

    The product stored in `_examples/rosette/products` was created with `lvm-dap-conf`, with the same configuration and random seed. The
    next cell compares all the numerical columns of all the tables. The differences should be zero, or at the level of the numerical precision in
    other computers.
    """)


@app.cell
def _(label, nb, np, run_directory):
    def _cell():
        from astropy.io import fits


        def compare_products(first, second):
            """Compare the numerical columns of two DAP files.

            Parameters
            ----------
            first, second : Path
                The files.

            Returns
            -------
            tuple of int
                Columns compared, columns with any difference larger than one part in a million, and missing columns.
            """
            compared = different = missing = 0
            with fits.open(first) as one, fits.open(second) as two:
                for hdu in one:
                    if hdu.name in ('INFO', 'PRIMARY') or not hasattr(hdu, 'columns'):
                        continue
                    for column in hdu.columns.names:
                        if hdu.name not in two or column not in two[hdu.name].columns.names:
                            missing += 1
                            continue
                        a, b = hdu.data[column], two[hdu.name].data[column]
                        if a.dtype.kind in 'fiub' and a.shape == b.shape:
                            compared += 1
                            different += not np.allclose(a.astype(float), b.astype(float), rtol=1e-6, atol=0, equal_nan=True)
            return compared, different, missing


        reference = nb.PRODUCTS / 'rosette-bin.dap.fits.gz'
        print('Columns compared: %d, different: %d, missing: %d' % compare_products(run_directory / f'{label}.dap.fits.gz', reference))

    _cell()


if __name__ == "__main__":
    app.run()
