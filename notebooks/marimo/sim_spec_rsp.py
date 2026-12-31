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
    # Simulations with RSP templates

    This notebook creates simulated spectra with known parameters, analyzes them with the LVM Data Analysis Pipeline
    (LVM-DAP), version 2.1.6, and compares the input with the output. It replaces the notebook of version 1, which prepared the
    simulations of the script `lvm-dap-sim`. This script does not work with the frames and the products of the current
    version (Section 8), so here the simulation is written in the notebook.

    The method follows the simulations of Sánchez et al. (2025), with the current DESI templates. Each simulated spectrum is

    $$F(\lambda) = \left[\sum_i w_i\,T_i(\lambda)\;10^{-0.4\,A_V\,k(\lambda)}\right] * G(v_\star,\sigma_\star)
    + \sum_j \frac{F_j}{\sqrt{2\pi}\,\sigma_j}\exp\left(-\frac{[\lambda-\lambda_j(1+v/c)]^2}{2\,\sigma_j^2}\right)
    + \epsilon(\lambda)$$

    with $T_i$ the RSP templates, $k(\lambda)$ the extinction curve of Cardelli et al. (1989) with $R_V$ = 3.1, and
    $\sigma_j^2 = \sigma_{LSF}^2 + (\lambda_j\,\sigma_{gas}/c)^2$. The noise $\epsilon$ is Gaussian, with the errors of the real
    frame.

    **Example.** The errors, the resolution, the masks and the positions are those of the Rosette nebula, exposure 30873, from
    the [SDSS Data Release 20](https://www.sdss.org/dr20/), binned in 49 apertures. The fluxes of the emission lines
    are those measured in the same spectra.

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1, with its simulations](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027).
    * Sánchez 2026: [stellar templates based on DESI, version 57](https://doi.org/10.5281/zenodo.25768488).
    * Koposov et al. 2025: [the DESI DR1 stellar catalog](https://arxiv.org/abs/2505.14787).
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Cardelli et al. 1989: [extinction curve](https://doi.org/10.1086/167900).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules and options

    * `N_FIT`: number of spectra to be fitted, the first ones of the frame. The 49 apertures take about four minutes with
      eight processes.
    * `N_STARS`: number of templates in each spectrum, selected at random.
    * `SEED`: seed of the random numbers. The same seed gives the same simulation.

    To run the DAP again with other values, use another `label`. If the product exists, it is not repeated.
    """)


@app.cell
def _(mo):
    def _cell():
        import os
        import sys
        from pathlib import Path

        for _name in ('OMP', 'OPENBLAS', 'MKL'):
            os.environ[f'{_name}_NUM_THREADS'] = '1'

        import matplotlib.pyplot as plt
        import numpy as np
        from astropy.io import fits
        from astropy.table import Table
        from scipy.ndimage import gaussian_filter1d

        _file = Path(globals().get('__file__', 'notebook')).resolve()
        sys.path[:0] = [str(_file.parent), str(_file.parents[1])]    # directory of nbtools.py, from Jupyter or from marimo
        __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
        import nbtools as nb
        import lvmdap.dap_tools
        from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust

        nb.set_style()
        N_FIT, N_STARS, SEED = 25, 10, 30873
        label = f'simulation-{N_FIT}-{N_STARS}'
        folder = nb.OUTPUT / 'simulation'
        folder.mkdir(parents=True, exist_ok=True)
        return N_FIT, N_STARS, SEED, Table, fits, folder, gaussian_filter1d, label, nb, np, os, plt, spec_apply_dust

    N_FIT, N_STARS, SEED, Table, fits, folder, gaussian_filter1d, label, nb, np, os, plt, spec_apply_dust = _cell()
    return (
        N_FIT,
        N_STARS,
        SEED,
        Table,
        fits,
        folder,
        gaussian_filter1d,
        label,
        nb,
        np,
        os,
        plt,
        spec_apply_dust,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Reference frame

    From the binned frame we use:

    | Extension | Use |
    |---|---|
    | `IVAR` | error of each pixel, $\epsilon = 1/\sqrt{IVAR}$ |
    | `MASK` | the masked pixels do not change |
    | `LSF` | instrumental resolution (**FWHM** in Å; it is divided by 2.355 to obtain $\sigma_{LSF}$) |
    | `WAVE`, `SLITMAP` | wavelength and position of each spectrum |

    `FLUX` is replaced by the simulated spectra. We work in units of 10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$, as the DAP.
    """)


@app.cell
def _(fits, nb, np):
    def _cell():
        def read_reference(path):
            """Read the arrays of a frame needed for the simulation.

            Returns
            -------
            dict
                ``wave`` (Angstrom), ``error`` (1e-16 erg/s/cm2/A, NaN in the bad pixels) and ``lsf`` (sigma in Angstrom).
            """
            with fits.open(path) as hdus:
                ivar = np.asarray(hdus['IVAR'].data, float)
                good = (ivar > 0) & (hdus['MASK'].data == 0)
                lsf = np.asarray(hdus['LSF'].data, float) / 2.3548
                return {'wave': np.asarray(hdus['WAVE'].data, float), 'lsf': np.where(lsf > 0, lsf, np.nan),
                        'error': 1e16 / np.sqrt(np.where(good, ivar, np.nan))}


        reference = read_reference(nb.FRAME)
        wave, n_spectra = reference['wave'], len(reference['error'])
        print(f"{n_spectra} spectra, {wave[0]:.0f}-{wave[-1]:.0f} A; median error {np.nanmedian(reference['error']):.0f}")
        return reference, wave

    reference, wave = _cell()
    return reference, wave


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Stellar continuum

    For each spectrum we take `N_STARS` templates of `_rsp/rsp-36.fits` with random coefficients, normalized to one. The
    other parameters are also random:

    | Parameter | Distribution |
    |---|---|
    | $A_V$ (mag) | normal, 0.5 ± 0.35, between 0 and 1.5 |
    | $v_\star$ (km s$^{-1}$) | normal, 0 ± 30 |
    | $\sigma_\star$ (km s$^{-1}$) | uniform, 3 to 28 (the survey configuration fits from 0.1 to 30) |
    | S/N per pixel at 5450-5550 Å | uniform in logarithm, 10 to 100 |

    The velocity and its dispersion are applied in a logarithmic scale of wavelength, with steps of 5 km s$^{-1}$. We use the
    same library for the simulation and for the fit. Therefore, the results are the best possible ones: in real spectra
    there is also the difference between the templates and the stars.

    The simulated averages are calculated as in the DAP, e.g. $\langle log\,T_{eff}\rangle = \sum_i w_i\,log\,T_{eff,i}$.
    """)


@app.cell
def _(
    N_STARS,
    SEED,
    Table,
    fits,
    gaussian_filter1d,
    nb,
    np,
    reference,
    spec_apply_dust,
):
    def _cell():
        def simulate_stars(reference, n_stars, seed):
            """Simulate the stellar continuum.

            Parameters
            ----------
            reference : dict
                Output of ``read_reference``.
            n_stars : int
                Templates in each spectrum.
            seed : int
                Seed of the random numbers.

            Returns
            -------
            tuple
                Spectra (spectrum, wavelength) and table with the parameters: ``sn``, ``Av``, ``vel`` and ``sigma`` (km/s),
                ``logT``, ``Log_g``, ``Fe`` and ``alpha``.
            """
            random, wave = np.random.default_rng(seed), reference['wave']
            size = len(reference['error'])
            with fits.open(nb.RSP) as hdus:
                header, templates = hdus[0].header, np.nan_to_num(np.asarray(hdus[0].data, float))
                parameters = Table(hdus['PARAMETERS'].data)
            template_wave = header['CRVAL1'] + header['CDELT1'] * np.arange(templates.shape[1])
            truth = Table({'sn': 10 ** random.uniform(1, 2, size), 'Av': np.clip(random.normal(0.5, 0.35, size), 0, 1.5),
                           'vel': random.normal(0, 30, size), 'sigma': random.uniform(3, 28, size)})
            coefficients = np.zeros((size, len(templates)))
            for row in coefficients:
                row[random.choice(len(templates), n_stars, replace=False)] = random.random(n_stars)
            coefficients /= coefficients.sum(axis=1, keepdims=True)
            for name, column in (('logT', 'TEFF'), ('Log_g', 'LOGG'), ('Fe', 'MET'), ('alpha', 'ALPHAM')):
                truth[name] = coefficients @ np.asarray(parameters[column], float)

            step = 5 / nb.C_KMS                                       # logarithmic scale, 5 km/s
            log_wave = template_wave[0] * np.exp(step * np.arange(int(np.log(template_wave[-1] / template_wave[0]) / step)))
            window = (wave > 5450) & (wave < 5550)
            spectra = np.empty((size, len(wave)))
            for i, row in enumerate(truth):
                spectrum = np.interp(log_wave, template_wave, coefficients[i] @ templates)
                spectrum = spec_apply_dust(log_wave, spectrum, row['Av'], R_V=3.1, extlaw='CCM')
                spectrum = np.interp(wave, log_wave * (1 + row['vel'] / nb.C_KMS), gaussian_filter1d(spectrum, row['sigma'] / 5))
                level = row['sn'] * np.nanmedian(reference['error'][i, window])
                spectra[i] = spectrum / np.median(spectrum[window]) * level
            return spectra, truth


        stars, star_truth = simulate_stars(reference, N_STARS, SEED)
        print(star_truth[:5])
        return star_truth, stars

    star_truth, stars = _cell()
    return star_truth, stars


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Emission lines

    The fluxes are the BEST measurements of the same spectra (columns `flux_*_best_C01` of the example product). When a line
    has S/N < 5 in one spectrum we use its median ratio to Hα in the field. The lines with a median S/N below 1.5 are not
    included. He II 6560 is always excluded, because it cannot be separated from Hα.

    All the lines of one spectrum have the same velocity, that measured for Hα plus a gradient of ±20 km s$^{-1}$ in the
    direction of the declination, to have a larger range of values, and the same intrinsic dispersion, uniform
    between 5 and 40 km s$^{-1}$. The function `nb.gaussian_line` returns the Gaussian profile, with $\sigma_{LSF}$ at the
    wavelength of the line.
    """)


@app.cell
def _(SEED, nb, np, reference):
    def _cell():
        def simulate_lines(reference, dap_file, seed):
            """Simulate the emission lines with the fluxes measured by the DAP.

            Returns
            -------
            tuple
                Spectra (spectrum, wavelength), dictionary ``{line: input flux}``, input velocity and intrinsic dispersion (km/s).
            """
            random, wave = np.random.default_rng(seed + 1), reference['wave']
            table = nb.read_table(dap_file)
            lines = [name[5:-9] for name in table.colnames if name.startswith('flux_') and name.endswith('_best_C01')]
            halpha = nb.values(table, 'flux_Halpha_6562.85_best_C01')
            velocity = nb.values(table, 'vel_Halpha_6562.85_best_C01')
            offset = np.asarray(table['dec'], float) - np.mean(table['dec'])
            velocity = velocity + 20 * offset / np.abs(offset).max()
            dispersion = random.uniform(5, 40, len(table))
            spectra, fluxes = np.zeros((len(table), len(wave))), {}
            for line in lines:
                flux, error = (nb.values(table, f'{prefix}flux_{line}_best_C01') for prefix in ('', 'e_'))
                valid = np.isfinite(flux) & (error > 0)
                if line == 'HeII_6560.10' or not valid.any() or np.median((flux / error)[valid]) < 1.5:
                    continue
                ratio = max(np.nanmedian(flux / halpha), 0)
                fluxes[line] = np.where(flux > 5 * error, flux, ratio * halpha)
                rest = float(line.rsplit('_', 1)[1])
                for i, value in enumerate(fluxes[line]):
                    near = np.abs(wave - rest * (1 + velocity[i] / nb.C_KMS)) < 15
                    instrumental = np.nanmedian(reference['lsf'][i, near])
                    sigma = np.hypot(instrumental, rest * dispersion[i] / nb.C_KMS)
                    if value > 0 and np.isfinite(sigma):
                        spectra[i, near] += nb.gaussian_line(wave[near], value, velocity[i], sigma, rest)
            return spectra, fluxes, velocity, dispersion


        gas, line_truth, gas_velocity, gas_sigma = simulate_lines(reference, nb.PRODUCTS / 'rosette-bin.dap.fits.gz', SEED)
        print(f'{len(line_truth)} emission lines')
        return gas, gas_sigma, gas_velocity, line_truth

    gas, gas_sigma, gas_velocity, line_truth = _cell()
    return gas, gas_sigma, gas_velocity, line_truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Simulated frame

    `write_frame` adds the noise and writes the spectra in a copy of the frame, with the same extensions as an `lvmSFrame` of
    the DRP. The units are changed to those of the frame (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$) with the factor 10$^{-16}$. The bad
    pixels have a flux of zero, and they are already in the mask. The keyword `SIMUL` identifies the file as a simulation.

    The figure shows the first simulated spectrum and its components.
    """)


@app.cell
def _(
    N_FIT,
    SEED,
    fits,
    folder,
    gas,
    nb,
    np,
    plt,
    reference,
    star_truth,
    stars,
    wave,
):
    def _cell():
        def write_frame(reference_file, reference, spectra, path, seed):
            """Add the noise to the spectra and write them in the format of an lvmSFrame.

            Returns
            -------
            ndarray
                Spectra with noise, in units of 1e-16 erg/s/cm2/A.
            """
            error = reference['error']
            noise = np.random.default_rng(seed + 2).normal(size=error.shape) * error
            flux = np.where(np.isfinite(error), spectra + noise, 0.0)
            with fits.open(reference_file) as hdus:
                hdus['FLUX'].data = (flux * 1e-16).astype('float32')
                hdus[0].header['SIMUL'] = (True, 'simulated spectra: RSP templates and Gaussian lines')
                hdus.writeto(path, overwrite=True)
            return flux


        def plot_simulation(row):
            """Draw one simulated spectrum with its components."""
            figure, axes = plt.subplots(1, 3, figsize=(19, 5.5), width_ratios=(2, 1, 1))
            nb.windows(axes, wave, {'simulated': (np.where(np.isfinite(reference['error'][row]), simulated[row], np.nan), nb.GREY), 'stars': (stars[row], nb.BLUE),
                                    'stars + lines': ((stars + gas)[row], nb.CORAL)},
                       [(3700, 9700), (4840, 5030), (6530, 6610)], [f'Spectrum {row}', r'H$\beta$, [O III]', r'H$\alpha$, [N II]'])
            axes[0].set_ylim(0, 3 * np.median(stars[row]))
            axes[0].set_ylabel(r'$F_\lambda$ ($10^{-16}$ erg/s/cm$^2$/$\AA$)')
            axes[1].legend(loc='upper left')
            plt.show()


        simulated_file = folder / 'lvmSFrame-simulation.fits'
        simulated = write_frame(nb.FRAME, reference, stars + gas, simulated_file, SEED)
        plot_simulation(int(np.argmax(star_truth['sn'][:N_FIT])))
        return simulated_file

    simulated_file = _cell()
    plt.gcf()
    return (simulated_file,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Fit with `lvm-dap-conf`

    The commands are the same as for an observed frame (see the notebook `lvm-dap-conf`):

    ```
    lvm-dap-yaml-set-z lvmSFrame-simulation.fits _legacy/gaia_rv_map.fits generic.yaml fit.yaml ...
    lvm-dap-conf lvmSFrame-simulation.fits simulation fit.yaml --output-profile compact --fiber-workers 8
    ```

    The option `ny_range: [0, N_FIT]` of the configuration selects the first `N_FIT` rows of the frame (the last value is not
    included). The search for Gaia stars is disabled (`gaia_foreground: false`), as there are no real stars.
    """)


@app.cell
def _(N_FIT, folder, label, nb, np, simulated_file):
    def _cell():
        def fit_simulation(frame, folder, label, n_fit):
            """Fit the simulated frame, if the product does not exist, and return the DAP file."""
            product = folder / f'{label}.dap.fits.gz'
            if not product.exists():
                generic = nb.write_config(folder / 'generic.yaml', output_path=str(folder), ny_range=[0, n_fit],
                                          gaia_foreground=False, gaia_cache_dir='')
                nb.set_velocity_prior(frame, generic, folder / f'{label}.yaml')
                nb.run_command('lvmdap._cmdline.dap:_dap_yaml', frame, label, folder / f'{label}.yaml', '--output-profile',
                               'compact', '--fiber-workers', 8)
            return product


        output = nb.read_table(fit_simulation(simulated_file, folder, label, N_FIT))
        fibers = np.asarray(output['fiberid'], int) - 1               # row of each spectrum in the simulation
        print(f'{len(output)} spectra fitted')
        return fibers, output

    fibers, output = _cell()
    return fibers, output


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Comparison between the input and the output

    ### 7.1 Emission lines

    The first figure shows, for all the lines and spectra:

    * the ratio between the output and the input flux as a function of the S/N of the measured line,
    * the difference of velocity, with the output of Hα,
    * the velocity dispersion of Hα, after the subtraction of the instrumental one (`sigma_kms`).

    In the text, the normalized difference $(F_{out}-F_{in})/e_F$ should have a median of zero and a standard deviation of
    one if the errors are correct. We estimate the deviation from the percentiles 16 and 84. If it is larger than one, the
    errors are underestimated by this factor. It is usual in the strong lines, because their statistical errors are smaller
    than the systematic ones, e.g. those of the continuum or of the instrumental resolution.
    """)


@app.cell
def _(Table, fibers, gas_sigma, gas_velocity, line_truth, nb, np, output, plt):
    def _cell():
        def compare_lines(output, fibers):
            """Return the input flux, output flux and error of all the lines and spectra, as an astropy table."""
            parts = []
            for line, flux in line_truth.items():
                name = f'flux_{line}_best_C01'
                parts.append(np.column_stack((flux[fibers], nb.values(output, name), nb.values(output, f'e_{name}'))))
            result = Table(np.vstack(parts), names=('input', 'output', 'error'))
            return result[(result['input'] > 0) & np.isfinite(result['output']) & (result['error'] > 0)]


        def spread(values):
            """Return the median and half of the difference between the percentiles 16 and 84."""
            low, middle, high = np.nanpercentile(np.asarray(values, float), [16, 50, 84])
            return middle, (high - low) / 2


        def plot_lines(output, fibers):
            """Compare the fluxes, the velocity and the velocity dispersion of the emission lines."""
            lines = compare_lines(output, fibers)
            ratio, sn = lines['output'] / lines['input'], lines['output'] / lines['error']
            for low, high in ((3, 10), (10, 30), (30, np.inf)):
                used = (sn >= low) & (sn < high)
                if used.any():
                    middle, width = spread(ratio[used])
                    shift, normalized = spread(((lines['output'] - lines['input']) / lines['error'])[used])
                    print(f'S/N {low}-{high}: {used.sum()} values, output/input {middle:.3f} +- {width:.3f}, '
                          f'(output-input)/error {shift:+.2f} +- {normalized:.2f}')
            figure, axes = plt.subplots(1, 3, figsize=(20, 6))
            used = sn > 1
            axes[0].scatter(sn[used], ratio[used], s=14, color=nb.CORAL, alpha=0.4, edgecolor='none')
            axes[0].axhline(1, color='k', ls='--')
            axes[0].set(xscale='log', ylim=(0, 2), xlabel='S/N of the line', ylabel='Output / input flux')
            for ax, name, truth, text, color in ((axes[1], 'vel', gas_velocity, 'v', nb.BLUE),
                                                 (axes[2], 'sigma_kms', gas_sigma, r'$\sigma$', nb.GREEN)):
                value = nb.values(output, f'{name}_Halpha_6562.85_best_C01')
                if name == 'vel':
                    ax.scatter(truth[fibers], value - truth[fibers], s=90, color=color, edgecolor='white')
                    ax.axhline(0, color='k', ls='--')
                    ax.set(xlabel=r'Input v(H$\alpha$) (km/s)', ylabel=r'Output $-$ input (km/s)')
                else:
                    ax.scatter(truth[fibers], value, s=90, color=color, edgecolor='white')
                    ax.plot((0, 45), (0, 45), color='k', ls='--')
                    ax.set(xlabel=r'Input $\sigma$(H$\alpha$) (km/s)', ylabel=r'Output $\sigma$ (km/s)')
                middle, width = spread(value - truth[fibers])
                print(f'{name}(Halpha), output - input: {middle:+.2f} +- {width:.2f} km/s')
            plt.show()


        plot_lines(output, fibers)
        return spread

    spread = _cell()
    plt.gcf()
    return (spread,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 7.2 Stellar population

    The second figure compares the parameters of the extension `RSP`: the average effective temperature, gravity, metallicity
    and abundance of alpha elements, the dust attenuation and the velocity. `read_DAP_file` changes the name of the last ones to
    `Av_st` and `vel_st`. The color is the S/N of the continuum.

    As the number of spectra is small, the numbers are only indicative. They show the general behavior: the temperature and
    the velocity are recovered well at high S/N only, and the gravity and the dust attenuation have a large dispersion.
    See Sánchez et al. (2025) for a complete set of simulations. **The velocity dispersion of the stars is not included in
    the figure**: its values (below 30 km s$^{-1}$) are lower than the instrumental resolution of the LVM (approximately 25 to
    60 km s$^{-1}$, from the red to the blue), and in general it is not recovered for individual spectra. The text writes
    the differences.
    """)


@app.cell
def _(fibers, nb, np, output, plt, spread, star_truth):
    def _cell():
        def plot_stars(output, fibers):
            """Compare the parameters of the stellar population."""
            truth = star_truth[fibers]
            measured = {'logT': np.log10(nb.values(output, 'Teff')), 'Log_g': nb.values(output, 'Log_g'),
                        'Fe': nb.values(output, 'Fe'), 'alpha': nb.values(output, 'alpha'), 'Av': nb.values(output, 'Av_st'),
                        'vel': nb.values(output, 'vel_st'), 'sigma': nb.values(output, 'disp_st')}
            text = {'logT': r'log $T_{eff}$ (K)', 'Log_g': r'log $g$', 'Fe': '[Fe/H]', 'alpha': r'[$\alpha$/M]',
                    'Av': r'$A_V$ (mag)', 'vel': r'$v_\star$ (km/s)'}
            print('Output - input      all            S/N > 30')
            high = np.asarray(truth['sn']) > 30
            for name, value in measured.items():
                difference = value - truth[name]
                print(f'{name:8s}  {{:+8.3f}} +- {{:.3f}}   {{:+8.3f}} +- {{:.3f}}'.format(*spread(difference), *spread(difference[high])))
            figure, axes = plt.subplots(2, 3, figsize=(19, 11))
            for ax, name in zip(axes.flat, text):
                x, y = np.asarray(truth[name]), measured[name]
                limits = np.nanmin([x, y]), np.nanmax([x, y])
                ax.plot(limits, limits, color='k', ls='--')
                points = ax.scatter(x, y, c=truth['sn'], cmap=nb.SEQ, s=110, edgecolor='grey', norm='log', vmin=10, vmax=100)
                ax.set(xlabel=f'Input {text[name]}', ylabel=f'Output {text[name]}')
            figure.colorbar(points, ax=axes, label='Continuum S/N')
            plt.show()


        plot_stars(output, fibers)

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. The command `lvm-dap-sim`

    The package still contains the script of version 1, `lvm-dap-sim` (`lvmdap/_cmdline/sim_spec_rsp.py`). It creates the
    simulated spectra with the coefficients and lines of a previous analysis. We tested it with a frame and products of
    version 2.1.6, and **it does not work**. There are three consecutive problems:

    | Step | Error | Cause |
    |---|---|---|
    | reading of the frame | `KeyError: "Extension 'ERROR' not found."` (line 558) | it needs the extensions `ERROR`, `FWHM` and `SKY_ERROR`; the current frames have `IVAR`, `LSF` and `SKY_IVAR` |
    | names of the lines | `ValueError: could not convert string to float: 'C01'` (line 571) | it takes the wavelength from the end of the name of the column, where there is now the component |
    | simulation of the stars | `NameError: name 'full_verbose' is not defined` (`lvmdap/modelling/auto_rsp_tools.py`, line 793) | error in the code: the variable is not defined in the function |

    The second and the third errors were found by adding the missing extensions to a temporary frame, and by changing the
    names of the columns in memory. The code was not modified. The next cell repeats the first test. It also needs the options
    `DAP_output_in` (MODEL file) and `DAP_table_in` (DAP file) in the configuration.
    """)


@app.cell
def _(folder, nb, os):
    def _cell():
        def test_lvm_dap_sim():
            """Run ``lvm-dap-sim`` with the example frame and products, and return the last line of its error."""
            config = nb.write_config(folder / 'lvm-dap-sim.yaml', output_path=str(folder),
                                     DAP_output_in=str(nb.PRODUCTS / 'rosette-bin.model.fits.gz'),
                                     DAP_table_in=str(nb.PRODUCTS / 'rosette-bin.dap.fits.gz'))
            os.environ['PYTHONUNBUFFERED'] = '1'                       # the text of the error is then the last one
            try:
                nb.run_command('lvmdap._cmdline.sim_spec_rsp:_main', nb.FRAME, 'test', config, '-n_sim', 2, '-d')
            except RuntimeError as error:
                return next((line for line in str(error).splitlines()[::-1] if 'Error:' in line), str(error)[-500:])
            return 'lvm-dap-sim finished without errors'


        print(test_lvm_dap_sim())

    _cell()


if __name__ == "__main__":
    app.run()
