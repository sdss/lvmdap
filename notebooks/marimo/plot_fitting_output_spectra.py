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
    # Spectra and models of the DAP

    This notebook reads the MODEL product of the LVM Data Analysis Pipeline (LVM-DAP), version 2.1.6, and compares the
    observed spectra with the models of the stars and of the gas. It also shows how to build the model of the emission lines
    from the tables, and how to evaluate the quality of the fits. It replaces the notebooks `plot_fitting_output_spectra` and
    `plot_fitting_output_spectra_LVM-ART`, which used the `output.fits` files of version 1.

    **Example.** The Rosette nebula, exposure 30873, from the [SDSS Data Release 20](https://www.sdss.org/dr20/), binned in
    hexagonal apertures of up to 37 fibers. The products are included in `_examples/rosette/products`. For a scientific
    analysis of this nebula with the LVM see
    [Villa-Durango et al. 2025, MNRAS, 543, 1196](https://doi.org/10.1093/mnras/staf1530).

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027).
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Documentation: `docs/sphinx/source/Products.rst`, section "The MODEL file", and `docs/sphinx/source/DapConf.rst`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules

    `nbtools.py` contains the path of the examples (`nb.PRODUCTS`), the reader of the MODEL files (`nb.read_model`), and the
    functions for the plots.
    """)


@app.cell
def _(mo):
    def _cell():
        import sys
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np

        _file = Path(globals().get('__file__', 'notebook')).resolve()
        sys.path[:0] = [str(_file.parent), str(_file.parents[1])]    # directory of nbtools.py, from Jupyter or from marimo
        __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
        import nbtools as nb

        sys.path.insert(0, str(nb.REPO))                             # the DAP of this checkout, not another installed version
        import lvmdap.dap_tools

        nb.set_style()
        return nb, np, plt

    nb, np, plt = _cell()
    return nb, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Reading the MODEL file

    The primary extension of `LABEL.model.fits.gz` is an image of (planes, spectra, wavelengths). The keyword `NAMEi` gives
    the name of each plane. The *compact* profile, the default of the pipeline, stores:

    | Plane | Content |
    |---|---|
    | `org_spec` | observed spectrum |
    | `model_spec` | model of the stellar continuum |
    | `gas_model_best_C01` | emission lines of the first component (BEST) |
    | `gas_model_best_C02` | emission lines of the second component, where it is detected |
    | `gas_model_forced_C02` | second component of the forced fit, at the position given by the neighbors |

    The extension `ERROR` contains the 1$\sigma$ errors, and `MASK` the samples that are not used. The planes of the second
    component are present only if there is one. The *full* profile also stores the sums of the models and the residuals.

    `nb.read_model` returns the wavelength (Å, in air and in the observed frame) and a dictionary with the planes. It
    multiplies the fluxes by 10$^{16}$, and then they are in units of 10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$ per aperture,
    as in the tables. The row *i* of each plane is the row *i* of the extension `PT` of the DAP file.

    **Order of the rows.** The table of `read_DAP_file` has a different order: its rows are sorted by `id` as a text (30873.1,
    30873.10, 30873.11...). The function `read_in_order` returns them to the order of `PT`. This step is needed in any
    comparison of the tables with the MODEL file.

    The function `complete_model` adds the stellar model and the two gas components. It does not include the forced one, which
    is not a detection. This is the same rule used in the full profile (plane `mod_joint_spec`).
    """)


@app.cell
def _(nb, np):
    def _cell():
        from astropy.io import fits


        def read_in_order(path):
            """Read a DAP product with its rows in the order of the extension PT.

            ``read_DAP_file`` joins the extensions and sorts the rows by ``id`` as a text (30873.1, 30873.10, 30873.11, ...). The
            planes of the MODEL file have the order of PT. Without this step the models would be compared with other spectra.

            Parameters
            ----------
            path : str or Path
                ``LABEL.dap.fits.gz`` file.

            Returns
            -------
            astropy.table.Table
                Table of ``nb.read_table``, in which the row i corresponds to the row i of each plane.
            """
            unsorted = nb.read_table(path)
            position = {str(name).strip(): k for k, name in enumerate(unsorted['id'])}
            return unsorted[[position[str(name).strip()] for name in fits.getdata(path, 'PT')['id']]]


        def complete_model(planes):
            """Return the sum of the stellar model and the detected gas components.

            Parameters
            ----------
            planes : dict
                Planes of ``nb.read_model``.

            Returns
            -------
            ndarray
                Model of each spectrum, with NaN in the masked samples.
            """
            total = planes['model_spec'].copy()
            for name in ('gas_model_best_C01', 'gas_model_best_C02'):
                if name in planes:
                    total += np.nan_to_num(planes[name])
            return total


        wave, spectra = nb.read_model(nb.PRODUCTS / 'rosette-bin.model.fits.gz')
        dap = read_in_order(nb.PRODUCTS / 'rosette-bin.dap.fits.gz')
        joint = complete_model(spectra)
        residual = spectra['org_spec'] - joint
        gas = spectra['org_spec'] - spectra['model_spec']
        halpha_flux = nb.values(dap, 'flux_Halpha_6562.85_best_C01')
        row = int(np.nanargmax(halpha_flux))
        print('Planes:', ', '.join(spectra))
        print(f'{joint.shape[0]} spectra of {joint.shape[1]} samples, {wave[0]:.1f}-{wave[-1]:.1f} A')
        print(f'Example: row {row}, fiberid {dap["fiberid"][row]}, the brightest one in Halpha')
        return complete_model, dap, gas, halpha_flux, joint, residual, row, spectra, wave

    complete_model, dap, gas, halpha_flux, joint, residual, row, spectra, wave = _cell()
    return (
        complete_model,
        dap,
        gas,
        halpha_flux,
        joint,
        residual,
        row,
        spectra,
        wave,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The complete spectrum

    The next cell draws the spectrum with the highest flux of H$\alpha$. To show another one, change `row` in the previous
    cell. The figure has three panels:

    1. the observed spectrum and the complete model, on a scale that is linear near zero and logarithmic for high fluxes,
       so that the continuum and the bright lines are visible together,
    2. the continuum, i.e., the observed spectrum and the stellar model, in a narrow range of fluxes, and
    3. the residual divided by the error. The band indicates $\pm$3$\sigma$. The residuals below the bright lines are larger
       than that because the errors are very small there, and a Gaussian function is not a perfect description of the profile.

    If the continuum is low, or even negative because of the sky subtraction, the DAP uses the smooth trend of the stellar
    model only, to avoid false absorption lines (`DapConf.rst`).
    """)


@app.cell
def _(joint, nb, np, plt, residual, row, spectra, wave):
    def _cell():
        fig, axes = plt.subplots(3, 1, figsize=(20, 14), sharex=True, height_ratios=(1.4, 1, 0.8))
        observed, noise = spectra['org_spec'][row], spectra['error'][row]
        axes[0].plot(wave, observed, color='black', lw=1.2, label='Observed')
        axes[0].plot(wave, joint[row], color=nb.CORAL, lw=1.0, label='Stars + gas')
        axes[0].set_yscale('symlog', linthresh=1.001 * float(10 ** np.floor(np.log10(10 * np.nanmedian(noise)))))
        axes[0].legend(loc='upper left', ncol=2)
        axes[1].plot(wave, observed, color=nb.GREY, lw=1.0, label='Observed')
        axes[1].plot(wave, spectra['model_spec'][row], color=nb.BLUE, lw=2.5, label='Stellar model')
        low, high = np.nanpercentile(observed, [2, 90])
        axes[1].set_ylim(low - 0.8 * (high - low), high + 1.2 * (high - low))
        axes[1].legend(loc='upper left', ncol=2)
        axes[1].set_ylabel(r'Flux density [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]')
        axes[2].plot(wave, residual[row] / noise, color=nb.GREEN, lw=0.8)
        axes[2].axhspan(-3, 3, color=nb.GREY, alpha=0.4)
        _ = axes[2].set(ylim=(-15, 15), xlim=(3600, 9800), xlabel=r'Wavelength [$\AA$]', ylabel=r'Residual/$\sigma$')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The most important emission lines

    Windows of the gas spectrum (observed minus stellar model) around the brightest lines, for the same row. The BEST model is
    the one written in the plane `gas_model_best_C01`. In each window, the residual is displaced below the spectrum. The
    windows are centered at the wavelengths of rest, in air. Then, the shift of the line is its velocity in the observed
    frame. A gap in a spectrum corresponds to masked samples.
    """)


@app.cell
def _(gas, nb, np, plt, residual, row, spectra, wave):
    def _cell():
        centers = {'[O II] 3726,3729': 3727.5, r'H$\beta$': 4861.36, '[O III] 5007': 5006.84, '[N II] 5755': 5754.59,
                   'He I 5876': 5875.62, r'H$\alpha$ + [N II]': 6562.85, '[S II] 6716,6731': 6723.5, '[S III] 9531': 9530.98}
        fig, axes = plt.subplots(2, 4, figsize=(22, 11))
        half_widths = [30 if 'N II]' in title and 'alpha' in title else 16 for title in centers]
        for ax, center, half_width in zip(axes.flat, centers.values(), half_widths):
            inside = abs(wave - center) < half_width
            scale = np.nanmax(gas[row][inside])
            nb.windows([ax], wave, {'Observed - stars': (gas[row] / scale, 'black'),
                                    'BEST model': (spectra['gas_model_best_C01'][row] / scale, nb.CORAL),
                                    'Residual': (residual[row] / scale - 0.2, nb.GREEN)}, [(center - half_width, center + half_width)])
            ax.axhline(-0.2, color=nb.GREY, lw=1, zorder=0)
            ax.set_ylim(-0.4, 1.15)
        for ax, title in zip(axes.flat, centers):
            ax.set_title(title)
        axes[0, 0].legend(loc='upper left', fontsize=15)
        for ax in axes[:, 0]:
            ax.set_ylabel('Normalized flux')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The two components

    In the spectra with a second component (`second` of the extension `PT`), its model is in the plane `gas_model_best_C02`.
    The cell selects the detection with the highest S/N of H$\alpha$ in this component and draws both models with a scale
    that is linear near zero and logarithmic above. In the Rosette this component has a flux of ~1% or less of the
    first one. A feature of this size, symmetric or placed at the wings of the line, may be the instrumental profile and not a
    different gas cloud.
    """)


@app.cell
def _(dap, gas, halpha_flux, nb, np, plt, row, spectra, wave):
    def _cell():
        second_flux, second_error = (nb.values(dap, f'{name}_Halpha_6562.85_best_C02') for name in ('flux', 'e_flux'))
        significance = np.where(np.asarray(dap['second'], bool), second_flux / second_error, np.nan)
        fig, ax = plt.subplots(figsize=(15, 7.5))
        if np.isfinite(significance).any():
            k = int(np.nanargmax(significance))
            title = f'Row {k}: F(C02)/F(C01) = {second_flux[k] / halpha_flux[k]:.4f}, S/N(C02) = {significance[k]:.0f}'
        else:
            k, title = row, 'No second component in this product'
        nb.windows([ax], wave, {'Observed - stars': (gas[k], 'black'), 'C01': (spectra['gas_model_best_C01'][k], nb.CORAL)},
                   [(6530, 6605)], [title])
        if 'gas_model_best_C02' in spectra:
            ax.plot(wave, spectra['gas_model_best_C02'][k], color=nb.BLUE, label='C02')
        ax.plot(wave, spectra['error'][k], color=nb.GREY, label='Error')
        ax.set_yscale('symlog', linthresh=1.001 * float(10 ** np.ceil(np.log10(5 * np.nanmedian(spectra['error'][k])))))
        ax.set_ylim(bottom=0)
        ax.set_ylabel(r'Flux density [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]')
        _ = ax.legend(ncol=4, loc='upper center', fontsize=17)

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The model from the tables

    The planes of the gas can be calculated from the tables, because each line is a Gaussian function with three parameters
    of the BEST tables: `flux_*_best_C01`, `vel_*_best_C01` (km s$^{-1}$, as $cz$ in the observed frame) and `disp_*_best_C01`
    (observed dispersion in Å). `nb.gaussian_line` uses the same convention as the DAP. The function `model_from_table` adds all
    the lines.

    The cell compares its result with the plane of the MODEL file, and prints the largest difference relative to the peak. This
    is useful to build the model in another wavelength range or sampling, or to remove only some of the lines. The complete
    procedure, including the stellar model, is described in the notebook `lvm-dap-gen-out-mod`.
    """)


@app.cell
def _(dap, nb, np, plt, row, spectra, wave):
    def _cell():
        def model_from_table(table, k, wavelength, component='C01'):
            """Calculate the emission-line model of one spectrum from the BEST columns.

            Parameters
            ----------
            table : astropy.table.Table
                Table of the DAP products.
            k : int
                Row of the spectrum.
            wavelength : ndarray
                Wavelength in Angstrom.
            component : str
                Kinematic component.

            Returns
            -------
            ndarray
                Flux density in 1e-16 erg/s/cm2/A.
            """
            model, ending = np.zeros(wavelength.size), f'_best_{component}'
            for name in table.colnames:
                if name.startswith('flux_') and name.endswith(ending):
                    line = name[len('flux_'):-len(ending)]
                    flux, velocity, sigma = (float(np.ma.filled(table[f'{q}_{line}{ending}'][k], np.nan))
                                             for q in ('flux', 'vel', 'disp'))
                    if np.isfinite([flux, velocity, sigma]).all() and sigma > 0:
                        model += nb.gaussian_line(wavelength, flux, velocity, sigma, float(line.rsplit('_', 1)[1]))
            return model


        rebuilt = model_from_table(dap, row, wave)
        stored = spectra['gas_model_best_C01'][row]
        difference = rebuilt - stored
        print(f'Largest difference: {np.nanmax(abs(difference)) / np.nanmax(stored):.1e} of the peak')
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        for ax, limits in zip(axes, ((4940, 5020), (6535, 6600), (6700, 6750))):
            nb.windows([ax], wave, {'MODEL file': (stored, 'black'), 'From the table': (rebuilt, nb.CORAL)}, [limits])
            ax.lines[1].set_linestyle('--')
        axes[0].legend(loc='upper left')
        _ = axes[0].set_ylabel(r'Flux density [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Residuals of all the spectra

    The image shows the residual divided by the error for all the spectra (one in each row) and wavelengths. A problem that
    affects all of them, like the residuals of the sky lines or an error of the flux calibration, is visible as a vertical
    structure. A problem of a single spectrum is a horizontal one. The samples are averaged in groups of eight in wavelength,
    and their combined error is used.
    """)


@app.cell
def _(nb, np, plt, residual, spectra, wave):
    def _cell():
        step = 8
        used = wave.size // step * step
        valid = np.isfinite(residual) & np.isfinite(spectra['error']) & ~spectra['mask']
        number = valid[:, :used].reshape(len(residual), -1, step).sum(axis=2)
        total = np.where(valid, residual, 0)[:, :used].reshape(len(residual), -1, step).sum(axis=2)
        variance = np.where(valid, spectra['error'], 0)[:, :used].reshape(len(residual), -1, step).__pow__(2).sum(axis=2)
        ratio_image = np.divide(total, np.sqrt(variance), out=np.full(total.shape, np.nan), where=number > 0)
        fig, ax = plt.subplots(figsize=(20, 7))
        image = ax.imshow(ratio_image, aspect='auto', origin='lower', cmap=nb.DIV, vmin=-5, vmax=5, interpolation='nearest',
                          extent=(wave[0], wave[used - 1], -0.5, len(residual) - 0.5))
        fig.colorbar(image, label=r'Residual/$\sigma$')
        _ = ax.set(xlabel=r'Wavelength [$\AA$]', ylabel='Spectrum (row)')
        return valid

    valid = _cell()
    plt.gcf()
    return (valid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Quality of the fits

    For each spectrum we calculate the robust dispersion of residual/error (half of the difference between the percentiles 84
    and 16) in the three arms. It would be one if the model and the errors were perfect. Values above one indicate
    errors that are too small or differences between the model and the data, and values below one errors that are too large.
    The frames of the LVM are resampled in wavelength, and then the noise of close samples is correlated.

    The DAP also stores the quality of each line: `X_sq_*` (reduced $\chi^2$) and `RMS_*`, measured in a window of
    $\pm$3 times the dispersion of the line. The second panel shows `X_sq` of the BEST model for H$\alpha$, as a function of its
    S/N. For lines with a very high S/N, $\chi^2$ is large although the residual is only a small fraction of the flux, because
    the real profile is not a Gaussian function.
    """)


@app.cell
def _(dap, halpha_flux, nb, np, plt, residual, spectra, valid, wave):
    def _cell():
        fig, axes = plt.subplots(1, 2, figsize=(19, 7))
        for name, limits, color in (('B', (3700, 5700), nb.BLUE), ('R', (5900, 7400), nb.GREEN), ('I', (7700, 9700), nb.CORAL)):
            arm = (wave > limits[0]) & (wave < limits[1])
            low_high = np.nanpercentile(np.where(valid, residual / spectra['error'], np.nan)[:, arm], [16, 84], axis=1)
            axes[0].plot((low_high[1] - low_high[0]) / 2, 'o', ms=9, color=color, label=f'Arm {name}')
        axes[0].axhline(1, color='black', lw=1)
        axes[0].set(xlabel='Spectrum (row)', ylabel=r'Dispersion of residual/$\sigma$', ylim=(0, None))
        axes[0].legend(ncol=3, loc='upper center')
        axes[0].margins(y=0.25)
        line_error = nb.values(dap, 'e_flux_Halpha_6562.85_best_C01')
        axes[1].scatter(halpha_flux / line_error, nb.values(dap, 'X_sq_Halpha_6562.85_best_C01'), s=80, color=nb.PURPLE, edgecolor='white')
        _ = axes[1].set(xscale='log', yscale='log', xlabel=r'S/N of H$\alpha$', ylabel=r'$\chi^2_\nu$ of H$\alpha$')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. The integrated spectrum

    The DAP first analyzes the average of all the spectra, and writes its results in `m_LABEL.dap.fits.gz` and
    `m_LABEL.model.fits.gz`, with the same planes but only one spectrum. Its results are used as the initial guess for the
    velocities, for the selection of the lines, and for the stellar population of the spectra with a low S/N.

    **Units.** The planes of this file are already stored in units of 10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$, while those of
    `LABEL.model.fits.gz` are in erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$. Therefore, the factor of `nb.read_model` is removed here. The
    errors are those of the average of all the spectra. They are very small, and then the residuals relative to them are
    dominated by the systematic differences with the templates and by the lines that are not in the list of this fit.
    """)


@app.cell
def _(complete_model, nb, np, plt):
    def _cell():
        integrated_wave, integrated = nb.read_model(nb.PRODUCTS / 'm_rosette-bin.model.fits.gz')
        integrated = {name: np.squeeze(plane) for name, plane in integrated.items()}
        if np.nanmedian(integrated['error']) > 1e10:              # factor 1e16 applied to values already in 1e-16 erg/s/cm2/A
            integrated = {name: plane if name == 'mask' else plane / 1e16 for name, plane in integrated.items()}
        noise = integrated['error']
        integrated_joint = complete_model(integrated)
        fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True, height_ratios=(1.6, 1))
        axes[0].plot(integrated_wave, integrated['org_spec'], color='black', lw=1.2, label='Observed, integrated')
        axes[0].plot(integrated_wave, integrated_joint, color=nb.CORAL, lw=1, label='Stars + gas')
        axes[0].plot(integrated_wave, integrated['model_spec'], color=nb.BLUE, lw=2, label='Stars')
        axes[0].set_yscale('symlog', linthresh=1.001 * float(10 ** np.floor(np.log10(10 * np.nanmedian(noise)))))
        axes[0].set_ylabel(r'10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$')
        axes[0].legend(ncol=3, loc='upper left')
        axes[1].plot(integrated_wave, (integrated['org_spec'] - integrated_joint) / noise, color=nb.GREEN, lw=0.8)
        _ = axes[1].set(xlim=(3600, 9800), ylim=(-60, 60), xlabel=r'Wavelength [$\AA$]', ylabel=r'Residual/$\sigma$')

    _cell()
    plt.gcf()


if __name__ == "__main__":
    app.run()
