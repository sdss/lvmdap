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
    # Model spectra from the tables of the DAP: `lvm-dap-gen-out-mod`

    The LVM-DAP stores the results of the analysis in tables (`LABEL.dap.fits.gz`) and the model spectra in a second file
    (`LABEL.model.fits.gz`). This notebook shows how to calculate the models again from the tables only.

    **In version 2.1.6 this is not needed for the standard analysis:** `lvm-dap-conf` writes the MODEL file directly. The
    calculation is useful in three cases: when only the tables are available, since they are smaller; when we need the model of
    some lines and not of others; and to understand the exact meaning of the columns.

    | Plane of the MODEL file | Content | Can we rebuild it from the tables? |
    |---|---|---|
    | `org_spec` | observed spectrum | no, it is the input frame |
    | `model_spec` | stellar model plus a smooth correction | the stellar model, yes; the correction needs the observed spectrum |
    | `gas_model_best_C01` | emission lines, main component | yes |
    | `gas_model_best_C02` | emission lines, second component, only where it is detected | yes |
    | `gas_model_forced_C02` | lines of the second component with a fixed velocity and width | yes, with the extension `FORCED_SEC` |

    The masked samples are NaN in all the planes. The notebook `lvm-dap-conf.ipynb` explains how the tables are derived.

    **The command.** `lvm-dap-gen-out-mod` does the complete calculation, including the smooth correction, and writes a file with
    the format of the MODEL file (Section 6). This notebook explains each step. The notebook
    `lvm-dap-gen-out-mod_v1.1.0.ipynb` contains the original calculation, for the products of versions 1.x.

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027), with the equations of the stellar model.
    * Cardelli, Clayton & Mathis 1989, ApJ, 345, 245: [the extinction curve](https://doi.org/10.1086/167900).
    * Sánchez 2026: [stellar templates based on DESI, version 57](https://doi.org/10.5281/zenodo.25768488).
    * The changes of versions 2.1.x are described in a manuscript in preparation, and in `docs/sphinx/source/Products.rst`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Products of the example

    We use the products of the Rosette nebula in `_examples/rosette/products`: 49 hexagonal apertures of exposure 30873. The
    function `read_DAP_file` joins all the tables in one, with one row for each spectrum. It adds `_C01` or `_C02`, the number
    of the kinematic component, to the names of the lines, and `_st` to those of the stellar population.

    **The rows of this table are sorted by the text of `id`** (30873.1, 30873.10, 30873.11...), and the MODEL file has the order of
    the input frame. Then, before any comparison, we must sort the table as the extension `PT`.
    """)


@app.cell
def _(mo):
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.io import fits

    __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
    import nbtools as nb

    nb.set_style()
    dap_file = nb.PRODUCTS / 'rosette-bin.dap.fits.gz'
    model_file = nb.PRODUCTS / 'rosette-bin.model.fits.gz'
    return dap_file, fits, model_file, nb, np, plt


@app.cell
def _(dap_file, fits, model_file, nb):
    def _cell():
        def read_products(dap_path, model_path):
            """Read the table, the configuration and the model planes, all with the order of the input frame.

            Returns
            -------
            tuple
                Table of the DAP, dictionary with the configuration (extension ``INFO``), wavelength in Angstrom, and dictionary
                of planes in units of 1e-16 erg/s/cm2/A.
            """
            joined = nb.read_table(dap_path)
            with fits.open(dap_path) as hdus:
                order = [str(name).strip() for name in hdus['PT'].data['id']]
                info = {str(row[0]).strip(): str(row[1]).strip() for row in hdus['INFO'].data}
            position = {str(name).strip(): row for row, name in enumerate(joined['id'])}
            return joined[[position[name] for name in order]], info, *nb.read_model(model_path)


        table, configuration, wave, planes = read_products(dap_file, model_file)
        print(len(table), 'spectra,', len(wave), 'samples between', wave[0], 'and', wave[-1], 'A')
        print('Planes:', ', '.join(planes))
        return configuration, planes, table, wave

    configuration, planes, table, wave = _cell()
    return configuration, planes, table, wave


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Emission lines

    Each line is a Gaussian function,

    $$ F(\lambda) = \frac{F_l}{\sqrt{2\pi}\,\sigma} \exp\left[-\frac{(\lambda-\lambda_0(1+v/c))^2}{2\sigma^2}\right] $$

    where $F_l$ is `flux_LINE_best_C01`, $v$ is `vel_LINE_best_C01` in km/s, and $\sigma$ is `disp_LINE_best_C01`. The width is
    the **observed** dispersion in Angstrom, not the FWHM: it includes the resolution of the instrument. The dispersion
    corrected for the resolution is `sigma_kms_LINE_best_C01`, and it must not be used here. $\lambda_0$ is the wavelength in
    air, at the end of the name of the line.

    `best` is the adopted value of each line, selected from the non-parametric (NP) and parametric (PM, PEK) methods. The
    negative fluxes are included, as the DAP does. The lines without a valid width do not contribute.
    """)


@app.cell
def _(nb, np, table, wave):
    def _cell():
        def line_names(joined, component='C01'):
            """Return the names of the lines with an adopted measurement in one kinematic component."""
            ending = f'_best_{component}'
            return [name[len('flux_'):-len(ending)] for name in joined.colnames
                    if name.startswith('flux_') and name.endswith(ending)]


        def emission_model(wavelength, joined, component='C01', lines=None):
            """Return the sum of the adopted lines of one kinematic component, for all the spectra.

            Parameters
            ----------
            wavelength : ndarray
                Wavelength in Angstrom. It can be different from that of the data.
            joined : astropy.table.Table
                Table from ``read_DAP_file``.
            component : str
                ``C01`` for the main component and ``C02`` for the second one.
            lines : list of str
                Names of the lines, e.g. ``['Halpha_6562.85']``. The default is all of them.

            Returns
            -------
            ndarray
                Flux density in 1e-16 erg/s/cm2/A, with one row for each spectrum.
            """
            model = np.zeros((len(joined), len(wavelength)))
            for line in lines or line_names(joined, component):
                rest = float(line.rsplit('_', 1)[1])
                flux, velocity, sigma = (nb.values(joined, f'{kind}_{line}_best_{component}') for kind in ('flux', 'vel', 'disp'))
                for row in np.flatnonzero(np.isfinite(flux) & np.isfinite(velocity) & np.isfinite(sigma) & (sigma > 0)):
                    model[row] += nb.gaussian_line(wavelength, flux[row], velocity[row], sigma[row], rest)
            return model


        gas = {component: emission_model(wave, table, component) for component in ('C01', 'C02')}
        for component in gas:
            print(component, len(line_names(table, component)), 'lines')
        return emission_model, gas

    emission_model, gas = _cell()
    return emission_model, gas


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 Main component

    We compare the rebuilt model with the plane `gas_model_best_C01`. The difference must be negligible. It is
    about one part per million, because the function of the DAP uses 3.1416 for $\pi$.
    """)


@app.cell
def _(gas, np, planes):
    def compare(rebuilt, stored, name):
        """Print the rms and the maximum of the difference, relative to the rms and the maximum of the stored plane."""
        difference = rebuilt - stored
        rms = np.sqrt(np.nanmean(difference**2) / np.nanmean(stored**2))
        print(f'{name}: relative rms {rms:.1e}, maximum difference {np.nanmax(np.abs(difference)):.3g} '
              f'for a peak of {np.nanmax(np.abs(stored)):.3g}')


    compare(gas['C01'], planes['gas_model_best_C01'], 'gas_model_best_C01')
    return (compare,)


@app.cell
def _(nb, np, table):
    brightest = int(np.nanargmax(nb.values(table, 'flux_Halpha_6562.85_best_C01')))
    ranges = [(4850, 5020), (6535, 6600), (6705, 6745)]
    titles = [r'H$\beta$ + [O III]', r'H$\alpha$ + [N II]', '[S II]']
    return brightest, ranges, titles


@app.cell
def _(brightest, gas, nb, planes, plt, ranges, titles, wave):
    def _cell():
        fig, axes = plt.subplots(2, 3, figsize=(20, 9), height_ratios=[3, 1], sharex='col')
        nb.windows(axes[0], wave, {'observed - stars': (planes['org_spec'][brightest] - planes['model_spec'][brightest], nb.GREY),
                                   'MODEL file': (planes['gas_model_best_C01'][brightest], nb.BLUE)}, ranges, titles)
        for ax, (low, high) in zip(axes[0], ranges):
            ax.plot(wave, gas['C01'][brightest], '--', color=nb.CORAL, label='from the table')
            ax.set_xlim(low, high)
            ax.set_xlabel('')
        nb.windows(axes[1], wave, {'': (gas['C01'][brightest] - planes['gas_model_best_C01'][brightest], nb.PURPLE)}, ranges)
        axes[0, 0].set_ylabel(r'Flux ($10^{-16}$ cgs/$\AA$)')
        axes[1, 0].set_ylabel('Difference')
        axes[0, 0].legend()
        plt.show()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Second component

    The second component has two origins, and the columns `_best_C02` contain both:

    * In the spectra where a second component is detected (`second` is true), they are the adopted values of that fit. The model
      is the plane `gas_model_best_C02`, which is zero in the rest of the spectra.
    * In the others, they are the fluxes of a **forced** fit of the strong lines, with the velocity and the width fixed. They
      are useful for upper limits and averages, and they are not detections. The column `forced_status` describes that fit. The model is in the plane
      `gas_model_forced_C02`. This plane also contains the forced fits of the spectra with a detection, which are stored only
      in the extension `FORCED_SEC`.

    Therefore, the sum of the lines of `_best_C02` must be compared with a combination of the two planes. If it is compared
    with `gas_model_best_C02` only, the forced fluxes seem to be an error.
    """)


@app.cell
def _(compare, gas, np, planes, table):
    def _cell():
        detected = np.asarray(table['second'], bool)
        second = np.where(detected[:, None], planes['gas_model_best_C02'], planes['gas_model_forced_C02'])
        print(detected.sum(), 'spectra with a second component; plane different from zero in',
              int((np.nansum(np.abs(planes['gas_model_best_C02']), axis=1) > 0).sum()))
        compare(gas['C02'][detected], second[detected], 'Detected, gas_model_best_C02')
        compare(gas['C02'][~detected], second[~detected], 'Not detected, gas_model_forced_C02')
        return detected

    detected = _cell()
    return (detected,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Stellar population

    The stellar model is a combination of the templates of a resolved stellar population (RSP) library, i.e., average spectra of
    groups of stars of similar properties:

    $$ S(\lambda) = \left[\sum_j w_j\,T_j(\lambda)\right] * G(v_\star,\sigma_\star)\;10^{-0.4\,A_V\,k(\lambda)} $$

    The steps are the same as in the DAP:

    1. **Weights.** $w_j$ is the column `N.Coeff` of the extension `COEFFS` (`n_W_rsp_J` in the joined table).
    2. **Velocity and dispersion.** `redshift_st` and `disp_st` in km/s, with `shift_convolve`. The DAP uses here
       `sigma-inst` (0.01 A, i.e., no broadening), because the templates have already a resolution similar to that of the LVM.
       The LSF of each fiber is used in the search for the velocity and the dispersion.
    3. **Dust.** `Av_st`, with the curve of Cardelli et al. (1989) and $R_V=3.1$.
    4. **Flux.** The model is scaled to `med_flux_st`, the median observed flux within 45 A of 5500 A. This flux includes the
       effect of the dust, so the scaling is the last step.
    5. **Negative continuum.** In faint spectra the subtraction of the sky can give a negative `med_flux_st`. The scaled model
       would be inverted, and its absorption lines would become false emission. In that case the DAP adopts only the trend of
       the model: a cubic spline through the medians in bins of 51 A (`nsp_width`).
    """)


@app.cell
def _():
    from types import SimpleNamespace

    from lvmdap.pyFIT3D.common.stats import shift_convolve
    from lvmdap.pyFIT3D.modelling.dust import scale_to_observed_flux, spec_apply_dust
    from lvmdap.residual_continuum import stellar_model_for_negative_flux

    return (
        SimpleNamespace,
        scale_to_observed_flux,
        shift_convolve,
        spec_apply_dust,
        stellar_model_for_negative_flux,
    )


@app.cell
def _(
    SimpleNamespace,
    configuration,
    fits,
    nb,
    np,
    scale_to_observed_flux,
    shift_convolve,
    spec_apply_dust,
    stellar_model_for_negative_flux,
    table,
    wave,
):
    def _cell():
        def read_templates(path):
            """Read a library of templates: wavelength, spectra and wavelength of the normalization."""
            with fits.open(path) as hdus:
                header, spectra = hdus['SPECTRA'].header, np.array(hdus['SPECTRA'].data, float)
            grid = header['CRVAL1'] + header['CDELT1'] * np.arange(spectra.shape[1])
            return grid, spectra, float(header.get('WAVENORM', 5500.0))


        def stellar_model(row, wavelength, library, settings, med_flux=None):
            """Return the stellar model of one spectrum, before the smooth correction.

            Parameters
            ----------
            row : astropy.table.Row
                Row of the joined table.
            wavelength : ndarray
                Wavelength in Angstrom.
            library : tuple
                Output of ``read_templates``. It must be the library used in the fit (``rsp_file`` in ``INFO``).
            settings : dict
                Configuration of the run, from ``INFO``.
            med_flux : float
                Flux at 5500 A. The default is the measured one, ``med_flux_st``.

            Returns
            -------
            ndarray
                Flux density in 1e-16 erg/s/cm2/A.
            """
            grid, spectra, normalization = library
            weights = np.array([row[f'n_W_rsp_{j}'] for j in range(len(spectra))], float)
            level = float(row['med_flux_st']) if med_flux is None else med_flux
            model = shift_convolve(wavelength, grid, weights / weights.sum() @ spectra, float(row['redshift_st']),
                                   float(row['disp_st']), float(settings['sigma_inst']))
            model = spec_apply_dust(wavelength, model, float(row['Av_st']), R_V=3.1, extlaw='CCM')
            window = np.abs(wavelength - normalization * (1 + row['redshift_st'])) <= 45
            model = scale_to_observed_flux(model, window, level)
            return stellar_model_for_negative_flux(SimpleNamespace(nsp_width=float(settings['nsp_width'])), wavelength, model, level)


        templates = read_templates(nb.RSP)
        print('Library of the fit:', configuration['rsp_file'].rsplit('/', 1)[-1], ' Library read:', nb.RSP.name)
        stars = np.array([stellar_model(row, wave, templates, configuration) for row in table])
        return stars, stellar_model, templates

    stars, stellar_model, templates = _cell()
    return stars, stellar_model, templates


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Smooth correction of the continuum

    The plane `model_spec` is not only this model. The DAP adds to it the smooth residual of the fit, which includes the errors
    of the flux calibration and of the sky, and the nebular continuum. It is calculated from

    $$ R(\lambda) = \mathrm{observed} - \mathrm{stars} - \mathrm{lines} $$

    with the same spline of medians in bins of 51 A. It is not stored separately. If the observed spectrum is available,
    it can be calculated again. The DAP does it before the last fit of the lines, with the lines of the PM method. Here we use the
    BEST lines, so we do not expect an exact result.
    """)


@app.cell
def _():
    from lvmdap.dap_tools import median_fit_spectrum

    return (median_fit_spectrum,)


@app.cell
def _(configuration, median_fit_spectrum, np, planes, stars, wave):
    def _cell():
        def smooth(wavelength, spectrum, width):
            """Return the cubic spline through the medians of a spectrum in bins of ``width`` Angstrom, ignoring the NaN."""
            return median_fit_spectrum(wavelength, spectrum, width, method='spline', spline_k=3, spline_s=0.0, min_points_bin=3)


        width = float(configuration['nsp_width'])
        residual = planes['org_spec'] - stars - planes['gas_model_best_C01'] - planes['gas_model_best_C02']
        continuum = stars + np.array([smooth(wave, spectrum, width) for spectrum in residual])
        return continuum, smooth, width

    continuum, smooth, width = _cell()
    return continuum, smooth, width


@app.cell
def _(continuum, np, planes, smooth, stars, wave, width):
    def _cell():
        stored_stars = planes['model_spec']
        level = np.nanmedian(np.abs(stored_stars), axis=1)[:, None]
        noise = np.nanmedian(planes['error'], axis=1)[:, None]
        narrow = np.array([d - smooth(wave, d, width) for d in stars - stored_stars])      # only the narrow structures
        for name, difference in (('stars only', stars - stored_stars), ('stars only, without its smooth part', narrow),
                                 ('stars + smooth correction', continuum - stored_stars)):
            size = np.nanmedian(np.abs(difference), axis=1)[:, None]
            print(f'{name:36s}: median |difference| = {100 * np.median(size / level):.2f}% of the continuum, '
                  f'{np.median(size / noise):.2f} of the error')
        return level, stored_stars

    level, stored_stars = _cell()
    return level, stored_stars


@app.cell
def _(brightest, continuum, level, nb, planes, plt, stars, stored_stars, wave):
    def _cell():
        fig, axes = plt.subplots(2, 1, figsize=(18, 11), height_ratios=[2, 1], sharex=True)
        axes[0].plot(wave, planes['org_spec'][brightest], color=nb.GREY, label='observed')
        axes[0].plot(wave, stored_stars[brightest], color=nb.BLUE, lw=3, label='MODEL file')
        axes[0].plot(wave, stars[brightest], color=nb.GOLD, label='stars, from the table')
        axes[0].plot(wave, continuum[brightest], '--', color=nb.CORAL, label='stars + smooth correction')
        axes[0].set_ylim(0, 3 * level[brightest, 0])
        axes[0].set_ylabel(r'Flux ($10^{-16}$ cgs/$\AA$)')
        axes[0].legend(ncols=2)
        axes[1].plot(wave, 100 * (stars - stored_stars)[brightest] / level[brightest], color=nb.GOLD)
        axes[1].plot(wave, 100 * (continuum - stored_stars)[brightest] / level[brightest], color=nb.CORAL)
        axes[1].axhline(0, color='k', lw=1)
        axes[1].set(xlim=(wave[0], wave[-1]), xlabel=r'Wavelength ($\AA$)', ylabel='Difference (%)')
        plt.show()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The difference of the stellar model (yellow) is a smooth curve, i.e., the correction of the continuum. The absorption lines
    are the same in both.

    ### 3.2 Example of the rule for the negative continuum

    We take the same spectrum and change the sign of its flux. The model without the rule (multiplied by the flux) has
    the absorption lines inverted. The adopted one has only the trend.
    """)


@app.cell
def _(brightest, nb, table):
    example = table[brightest]
    print('Spectra with negative continuum in this example:', int((nb.values(table, 'med_flux_st') < 0).sum()))
    negative = -float(example['med_flux_st'])
    return example, negative


@app.cell
def _(
    brightest,
    configuration,
    example,
    nb,
    negative,
    plt,
    stars,
    stellar_model,
    templates,
    wave,
):
    def _cell():
        fig, ax = plt.subplots(figsize=(18, 6))
        ax.plot(wave, -stars[brightest], color=nb.GREY, label='inverted model')
        ax.plot(wave, stellar_model(example, wave, templates, configuration, med_flux=negative), color=nb.CORAL, lw=3,
                label='adopted: trend')
        ax.set(xlim=(3800, 5400), xlabel=r'Wavelength ($\AA$)', ylabel=r'Flux ($10^{-16}$ cgs/$\AA$)')
        ax.legend()
        plt.show()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Quality of the complete model

    The total model is `model_spec` plus the lines of both components. We compare the residual with the errors, for the planes of
    the file and for the model rebuilt from the tables. We use the scaled median absolute deviation, which is not affected by the
    few samples with large residuals, e.g., those of the brightest lines and of the sky.
    """)


@app.cell
def _(continuum, detected, gas, np, planes, stored_stars):
    def _cell():
        def scatter(residuals):
            """Return the robust standard deviation of each row (1.4826 times the median absolute deviation)."""
            centre = np.nanmedian(residuals, axis=1, keepdims=True)
            return 1.4826 * np.nanmedian(np.abs(residuals - centre), axis=1)


        lines_stored = planes['gas_model_best_C01'] + planes['gas_model_best_C02']
        lines_rebuilt = gas['C01'] + np.where(detected[:, None], gas['C02'], 0)
        quality = {'MODEL file': scatter((planes['org_spec'] - stored_stars - lines_stored) / planes['error']),
                   'from the tables': scatter((planes['org_spec'] - continuum - lines_rebuilt) / planes['error'])}
        for name, value in quality.items():
            print(f'{name:16s}: residual/error = {np.median(value):.3f} (from {value.min():.3f} to {value.max():.3f})')
        return quality

    quality = _cell()
    return (quality,)


@app.cell
def _(nb, plt, quality, table):
    def _cell():
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        nb.field_map(axes[0], table, nb.values(table, 'flux_Halpha_6562.85_best_C01'), r'log H$\alpha$ flux', log=True)
        nb.field_map(axes[1], table, quality['from the tables'], 'residual / error')
        plt.show()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Model of some lines, with other sampling

    The functions accept any wavelength grid and any list of lines. As an example, we separate H$\alpha$ and [N II] in steps of
    0.05 A. The stored plane has steps of 0.5 A.
    """)


@app.cell
def _(brightest, np, table):
    fine = np.arange(6535, 6600, 0.05)
    one = table[brightest:brightest + 1]
    return fine, one


@app.cell
def _(brightest, emission_model, fine, nb, one, planes, plt, wave):
    def _cell():
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(wave, planes['gas_model_best_C01'][brightest], 'o', color=nb.GREY, label='MODEL file')
        ax.plot(fine, emission_model(fine, one, lines=['Halpha_6562.85'])[0], color=nb.CORAL, label=r'H$\alpha$')
        ax.plot(fine, emission_model(fine, one, lines=['[NII]_6548.05', '[NII]_6583.45'])[0], color=nb.BLUE, label='[N II]')
        ax.set(xlim=(6535, 6600), xlabel=r'Wavelength ($\AA$)', ylabel=r'Flux ($10^{-16}$ cgs/$\AA$)')
        ax.legend()
        plt.show()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The command `lvm-dap-gen-out-mod`

    The command requires the input frame, the DAP file, a label and the configuration of the fit:

    ```bash
    lvm-dap-gen-out-mod lvmSFrame-bin-00030873.fits.gz rosette-bin.dap.fits.gz rebuilt fit.yaml -output_path output
    ```

    We compare each plane of its output with the MODEL file, in units of the error. The only differences are in `model_spec`,
    because the smooth correction is measured again.
    """)


@app.cell
def _(dap_file, fits, model_file, nb, np):
    def _cell():
        def test_command():
            """Run ``lvm-dap-gen-out-mod`` with the example, and print the differences with the MODEL file."""
            folder = nb.OUTPUT / 'gen-out-mod'
            config = nb.write_config(folder / 'fit.yaml', output_path=str(folder))
            nb.run_command('lvmdap._cmdline.gen_output_model:_main', nb.FRAME, dap_file, 'rebuilt', config, '-output_path', folder)
            with fits.open(folder / 'rebuilt.output.fits.gz') as new, fits.open(model_file) as old:
                error = old['ERROR'].data
                for i, (rebuilt, stored) in enumerate(zip(new[0].data, old[0].data)):
                    difference = np.abs(rebuilt - stored) / error
                    print(f"{new[0].header[f'NAME{i}']:22s} median {np.nanmedian(difference):.3f}, "
                          f'99 per cent below {np.nanpercentile(difference, 99):.3f}')


        test_command()

    _cell()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary

    * The planes of the emission lines are recovered from the columns `_best_C01` and `_best_C02` with a precision of about
      one part per million. For the second component, remember that the columns include the forced fluxes.
    * The stellar model is recovered from the weights, the velocity, the dispersion, the dust and the flux. The plane
      `model_spec` has also a smooth correction, which needs the observed spectrum.
    * `lvm-dap-gen-out-mod` writes the complete result in a file with the format of the MODEL file.
    """)


if __name__ == "__main__":
    app.run()
