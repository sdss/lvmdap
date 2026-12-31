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
    # Maps of the DAP products

    This notebook reads a product of the LVM Data Analysis Pipeline (LVM-DAP), version 2.1.6, and draws the maps of the
    most common quantities: fluxes, velocities and widths of the emission lines, line ratios, three-color images, the
    second kinematic component and the stellar population. It replaces the notebooks `plot_DAP_RGB`, `plot_DAP_tests` and
    `plot_DAP_ORION`, which used the names of the columns of version 1.

    **Example.** The Rosette nebula, exposure 30873, from the
    [SDSS Data Release 20](https://www.sdss.org/dr20/). The frame was binned in hexagonal apertures of up to 37 fibers.
    The products are included in `_examples/rosette/products`, so it is not needed to run the DAP before. For a scientific
    analysis of the Rosette with the LVM see [Villa-Durango et al. 2025, MNRAS, 543, 1196](https://doi.org/10.1093/mnras/staf1530).

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027).
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Documentation: `docs/sphinx/source/Products.rst` (data model), `docs/sphinx/source/DapConf.rst` (analysis).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules

    `nbtools.py`, in the directory of the notebooks, contains the path of the examples (`nb.PRODUCTS`), the style of the
    figures (`nb.set_style`) and the function that draws one symbol for each spectrum (`nb.field_map`). In all the figures
    we use the color map *plasma* for the quantities with one sign, such as the fluxes, and *coolwarm* for velocities and
    differences.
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
    ## 2. Reading the DAP file

    The DAP file has several FITS extensions with one row for each spectrum. `lvmdap.dap_tools.read_DAP_file` joins them by
    the column `id` (exposure and fiber) in one table. The main extensions are:

    | Extension | Content |
    |---|---|
    | `PT` | position (`ra`, `dec`, in degrees), `fiberid`, result of the scan of components, flags of the Gaia stars |
    | `RSP` | stellar population: velocity, A$_V$, effective temperature, metallicity |
    | `COEFFS` | coefficients of the stellar templates |
    | `NP_ELINES_*`, `PEK_ELINES_*`, `BEST_ELINES_*` | emission lines, for each arm (B, R, I) and component (`C01`, `C02`) |

    The columns of the emission lines have the name `quantity_line_wavelength_estimator_component`:

    | Name | Meaning |
    |---|---|
    | `flux_Halpha_6562.85_C01` | non-parametric estimate (NP), first component |
    | `flux_Halpha_6562.85_pek_C01` | linked Gaussian fit with the instrumental resolution (PEK) |
    | `flux_Halpha_6562.85_best_C01` | the best of the estimates for this line and spectrum (BEST). **Recommended** |
    | `flux_Halpha_6562.85_best_C02` | the same for the second component |

    The quantities are `flux` (10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ in the aperture of the spectrum), `vel` (km s$^{-1}$),
    `disp` (observed dispersion in Å), `sigma_kms` (dispersion in km s$^{-1}$ after the subtraction of the instrumental
    one), `EW` (Å), and their errors, with the prefix `e_`. The names of version 1, such as `flux_Halpha_6562.85` or
    `flux_pe_6562.85`, do not exist in these products.

    The function `find_columns` searches for the columns with some text in their name. The lines are always called with their
    wavelength in air, as in `_legacy/emission_lines_long_list.LVM`.
    """)


@app.cell
def _(nb):
    def _cell():
        def find_columns(table, *texts):
            """Return the names of the columns that contain all the given texts.

            Parameters
            ----------
            table : astropy.table.Table
                Table of ``nb.read_table``.
            *texts : str
                Texts to search for, e.g. ``'flux_', 'Halpha'``.

            Returns
            -------
            list of str
                Names of the columns, without those of the errors.
            """
            return [name for name in table.colnames if all(text in name for text in texts) and not name.startswith('e_')]


        product = nb.PRODUCTS / 'rosette-bin.dap.fits.gz'
        dap = nb.read_table(product)
        print(f'{len(dap)} spectra, {len(dap.colnames)} columns')
        print('Halpha fluxes:', *find_columns(dap, 'flux_', 'Halpha'), sep='\n   ')
        print('Number of lines in BEST:', len(find_columns(dap, 'flux_', '_best_C01')))
        return dap

    dap = _cell()
    return (dap,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Flux, velocity and width of H$\alpha$

    The next cell draws four quantities of the BEST tables of the first component (extension `BEST_ELINES_R_1_C01`):

    * **Flux**, `flux_Halpha_6562.85_best_C01`, in logarithm. The binned frame stores the sum of the fibers, scaled to a
      complete aperture. Then, all the apertures can be compared directly.
    * **Velocity**, `vel_Halpha_6562.85_best_C01`. The DAP stores the velocities *in the observed frame*. The table contains
      the heliocentric correction in the column `HVCOR` (km s$^{-1}$), which has to be **added** to obtain the heliocentric
      velocity. The map shows the corrected velocity.
    * **Width**, `disp_Halpha_6562.85_best_C01`, the observed dispersion in Å. The column `sigma_kms_*` contains the intrinsic
      one, after the subtraction in quadrature of the instrumental dispersion (extension `LSF` of the frame, ~30 km s$^{-1}$ at
      H$\alpha$). It is NaN if the line is not wider than the instrumental profile. This is the case of H$\alpha$ in most
      of these apertures, as the cell prints: the line is not resolved. A value near zero has the same meaning.
    * **Equivalent width**, `EW_Halpha_6562.85_best_C01`. It is negative for an emission line, and we draw its absolute value.
      The EW depends on the continuum. Then, it is only indicative where the stars are weak and the sky subtraction dominates.

    `nb.values` changes the masked values to NaN, and `nb.field_map` draws those in grey.
    """)


@app.cell
def _(dap, nb, np, plt):
    def _cell():
        halpha = 'Halpha_6562.85_best_C01'
        velocity = nb.values(dap, f'vel_{halpha}') + nb.values(dap, 'HVCOR')
        fig, axes = plt.subplots(2, 2, figsize=(17, 14))
        nb.field_map(axes[0, 0], dap, dap[f'flux_{halpha}'], r'log F(H$\alpha$) [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$]', log=True)
        centre = np.nanmedian(velocity)
        width = np.nanpercentile(abs(velocity - centre), 95)
        nb.field_map(axes[0, 1], dap, velocity, r'v$_{hel}$ (H$\alpha$) [km s$^{-1}$]', nb.DIV, centre - width, centre + width)
        nb.field_map(axes[1, 0], dap, dap[f'disp_{halpha}'], r'$\sigma_{obs}$ (H$\alpha$) [$\AA$]')
        nb.field_map(axes[1, 1], dap, abs(nb.values(dap, f'EW_{halpha}')), r'log |EW(H$\alpha$)| [$\AA$]', log=True)
        for ax, title in zip(axes.flat, ('Flux', 'Velocity', 'Observed dispersion', 'Equivalent width')):
            ax.set_title(title)
        for line in ('Halpha_6562.85', '[OIII]_5006.84', '[SIII]_9530.98'):
            print(f'{line}: resolved in {np.isfinite(nb.values(dap, f"sigma_kms_{line}_best_C01")).sum()} of {len(dap)} spectra')
        return halpha

    halpha = _cell()
    plt.gcf()
    return (halpha,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Comparison of the estimators

    Each line is measured with different methods (Sánchez et al. 2025; `DapConf.rst`). NP integrates the spectrum without the
    stellar continuum in a window around the line. PEK fits Gaussian functions to groups of close lines that share velocity
    and dispersion. BEST selects for each line and spectrum the estimate with the lowest $\chi^2$, and the column
    `best_method_*_best_C01` records which one was selected.

    The cell compares the fluxes of several lines, as the ratio NP/BEST and PEK/BEST. Only the spectra with a signal-to-noise
    ratio (S/N) above 5 in BEST are included. A ratio far from one for a weak line close to a bright one (e.g. [N II] 6548)
    indicates that one of the methods does not separate them well.

    A large difference between the methods is also the signature of a line with masked samples. In some apertures of this frame
    the peak of H$\beta$ is masked. Then, all the methods extrapolate the flux from the wings, and they differ by tens of per cent. The
    columns `degen_<line>_best_C01` show the blended lines affected by the mask: 3 if part of the flux was filled with the profile of the line, and
    4 if a degenerate blend could not be measured (`docs/sphinx/source/Products.rst`).
    """)


@app.cell
def _(dap, nb, np, plt):
    def _cell():
        lines = ['[OII]_3728.82', 'Hbeta_4861.36', '[OIII]_5006.84', '[NII]_6548.05', 'Halpha_6562.85', '[NII]_6583.45',
                 '[SII]_6716.44', '[SII]_6730.82', '[SIII]_9530.98']
        fig, ax = plt.subplots(figsize=(15, 6.5))
        for shift, estimator, color in ((-0.17, '', nb.BLUE), (0.17, '_pek', nb.CORAL)):
            for k, line in enumerate(lines):
                best, error = (nb.values(dap, f'{start}_{line}_best_C01') for start in ('flux', 'e_flux'))
                good = best > 5 * error
                ratio = nb.values(dap, f'flux_{line}{estimator}_C01')[good] / best[good]
                ax.scatter(np.full(ratio.size, k + shift) + np.linspace(-0.12, 0.12, ratio.size), ratio, s=22, color=color, alpha=0.6,
                           label={'': 'NP / BEST', '_pek': 'PEK / BEST'}[estimator] if k == 0 else None)
        ax.axhline(1, color='black', lw=1)
        ax.set_xticks(range(len(lines)), [line.split('_')[0] + ' ' + line.split('_')[1].split('.')[0] for line in lines], rotation=35)
        ax.set_ylim(0.6, 1.6)
        ax.set_ylabel('Flux ratio')
        _ = ax.legend(ncol=2, loc='lower left')
        for line in lines:
            best = nb.values(dap, f'flux_{line}_best_C01')
            print(f'{line}: PEK and BEST differ by more than 20% in',
                  np.count_nonzero(abs(nb.values(dap, f'flux_{line}_pek_C01') / best - 1) > 0.2), 'spectra')
        methods = [name for name in dap.colnames if name.startswith('best_method_') and name.endswith('_best_C01')]
        print('Method selected by BEST, all the lines and spectra:',
              {m: int(sum(np.count_nonzero(np.asarray(dap[c]).astype(str) == m) for c in methods)) for m in ('NP', 'PM', 'PEK')})

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Line ratios

    The next cell defines `line_ratio`, which returns the decimal logarithm of the ratio of two lines and removes the
    spectra where one of them has a S/N below a limit, or where PEK and BEST differ by more than 20% (previous section). It
    draws four classic ratios:

    * H$\alpha$/H$\beta$ (not in logarithm), which traces the dust. The value without dust is ~2.86 for case B and 10$^4$ K
      (Osterbrock & Ferland 2006).
    * [N II] 6583/H$\alpha$ and [O III] 5007/H$\beta$, which trace the ionization.
    * [S II] 6716/6731, sensitive to the electron density. It has a limit of ~1.45 at low density.

    The fluxes are **not** corrected by dust, neither in this notebook nor in the DAP products. Each pair of the last three
    ratios is close in wavelength, so its effect is small.
    """)


@app.cell
def _(dap, nb, np, plt):
    def _cell():
        def line_ratio(table, first, second, minimum=3.0, difference=0.2, component='C01'):
            """Return the logarithm of the ratio of two emission lines.

            Parameters
            ----------
            table : astropy.table.Table
                Table of the DAP products.
            first, second : str
                Name and wavelength of the lines, e.g. ``'[NII]_6583.45'``.
            minimum : float
                Minimum signal-to-noise ratio of the two lines.
            difference : float
                Maximum relative difference between the PEK and BEST fluxes.
            component : str
                Kinematic component, ``'C01'`` or ``'C02'``.

            Returns
            -------
            ndarray
                Decimal logarithm of first/second, with NaN in the spectra that are removed.
            """
            a, ea, b, eb = (nb.values(table, f'{start}_{line}_best_{component}')
                            for line in (first, second) for start in ('flux', 'e_flux'))
            good = (a > minimum * ea) & (b > minimum * eb)
            for line, flux in ((first, a), (second, b)):
                good &= ~(abs(nb.values(table, f'flux_{line}_pek_{component}') / flux - 1) > difference)
            return np.log10(np.divide(a, b, out=np.full(len(table), np.nan), where=good))


        balmer = 10 ** line_ratio(dap, 'Halpha_6562.85', 'Hbeta_4861.36')
        n2 = line_ratio(dap, '[NII]_6583.45', 'Halpha_6562.85')
        o3 = line_ratio(dap, '[OIII]_5006.84', 'Hbeta_4861.36')
        s2 = 10 ** line_ratio(dap, '[SII]_6716.44', '[SII]_6730.82')
        fig, axes = plt.subplots(2, 2, figsize=(17, 14))
        for ax, quantity, title in zip(axes.flat, (balmer, n2, o3, s2), (
                r'H$\alpha$/H$\beta$', r'log [N II]/H$\alpha$', r'log [O III]/H$\beta$', '[S II] 6716/6731')):
            nb.field_map(ax, dap, quantity, title)
        return n2, o3

    n2, o3 = _cell()
    plt.gcf()
    return n2, o3


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Diagnostic diagram

    The two ratios that trace the ionization are frequently compared in the diagram of
    [Baldwin, Phillips & Terlevich (1981)](https://doi.org/10.1086/130766). The solid line is the maximum for the ionization
    by young stars of [Kewley et al. (2001)](https://doi.org/10.1086/321545), and the dashed line is the limit of
    [Kauffmann et al. (2003)](https://doi.org/10.1111/j.1365-2966.2003.07154.x). They were derived for complete galaxies. In
    a resolved nebula, a point above them does not prove a different source of ionization. The color is the flux of H$\alpha$.
    """)


@app.cell
def _(dap, halpha, n2, nb, np, o3, plt):
    def _cell():
        fig, ax = plt.subplots(figsize=(9.5, 8))
        points = ax.scatter(n2, o3, c=np.log10(nb.values(dap, f'flux_{halpha}')), s=90, cmap=nb.SEQ, edgecolor='white')
        fig.colorbar(points, label=r'log F(H$\alpha$) [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$]')
        x = np.linspace(-2, 0.3, 200)
        ax.plot(x, 0.61 / (x - 0.47) + 1.19, color='black', label='Kewley et al. (2001)')
        ax.plot(x[x < 0], 0.61 / (x[x < 0] - 0.05) + 1.3, color='black', ls='--', label='Kauffmann et al. (2003)')
        ax.set(xlim=(-1.25, 0.3), ylim=(-1.2, 1.2), xlabel=r'log [N II]/H$\alpha$', ylabel=r'log [O III]/H$\beta$')
        _ = ax.legend(loc='lower left')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Three-color images

    The function `rgb_map` draws an image with one line in each color channel. Each channel is divided by its percentile 98
    and raised to the exponent `gamma`: a value lower than one makes the weak regions visible, and a higher one the contrast. We draw two images with the
    BEST fluxes:

    * red [N II] 6583, green H$\alpha$, blue [O III] 5007 (the one of the articles of the LVM), and
    * red [S II] 6716, green H$\alpha$, blue [O III] 5007.

    The DAP has its own function for this purpose, `lvmdap.dap_tools.map_plot_DAP_rgb`. It writes the image in a file, and it
    is the one that `lvm-dap-conf` uses with `do_plots: 1`. In a call to this function, or to `map_plot_DAP`, the names of the
    columns have to be given explicitly, because their default values are those of version 1.
    """)


@app.cell
def _(dap, nb, np, plt):
    def _cell():
        def rgb_map(ax, table, columns, gamma=1.3):
            """Draw a three-color map of the field.

            Parameters
            ----------
            ax : matplotlib.axes.Axes
                Axes of the map.
            table : astropy.table.Table
                Table with the positions and the fluxes.
            columns : sequence of str
                Columns of the red, green and blue channels.
            gamma : float
                Exponent of the scaled fluxes.
            """
            channels = np.stack([nb.values(table, name) for name in columns], axis=1)
            channels = np.clip(np.nan_to_num(channels / np.nanpercentile(channels, 98, axis=0)), 0, 1) ** gamma
            nb.field_map(ax, table, np.arange(len(table)))       # geometry of the field; its colors are replaced
            symbols = ax.collections[0]
            symbols.colorbar.remove()
            symbols.set_array(None)
            symbols.set_facecolor(channels)


        fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
        for ax, red in zip(axes, ('[NII]_6583.45', '[SII]_6716.44')):
            rgb_map(ax, dap, [f'flux_{line}_best_C01' for line in (red, 'Halpha_6562.85', '[OIII]_5006.84')])
            for y, text, color in ((0.95, red.split('_')[0], 'red'), (0.89, r'H$\alpha$', 'green'), (0.83, '[OIII]', 'blue')):
                ax.text(0.03, y, text, color=color, transform=ax.transAxes, weight='bold', va='center')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. The second kinematic component

    With `secondary: true` (the default of the survey), the DAP searches for a second velocity component in each spectrum.

    * `second` (extension `PT`) is true where the component was detected, and `second_vel_det` is the velocity of its
      detection.
    * The BEST tables of this component (`_best_C02`) contain **all** the spectra. In those without a detection the lines are
      fitted at a position interpolated from their neighbors (*forced* fit, `forced_status`). Therefore, it is needed to use
      the column `second`, or the S/N of the line, to select the detections.

    The maps show the flux of H$\alpha$ of this component relative to the first one, and its velocity relative to it. In a
    nebula with only one component, as most of the Rosette, the values are ~1% or lower, and they may correspond to
    the wings of the instrumental profile. They have to be checked in the spectra (notebook `plot_fitting_output_spectra`)
    before any interpretation.
    """)


@app.cell
def _(dap, halpha, nb, np, plt):
    def _cell():
        second = np.asarray(dap['second'], bool)
        flux_1, flux_2, error_2 = (nb.values(dap, name) for name in (
            f'flux_{halpha}', 'flux_Halpha_6562.85_best_C02', 'e_flux_Halpha_6562.85_best_C02'))
        offset = nb.values(dap, 'vel_Halpha_6562.85_best_C02') - nb.values(dap, f'vel_{halpha}')
        detected = second & (flux_2 > 5 * error_2)
        print(f'Second component: {second.sum()} of {len(dap)} spectra; with S/N(Halpha) > 5: {detected.sum()}')
        if detected.any():
            print(f'Median flux relative to the first component: {100 * np.median((flux_2 / flux_1)[detected]):.2f} %')
        fig, axes = plt.subplots(1, 2, figsize=(17, 7))
        nb.field_map(axes[0], dap, np.where(detected, 100 * flux_2 / flux_1, np.nan), r'F(C02)/F(C01) of H$\alpha$ [%]')
        limit = np.nanmax(abs(offset[detected])) if detected.any() else 1
        nb.field_map(axes[1], dap, np.where(detected, offset, np.nan), r'v(C02) $-$ v(C01) [km s$^{-1}$]', nb.DIV, -limit, limit)

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. The stellar population

    The extension `RSP` contains the results of the decomposition of the continuum in spectra of the resolved stellar
    population (Sánchez et al. 2025, Section 3). The reader adds `_st` to the names that are also used by the gas. We draw:

    * `med_flux_st`, the median flux density of the stellar model (10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$),
    * the S/N of the continuum, `med_flux_st` / `e_med_flux_st`,
    * `Av_st`, the dust extinction of the stars (mag), and
    * `Teff`, the average effective temperature (K), weighted by the coefficients of the templates.

    The population is fitted only in the spectra with enough S/N in the continuum (`DapConf.rst`). In the others, the result is
    taken from other spectra. The cell prints the number of different values of each column. If it is much lower than the
    number of spectra, the maps **must not** be interpreted as a measurement of each one. In addition, the light of the
    continuum in a nebula includes the stars in the line of sight and the nebular continuum. Then, A$_V$ and T$_{eff}$ are not
    properties of the ionized gas, and an isolated value very different from its neighbors is usually one bright star.
    """)


@app.cell
def _(dap, nb, np, plt):
    def _cell():
        continuum, continuum_error = nb.values(dap, 'med_flux_st'), nb.values(dap, 'e_med_flux_st')
        fig, axes = plt.subplots(2, 2, figsize=(17, 14))
        nb.field_map(axes[0, 0], dap, continuum, r'Continuum [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]')
        nb.field_map(axes[0, 1], dap, continuum / continuum_error, 'S/N of the continuum')
        nb.field_map(axes[1, 0], dap, dap['Av_st'], r'A$_V$ of the stars [mag]')
        nb.field_map(axes[1, 1], dap, dap['Teff'], r'T$_{eff}$ [K]')
        for name in ('med_flux_st', 'Av_st', 'Teff', 'vel_st'):
            print(f'{name}: {len(np.unique(nb.values(dap, name)))} different values in {len(dap)} spectra')

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Several exposures

    The same functions can be used with several exposures. The column `id` is different for each exposure, and
    `astropy.table.vstack` joins the tables:

    ```python
    from astropy.table import vstack
    mosaic = vstack([nb.read_table(file) for file in files], join_type='outer')
    nb.field_map(ax, mosaic, mosaic['flux_Halpha_6562.85_best_C01'], log=True)
    ```

    Each exposure has its own `HVCOR`, and then the velocities have to be corrected before they are compared. For a large
    number of exposures it is better to keep only the needed columns, because the complete tables have thousands of them. The
    products of the Data Release 20 are of version 1.2.0 and use the names of version 1. They are described in
    [DR20 LVM data access](https://www.sdss.org/dr20/lvm/data/).
    """)


if __name__ == "__main__":
    app.run()
