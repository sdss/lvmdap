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
    # Distribution of the stellar parameters from the coefficients of the DAP

    The LVM Data Analysis Pipeline (LVM-DAP) fits the stellar continuum with a combination of **resolved stellar population**
    (RSP) templates. Each template is the average spectrum of many stars with similar spectra. Therefore, its physical
    parameters are not four numbers but a probability distribution (PDF) of effective temperature ($T_{eff}$), surface
    gravity (log $g$), metallicity ([Fe/H]) and abundance of alpha elements ([α/M]). This notebook combines the PDFs of the
    templates with the coefficients of the fit, to obtain the distribution of the stellar parameters of a spectrum. It is
    written for the products of version 2.1.6.

    If the model of the stellar continuum is

    $$S(\lambda) = F_{5500}\sum_i w_i\,T_i(\lambda), \qquad \sum_i w_i = 1,$$

    (before the effects of the kinematics and the dust), then the distribution of any pair of parameters $(x,y)$ is

    $$P(x,y) = \sum_i w_i\,P_i(x,y).$$

    As the templates are normalized at 5500 Å, **the distribution is weighted by the light at this wavelength**, and not by
    the number of stars or by their mass. The method is described in Sánchez et al. (2025).

    **Example.** The Rosette nebula, exposure 30873, from the [SDSS Data Release 20](https://www.sdss.org/dr20/), binned in
    apertures of up to 37 fibers. It is analyzed with a small library of 36 DESI templates (`_rsp/rsp-36.fits`). The survey
    products use 342.

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1, and the RSP method](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027), the code of the fits.
    * Sánchez 2026: [stellar templates based on DESI, version 57](https://doi.org/10.5281/zenodo.25768488).
    * Koposov et al. 2025: [the DESI DR1 stellar catalog](https://arxiv.org/abs/2505.14787), parameters of the stars.
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules and files

    We need three files: the templates, the DAP file of the individual spectra (`rosette-bin.dap.fits.gz`) and that of the
    integrated spectrum (`m_rosette-bin.dap.fits.gz`). The extension `COEFFS` of the DAP files contains one row for each
    spectrum and template:

    | Column | Content |
    |---|---|
    | `id`, `id_fib` | identifier (`EXPOSURE.FIBERID`) and row of the spectrum, from 0 |
    | `rsp` | number of the template, from 0, in the order of the file of templates |
    | `TEFF`, `LOGG`, `META`, `ALPHAM` | average parameters of the template; `TEFF` is $log_{10}(T_{eff}/K)$ |
    | `COEFF` | coefficient $w_i$, normalized to one |
    | `Err.Coeff` | standard deviation of the coefficient among the Monte Carlo realizations of the noise |
    """)


@app.cell
def _(mo):
    def _cell():
        import sys
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        from astropy.io import fits
        from astropy.table import Table
        from scipy.ndimage import gaussian_filter

        _file = Path(globals().get('__file__', 'notebook')).resolve()
        sys.path[:0] = [str(_file.parent), str(_file.parents[1])]    # directory of nbtools.py, from Jupyter or from marimo
        __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
        import nbtools as nb

        nb.set_style()
        dap_file = nb.PRODUCTS / 'rosette-bin.dap.fits.gz'
        model_file = nb.PRODUCTS / 'rosette-bin.model.fits.gz'
        integrated_file = nb.PRODUCTS / 'm_rosette-bin.dap.fits.gz'
        return Table, dap_file, fits, gaussian_filter, integrated_file, model_file, nb, np, plt

    Table, dap_file, fits, gaussian_filter, integrated_file, model_file, nb, np, plt = _cell()
    return (
        Table,
        dap_file,
        fits,
        gaussian_filter,
        integrated_file,
        model_file,
        nb,
        np,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. PDFs of the templates

    The file of templates has one extension for each pair of parameters, with a PDF of 100 x 100 bins for each template,
    normalized to one. `PARAMETERS` contains the averages. The first axis of the FITS image is $x$.

    | Extension | x | y |
    |---|---|---|
    | `PDF_TEFF_LOGG` | $log_{10} T_{eff}$ | log $g$ |
    | `PDF_TEFF_MET` | $log_{10} T_{eff}$ | [Fe/H] |
    | `PDF_TEFF_ALPHAM` | $log_{10} T_{eff}$ | [α/M] |
    | `PDF_MET_ALPHAM` | [Fe/H] | [α/M] |
    | `PDF_MET_LOGG` | [Fe/H] | log $g$ |
    | `PDF_LOGG_MET` | log $g$ | **[α/M]**, in spite of its name |

    The content of the last one was verified by comparing the average of its PDFs with the table `PARAMETERS`. The next cell
    repeats this test for all of them. The differences should be small in comparison with the range of the parameters.

    `read_pdfs` returns, for each extension, the PDFs with their order (template, y, x), and the centers of the bins. They
    are calculated with the keywords `CRVAL` and `CDELT`.
    """)


@app.cell
def _(Table, fits, nb, np):
    def _cell():
        AXES = {'PDF_TEFF_LOGG': ('TEFF', 'LOGG'), 'PDF_TEFF_MET': ('TEFF', 'MET'), 'PDF_TEFF_ALPHAM': ('TEFF', 'ALPHAM'),
                'PDF_MET_ALPHAM': ('MET', 'ALPHAM'), 'PDF_MET_LOGG': ('MET', 'LOGG'), 'PDF_LOGG_MET': ('LOGG', 'ALPHAM')}
        LABELS = {'TEFF': r'log $T_{eff}$ (K)', 'LOGG': r'log $g$', 'MET': '[Fe/H]', 'ALPHAM': r'[$\alpha$/M]'}


        def read_pdfs(path):
            """Read the PDFs of a library of RSP templates.

            Parameters
            ----------
            path : str or Path
                File of templates, as given in ``rsp-file``.

            Returns
            -------
            tuple
                Dictionary ``{extension: (pdf, x, y)}`` with ``pdf`` of size (template, y, x), and the table ``PARAMETERS``.
            """
            found = {}
            with fits.open(path) as hdus:
                for name in AXES:
                    header, pdf = hdus[name].header, np.asarray(hdus[name].data, float)
                    x = header['CRVAL1'] + header['CDELT1'] * np.arange(pdf.shape[2])
                    y = header['CRVAL2'] + header['CDELT2'] * np.arange(pdf.shape[1])
                    found[name] = pdf, x, y
                parameters = Table(hdus['PARAMETERS'].data)
            return found, parameters


        pdfs, parameters = read_pdfs(nb.RSP)
        print(f'{len(parameters)} templates')
        def test_axes():
            """Compare the averages of the PDFs of each extension with the table PARAMETERS."""
            for name, (pdf, x, y) in pdfs.items():
                dx = np.median(np.abs((pdf.sum(axis=1) * x).sum(axis=1) - parameters[AXES[name][0]]))
                dy = np.median(np.abs((pdf.sum(axis=2) * y).sum(axis=1) - parameters[AXES[name][1]]))
                print(f'{name:16s} median difference with PARAMETERS:  {AXES[name][0]} {dx:.3f}   {AXES[name][1]} {dy:.3f}')


        test_axes()
        return AXES, LABELS, parameters, pdfs

    AXES, LABELS, parameters, pdfs = _cell()
    return AXES, LABELS, parameters, pdfs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The figure shows the sum of the PDFs of all the templates, i.e., the region of the parameters covered by the library,
    and the average of each template (circles). A region without templates can never be recovered by the fit. The stars of
    DESI are mainly of late and intermediate types. The few hot templates have in general high gravities, as white dwarfs
    and hot subdwarfs, and not those of the massive young stars.
    """)


@app.cell
def _(AXES, LABELS, nb, np, parameters, pdfs, plt):
    def _cell():
        def draw_density(ax, density, x, y, **options):
            """Draw a PDF as an image, relative to its maximum, with a square-root scale."""
            ax.imshow(np.sqrt(density / density.max()), extent=(x[0], x[-1], y[0], y[-1]), origin='lower', aspect='auto', **options)


        MAIN = ('PDF_TEFF_LOGG', 'PDF_TEFF_MET', 'PDF_TEFF_ALPHAM', 'PDF_MET_ALPHAM')


        def set_axes(ax, name, limits=((3.4, 4.45), (-3, 1.1), (-0.5, 1.25), (0, 8.5))):
            """Write the labels and set the limits of a panel, with the temperature and the gravity decreasing."""
            ranges = dict(zip(('TEFF', 'MET', 'ALPHAM', 'LOGG'), limits))
            for axis, parameter in zip('xy', AXES[name]):
                low, high = ranges[parameter]
                getattr(ax, f'set_{axis}label')(LABELS[parameter])
                getattr(ax, f'set_{axis}lim')(*((high, low) if parameter in ('TEFF', 'LOGG') else (low, high)))


        def plot_library():
            """Draw the sum of the PDFs of the library and the average of each template."""
            figure, axes = plt.subplots(2, 2, figsize=(14, 11))
            for ax, name in zip(axes.flat, MAIN):
                pdf, x, y = pdfs[name]
                draw_density(ax, pdf.sum(axis=0), x, y, cmap=nb.SEQ)
                ax.scatter(parameters[AXES[name][0]], parameters[AXES[name][1]], s=60, facecolor='none', edgecolor='white', lw=1.6)
                set_axes(ax, name)
            plt.show()


        plot_library()
        return MAIN, draw_density, set_axes

    MAIN, draw_density, set_axes = _cell()
    plt.gcf()
    return MAIN, draw_density, set_axes


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Which spectra have a stellar fit

    The DAP does not fit the templates to all the spectra. It does it for those with S/N > `SN_CUT` in the range
    `w-range-nl` (3750-4200 Å, S/N > 5 in the survey configuration), where the S/N is the ratio of the averages of the flux
    and of the error, without the masked pixels. **In the other spectra the coefficients and the parameters are interpolated
    from the spectra with a fit**, and therefore their PDF is not a measurement. There is no column with this information in
    the DAP file. The next cell calculates it from the MODEL file (planes `org_spec`, `error` and `mask`), with the values of
    the configuration stored in the extension `INFO`.

    In these binned data most or all of the apertures are above the limit. In the individual fibers of the same frame it is
    not so, because the S/N is approximately six times lower.
    """)


@app.cell
def _(Table, dap_file, model_file, nb, np):
    def _cell():
        def read_info(path, name):
            """Return one parameter of the configuration of a DAP product, from the extension INFO."""
            import yaml
            info = Table.read(path, hdu='INFO')
            names = [str(x).strip() for x in info['param']]
            return yaml.safe_load(str(info['value_yaml'][names.index(name)]))


        def continuum_sn(path, limits):
            """Return the S/N of the continuum used by the DAP to select the spectra with a stellar fit."""
            wave, planes = nb.read_model(path)
            used = (wave >= limits[0]) & (wave < limits[1]) & ~planes['mask']
            flux, error = (np.nanmean(np.where(used, planes[name], np.nan), axis=1) for name in ('org_spec', 'error'))
            return flux / error


        sn_cut, sn_range = float(read_info(dap_file, 'SN_CUT')), read_info(dap_file, 'w_range_nl')
        sn = continuum_sn(model_file, sn_range)
        fitted = sn > sn_cut
        print(f'S/N > {sn_cut:g} in {sn_range[0]}-{sn_range[1]} A: {fitted.sum()} of {len(sn)} spectra')
        print('S/N, percentiles 0, 50 and 100:', np.round(np.percentile(sn, [0, 50, 100]), 1))
        return fitted, sn, sn_cut, sn_range

    fitted, sn, sn_cut, sn_range = _cell()
    return fitted, sn, sn_cut, sn_range


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Coefficients

    `coefficients` returns an array with the coefficients (spectrum, template) and another one with their errors. We select
    the individual spectrum with the largest S/N, and the integrated spectrum. The text shows the templates with a
    contribution, and the averages of the extension `RSP`. The fit does not accept negative coefficients, so in general only
    a few of them are different from zero.
    """)


@app.cell
def _(Table, dap_file, fitted, integrated_file, nb, np, parameters, sn):
    def _cell():
        def coefficients(path):
            """Read the coefficients of a DAP file.

            Returns
            -------
            tuple
                Coefficients and errors, both of size (spectrum, template), and the ``id`` of each spectrum.
            """
            table = Table.read(path, hdu='COEFFS')
            table.sort(['id_fib', 'rsp'])
            size = len(set(table['rsp']))
            return (np.asarray(table['COEFF'], float).reshape(-1, size), np.asarray(table['Err.Coeff'], float).reshape(-1, size),
                    [str(x).strip() for x in table['id'][::size]])


        weights, errors, identifiers = coefficients(dap_file)
        total_weights, total_errors = coefficients(integrated_file)[:2]
        best = int(np.argmax(np.where(fitted, sn, -np.inf)))
        selected = {'Integrated': (total_weights[0], total_errors[0], nb.CORAL),
                    f'Spectrum {identifiers[best]}': (weights[best], errors[best], nb.BLUE)}
        def print_coefficients():
            """Write the templates with a contribution larger than 1% to the selected spectra."""
            for label, (weight, error, _) in selected.items():
                print(f'\n{label}\n  template  coefficient  error   log Teff  log g  [Fe/H]  [alpha/M]')
                for k in np.argsort(-weight)[:int((weight > 0.01).sum())]:
                    print(f'  {k:8d}  {weight[k]:11.3f}  {error[k]:.4f}  '
                          + '  '.join(f'{parameters[key][k]:6.2f}' for key in ('TEFF', 'LOGG', 'MET', 'ALPHAM')))


        print_coefficients()
        return best, selected

    best, selected = _cell()
    return best, selected


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. PDF of the integrated spectrum and of one aperture

    `combine` applies the equation of the introduction. The contours of the figure contain 40%, 65% and 95% of the
    probability: `enclosed_levels` orders the bins by their density, and finds the density at which the sum is equal to each
    fraction. The background is the distribution of the complete library. The PDFs of the templates have the structure of
    the individual stars, so for the contours they are smoothed with a Gaussian of $\sigma$ = 2 bins.

    The function `PDF_plot` of `lvmdap.dap_tools` makes a similar figure for one spectrum. It does not use the same
    definition of the contours, and the axes of the gravity are not inverted.
    """)


@app.cell
def _(MAIN, draw_density, gaussian_filter, np, pdfs, plt, selected, set_axes):
    def _cell():
        def combine(pdf, weight):
            """Return the sum of the PDFs of the templates weighted by the coefficients, normalized to one."""
            density = np.tensordot(weight, pdf, axes=1)
            return density / density.sum()


        def enclosed_levels(density, fractions=(0.95, 0.65, 0.40)):
            """Return the densities whose contours contain the given fractions of the probability, in increasing order."""
            ordered = np.sort(density.ravel())[::-1]
            cumulative = np.cumsum(ordered) / ordered.sum()
            return np.unique([ordered[np.searchsorted(cumulative, f)] for f in fractions])


        def plot_pdfs():
            """Draw the PDFs of the selected spectra over that of the library."""
            figure, axes = plt.subplots(2, 2, figsize=(14, 11))
            for ax, name in zip(axes.flat, MAIN):
                pdf, x, y = pdfs[name]
                draw_density(ax, pdf.sum(axis=0), x, y, cmap='Greys', vmax=2)
                for weight, _, color in selected.values():
                    density = gaussian_filter(combine(pdf, weight), 2, mode='constant')
                    ax.contourf(x, y, density, [*enclosed_levels(density), 1], colors=[color], alpha=0.25)
                    ax.contour(x, y, density, enclosed_levels(density), colors=[color], linewidths=2.2)
                set_axes(ax, name)
            for label, (_, _, color) in selected.items():
                axes[0, 0].plot([], [], color=color, lw=4, label=label)
            axes[0, 0].legend(loc='upper left')
            plt.show()


        plot_pdfs()
        return combine

    combine = _cell()
    plt.gcf()
    return (combine,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Distribution of each parameter

    The distribution of one parameter is the sum of the two-dimensional PDF along the other axis. The next figure shows the
    four of them, with the average of the PDF (dashed lines). The text compares this average,

    $$\langle x\rangle = \sum_i w_i\,\langle x\rangle_i,$$

    with the columns `Teff`, `Log_g`, `Fe` and `alpha` of the extension `RSP`. The `Teff` of the DAP is the average of
    $log\,T_{eff}$ converted to K, not the average of the temperatures. Small differences are expected because of the size
    of the bins of the PDF and of the limits of its axes.

    The width of the distribution (the standard deviation in the text) is **not** the error of the average. It includes the
    different types of stars in the spectrum and the range of parameters of the stars in each template.
    """)


@app.cell
def _(
    AXES,
    LABELS,
    Table,
    best,
    combine,
    dap_file,
    integrated_file,
    np,
    pdfs,
    plt,
    selected,
):
    def _cell():
        def marginal(parameter, weight):
            """Return the bins and the probability density of one parameter."""
            name = 'PDF_TEFF_LOGG' if parameter in ('TEFF', 'LOGG') else 'PDF_MET_ALPHAM'
            pdf, x, y = pdfs[name]
            density, first = combine(pdf, weight), AXES[name][0] == parameter
            bins = x if first else y
            return bins, density.sum(axis=0 if first else 1) / (bins[1] - bins[0])


        def averages(path, row):
            """Return the four averages of the extension RSP of one spectrum, with the temperature as a logarithm."""
            table = Table.read(path, hdu='RSP')
            return {'TEFF': np.log10(table['Teff'][row]), 'LOGG': table['Log_g'][row], 'MET': table['Fe'][row],
                    'ALPHAM': table['alpha'][row]}


        def plot_marginals():
            """Draw the distribution of each parameter, and compare the averages with the extension RSP."""
            figure, axes = plt.subplots(2, 2, figsize=(14, 9))
            dap = averages(integrated_file, 0), averages(dap_file, best)
            for ax, parameter in zip(axes.flat, LABELS):
                for (label, (weight, _, color)), values in zip(selected.items(), dap):
                    bins, density = marginal(parameter, weight)
                    step = bins[1] - bins[0]
                    mean = (bins * density).sum() * step
                    width = np.sqrt(((bins - mean) ** 2 * density).sum() * step)
                    ax.fill_between(bins, density, color=color, alpha=0.25, step='mid')
                    ax.step(bins, density, where='mid', color=color, label=label)
                    ax.axvline(mean, color=color, ls='--')
                    print(f'{parameter:7s} {label:18s} PDF {mean:6.2f}, width {width:.2f}    extension RSP {values[parameter]:6.2f}')
                ax.set(xlabel=LABELS[parameter], ylabel='Probability density', ylim=(0, None))
            axes[0, 0].set_xlim(4.45, 3.4)
            axes[0, 1].set_xlim(8.5, 0)
            axes[0, 1].legend()
            plt.show()


        plot_marginals()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. How reliable is it?

    Before the use of these distributions for a scientific analysis we should consider:

    1. **Direct fits only.** Use the spectra selected in Section 3. In the others the PDF is that of their neighbors.
    2. **S/N.** The coefficients are degenerate: different combinations of templates and dust attenuation give similar
       spectra. The S/N needed for a robust recovery is much higher than the limit of S/N=5 used to decide if a spectrum is
       fitted (see the simulations in Sánchez et al. 2025 and the notebook `sim_spec_rsp`). It is better to add the spectra
       before the fit than to average their coefficients.
    3. **`Err.Coeff` is a lower limit.** It includes the noise of the spectrum only, and not the systematic errors of the flux
       calibration, the subtraction of the sky, or the templates.
    4. **Content of the library.** In H II regions the continuum includes the nebular emission and the light of massive
       stars scattered by the dust. Neither of them is in the library. The fit describes a blue continuum with the available
       hot templates, even if their gravity and abundances have no physical meaning. **The PDFs of this example show how to use
       the products. They should not be interpreted as the stellar population of the Rosette.**
    5. **Sky.** With an over-subtracted sky the continuum is negative and the parameters have no meaning.

    The figure shows the average temperature and gravity as a function of the S/N of the continuum for all the apertures,
    separated into direct fits and interpolated values. If the variations between neighbors are larger than the errors, they
    are most likely a consequence of points 2 to 4.
    """)


@app.cell
def _(Table, dap_file, fitted, nb, np, plt, sn, sn_cut, sn_range):
    def _cell():
        def rsp_table(path):
            """Return the extension RSP of a DAP file."""
            return Table.read(path, hdu='RSP')


        def plot_against_sn(table):
            """Draw the average temperature and gravity of each spectrum as a function of the S/N of its continuum."""
            figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            for ax, name, label in zip(axes, ('Teff', 'Log_g'), (r'$T_{eff}$ (K)', r'log $g$')):
                for rows, color, text in ((fitted, nb.BLUE, 'direct fit'), (~fitted, nb.GOLD, 'interpolated')):
                    if rows.any():
                        ax.errorbar(sn[rows], np.asarray(table[name])[rows], yerr=np.asarray(table[f'e_{name}'])[rows],
                                    fmt='o', ms=9, color=color, mec='white', label=text)
                ax.axvline(sn_cut, color=nb.GREY, ls='--')
                ax.set(xlabel=f'Continuum S/N ({sn_range[0]}-{sn_range[1]} $\\AA$)', ylabel=label)
            axes[1].legend(loc='upper right')
            plt.show()


        plot_against_sn(rsp_table(dap_file))

    _cell()
    plt.gcf()


if __name__ == "__main__":
    app.run()
