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
    # Interactive view of the frames and of the DAP models

    This notebook shows a map of the field together with the spectrum of one fiber or aperture, for

    * a frame of the Data Reduction Pipeline (`lvmSFrame`, native or binned), and
    * the products of the LVM Data Analysis Pipeline (LVM-DAP), version 2.1.6.

    It replaces the notebooks `LVMview`, `LVMview_CFrame`, `LVMview_SFrame` and `LVMview_DAP_model`. First, each view is a
    function that draws a normal figure. After that, the same functions are used with controls to select the spectrum: with
    `ipywidgets` in the Jupyter version, and with `mo.ui` in the [marimo](https://marimo.io) version
    (`notebooks/marimo/LVMview.py`).

    There are complete viewers to be run in the terminal: `cmdline_tools/LVMview_SFrame.py`,
    `cmdline_tools/LVMview_DAP_model.py` and `cmdline_tools/LVMview_DAP_cube.py` (`docs/sphinx/source/CLI.rst`). For the public
    products of the Data Release 20 there is also the web page [LVMvis](https://dr20.sdss.org/lvmvis/).

    **Example.** The Rosette nebula, exposure 30873, from the [SDSS Data Release 20](https://www.sdss.org/dr20/), binned in
    hexagonal apertures of up to 37 fibers (`_examples/rosette`). See
    [Villa-Durango et al. 2025, MNRAS, 543, 1196](https://doi.org/10.1093/mnras/staf1530) for the analysis of this nebula.

    **References**

    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027).
    * Documentation: `docs/sphinx/source/InputFormat.rst` (frames) and `docs/sphinx/source/Products.rst` (products).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules

    To use the notebook with other data, change `frame_file`, `dap_file` and `model_file`. The frame can be a native
    `lvmSFrame` or one written by `lvm-dap-bin-frame`.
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


@app.cell
def _(nb):
    frame_file = nb.FRAME
    dap_file = nb.PRODUCTS / 'rosette-bin.dap.fits.gz'
    model_file = nb.PRODUCTS / 'rosette-bin.model.fits.gz'
    return dap_file, frame_file, model_file


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Reading the frame

    An `lvmSFrame` contains one row for each fiber in the extensions

    | Extension | Content |
    |---|---|
    | `FLUX` | sky-subtracted and flux-calibrated spectra, erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$ |
    | `IVAR` | inverse of the variance |
    | `MASK` | samples that must not be used (values different from zero) |
    | `WAVE` | wavelength in Å |
    | `LSF` | instrumental resolution, as the FWHM in Å |
    | `SKY` | sky spectrum that was subtracted |
    | `SLITMAP` | table with the properties of the fibers: `fiberid`, `targettype`, `ra`, `dec`, `fibstatus` |

    `read_frame` keeps the good science fibers only (`targettype` 'science' and `fibstatus` 0), and multiplies the fluxes by
    10$^{16}$, as the DAP does. The masked samples become NaN.
    """)


@app.cell
def _(frame_file, np):
    def _cell():
        from astropy.io import fits
        from astropy.table import Table


        def read_frame(path):
            """Read the good science fibers of an LVM frame.

            Parameters
            ----------
            path : str or Path
                ``lvmSFrame`` file, native or binned.

            Returns
            -------
            dict
                ``wave``, the arrays ``flux``, ``error``, ``sky`` (1e-16 erg/s/cm2/A) and ``lsf`` (FWHM in A), and the table
                ``fibers``.
            """
            with fits.open(path) as hdus:
                fibers = Table(hdus['SLITMAP'].data)
                good = (np.char.strip(np.asarray(fibers['targettype']).astype(str)) == 'science') & (np.asarray(fibers['fibstatus']) == 0)
                flux, ivar, sky, resolution = (np.asarray(hdus[name].data[good], float) for name in ('FLUX', 'IVAR', 'SKY', 'LSF'))
                bad = (np.asarray(hdus['MASK'].data[good]) != 0) | ~(ivar > 0)
                wavelength = np.asarray(hdus['WAVE'].data, float)
            error = 1e16 / np.sqrt(np.where(bad, np.nan, ivar))
            return {'wave': wavelength, 'flux': np.where(bad, np.nan, flux * 1e16), 'error': error, 'sky': sky * 1e16,
                    'lsf': resolution, 'fibers': fibers[good]}


        frame = read_frame(frame_file)
        print(f'{len(frame["fibers"])} good science spectra, {frame["wave"][0]:.0f}-{frame["wave"][-1]:.0f} A')
        return fits, frame

    fits, frame = _cell()
    return fits, frame


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. View of the frame

    `frame_view` draws three panels:

    1. the map of the flux in the selected wavelength window, with the selected spectrum marked with a circle,
    2. the complete spectrum with its error. The band is the window of the map, and
    3. the window, with the sky spectrum divided by a factor to be compared with the signal. A strong residual at the
       position of a sky line is not a real emission line.

    The flux of the map is the sum of the samples without the subtraction of the continuum. The first call shows the brightest
    spectrum around H$\alpha$ and [N II].
    """)


@app.cell
def _(frame, nb, np, plt):
    def _cell():
        def mark(ax, table, k):
            """Mark the position of the row ``k`` in a map of ``nb.field_map``."""
            ra, dec = np.asarray(table['ra'], float), np.asarray(table['dec'], float)
            ax.plot((ra[k] - np.nanmean(ra)) * np.cos(np.radians(np.nanmean(dec))) * 60, (dec[k] - np.nanmean(dec)) * 60, 'o',
                    ms=26, mfc='none', mec='white', mew=4)
            ax.plot((ra[k] - np.nanmean(ra)) * np.cos(np.radians(np.nanmean(dec))) * 60, (dec[k] - np.nanmean(dec)) * 60, 'o',
                    ms=26, mfc='none', mec='black', mew=1.5)


        def frame_view(k, center=6563.0, width=60.0):
            """Draw the map and one spectrum of the frame.

            Parameters
            ----------
            k : int
                Row of the spectrum, among the good science fibers.
            center, width : float
                Center and complete width of the window, in Angstrom.

            Returns
            -------
            matplotlib.figure.Figure
                The figure.
            """
            w, inside = frame['wave'], abs(frame['wave'] - center) <= width / 2
            figure, axs = plt.subplot_mosaic([['map', 'all'], ['map', 'zoom']], figsize=(21, 9.5), width_ratios=(1, 1.35))
            flux_map = np.nansum(frame['flux'][:, inside], axis=1) * np.median(np.diff(w))
            nb.field_map(axs['map'], frame['fibers'], flux_map, r'log F [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$]', log=True)
            mark(axs['map'], frame['fibers'], k)
            axs['map'].set_title(f'{center - width / 2:.0f}-{center + width / 2:.0f} ' + r'$\AA$')
            axs['all'].plot(w, frame['flux'][k], color='black', lw=1, label='Flux')
            axs['all'].plot(w, frame['error'][k], color=nb.CORAL, lw=1, label='Error')
            axs['all'].axvspan(center - width / 2, center + width / 2, color=nb.GOLD, alpha=0.3)
            axs['all'].set_yscale('symlog', linthresh=1.001 * float(10 ** np.floor(np.log10(10 * np.nanmedian(frame['error'][k])))))
            axs['all'].set_xlim(w[0], w[-1])
            axs['all'].legend(ncol=2, loc='upper left')
            axs['all'].set_title(f'Row {k}, fiberid {frame["fibers"]["fiberid"][k]}')
            peak, sky_peak = np.nanmax(frame['flux'][k][inside]), np.nanmax(frame['sky'][k][inside])
            factor = max(1.0, float(sky_peak / peak)) if peak > 0 else 1.0
            nb.windows([axs['zoom']], w, {'Flux': (frame['flux'][k], 'black'), f'Sky/{factor:.0f}' if factor > 1 else 'Sky': (frame['sky'][k] / factor, nb.BLUE)},
                       [(center - width / 2, center + width / 2)])
            axs['zoom'].legend(loc='upper left')
            axs['zoom'].set_ylabel(r'10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$')
            return figure


        near_halpha = abs(frame['wave'] - 6563) < 5
        brightest = int(np.nanargmax(np.nansum(frame['flux'][:, near_halpha], axis=1)))
        _ = frame_view(brightest)
        return brightest, frame_view, mark

    brightest, frame_view, mark = _cell()
    plt.gcf()
    return brightest, frame_view, mark


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. View of the DAP products

    The DAP file is read as one table (`nb.read_table`) and the MODEL file as a dictionary of planes (`nb.read_model`). The
    table is sorted by `id` as a text (30873.1, 30873.10, 30873.11...), and `read_in_order` returns it to the order of the extension
    `PT`, which is the one of the planes and of the good science fibers of the frame. The planes used here are `org_spec` (observed), `model_spec` (stars), `gas_model_best_C01` and
    `gas_model_best_C02` (gas).

    `dap_view` draws:

    1. the map of any column of the table, by default the flux of H$\alpha$ of the first component,
       `flux_Halpha_6562.85_best_C01`. The columns of velocity are drawn with the color map *coolwarm*, centered at their median,
    2. the observed spectrum, the stellar model and the complete model, and
    3. the window, with the residual displaced below the spectrum.

    In the title there are the flux, the velocity and the observed dispersion (Å) of H$\alpha$. The velocity is in the observed frame. To
    obtain the heliocentric one, add the column `HVCOR`.
    """)


@app.cell
def _(dap_file, fits, mark, model_file, nb, np, plt):
    def _cell():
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


        dap = read_in_order(dap_file)
        wave, planes = nb.read_model(model_file)


        def dap_view(k, column='flux_Halpha_6562.85_best_C01', center=6563.0, width=60.0):
            """Draw the map of one column and the spectrum with its models.

            Parameters
            ----------
            k : int
                Row of the spectrum.
            column : str
                Column of the map.
            center, width : float
                Center and complete width of the window, in Angstrom.

            Returns
            -------
            matplotlib.figure.Figure
                The figure.
            """
            figure, axs = plt.subplot_mosaic([['map', 'all'], ['map', 'zoom']], figsize=(21, 9.5), width_ratios=(1, 1.35))
            quantity = nb.values(dap, column)
            if column.startswith('vel_'):
                middle = np.nanmedian(quantity)
                limit = max(np.nanpercentile(abs(quantity - middle), 95), 1e-3)
                nb.field_map(axs['map'], dap, quantity, r'km s$^{-1}$', nb.DIV, middle - limit, middle + limit)
            else:
                nb.field_map(axs['map'], dap, quantity, 'log value' if column.startswith('flux_') else 'Value', log=column.startswith('flux_'))
            mark(axs['map'], dap, k)
            axs['map'].set_title(column, fontsize=17)
            stars, observed = planes['model_spec'][k], planes['org_spec'][k]
            complete = stars + sum(np.nan_to_num(planes[name][k]) for name in ('gas_model_best_C01', 'gas_model_best_C02') if name in planes)
            axs['all'].plot(wave, observed, color='black', lw=1, label='Observed')
            axs['all'].plot(wave, complete, color=nb.CORAL, lw=1, label='Stars + gas')
            axs['all'].plot(wave, stars, color=nb.BLUE, lw=2, label='Stars')
            axs['all'].axvspan(center - width / 2, center + width / 2, color=nb.GOLD, alpha=0.3)
            axs['all'].set_yscale('symlog', linthresh=1.001 * float(10 ** np.floor(np.log10(10 * np.nanmedian(planes['error'][k])))))
            axs['all'].set_xlim(wave[0], wave[-1])
            axs['all'].legend(ncol=3, loc='upper left')
            flux, velocity, dispersion = (nb.values(dap, f'{q}_Halpha_6562.85_best_C01')[k] for q in ('flux', 'vel', 'disp'))
            axs['all'].set_title(rf'Row {k}: F(H$\alpha$) = {flux:.3g}, v = {velocity:.1f} km/s, $\sigma_{{obs}}$ = {dispersion:.2f} $\AA$')
            peak = np.nanmax(np.where(abs(wave - center) <= width / 2, observed, np.nan))
            nb.windows([axs['zoom']], wave, {'Observed': (observed, 'black'), 'Stars + gas': (complete, nb.CORAL),
                                             'Residual': (observed - complete - 0.15 * peak, nb.GREEN)}, [(center - width / 2, center + width / 2)])
            axs['zoom'].axhline(-0.15 * peak, color=nb.GREY, lw=1, zorder=0)
            axs['zoom'].legend(loc='upper left')
            axs['zoom'].set_ylabel(r'10$^{-16}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$')
            return figure


        _ = dap_view(int(np.nanargmax(nb.values(dap, 'flux_Halpha_6562.85_best_C01'))))
        return dap, dap_view

    dap, dap_view = _cell()
    plt.gcf()
    return dap, dap_view


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Interactive controls

    The next cells connect the controls with the two functions:

    * **Spectrum**: row of the frame or of the DAP products,
    * **Column**: quantity of the map of the DAP products, and
    * **Line**: center of the window.

    The controls need a running kernel. They do not work in the preview of the notebook in GitHub. The labels of the lines and
    the columns of the map are defined first. More of them can be added to the lists.
    """)


@app.cell
def _(dap):
    line_centers = {'Halpha + [NII]': 6563.0, '[OII] 3726,3729': 3727.5, 'Hbeta': 4861.36, '[OIII] 5007': 5006.84,
                    '[OI] 6300': 6300.3, '[SII] 6716,6731': 6723.5, '[SIII] 9531': 9530.98}
    map_columns = [name for name in ('flux_Halpha_6562.85_best_C01', 'vel_Halpha_6562.85_best_C01', 'disp_Halpha_6562.85_best_C01',
                                     'flux_[OIII]_5006.84_best_C01', 'flux_[NII]_6583.45_best_C01', 'flux_[SII]_6716.44_best_C01',
                                     'flux_Halpha_6562.85_best_C02', 'Av_st', 'med_flux_st') if name in dap.colnames]
    return line_centers, map_columns


@app.cell
def _(brightest, dap, line_centers, map_columns, mo):
    spectrum_control = mo.ui.slider(0, len(dap) - 1, value=brightest, label='Spectrum', show_value=True, debounce=True)
    column_control = mo.ui.dropdown(map_columns, value=map_columns[0], label='Column')
    line_control = mo.ui.dropdown(line_centers, value='Halpha + [NII]', label='Line')
    width_control = mo.ui.slider(20, 400, step=10, value=60, label='Width (Å)', show_value=True, debounce=True)
    mo.vstack([mo.hstack([spectrum_control, width_control], justify='start'),
               mo.hstack([line_control, column_control], justify='start')])
    return column_control, line_control, spectrum_control, width_control


@app.cell
def _(frame, frame_view, line_control, spectrum_control, width_control):
    frame_view(min(spectrum_control.value, len(frame['fibers']) - 1), line_control.value, width_control.value)


@app.cell
def _(column_control, dap_view, line_control, spectrum_control, width_control):
    dap_view(spectrum_control.value, column_control.value, line_control.value, width_control.value)


if __name__ == "__main__":
    app.run()
