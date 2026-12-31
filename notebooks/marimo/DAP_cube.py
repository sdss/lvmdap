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
    # Data cubes with the DAP

    The LVM Data Analysis Pipeline (LVM-DAP), version 2.1.6, can create a data cube from one or more frames, and analyze it
    in the same way as the individual fibers. This notebook shows the complete procedure:

    1. create the cube with `lvm-dap-3dcube-gen`,
    2. fit it with `lvm-dap-conf --in-cube`,
    3. read the product, with its extensions `PLANE_INDEX` and `SPAXEL_INDEX`,
    4. draw the maps, and
    5. test the conservation of the flux of Hα, by comparing the cube with the binned frame.

    **Example.** The Rosette nebula, exposure 30873, from the [SDSS Data Release 20](https://www.sdss.org/dr20/). To keep it
    small, the cube of the repository (`_examples/rosette/lvmCube-00030873.fits.gz`) has very large spaxels of 240 arcsec.
    For a scientific analysis use the default size, 17.65 arcsec for a single exposure, or 35.3 arcsec, the diameter
    of a fiber, to have fewer spectra. For the analysis of the Rosette with the LVM see
    [Villa-Durango et al. 2025, MNRAS, 543, 1196](https://doi.org/10.1093/mnras/staf1530).

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027).
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Documentation: `docs/sphinx/source/Products.rst` and `CLI.rst`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules and files

    `nbtools.py` contains the paths of the examples: `nb.CUBE`, `nb.FRAME` (the same exposure binned in apertures of up to 37
    fibers) and `nb.PRODUCTS`.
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

        _file = Path(globals().get('__file__', 'notebook')).resolve()
        sys.path[:0] = [str(_file.parent), str(_file.parents[1])]    # directory of nbtools.py, from Jupyter or from marimo
        __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
        import nbtools as nb
        import lvmdap.dap_tools

        nb.set_style()
        return Table, fits, nb, np, plt

    Table, fits, nb, np, plt = _cell()
    return Table, fits, nb, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Creating the cube

    The command is

    ```
    lvm-dap-3dcube-gen lvmSFrame-00030873.fits --output lvmCube-00030873.fits --spaxel-size 240 --fiber-workers 4
    ```

    It accepts several frames, to make a mosaic. Without `--spaxel-size` it uses half of the distance between fibers, with
    a maximum of 17.65 arcsec. The flux of the spaxel $s$ is

    $$F_s(\lambda) = \frac{A_{spaxel}}{A_{fiber}}\,\frac{\sum_i w_{is}\,F_i(\lambda)}{\sum_i w_{is}}, \qquad
    w_{is} = \exp\left(-\frac{d_{is}^2}{2\,\sigma_k^2}\right)$$

    where $F_i$ is the spectrum of the fiber $i$, $d_{is}$ its distance to the center of the spaxel, and $\sigma_k$ = 18.5
    arcsec. Only the fibers within a certain radius (44.4 arcsec here) are included, and only their good pixels. The
    variance is propagated with the squares of the weights. The errors of neighboring spaxels are correlated if they share
    fibers, and the cube does not contain this covariance.

    Three consequences are important:

    * **The surface brightness is preserved.** The flux corresponds to the area of the spaxel, and the space between the
      fibers is filled. Then, the sum of the cube is larger than the sum of the fibers (Section 7).
    * **The wavelengths are heliocentric**, contrary to those of the frames. The spectra are shifted before being combined.
    * With spaxels as large as those of this example, only the few fibers near the center of each one contribute. With the
      default size all of them do.

    The original frame is not in the repository, because of its size. If the file
    [`lvmSFrame-00030873.fits`](https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/1041XX/1041904/60653/lvmSFrame-00030873.fits)
    (DR20, DRP 1.2.0) is in the directory `nb.OUTPUT`, the next cell creates the cube. If not, it uses that of the repository.
    """)


@app.cell
def _(nb):
    def _cell():
        def make_cube(frame, output, size=240):
            """Create a cube from a frame with ``lvm-dap-3dcube-gen``.

            Parameters
            ----------
            frame : Path
                Frame of the DRP (lvmSFrame).
            output : Path
                Output cube.
            size : float
                Size of the spaxels in arcsec.

            Returns
            -------
            Path
                The new cube, or that of the repository if the frame does not exist.
            """
            if not frame.exists():
                print(f'{frame.name} not found: we use the cube of the repository')
                return nb.CUBE
            print(nb.run_command('lvmdap._cmdline.cube_gen:main', frame, '--output', output, '--spaxel-size', size,
                                 '--fiber-workers', 4))
            return output


        cube_file = make_cube(nb.OUTPUT / 'lvmSFrame-00030873.fits', nb.OUTPUT / 'lvmCube-00030873.fits')
        return cube_file

    cube_file = _cell()
    return (cube_file,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 Content of the cube

    | Extension | Size | Content |
    |---|---|---|
    | `FLUX` | wavelength, y, x | flux density of the spaxel (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$), with the WCS |
    | `IVAR` | wavelength, y, x | inverse of the variance |
    | `MASK` | wavelength, y, x | 1 = without data |
    | `WAVE` | wavelength | wavelength in Å, heliocentric |
    | `LSF` | wavelength, y, x | instrumental resolution, FWHM in Å |
    | `SKY` | wavelength, y, x | sky spectrum subtracted by the DRP |
    | `SLITMAP` | table | one row for each spaxel: `fiberid`, `xpix`, `ypix`, `ra`, `dec` |

    The keywords `PIXSCALE`, `KERSIGMA` and `KERRAD` contain the size of the spaxel, $\sigma_k$ and the radius, in arcsec. The
    DAP also reads the cubes of the external program 3DCubeGen, with the flux and the error in the first two
    extensions.
    """)


@app.cell
def _(cube_file, fits):
    def _cell():
        with fits.open(cube_file) as _hdus:
            for _hdu in _hdus[1:]:
                print(f"{_hdu.name:8s} {_hdu.shape if _hdu.is_image else (len(_hdu.data),)}  {_hdu.header.get('BUNIT', '')}")
            print({_key: _hdus[0].header[_key] for _key in ('PIXSCALE', 'KERSIGMA', 'KERRAD', 'SPECSYS', 'DRPVER')})

    _cell()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The next figure shows an image of the cube around Hα and [N II] (the sum of `FLUX` between 6540 and 6590 Å, without
    subtraction of the continuum), and the spectrum of the brightest spaxel (the strong lines are out of the axis). The spaxels outside the field are empty.
    """)


@app.cell
def _(cube_file, fits, nb, np, plt):
    def _cell():
        def read_cube(path):
            """Read a cube.

            Returns
            -------
            tuple
                Wavelength (Angstrom), and the flux density in units of 1e-16 erg/s/cm2/A with NaN in the masked pixels.
            """
            with fits.open(path) as hdus:
                flux = np.where(hdus['MASK'].data == 0, hdus['FLUX'].data, np.nan) * 1e16
                return np.asarray(hdus['WAVE'].data, float), flux


        def draw_map(ax, image, scale, label, cmap=nb.SEQ, limits=(None, None)):
            """Draw an image of the cube with the distance to its center in arcmin.

            Parameters
            ----------
            ax : matplotlib.axes.Axes
                Axes of the map.
            image : ndarray
                Map (y, x). The right ascension decreases with x, so the East is on the left.
            scale : float
                Size of the spaxel in arcsec.
            label : str
                Text of the color bar.
            cmap : str
                Color map.
            limits : tuple
                Minimum and maximum of the colors.
            """
            half_y, half_x = (n * scale / 120 for n in image.shape)
            ax.set_facecolor('#E6E8EB')
            drawn = ax.imshow(image, origin='lower', extent=(half_x, -half_x, -half_y, half_y), cmap=cmap, vmin=limits[0],
                              vmax=limits[1])
            ax.figure.colorbar(drawn, ax=ax, label=label, shrink=0.85)
            ax.set_xlabel(r'$\Delta$RA (arcmin)')
            ax.set_ylabel(r'$\Delta$Dec (arcmin)')


        def plot_cube(path):
            """Draw the image around Halpha and the spectrum of the brightest spaxel of a cube."""
            wave, flux = read_cube(path)
            inside = (wave > 6540) & (wave < 6590)
            image = np.where(np.isfinite(flux[inside]).any(axis=0), np.nansum(flux[inside], axis=0) * (wave[1] - wave[0]), np.nan)
            y, x = np.unravel_index(np.nanargmax(image), image.shape)
            figure, axes = plt.subplots(1, 2, figsize=(17, 6), width_ratios=(1, 1.7))
            draw_map(axes[0], np.log10(image), fits.getval(path, 'PIXSCALE'), r'log F(6540-6590 $\AA$)')
            spectrum = flux[:, y, x]
            axes[1].plot(wave, spectrum, color=nb.BLUE, lw=1)
            axes[1].set(xlabel=r'Wavelength ($\AA$)', ylabel=r'$F_\lambda$ ($10^{-16}$ erg/s/cm$^2$/$\AA$)', xlim=(wave[0], wave[-1]),
                        ylim=(0, 6 * np.nanmedian(spectrum)), title=f'Spaxel x={x}, y={y}')
            plt.show()


        plot_cube(cube_file)
        return draw_map

    draw_map = _cell()
    plt.gcf()
    return (draw_map,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Fitting the cube

    The analysis is the same as for a frame, with the option `--in-cube`. The DAP converts the cube into a list of spectra
    (one row for each spaxel with data), fits them, and finally converts the tables into maps. The commands are:

    ```
    lvm-dap-yaml-set-z lvmCube-00030873.fits.gz _legacy/gaia_rv_map.fits generic.yaml fit.yaml --nsigma 1 \
        --sigma-floor 1000 --gas-regions _legacy/gas_regions.yaml --create-missing --hvcor 0
    lvm-dap-conf lvmCube-00030873.fits.gz rosette-cube fit.yaml --in-cube --output-profile compact --fiber-workers 8
    ```

    The first one writes the ranges of velocity of the stars and of the gas in the configuration, with the survey options.
    **`--hvcor 0` is needed for the cubes**: the heliocentric correction was already applied, so its keyword does not exist
    in the header, and without this option the command stops with an error.

    The next cell uses the products of the repository. If they do not exist, it runs both commands, which takes about four
    minutes.
    """)


@app.cell
def _(cube_file, nb):
    def _cell():
        def cube_products(label='rosette-cube'):
            """Return the directory with the products of the cube, and run the DAP if they do not exist."""
            folder = nb.PRODUCTS
            if (folder / f'{label}.cube.dap.fits.gz').exists():
                return folder
            folder = nb.OUTPUT / 'cube'
            if not (folder / f'{label}.cube.dap.fits.gz').exists():
                generic = nb.write_config(folder / 'generic.yaml', output_path=str(folder))
                nb.run_command('lvmdap._cmdline.set_dap_redshift:_main', cube_file, nb.LEGACY / 'gaia_rv_map.fits', generic,
                               folder / 'fit.yaml', '--nsigma', 1, '--sigma-floor', 1000, '--gas-regions',
                               nb.LEGACY / 'gas_regions.yaml', '--create-missing', '--hvcor', 0)
                nb.run_command('lvmdap._cmdline.dap:_dap_yaml', cube_file, label, folder / 'fit.yaml', '--in-cube',
                               '--output-profile', 'compact', '--fiber-workers', 8)
            return folder


        products = cube_products()
        dap_file = products / 'rosette-cube.cube.dap.fits.gz'
        model_file = products / 'rosette-cube.model.fits.gz'
        print(', '.join(sorted(path.name for path in products.glob('*rosette-cube*.fits.gz'))))
        return dap_file, model_file

    dap_file, model_file = _cell()
    return dap_file, model_file


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Structure of the product

    In `LABEL.cube.dap.fits.gz` each table of the DAP file is an image extension with one plane for each column: (plane, y,
    x), with the WCS of the cube. The spaxels without data are NaN. The names of the columns do not change, e.g.
    `flux_Halpha_6562.85_best_C01`. They are described in the notebook `datamodel_DAP`. The indexes are:

    * `PLANE_INDEX`: one row for each plane, with `HDU` (extension), `PLANE` (from 0), `PARAMETER` (name of the column),
      `UNIT` and `ENCODING`. For the columns with text, `ENCODING` is `CATEGORY`, the plane contains a code, and the
      table `CATEGORIES` its meaning. The coefficients have the name `COEFF@rsp=N`, with N the number of the template.
    * `SPAXEL_INDEX`: one row for each analyzed spaxel, with `id`, `xpix`, `ypix`, `ra` and `dec`. The row is the one of the
      spectrum in the MODEL file, which keeps the format (plane, spectrum, wavelength).

    `CubeProduct` reads any quantity by its name, without the need of the number of the extension or of the plane.
    """)


@app.cell
def _(Table, dap_file, fits, np):
    def _cell():
        class CubeProduct:
            """Maps of a DAP cube product.

            Parameters
            ----------
            path : str or Path
                ``LABEL.cube.dap.fits.gz`` file.

            Attributes
            ----------
            index : dict
                ``{parameter: (extension, plane, encoding)}``. If a name is in more than one extension, the first is kept.
            spaxels : astropy.table.Table
                Extension ``SPAXEL_INDEX``.
            header : astropy.io.fits.Header
                Primary header.
            """

            def __init__(self, path):
                self.path = path
                with fits.open(path) as hdus:
                    planes = hdus['PLANE_INDEX'].data
                    self.index = {}
                    for row in planes:
                        self.index.setdefault(row['PARAMETER'].strip(), (row['HDU'].strip(), int(row['PLANE']),
                                                                         row['ENCODING'].strip()))
                    self.spaxels = Table(hdus['SPAXEL_INDEX'].data)
                    self.categories = Table(hdus['CATEGORIES'].data)
                    self.header = hdus[0].header.copy()
                    self.images = {hdu.name: np.asarray(hdu.data) for hdu in hdus if hdu.is_image and hdu.data is not None}

            def map(self, name):
                """Return the map (y, x) of one column of the DAP tables."""
                extension, plane, _ = self.index[name]
                return self.images[extension][plane]

            def names(self, *texts):
                """Return the names of the columns that contain all the given texts."""
                return [name for name in self.index if all(text in name for text in texts)]

            def categories_of(self, name):
                """Return the meaning ``{code: text}`` of a column with text."""
                extension, plane, _ = self.index[name]
                return {row['CODE']: str(row['VALUE']).strip() for row in self.categories
                        if str(row['HDU']).strip() == extension and row['PLANE'] == plane}

            def column(self, name):
                """Return the values of a map in the order of ``SPAXEL_INDEX``, the same as in the MODEL file."""
                return self.map(name)[self.spaxels['ypix'], self.spaxels['xpix']]


        cube = CubeProduct(dap_file)
        print(f"{len(cube.index)} planes, {len(cube.spaxels)} spaxels with data of {cube.header['CUBENX']} x {cube.header['CUBENY']}")
        print('Halpha, BEST, first component:', ', '.join(cube.names('Halpha_6562.85_best_C01')))
        print('Position of the flux:', cube.index['flux_Halpha_6562.85_best_C01'])
        print('Method:', cube.categories_of('best_method_Halpha_6562.85_best_C01'))
        return cube

    cube = _cell()
    return (cube,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Maps

    We draw the flux of Hα, its velocity, and two line ratios of the BEST measurements of the first component:

    * [S II] 6717,6731 / Hα, larger in the regions of low ionization,
    * [O III] 5007 / Hβ, larger in the regions of high ionization.

    Only the spaxels with S/N > 5 in all the lines are included. The velocities of the cube are heliocentric.
    """)


@app.cell
def _(cube, draw_map, nb, np, plt):
    def _cell():
        def flux(name, component='C01', minimum=5.0):
            """Return the BEST flux map of a line, with NaN where the S/N is below the minimum."""
            value, error = (cube.map(f'{prefix}flux_{name}_best_{component}') for prefix in ('', 'e_'))
            return np.where(value > minimum * error, value, np.nan)


        def plot_maps():
            """Draw the flux and the velocity of Halpha, and two line ratios."""
            halpha, scale = flux('Halpha_6562.85'), cube.header['PIXSCALE']
            velocity = np.where(np.isfinite(halpha), cube.map('vel_Halpha_6562.85_best_C01'), np.nan)
            sulfur = np.log10((flux('[SII]_6716.44') + flux('[SII]_6730.82')) / halpha)
            oxygen = np.log10(flux('[OIII]_5006.84') / flux('Hbeta_4861.36'))
            center = np.nanmedian(velocity)
            width = np.nanpercentile(np.abs(velocity - center), 95)
            figure, axes = plt.subplots(2, 2, figsize=(15, 11.5))
            draw_map(axes[0, 0], np.log10(halpha), scale, r'log F(H$\alpha$) ($10^{-16}$ erg/s/cm$^2$)')
            draw_map(axes[0, 1], velocity, scale, r'v(H$\alpha$) (km/s)', nb.DIV, (center - width, center + width))
            draw_map(axes[1, 0], sulfur, scale, r'log [S II]/H$\alpha$')
            draw_map(axes[1, 1], oxygen, scale, r'log [O III]/H$\beta$')
            plt.show()


        plot_maps()

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. From a spaxel to its spectrum

    The primary header of the MODEL file contains `CUBEMODE` = True and `MAPFILE`, the name of the file with the maps. To
    find the spectra of a spaxel we look for its `xpix` and `ypix` in `SPAXEL_INDEX`. The next figure shows the observed
    spectrum and the total model of the brightest spaxel. The total model is the sum of the stellar model (`model_spec`) and
    of the emission lines of the two components (`gas_model_best_C01`, `gas_model_best_C02`).

    The viewer of the repository shows any map and the spectrum of the selected spaxel:
    `python cmdline_tools/LVMview_DAP_cube.py rosette-cube.cube.dap.fits.gz`.
    """)


@app.cell
def _(cube, model_file, nb, np, plt):
    def _cell():
        def spectrum_row(x, y):
            """Return the row of the MODEL file of the spaxel (x, y)."""
            found = np.flatnonzero((cube.spaxels['xpix'] == x) & (cube.spaxels['ypix'] == y))
            if not len(found):
                raise ValueError(f'the spaxel x={x}, y={y} has no data')
            return int(found[0])


        def plot_spaxel(x, y):
            """Draw the observed spectrum and the model of one spaxel in three windows."""
            wave, planes = nb.read_model(model_file)
            row = spectrum_row(x, y)
            model = sum(planes[name][row] for name in ('model_spec', 'gas_model_best_C01', 'gas_model_best_C02') if name in planes)
            figure, axes = plt.subplots(1, 3, figsize=(19, 5.5))
            nb.windows(axes, wave, {'observed': (planes['org_spec'][row], nb.GREY), 'model': (model, nb.CORAL)},
                       [(4840, 5030), (6530, 6610), (6700, 6745)], [r'H$\beta$, [O III]', r'H$\alpha$, [N II]', '[S II]'])
            axes[0].set_ylabel(r'$F_\lambda$ ($10^{-16}$ erg/s/cm$^2$/$\AA$)')
            axes[2].legend(loc='upper left')
            plt.show()


        _y, _x = np.unravel_index(np.nanargmax(cube.map('flux_Halpha_6562.85_best_C01')), (cube.header['CUBENY'], cube.header['CUBENX']))
        print(f'Spaxel x={_x}, y={_y}: row {spectrum_row(_x, _y)} of', model_file.name)
        plot_spaxel(_x, _y)

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Conservation of the flux

    The fibers have a diameter of 35.3 arcsec and a separation of 37.0 arcsec. Therefore, they cover only a part of the
    field,

    $$f = \frac{\pi}{2\sqrt{3}}\left(\frac{35.3}{37.0}\right)^2 = 0.83,$$

    and the cube also fills the space between them. Within the area sampled by the fibers, the flux of the cube is
    expected to be 1/f = 1.21 times the sum of the fibers. This is not a loss or a gain of flux: the surface brightness is
    the same. In the Helix Nebula the measured ratio is 1.215, for an expected value of 1.211 (LVM-DAP 2.1 article, in
    preparation). The cube should not be normalized to the sum of the fibers. The line ratios are not affected.

    Then, to compare spectra of different areas we use the surface brightness,

    $$\Sigma_{cube} = \frac{F_{spaxel}}{l^2}, \qquad \Sigma_{bin} = \frac{F_{aperture}}{N\,\pi\,(35.3/2)^2}$$

    with $l$ the size of the spaxel (`PIXSCALE`) and $N$ the number of fibers of a complete aperture (keyword `BINNED`, 37).
    The fluxes of the incomplete apertures are already corrected by `lvm-dap-bin-frame` to the area of a complete one.
    The next cell compares each spaxel with the nearest aperture, if its center is closer than 111 arcsec (half of the
    diameter of an aperture).

    The two measurements do not contain the same light: the spaxel samples the central fibers and the aperture all of them.
    Thus, a dispersion between them is expected where the brightness changes within the aperture, but the ratio of the sums
    should be close to one. The velocities have to be compared in the same frame: those of the binned frame are in the frame
    of the observatory, and we add the heliocentric correction of its header (`WAVE HELIORV_SCI`).
    """)


@app.cell
def _(Table, cube, fits, nb, np, plt):
    def _cell():
        def compare_halpha(cube, binned_file, frame, radius=111.0):
            """Compare the Halpha surface brightness and velocity of the cube with those of the binned frame.

            Parameters
            ----------
            cube : CubeProduct
                Product of the cube.
            binned_file : Path
                DAP file of the binned frame.
            frame : Path
                Binned frame, needed for its header.
            radius : float
                Maximum distance between the centers, in arcsec.

            Returns
            -------
            astropy.table.Table
                One row for each spaxel with an aperture: ``x``, ``y``, distance (arcsec), surface brightness of both
                (1e-16 erg/s/cm2/arcsec2) and heliocentric velocities (km/s).
            """
            header, table = fits.getheader(frame), nb.read_table(binned_file)
            name = 'Halpha_6562.85_best_C01'
            area = header['BINNED'] * np.pi * (35.3 / 2) ** 2
            ra, dec = np.asarray(table['ra'], float), np.asarray(table['dec'], float)
            dx = (np.asarray(cube.spaxels['ra'])[:, None] - ra) * np.cos(np.radians(dec)) * 3600
            distance = np.hypot(dx, (np.asarray(cube.spaxels['dec'])[:, None] - dec) * 3600)
            nearest = distance.argmin(axis=1)
            result = Table({'x': cube.spaxels['xpix'], 'y': cube.spaxels['ypix'], 'distance': distance.min(axis=1),
                            'sb_cube': cube.column(f'flux_{name}') / cube.header['PIXSCALE'] ** 2,
                            'sb_bin': nb.values(table, f'flux_{name}')[nearest] / area,
                            'v_cube': cube.column(f'vel_{name}'),
                            'v_bin': nb.values(table, f'vel_{name}')[nearest] + header['WAVE HELIORV_SCI']})
            return result[(result['distance'] < radius) & (result['sb_cube'] > 0) & (result['sb_bin'] > 0)]


        def plot_comparison(pairs):
            """Write the statistics of the comparison and draw both quantities."""
            ratio, difference = pairs['sb_cube'] / pairs['sb_bin'], pairs['v_cube'] - pairs['v_bin']
            print(f'{len(pairs)} spaxels with an aperture')
            print(f"Ratio of the sums, cube/binned: {pairs['sb_cube'].sum() / pairs['sb_bin'].sum():.3f}")
            print('Ratio, percentiles 16, 50, 84:', np.round(np.percentile(ratio, [16, 50, 84]), 3))
            print('Velocity difference (km/s), percentiles 16, 50, 84:', np.round(np.percentile(difference, [16, 50, 84]), 2))
            figure, axes = plt.subplots(1, 2, figsize=(15, 6.5))
            for ax, name, color in ((axes[0], 'sb', nb.CORAL), (axes[1], 'v', nb.BLUE)):
                x, y = (np.log10(pairs[f'{name}_{k}']) if name == 'sb' else pairs[f'{name}_{k}'] for k in ('bin', 'cube'))
                limits = (min(x.min(), y.min()), max(x.max(), y.max()))
                ax.plot(limits, limits, color=nb.GREY)
                ax.scatter(x, y, s=90, color=color, edgecolor='white')
            axes[0].set(xlabel=r'log $\Sigma(H\alpha)$, binned frame', ylabel=r'log $\Sigma(H\alpha)$, cube')
            axes[1].set(xlabel=r'v(H$\alpha$), binned frame (km/s)', ylabel=r'v(H$\alpha$), cube (km/s)')
            plt.show()


        comparison = compare_halpha(cube, nb.PRODUCTS / 'rosette-bin.dap.fits.gz', nb.FRAME)
        plot_comparison(comparison)

    _cell()
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the default size of the spaxels the agreement with the individual fibers is much better. For the complete frame of
    the Rosette with spaxels of 35.3 arcsec the median ratio between the flux of the cube and that of the fibers is 1.008,
    with the percentiles 16 and 84 at 0.999 and 1.017, after the correction by the ratio of the areas (1.273). The difference
    between the velocities is +0.1 km s$^{-1}$ (LVM-DAP 2.1 article, in preparation, analysis of a different reduction of the
    same exposure).

    ## 8. Writing one map

    Finally, we write one map in a FITS file with its WCS, to be opened with other programs, such as
    [DS9](https://sites.google.com/cfa.harvard.edu/saoimageds9). The WCS of the two spatial axes is in the header of each
    extension.
    """)


@app.cell
def _(cube, fits, nb):
    def _cell():
        def write_map(name, path):
            """Write one map of the cube product in a FITS file with the celestial WCS.

            Parameters
            ----------
            name : str
                Column of the DAP tables.
            path : Path
                Output file. It is replaced if it exists.
            """
            from astropy.wcs import WCS
            extension, _, _ = cube.index[name]
            header = WCS(fits.getheader(cube.path, extension)).celestial.to_header()
            header['PARAM'] = name
            path.parent.mkdir(parents=True, exist_ok=True)
            fits.writeto(path, cube.map(name), header, overwrite=True)
            return path


        print('Written:', write_map('flux_Halpha_6562.85_best_C01', nb.OUTPUT / 'rosette-cube_Halpha.fits').name)

    _cell()


if __name__ == "__main__":
    app.run()
