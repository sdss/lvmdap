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
    # Data model of the DAP products, version 2.1.6

    This notebook describes the files written by the LVM Data Analysis Pipeline (LVM-DAP), version 2.1.6: extensions,
    columns, units and header keywords. The tables are generated from the example files, so they correspond to what the
    current code writes and not to a list written by hand. The last cell writes the same content in one HTML file. It
    replaces `datamodel/datamodel_DAP_html.ipynb`, which describes the products of version 1.

    **Example.** The Rosette nebula, exposure 30873, from the [SDSS Data Release 20](https://www.sdss.org/dr20/), binned in
    hexagonal apertures of up to 37 fibers and analyzed with the survey configuration and two kinematic components. The
    products are included in `_examples/rosette/products`.

    | File | Content |
    |---|---|
    | `LABEL.dap.fits.gz` | **DAP file**: all the measurements, one row for each spectrum |
    | `LABEL.model.fits.gz` | **MODEL file**: observed and model spectra |
    | `m_LABEL.dap.fits.gz`, `m_LABEL.model.fits.gz` | the same for the integrated spectrum of the exposure (one row) |
    | `avg_LABEL.*` | averages of the individual results |
    | `LABEL.cube.dap.fits.gz` | for the data cubes only: the same measurements as maps. See the notebook `DAP_cube` |

    **References**

    * Sánchez et al. 2025, AJ, 169, 52: [the LVM-DAP, version 1](https://doi.org/10.3847/1538-3881/ad93bb).
    * Lacerda et al. 2022: [pyFIT3D and pyPipe3D](https://arxiv.org/abs/2202.08027).
    * Drory et al. 2024: [the Local Volume Mapper](https://arxiv.org/abs/2405.01637).
    * Documentation: `docs/sphinx/source/Products.rst`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Modules and files

    `nbtools.py` contains the paths of the examples. `compact_measurement` is the function of the DAP that decides which
    columns are written in the compact profile. We use it in Section 6.
    """)


@app.cell
def _(mo):
    def _cell():
        import re
        import sys
        from collections import defaultdict
        from html import escape
        from pathlib import Path

        import numpy as np
        from astropy.io import fits
        from IPython.display import HTML

        _file = Path(globals().get('__file__', 'notebook')).resolve()
        sys.path[:0] = [str(_file.parent), str(_file.parents[1])]    # directory of nbtools.py, from Jupyter or from marimo
        __import__('sys').path.insert(0, str(mo.notebook_dir().parent))
        import nbtools as nb
        from lvmdap.production_products import compact_measurement

        dap_file = nb.PRODUCTS / 'rosette-bin.dap.fits.gz'
        model_file = nb.PRODUCTS / 'rosette-bin.model.fits.gz'
        integrated_file = nb.PRODUCTS / 'm_rosette-bin.dap.fits.gz'
        return HTML, compact_measurement, dap_file, defaultdict, escape, fits, integrated_file, model_file, nb, np, re

    HTML, compact_measurement, dap_file, defaultdict, escape, fits, integrated_file, model_file, nb, np, re = _cell()
    return (
        HTML,
        compact_measurement,
        dap_file,
        defaultdict,
        escape,
        fits,
        integrated_file,
        model_file,
        nb,
        np,
        re,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Functions and descriptions

    The FITS files store the units of only a few columns. The descriptions and the units below are those of the
    documentation, and the notebook checks in the next sections that each column of the files has one.

    * `html_table` writes a list of rows as an HTML table.
    * `extensions` lists the extensions of a file with their type and size.
    * `split_column` divides the name of a column of the emission-line tables into its parts.
    """)


@app.cell
def _(escape, fits, re):
    def _cell():
        EXTENSIONS = {
            'PRIMARY': 'Header of the input frame and keywords of the DAP. In the MODEL file it contains the spectra',
            'PT': 'Position table: coordinates, fiber, scan of components, flags of the second component and of the Gaia stars',
            'RSP': 'Stellar population: kinematics, dust attenuation and average properties of the stars',
            'COEFFS': 'Coefficient of each stellar template in each spectrum, with the properties of the template',
            'NP_ELINES': 'Emission lines, non-parametric estimate (NP): moments of the spectrum without continuum',
            'PM_ELINES': 'Emission lines, parametric estimate (PM): one Gaussian for each line. Full profile only',
            'PEK_ELINES': 'Emission lines, linked Gaussians with the instrumental resolution (PEK)',
            'BEST_ELINES': 'Emission lines, estimate selected for each line and spectrum (BEST). Recommended',
            'AVG_PARAM_STATS': 'Number of values, mean, standard deviation and error of each parameter in the field',
            'AVG_EL_FIT_QA': 'Quality of the fits of each line, averaged in the field. Full profile only',
            'BADPIX': 'Mask used in the fits (1 = not used): spectrum, wavelength',
            'MASK': 'In the MODEL file, the mask used in the fits. In the DAP file (full profile), the input mask',
            'FORCED_SEC': 'Fluxes of seven strong lines of the second component, with fixed velocity and dispersion',
            'GAIA_STARS': 'Gaia stars within the apertures: one row for each pair of star and spectrum',
            'GAIA_FIBER': 'Contribution of the Gaia stars to each spectrum',
            'GAIA_PT': 'Flags of the Gaia stars of each spectrum (integrated file)',
            'NVALID': 'Number of spectra added at each wavelength (integrated file)',
            'INFO': 'Configuration of the run: name, value, and value in YAML format',
            'ERROR': '1-sigma error of the observed spectra, in the same units'}


        def html_table(rows, header, caption=''):
            """Return an HTML table.

            Parameters
            ----------
            rows : iterable of sequences
                Content of the table, as text or numbers.
            header : sequence of str
                Names of the columns.
            caption : str
                Title of the table.

            Returns
            -------
            str
                HTML code. The special characters of the content are escaped.
            """
            head = ''.join(f'<th style="text-align:left">{escape(str(x))}</th>' for x in header)
            body = ''.join('<tr>' + ''.join(f'<td style="text-align:left">{escape(str(x))}</td>' for x in row) + '</tr>\n'
                           for row in rows)
            return f'<table><caption><b>{escape(caption)}</b></caption><thead><tr>{head}</tr></thead><tbody>\n{body}</tbody></table>\n'


        def describe(name):
            """Return the description of an extension from the first part of its name."""
            return EXTENSIONS.get(re.sub(r'_[BRI]_\d+_C\d\d$', '', name), 'not described')


        def extensions(path):
            """List the extensions of a FITS file.

            Returns
            -------
            list of tuple
                Number, name, type, size and description of each extension.
            """
            found = []
            with fits.open(path) as hdus:
                for number, hdu in enumerate(hdus):
                    if hdu.is_image:
                        size = ' x '.join(map(str, hdu.shape)) or 'header only'
                        kind = 'image'
                    else:
                        size, kind = f'{len(hdu.data)} rows, {len(hdu.columns)} columns', 'table'
                    found.append((number, hdu.name, kind, size, describe(hdu.name)))
            return found


        def split_column(name):
            """Divide the name of a column of an emission-line table.

            Parameters
            ----------
            name : str
                For example ``e_flux_Halpha_6562.85_best_C01``.

            Returns
            -------
            tuple or None
                Quantity, line, wavelength, estimator and component, or None for the columns that are not of one line.
            """
            found = re.match(r'^(.+?)_([^_]+)_(\d+\.\d+)(?:_(pm|pek|best))?_(C\d\d)$', name)
            if not found:
                return None
            quantity, line, wavelength, estimator, component = found.groups()
            return quantity, line, float(wavelength), (estimator or 'NP').upper(), component
        return extensions, html_table, split_column

    extensions, html_table, split_column = _cell()
    return extensions, html_table, split_column


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Extensions of the DAP file

    The emission lines are divided into three groups by their rest wavelength: B (below 4940 Å), R (4940-7350 Å) and I
    (above 7350 Å). They do not correspond exactly to the arms of the spectrographs. A FITS table cannot have more than 999
    columns, so a group may continue in a second table (`B_1`, `B_2`). `C01` and `C02` are the first and the second
    kinematic component. The tables NP and PEK of `C02` contain only the spectra in which it is detected, so they have fewer
    rows. `BEST` of `C02` contains all of them: where it is not detected, the strong lines have the forced fluxes.

    All the tables with one row for each spectrum contain the column `id` = `EXPOSURE.FIBERID`, e.g. `30873.3`. It should be
    used to join the tables. `lvmdap.dap_tools.read_DAP_file(file)` does it, and returns one table with all the columns.
    """)


@app.cell
def _(dap_file, extensions):
    dap_extensions = extensions(dap_file)
    if any(row[-1] == 'not described' for row in dap_extensions):
        print('Extensions without description:', [row[1] for row in dap_extensions if row[-1] == 'not described'])
    return (dap_extensions,)


@app.cell
def _(HTML, dap_extensions, dap_file, html_table):
    HTML(html_table(dap_extensions, ['HDU', 'Extension', 'Type', 'Size', 'Content'], dap_file.name))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Integrated spectrum

    The file `m_LABEL.dap.fits.gz` has the same tables with only one row. The lines are fewer, because the integrated
    spectrum is analyzed with the list of the strong lines. The extension `NVALID` is the number of spectra combined at each
    wavelength.
    """)


@app.cell
def _(HTML, extensions, html_table, integrated_file):
    HTML(html_table(extensions(integrated_file), ['HDU', 'Extension', 'Type', 'Size', 'Content'], integrated_file.name))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Header keywords

    The primary header of the DAP file is a copy of that of the input frame, with the keywords of the observation and of
    the reduction (`EXPOSURE`, `DRPVER`, ...). The DAP adds those of the next table. `WAVE HELIORV_SCI` of the input frame is
    the heliocentric correction (km s$^{-1}$). **The velocities of the DAP are in the frame of the observatory**, so this
    value should be added to compare them with other data.
    """)


@app.cell
def _(fits):
    def _cell():
        KEYWORDS = {
            'EXPOSURE': 'Number of the exposure', 'DRPVER': 'Version of the reduction (DRP)',
            'HIERARCH WAVE HELIORV_SCI': 'Heliocentric correction (km/s)',
            'BINNED': 'Fibers in a complete aperture (binned frames only)', 'BINSRC': 'Frame before the binning',
            'DAP_VER': 'Version of the DAP', 'DAP_DATE': 'Date of the version of the DAP',
            'DAP_SHA': 'Commit of the code; "-dirty" if the directory had changes',
            'PRODVER': 'Version of the format of the products', 'OUTPROF': 'Output profile: compact or full',
            'SPLITBR': 'Limit between the line tables B and R (Angstrom)',
            'SPLITRI': 'Limit between the line tables R and I (Angstrom)',
            'MWRESULT': 'Component of the Milky Way: 1 or 2', 'PILOTFIT': 'Pilot fit of the second component requested',
            'NPILOT': 'Number of spectra with a pilot fit', 'GAIASTAT': 'Status of the search of Gaia stars',
            'GAIAREL': 'Gaia data release', 'REPLAY': 'Configuration of the run, encoded. lvm-dap-info-yaml recovers the YAML'}


        def keywords(path):
            """Return the name, value (its first 40 characters) and description of the main keywords of a product."""
            found = []
            for hdu in fits.open(path):
                for name, text in KEYWORDS.items():
                    key = name.replace('HIERARCH ', '')
                    if key in hdu.header and hdu.name in ('PRIMARY', 'INFO'):
                        found.append((hdu.name, key, str(hdu.header[key])[:40], text))
            return found
        return keywords

    keywords = _cell()
    return (keywords,)


@app.cell
def _(HTML, dap_file, html_table, keywords):
    HTML(html_table(keywords(dap_file), ['Extension', 'Keyword', 'Value', 'Meaning'], 'Main keywords of the DAP file'))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Columns

    ### 5.1 Positions, stellar population and coefficients

    The next table contains the columns of `PT`, `RSP`, `COEFFS`, `FORCED_SEC` and `AVG_PARAM_STATS`, with a value from the
    first row. Some notes:

    * In `RSP`, `Teff` is in K, and in `COEFFS` the column `TEFF` is its decimal logarithm.
    * `Teff`, `Log_g`, `Fe` and `alpha` are averages of the templates weighted by light, and those with the suffix `_MW` are
      weighted by mass. `_MW` does not mean Milky Way here.
    * `med_flux` is the absolute value of the median flux density of the continuum near the normalization wavelength
      (5500 Å), and `e_med_flux` is the dispersion of the residual of the fit. If the sky was over-subtracted, the continuum
      is negative and `med_flux` does not show it. Check it in the MODEL file.
    * `gaia_frac` is the ratio between the flux expected from the Gaia stars and the fitted continuum. It can be above one.
    * Only the spectra with S/N above `SN_CUT` in the range `w-range-nl` have an individual stellar fit. In the others the
      values of `RSP` and `COEFFS` are interpolated from their neighbors.
    * `ccf_*` are the results of the cross-correlation with the stellar templates, used to measure the velocity.
    """)


@app.cell
def _(fits, np):
    def _cell():
        FLUX = '1e-16 erg/s/cm2'
        DENSITY = '1e-16 erg/s/cm2/A'
        COLUMNS = {
            'id': ('', 'Identifier: exposure and fiber (EXPOSURE.FIBERID)'), 'id_fib': ('', 'Number of the row, from 0'),
            'ra': ('deg', 'Right ascension (ICRS)'), 'dec': ('deg', 'Declination (ICRS)'),
            'mask': ('', 'True for the spectra included in the analysis'), 'fiberid': ('', 'Fiber or aperture in the SLITMAP'),
            'exposure': ('', 'Number of the exposure'),
            'ncomp_scan': ('', 'Number of components found in the scan'),
            'vcomp_scan_1': ('km/s', 'Velocity of the first component of the scan; 2 and 3 for the others'),
            'primary_seed_fallback': ('', 'The initial velocity was not obtained from its own spectrum'),
            'second': ('', 'The second component is detected'),
            'second_vel_det': ('km/s', 'Velocity of the second component at the detection'),
            'second_halpha_only': ('', 'Second component detected in Halpha only'),
            'second_nlines': ('', 'Number of lines detected in the second component'),
            'forced_status': ('', 'Result of the forced fit of the second component'),
            'gaia_star': ('', '1 if a Gaia star contributes to the spectrum; -1 if unknown'),
            'gaia_star_scat': ('', '1 if this light is above the limit of scattered light'),
            'gaia_fg_dominated': ('', '1 if the continuum is dominated by foreground stars'),
            'gaia_frac': ('', 'Flux expected from the Gaia stars relative to the fitted stellar continuum'),
            'MIN_CHISQ': ('', 'Reduced chi2 of the stellar fit'),
            'Teff': ('K', 'Effective temperature'), 'Log_g': ('dex', 'Surface gravity, log(g)'),
            'Fe': ('dex', 'Metallicity, [Fe/H]'), 'alpha': ('dex', 'Abundance of alpha elements, [alpha/M]'),
            'Av': ('mag', 'Dust attenuation of the stars'), 'z': ('', 'Redshift of the stars'),
            'redshift': ('', 'Redshift of the stars (copy of z)'), 'disp': ('km/s', 'Velocity dispersion of the stars'),
            'flux': (FLUX, 'Integrated flux of the stellar model'),
            'med_flux': (DENSITY, 'Median flux density of the continuum near 5500 A, in absolute value'),
            'e_med_flux': (DENSITY, 'Dispersion of the residual of the stellar fit'),
            'sys_vel': ('km/s', 'Velocity of the stars, c z'),
            'log_ML': ('', 'Logarithm of the mass-to-light ratio, relative to the units of the templates'),
            'log_Mass': ('', 'Logarithm of the mass, in the same relative units'),
            'ccf_vel': ('km/s', 'Velocity of the cross-correlation'), 'ccf_disp': ('km/s', 'Width of the cross-correlation'),
            'ccf_peak': ('', 'Maximum of the cross-correlation'), 'ccf_valid': ('', '1 if the cross-correlation is used'),
            'res_smooth_scale': ('Angstrom', 'Scale of the smooth residual of the continuum'),
            'res_smooth_nclip': ('', 'Pixels rejected in the smooth residual'),
            'rsp': ('', 'Number of the template, from 0'), 'TEFF': ('log10(K)', 'Effective temperature of the template'),
            'LOGG': ('dex', 'Surface gravity of the template'), 'META': ('dex', '[Fe/H] of the template'),
            'ALPHAM': ('dex', '[alpha/M] of the template'), 'COEFF': ('', 'Fraction of light of the template at 5500 A'),
            'Min.Coeff': ('', 'Coefficient of the fit without noise'), 'log(M/L)': ('', 'Mass-to-light ratio of the template'),
            'AV': ('mag', 'Dust attenuation'), 'N.Coeff': ('', 'Coefficient normalized by the total'),
            'Err.Coeff': ('', 'Error of the coefficient'),
            'forced_vel': ('km/s', 'Fixed velocity'), 'forced_disp': ('km/s', 'Fixed velocity dispersion'),
            'forced_n_anchors': ('', 'Number of spectra that define the fixed velocity and dispersion'),
            'source': ('', 'Table of the parameter'), 'parameter': ('', 'Name of the parameter'),
            'N_fibers': ('', 'Number of valid spectra'), 'N_error': ('', 'Number of valid errors'),
            'mean': ('', 'Mean'), 'std': ('', 'Standard deviation'), 'error': ('', 'Error of the mean')}


        def column_meaning(name):
            """Return the unit and the description of one column, or None if it is not in the list."""
            if name in COLUMNS:
                return COLUMNS[name]
            if name.startswith('vcomp_scan_'):
                return 'km/s', f'Velocity of the component {name[-1]} of the scan'
            if name.endswith('_forced'):
                kind = name.split('_')[0]
                text = {'flux': 'Flux of the line', 'e': 'Error of the flux of the line', 'npix': 'Number of pixels used'}[kind]
                return ('' if kind == 'npix' else FLUX), text
            if name.endswith('_MW'):
                inner = column_meaning(name[:-3])
                return inner and (inner[0], inner[1] + ', weighted by mass')
            if name.startswith('e_'):
                inner = column_meaning(name[2:])
                return inner and (inner[0], 'Error: ' + inner[1])
            return None


        def columns(path, names):
            """Return extension, column, unit, meaning and value of the first row for some tables of a DAP file.

            Raises
            ------
            KeyError
                If a column is not described in ``COLUMNS``.
            """
            found = []
            with fits.open(path) as hdus:
                for extension in names:
                    data = hdus[extension].data
                    for name in data.names:
                        meaning = column_meaning(name)
                        if meaning is None:
                            raise KeyError(f'{extension}.{name} is not described')
                        value = data[name][0]
                        found.append((extension, name, *meaning, f'{value:.5g}' if isinstance(value, np.floating) else value))
            return found
        return DENSITY, FLUX, columns

    DENSITY, FLUX, columns = _cell()
    return DENSITY, FLUX, columns


@app.cell
def _(columns, dap_file):
    main_columns = columns(dap_file, ['PT', 'RSP', 'COEFFS', 'FORCED_SEC', 'AVG_PARAM_STATS'])
    return (main_columns,)


@app.cell
def _(HTML, html_table, main_columns):
    HTML(html_table(main_columns, ['Extension', 'Column', 'Unit', 'Meaning', 'First row'], 'Columns of the main tables'))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2 Emission lines

    The columns have the name `quantity_line_wavelength[_estimator]_component`, with the wavelength in air (Å). There are
    thousands of them, so the table shows each quantity once, with the tables that contain it. The name of the estimator is
    omitted for NP. The equations are:

    $$v = c\,\left(\frac{\lambda_{obs}}{\lambda_0}-1\right), \qquad
    \sigma_{kms} = \frac{c}{\lambda_{obs}}\,\sqrt{\sigma_{obs}^2-\sigma_{LSF}^2}, \qquad
    EW = \frac{F}{F_{\lambda,cont}}$$

    with $\sigma_{obs}$ the column `disp` and $\sigma_{LSF}$ the instrumental dispersion. The extension `LSF` of the input
    frame is the FWHM, i.e., 2.355 $\sigma_{LSF}$.

    `blend` is a flag of the weak lines at the wavelength of a strong line of the other kinematic component. A quantity that could
    not be measured is NaN. It is never zero.
    """)


@app.cell
def _(DENSITY, FLUX, dap_file, defaultdict, fits, split_column):
    def _cell():
        QUANTITIES = {
            'flux': (FLUX, 'Integrated flux in the aperture of the spectrum'),
            'vel': ('km/s', 'Velocity in the frame of the observatory'),
            'disp': ('Angstrom', 'Observed dispersion (sigma), with the instrumental one'),
            'sigma_kms': ('km/s', 'Dispersion after the subtraction of the instrumental one'),
            'EW': ('Angstrom', 'Equivalent width'),
            'X_sq': ('', 'Reduced chi2 within 3 sigma of the line'),
            'RMS': (DENSITY, 'Standard deviation of the residual within 3 sigma of the line'),
            'fr': ('', 'Sum of the absolute residual relative to that of the gas flux'),
            'best_method': ('', 'Estimator selected: NP, PM or PEK'),
            'blend': ('', 'The line coincides with a strong line of the other component'),
            'rbound': ('', 'Ratio of a doublet: 0 free, 1 lower limit, 2 upper limit, -1 not a doublet'),
            'fbound': ('', 'Flux at the limit of the fit')}


        def line_columns(path):
            """Summarize the columns of the emission-line tables.

            Returns
            -------
            tuple of list
                Rows with quantity, unit, meaning and tables; and rows with the wavelength, name, group and one column of each line.
            """
            quantities, lines = defaultdict(set), {}
            with fits.open(path) as hdus:
                for hdu in hdus:
                    if '_ELINES_' not in hdu.name:
                        continue
                    for name in hdu.columns.names:
                        parts = split_column(name)
                        if parts:
                            quantity, line, wavelength, estimator, component = parts
                            quantities[quantity].add(f'{estimator} {component}')
                            lines[wavelength, line] = hdu.name.split('_')[2]
            summary = []
            for quantity, tables in quantities.items():
                plain = quantity.removeprefix('e_')
                unit, text = QUANTITIES.get(plain, ('', 'not described'))
                summary.append((quantity, unit, ('Error: ' if plain != quantity else '') + text, ', '.join(sorted(tables))))
            order = list(QUANTITIES)
            summary.sort(key=lambda row: (order.index(row[0].removeprefix('e_')) if row[0].removeprefix('e_') in order else 99,
                                          row[0].startswith('e_')))
            catalogue = [(f'{wavelength:.2f}', line, group, f'flux_{line}_{wavelength:.2f}_best_C01')
                         for (wavelength, line), group in sorted(lines.items())]
            return summary, catalogue


        line_quantities, line_list = line_columns(dap_file)
        print(f'{len(line_list)} emission lines,', ', '.join(
            f"{sum(row[2] == group for row in line_list)} in {group}" for group in 'BRI'))
        return line_list, line_quantities

    line_list, line_quantities = _cell()
    return line_list, line_quantities


@app.cell
def _(HTML, html_table, line_quantities):
    HTML(html_table(line_quantities, ['Quantity', 'Unit', 'Meaning', 'Tables'], 'Columns of the emission-line tables'))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The next table contains the strongest lines, with the name of the column of their recommended flux. The complete list is
    in the HTML file. Its source is `_legacy/emission_lines_long_list.LVM`.
    """)


@app.cell
def _(HTML, html_table, line_list):
    def _cell():
        STRONG = ('3728.82', '4101.77', '4340.49', '4363.21', '4861.36', '5006.84', '5754.59', '5875.62', '6300.30', '6562.85',
                  '6583.45', '6716.44', '6730.82', '9068.60', '9530.98')
        HTML(html_table([row for row in line_list if row[0] in STRONG], ['Wavelength (A)', 'Line', 'Group', 'Column'],
                        'Main emission lines'))

    _cell()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.3 Gaia stars

    `GAIA_STARS` contains the columns of the Gaia archive with their original names and units
    ([Gaia data model](https://gea.esac.esa.int/archive/documentation/)), and `GAIA_FIBER` their average for each spectrum,
    weighted by the light. The suffix `_wcov` is the fraction of the light with a value of this parameter. The columns added
    by the DAP are: `F*_pred`, the flux expected in each range from the magnitudes; `sep_arcsec`, the distance to the center
    of the spectrum; `light_frac`, the fraction of the light of the star within it; and `above_scat`. This annotation does
    not change the fits.
    """)


@app.cell
def _(HTML, dap_file, fits, html_table):
    def _cell():
        def names_of(path, extension):
            """Return the names of the columns of one extension as text."""
            with fits.open(path) as hdus:
                return ', '.join(hdus[extension].columns.names)


        HTML(html_table([(key, names_of(dap_file, key)) for key in ('GAIA_STARS', 'GAIA_FIBER')], ['Extension', 'Columns'],
                        'Columns of the Gaia tables'))

    _cell()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Full and compact profiles

    `lvm-dap-conf` writes two profiles (`--output-profile`). **compact** is the default and the one of the public products.
    It keeps what is needed for the scientific analysis. **full** (the default with `-d`) adds the intermediate results.
    The names are the same in both, so a program that reads the compact file also reads the full one.

    | Only in the full profile | Content |
    |---|---|
    | `PM_ELINES_*` | parametric fits, one Gaussian for each line |
    | `MASK` | input mask |
    | `AVG_EL_FIT_QA` | quality of the fits of each line |
    | `GAS_SPATIAL_SEED` | initial velocities of the gas and their origin |
    | `REFINE_QA` | joint fit of the two components, if it was requested |
    | MODEL file | `mod_joint_spec`, `gas_spec`, `res_joint_spec`, `no_gas_spec` and the models of NP and PEK |

    The planes omitted can be calculated from the others: `mod_joint_spec` is the sum of the stellar and gas models,
    `res_joint_spec` is the observed spectrum minus this model, and `no_gas_spec` is the observed spectrum minus the gas
    models. For the Rosette frame with 1754 fibers and 342 templates the DAP file has 137 MB in the
    full profile and 103 MB in the compact one, and the MODEL file 691 and 259 MB.

    The next cell asks the DAP which columns are kept in the compact tables, for one example of each type.
    """)


@app.cell
def _(HTML, compact_measurement, html_table):
    def _cell():
        def compact_examples():
            """Return, for some columns of the full profile, if they are also in the compact one."""
            names = ['flux_Halpha_6562.85', 'e_flux_Halpha_6562.85', 'vel_Halpha_6562.85', 'disp_Halpha_6562.85',
                     'sigma_kms_Halpha_6562.85', 'X_sq_Halpha_6562.85', 'RMS_Halpha_6562.85', 'fr_Halpha_6562.85',
                     'vel_w_Halpha_6562.85', 'flux_Halpha_6562.85_best', 'best_method_Halpha_6562.85_best',
                     'fbound_Halpha_6562.85_pek']
            return [(name, 'yes', 'yes' if compact_measurement(name + '_C01') or compact_measurement(name) else 'no')
                    for name in names]


        HTML(html_table(compact_examples(), ['Column (without the component)', 'Full', 'Compact'], 'Columns in each profile'))

    _cell()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. MODEL file

    The primary extension is an image (plane, spectrum, wavelength). The row of each spectrum is the same as in the tables of
    the DAP file. The name of the planes is in the keywords `NAME0`, `NAME1`, ..., and the wavelength in Å is
    $\lambda_i = CRVAL1 + CDELT1\,(i + 1 - CRPIX1)$, with $i$ from 0. The spectra have the units of the input frame
    (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$), i.e., they should be multiplied by 10$^{16}$ to compare them with the tables.
    `nbtools.read_model` reads this file.
    """)


@app.cell
def _(fits):
    def _cell():
        PLANES = {'org_spec': 'Observed spectrum', 'model_spec': 'Stellar model',
                  'gas_model_best_C01': 'Emission lines of the first component (BEST)',
                  'gas_model_best_C02': 'Emission lines of the second component (BEST)',
                  'gas_model_forced_C02': 'Forced fit of the second component; not included in the total model'}


        def planes(path):
            """Return the keyword, name and content of each plane of a MODEL file."""
            header = fits.getheader(path)
            return [(f'NAME{i}', header[f'NAME{i}'], PLANES.get(header[f'NAME{i}'], '')) for i in range(header['NAXIS3'])]
        return planes

    planes = _cell()
    return (planes,)


@app.cell
def _(HTML, extensions, html_table, model_file, planes):
    HTML(html_table(extensions(model_file), ['HDU', 'Extension', 'Type', 'Size', 'Content'], model_file.name)
         + html_table(planes(model_file), ['Keyword', 'Name', 'Content'], 'Planes of the primary extension'))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. HTML file

    Finally, we write all the tables in one HTML file, `datamodel_DAP.html`, in the output directory of the notebooks
    (`nb.OUTPUT`). It has no external files, so it can be copied to a web page. The file of the distributed documentation is
    not modified.
    """)


@app.cell
def _(
    dap_file,
    extensions,
    fits,
    html_table,
    integrated_file,
    keywords,
    line_list,
    line_quantities,
    main_columns,
    model_file,
    nb,
    planes,
):
    def _cell():
        STYLE = '''body{font:16px/1.45 sans-serif;margin:2em auto;max-width:75em;padding:0 1em;color:#222}
        table{border-collapse:collapse;margin:1.5em 0;width:100%}caption{text-align:left;font-size:1.15em;padding:.4em 0}
        th,td{border-bottom:1px solid #ddd;padding:.3em .7em;vertical-align:top;overflow-wrap:anywhere}th{background:#eef4fa}'''


        def write_html(path):
            """Write the data model of the example products in one HTML file and return its path."""
            size = ['HDU', 'Extension', 'Type', 'Size', 'Content']
            version = fits.getval(dap_file, 'DAP_VER')
            parts = [html_table(extensions(name), size, name.name) for name in (dap_file, integrated_file, model_file)]
            parts += [html_table(planes(model_file), ['Keyword', 'Name', 'Content'], 'Planes of the MODEL file'),
                      html_table(keywords(dap_file), ['Extension', 'Keyword', 'Value', 'Meaning'], 'Main keywords'),
                      html_table(main_columns, ['Extension', 'Column', 'Unit', 'Meaning', 'First row'], 'Main tables'),
                      html_table(line_quantities, ['Quantity', 'Unit', 'Meaning', 'Tables'], 'Emission-line tables'),
                      html_table(line_list, ['Wavelength (A)', 'Line', 'Group', 'Column'], 'List of emission lines')]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>LVM-DAP {version} data model'
                            f'</title><style>{STYLE}</style></head><body><h1>Data model of the LVM-DAP {version}</h1>\n'
                            + '\n'.join(parts) + '</body></html>\n', encoding='utf-8')
            return path


        html_file = write_html(nb.OUTPUT / 'datamodel_DAP.html')
        print(html_file.name, f'{html_file.stat().st_size / 1024:.0f} kB')

    _cell()


if __name__ == "__main__":
    app.run()
