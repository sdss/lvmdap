"""Offline Gaia catalogue and per-exposure fiber matching.

These routines compute angular separations, aperture fractions, and per-fiber
foreground diagnostics from the Gaia catalogue.
"""
from functools import lru_cache

import numpy as np
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.stats import ncx2

G_ZERO = 2.5e7  # 10^-16 erg s^-1 cm^-2 Å^-1
BANDS = ((3700, 4500), (4500, 5500), (6000, 6800), (8000, 9000))
FLUX = tuple(f'F{lo}_{hi}' for lo, hi in BANDS)
REF = FLUX[2]
SOURCE_COLUMNS = ('source_id ra dec phot_g_mean_mag phot_bp_mean_mag phot_rp_mean_mag bp_rp '
                  'parallax parallax_error pmra pmdec ruwe radial_velocity radial_velocity_error '
                  'has_xp_continuous phot_variable_flag non_single_star').split()
PHYSICAL = ('teff_gspphot logg_gspphot mh_gspphot distance_gspphot ag_gspphot '
            'azero_gspphot ebpminrp_gspphot teff_gspspec logg_gspspec mh_gspspec '
            'feh_gspspec alphafe_gspspec').split()
AP_COLUMNS = [k+s for k in PHYSICAL for s in ('', '_lower', '_upper')] + ['flags_gspspec']
RADIUS_DEG = 15.1/60 + 1/60
FIBER_RADIUS = 17.65  # native LVM fiber aperture radius, arcsec


def fiber_radii(lvm_file, fiberids, radius=FIBER_RADIUS):
    """Aperture radius of each spectrum, in arcseconds.

    Owner 2026-12-19: the Gaia match uses the actual size of each spectrum's aperture. A binned
    frame (SLITMAP column ``nmember``) gets the equal-area radius ``radius * sqrt(nmember)``;
    unbinned frames, rows without a valid ``nmember`` and unreadable files keep ``radius``.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM frame whose SLITMAP describes the spectra.
    fiberids : array-like
        Fiber (or bin) identifiers of the spectra, in output order.
    radius : float
        Native fiber aperture radius in arcseconds. Defaults to ``FIBER_RADIUS``.

    Returns
    -------
    numpy.ndarray
        One aperture radius per spectrum, in arcseconds.
    """
    fiberids = np.asarray(fiberids)
    out = np.full(len(fiberids), float(radius))
    try:
        from astropy.io import fits
        with fits.open(lvm_file) as hdus:
            slit = hdus['SLITMAP'].data
            if 'nmember' not in slit.columns.names:
                return out
            members = dict(zip(np.asarray(slit['fiberid']).tolist(),
                               np.asarray(slit['nmember'], dtype=float).tolist()))
    except Exception:
        return out
    n = np.array([members.get(f, np.nan) for f in fiberids.tolist()], dtype=float)
    valid = np.isfinite(n) & (n >= 1)
    out[valid] = float(radius) * np.sqrt(n[valid])
    return out


def unit_vectors(ra, dec):
    """Convert sky angles in degrees to Cartesian unit vectors.

    Returns a vector with three Cartesian components per input position.

    Parameters
    ----------
    ra : float or array-like
        Right ascension in degrees.
    dec : float or array-like
        Declination in degrees.

    Returns
    -------
    numpy.ndarray, shape (n_position, 3)
        Cartesian unit vectors in x, y, z order.
    """
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)))


def chord(degrees):
    """Convert an angular separation in degrees to a unit-sphere chord.

    The result is used as a radius for a Cartesian sky search.

    Parameters
    ----------
    degrees : float
        Angular separation in degrees.

    Returns
    -------
    float
        Chord length on the unit sphere.
    """
    return 2*np.sin(np.deg2rad(degrees)/2)


@lru_cache(maxsize=1)
def aperture_lookup():
    """Construct the aperture throughput interpolation table.

    The table relates a displaced seeing profile to enclosed light.

    Returns
    -------
    scipy.interpolate.RegularGridInterpolator
        Aperture throughput as a function of normalized separation and radius.
    """
    relative_offset = np.linspace(-10., 10., 2001)
    radius = np.linspace(0., 100., 2001)
    values = np.empty((len(relative_offset),len(radius)),dtype=np.float32)
    for start in range(0,len(relative_offset),100):
        block = slice(start,start+100)
        offset = np.maximum(relative_offset[block,None]+radius[None,:],0.)
        values[block] = ncx2.cdf(radius[None,:]**2,2,offset**2)
    return RegularGridInterpolator((relative_offset, radius), values)


def light_fraction(sep, radius, seeing):
    """Evaluate the fraction of light inside a fiber aperture.

    Separation, radius and seeing are supplied in arcseconds.

    Parameters
    ----------
    sep : array-like
        Star-to-fiber angular offsets in arcseconds.
    radius : float or array-like
        Angular fiber aperture radius in arcseconds (one value or one per separation).
    seeing : float
        Seeing FWHM in arcseconds.

    Returns
    -------
    array-like
        Fraction of source light entering each fiber aperture.

    Notes
    -----
    Apertures larger than the lookup domain (radius > 100 seeing sigma, e.g. binned
    apertures) use the value at 100 sigma for the same edge offset: at that size the aperture
    edge is straight on the scale of the seeing profile.
    """
    sigma = seeing/np.sqrt(8*np.log(2))
    radius = np.asarray(radius, dtype=float)
    offset, r = np.broadcast_arrays(np.asarray(sep)/sigma-radius/sigma, radius/sigma)
    points = np.stack((np.clip(offset,-10,10), np.minimum(r, 100.)),axis=-1)
    return aperture_lookup()(points)


def pairs(fibers, stars, radius, seeing):
    """Find Gaia star and fiber pairs with overlapping light.

    Returns index arrays for the candidates together with separations and aperture
    fractions.

    Parameters
    ----------
    fibers : astropy.table.Table
        Pointing rows with RA and Dec in degrees.
    stars : astropy.table.Table
        Gaia catalogue rows with RA and Dec in degrees.
    radius : float or array-like
        Fiber aperture radius in arcseconds: one value, or one per fiber row (binned
        frames, see ``fiber_radii``).
    seeing : float
        Seeing FWHM in arcseconds.

    Returns
    -------
    tuple of numpy.ndarray
        Aligned 1D fiber indices, Gaia row indices, separations in arcseconds and enclosed
        fractions for the accepted matches. No matches produce empty arrays.

    Raises
    ------
    ValueError
        Reported for ``Fiber radius and seeing must be positive and finite``.
    """
    radius = np.broadcast_to(np.asarray(radius, dtype=float), (len(fibers),))
    if (not np.isfinite(seeing) or seeing <= 0 or not np.all(np.isfinite(radius))
            or np.any(radius <= 0)):
        raise ValueError('Fiber radius and seeing must be positive and finite')
    f = unit_vectors(fibers['ra'], fibers['dec'])
    s = unit_vectors(stars['ra'], stars['dec'])
    fi = np.flatnonzero(np.isfinite(f).all(axis=1))
    si = np.flatnonzero(np.isfinite(s).all(axis=1))
    limit = (radius+3*seeing)/3600  # degrees, per fiber row
    neighborhoods = cKDTree(s[si]).query_ball_point(f[fi], chord(limit[fi]))
    counts = np.fromiter(map(len, neighborhoods), dtype=np.intp, count=len(fi))
    if not np.any(counts):
        empty = np.empty(0,np.intp)
        return empty, empty, empty.astype(float), empty.astype(float)
    fiber = np.repeat(fi,counts)
    star = si[np.concatenate(neighborhoods).astype(np.intp)]
    distance = np.linalg.norm(f[fiber]-s[star],axis=1)
    sep = np.rad2deg(2*np.arcsin(distance/2))*3600
    frac = light_fraction(sep, radius[fiber], seeing)
    keep = (frac >= .01) & (sep < limit[fiber]*3600)
    return fiber[keep],star[keep],sep[keep],frac[keep]


def limits(flux, error, bad):
    """Estimate per-fiber continuum detection limits.

    The flux, error and mask share the input RSS layout.

    Parameters
    ----------
    flux : array-like
        Sampled flux density on the input wavelength grid, in the input spectral units.
    error : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : ndarray of bool
        Invalid spectral samples, aligned with the flux array.

    Returns
    -------
    tuple
        Continuum level and detection statistics for the fiber.
    """
    valid = ~bad & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    values = np.where(valid, flux, np.nan)
    n = valid.sum(axis=1)
    continuum = np.full(len(n), np.nan)
    good = n > 0
    continuum[good] = np.nanmedian(values[good], axis=1)
    if not good.any():
        return continuum, dict(F_stat=np.nan, F_scat=np.nan, G_lim_stat=np.nan, G_lim_scat=np.nan)
    stat = 3*np.median(np.nanmedian(np.where(valid[good], error[good], np.nan), axis=1)/np.sqrt(n[good]))
    faint = continuum[good & (continuum <= np.nanquantile(continuum,.9))]
    scat = 3*1.4826*np.median(abs(faint-np.median(faint)))
    mag = lambda f: -2.5*np.log10(f/G_ZERO) if f > 0 else np.nan
    return continuum, dict(F_stat=stat, F_scat=scat, G_lim_stat=mag(stat), G_lim_scat=mag(scat))


def values(table, col):
    """Read one catalogue column as floating-point values.

    Masked entries are filled with NaN.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    col : str
        Catalogue field to read with missing values handled.

    Returns
    -------
    numpy.ndarray, shape (n_row,)
        Column values as floats. A missing column or masked entries are represented by NaN.
    """
    return np.ma.asarray(table[col], dtype=float).filled(np.nan) if col in table.colnames else np.full(len(table), np.nan)


def cloud_members(table):
    """Classify catalogue astrometry against the Cloud criteria.

    Returns membership masks used by the foreground annotation.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.

    Returns
    -------
    ndarray of bool
        Source membership flags in catalogue order.
    """
    star = unit_vectors(table['ra'], table['dec'])
    out = np.full(len(table), 'unknown', dtype='U7')
    par, er, pmra, pmdec = (values(table,k) for k in ('parallax','parallax_error','pmra','pmdec'))
    for name, ra, dec, radius, mx, my, r in (
        ('LMC',81.28,-69.78,12,1.85,.30,1.5), ('SMC',13.19,-72.83,6,.69,-1.24,1.)):
        inside = np.linalg.norm(star-unit_vectors([ra],[dec]),axis=1) < chord(radius)
        pm = np.hypot(pmra-mx,pmdec-my)
        nearby = (er > 0) & (par >= 5*er)
        weak = (er > 0) & (par < 5*er)
        out[inside & (nearby | (pm >= r))] = 'MW'
        out[inside & weak & (pm < r)] = name
    return out


def match(fibers, stars, continuum, stat, scat, radius=17.65, seeing=2., dominated=.5,
          *, predict_pairs=None):
    """Combine Gaia foreground matches and predicted aperture flux per fiber.

    The output records star pairs and per-fiber contamination summaries.

    Parameters
    ----------
    fibers : astropy.table.Table
        Catalogue rows used to associate sources with science fibers.
    stars : astropy.table.Table
        Catalogue rows used to associate sources with science fibers.
    continuum : array-like
        Stellar continuum on the observed grid in input flux-density units, one spectrum per
        fitted fiber.
    stat : array-like
        Statistical detection limit per fiber in flux-density units.
    scat : array-like
        Scatter-based detection limit per fiber in flux-density units.
    radius : float or array-like
        Angular fiber aperture radius in arcseconds, one value or one per fiber row.
        Defaults to ``17.65``.
    seeing : float
        Seeing FWHM in arcseconds. Defaults to ``2.0``.
    dominated : float
        Fractional contribution threshold for marking a star-dominated fiber. Defaults to
        ``0.5``.
    predict_pairs : callable
        Predict stellar contributions for matched fiber and source indices. Defaults to
        ``None``.

    Returns
    -------
    tuple of astropy.table.Table
        One table per matched star-fiber pair and one table per pointing-table fiber.
    """
    fi, si, sep, light = pairs(fibers, stars, radius, seeing)
    if predict_pairs is None:
        bands = np.empty((0, len(BANDS)))
        methods = np.empty(0, dtype='U24')
    else:
        bands, methods = predict_pairs(fi, si)
    predicted = bands * light[:, None]
    pred = predicted[:, FLUX.index(REF)]
    include = np.isfinite(pred) & (pred > 0) & (pred >= stat)
    recorded = include | ~np.isfinite(pred)
    pf, ps = fi[recorded], si[recorded]
    pair = {k: np.asarray(fibers[k])[pf] for k in ('id', 'fiberid')}
    pair.update({k: np.asarray(stars[k])[ps] for k in stars.colnames if k not in FLUX})
    pair.update({key+'_pred': predicted[recorded, j] for j, key in enumerate(FLUX)})
    pair.update(sep_arcsec=sep[recorded], light_frac=light[recorded],
                above_scat=pred[recorded] >= scat, flux_source=methods[recorded])
    fi, si, light, weight = (a[include] for a in (fi, si, light, pred))
    above = weight >= scat
    count = lambda w=None: np.bincount(fi, weights=w, minlength=len(fibers))
    total = count(weight)
    identified = total > 0
    def divide(num, denom):
        """Divide a flux estimate by its matching continuum estimate.

        Undefined ratios retain the missing-value convention used in the Gaia diagnostics.

        Parameters
        ----------
        num : array-like
            Numerator or denominator per science fiber.
        denom : array-like
            Numerator or denominator per science fiber.

        Returns
        -------
        array-like
            Per-fiber ratios with NaN at invalid denominators.
        """
        return np.divide(num, denom, out=np.full(len(fibers),np.nan), where=denom>0)
    member = (np.asarray(stars['member_class']).astype('U7') if 'member_class' in stars.colnames
              else cloud_members(stars))
    fraction = divide(total, continuum)
    mw = divide(count(weight*(member[si]=='MW')), total)
    mw[count(weight*(member[si]!='unknown')) == 0] = np.nan
    fiber = {k: np.asarray(fibers[k]) for k in ('id','fiberid')}
    fiber.update(n_gaia=count().astype(int), n_gaia_scat=count(above).astype(int),
                 gaia_flux_pred=np.where(identified,total,np.nan), gaia_frac=fraction,
                 mw_weight_frac=mw, gaia_star=identified, gaia_star_scat=count(above)>0,
                 gaia_fg_dominated=(fraction >= dominated)&(mw >= .5))
    props = dict(teff='teff_gspphot',logg='logg_gspphot',mh='mh_gspphot',
                 ag='ag_gspphot',log_distance='distance_gspphot',rv='radial_velocity')
    props.update({name+'_w':name for name in PHYSICAL
                  if name != 'distance_gspphot'})
    props.update(log_distance_gspphot_w='distance_gspphot', rv_w='radial_velocity')
    for k, name in props.items():
        x = values(stars,name)[si]
        if name == 'distance_gspphot':
            x = np.log10(np.where(x>0,x,np.nan))
        good = np.isfinite(x)
        denom = count(weight*good)
        fiber[k] = divide(count(weight*np.where(good,x,0.)), denom)
        fiber[k+'_wcov'] = divide(denom,total)
    err = values(stars,'radial_velocity_error')[si]
    good = np.isfinite(err) & (err >= 0) & np.isfinite(values(stars,'radial_velocity')[si])
    fiber["rv_error"] = divide(np.sqrt(count(np.where(good,(weight*err)**2,0.))), count(weight*good))
    fiber['rv_error_wcov'] = divide(count(weight*good),total)
    order = np.lexsort((-weight,fi))
    _, first = np.unique(fi[order], return_index=True)
    chosen = order[first]
    dst, src = fi[chosen], si[chosen]
    fiber['bright_source_id'] = np.full(len(fibers),-1,np.int64)
    fiber['bright_source_id'][dst] = np.asarray(stars['source_id'],np.int64)[src]
    fiber['bright_member_class'] = np.full(len(fibers),'unknown',dtype='U7')
    fiber['bright_member_class'][dst] = member[src]
    for key, data in (('bright_g',values(stars,'phot_g_mean_mag')[src]),
                      ('bright_rv',values(stars,'radial_velocity')[src]),
                      ('bright_light_frac',light[chosen])):
        fiber[key] = np.full(len(fibers),np.nan)
        fiber[key][dst] = data
    pair['member_class'] = member[ps]
    return Table(pair), Table(fiber)
