"""Opt-in overlap and forced-secondary measurements after the sequential fit.

The third gas stage uses sequential fits and shared-pixel fits to produce measured and
forced component properties with conditional uncertainties.
"""
import warnings
import numpy as np
from scipy.spatial import cKDTree
from astropy.table import Table

C = 299792.458
HA = 'Halpha_6562.85'
LINE_IDS = ('Hbeta','[OIII]','[NII]','Halpha','[NII]','[SII]','[SII]')
LINE_HINTS = (4861,5007,6548,6563,6583,6716,6731)
DEFAULTS = dict(multicomp_refine=False,multicomp_refine_dv=250.,
                multicomp_refine_vwin='auto',multicomp_refine_vwin_q=99.,
                multicomp_refine_vwin_sn=10.,multicomp_forced=None,  # resolved from secondary by the CLI
                multicomp_forced_anchor_sn=5.,multicomp_forced_anchor_dv=75.,
                multicomp_forced_radius=120.,multicomp_forced_k=6,
                multicomp_forced_min_anchors=3,
                oii_doublet_ratio=(0.35, 1.50), sii_doublet_ratio=(0.44, 1.45))


def joint_flux_calibration(args):
    """Return effective calibration settings for the joint flux errors.

    Read from the YAML options ``joint_flux_error_scale`` (multiplicative factor, positive),
    ``joint_flux_error_systematic`` (fraction of the flux added in quadrature, non-negative) and
    ``joint_flux_error_source`` (label recorded in the products). Used by ``refine`` for the step-3
    joint flux errors and by ``dap.py`` to record the settings in the INFO table.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    dict
        ``joint_flux_error_scale``, ``joint_flux_error_systematic`` and
        ``joint_flux_error_source``.

    Raises
    ------
    ValueError
        Reported for ``Joint flux error scale must be positive and systematic fraction
        non-negative``.
    """
    scale = float(getattr(args, 'joint_flux_error_scale', 1.0))
    systematic = float(getattr(args, 'joint_flux_error_systematic', 0.0))
    source = str(getattr(args, 'joint_flux_error_source', 'neutral_pending_validation'))
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(systematic) or systematic < 0:
        raise ValueError('Joint flux error scale must be positive and systematic fraction non-negative')
    return dict(joint_flux_error_scale=scale, joint_flux_error_systematic=systematic,
                joint_flux_error_source=source)


def calibrated_flux_error(error, flux, calibration):
    """Apply the calibration after the residual-scaled analytic uncertainty.

    Used by ``refine`` on each joint-fit flux error: the error is multiplied by the scale and, when
    a systematic fraction is set, combined in quadrature with that fraction of the flux.

    Parameters
    ----------
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    flux : array-like
        Flux density in the working units of the fit.
    calibration : dict
        Settings from ``joint_flux_calibration``.

    Returns
    -------
    float or numpy.ndarray
        scale × error, or sqrt((scale × error)² + (systematic × flux)²).
    """
    scale = calibration['joint_flux_error_scale']
    systematic = calibration['joint_flux_error_systematic']
    if systematic == 0:
        return scale * error
    return np.hypot(scale * error, systematic * flux)


def coordinates(pt):
    """Convert pointing-table sky positions to Cartesian unit vectors.

    The unit vectors support local spatial queries for the two-component fits.

    Parameters
    ----------
    pt : astropy.table.Table
        Pointing table with ``ra`` and ``dec`` in degrees.

    Returns
    -------
    numpy.ndarray, shape (n_fiber, 3)
        Cartesian unit vectors of the fiber positions.
    """
    ra,dec = np.deg2rad(pt['ra']),np.deg2rad(pt['dec'])
    return np.column_stack((np.cos(ra)*np.cos(dec),np.sin(ra)*np.cos(dec),np.sin(dec)))


def chord(arcsec):
    """Convert an angular separation in arcseconds to a unit-sphere chord.

    The result can be compared with distances from a unit-vector search.

    Parameters
    ----------
    arcsec : float or numpy.ndarray
        Angular separation in arcsec.

    Returns
    -------
    float or numpy.ndarray
        Chord length 2 sin(θ/2) on the unit sphere, comparable with distances between
        ``coordinates`` vectors.
    """
    return 2*np.sin(np.deg2rad(arcsec/3600)/2)


def spectrum_columns(table,suffix,n,rows):
    """Extract per-fiber velocity values from a wide measurement table.

    Used by ``dap.py`` to collect the Halpha BEST measurements of the primary and secondary
    components as the starting point of step 3.

    Parameters
    ----------
    table : astropy.table.Table or None
        Line table of one component (e.g. BEST).
    suffix : str
        Column suffix, e.g. ``'_best'``.
    n : int
        Number of fibers of the output arrays.
    rows : slice or numpy.ndarray of int
        Output fibers that correspond to the rows of ``table``.

    Returns
    -------
    data : numpy.ndarray, shape (5, n)
        Halpha velocity, its error, flux, its error and dispersion; NaN where unavailable.
    """
    data=np.full((5,n),np.nan)
    if table is not None:
        for j,name in enumerate(('vel','e_vel','flux','e_flux','disp')):
            key=f'{name}_{HA}{suffix}'
            if key in table.colnames:
                data[j,rows]=np.asarray(table[key],float)
    return data


def windows(xyz,p,s,args):
    """Compute spatial windows for primary and secondary velocities.

    Used by ``dap.py`` before step 3 to set the velocity half-window searched for each component of
    each fiber. With ``multicomp_refine_vwin: auto`` the window is the ``multicomp_refine_vwin_q``
    percentile of the velocity differences between fiber pairs closer than 40 arcsec whose Halpha
    S/N exceeds ``multicomp_refine_vwin_sn`` (the other component's value, or 10 km/s, when fewer
    than 30 pairs exist), at least 3 times the fiber's velocity error, and capped at half the
    primary-secondary separation. Otherwise the configured value is used for all fibers.

    Parameters
    ----------
    xyz : numpy.ndarray, shape (n_fiber, 3)
        Fiber unit vectors from ``coordinates``.
    p : numpy.ndarray, shape (5, n_fiber)
        Primary-component Halpha measurements from ``spectrum_columns``.
    s : numpy.ndarray, shape (5, n_fiber)
        Secondary-component Halpha measurements.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    win : numpy.ndarray, shape (n_fiber, 2)
        Velocity half-windows in km/s for the primary and secondary components.
    capped : numpy.ndarray of bool, shape (n_fiber,)
        True where a window was capped at half the component separation.
    record : dict
        Number of pairs, percentile, adopted value and its source for each component (written to
        the products).
    """
    finite=np.isfinite(xyz).all(axis=1)
    idx=np.flatnonzero(finite)
    pairs=idx[cKDTree(xyz[idx]).query_pairs(chord(40),output_type='ndarray')]
    counts, qs = [],[]
    for data in (p,s):
        v,ev,f,ef,_=data
        eligible=np.isfinite(v)&np.isfinite(ev)&(ev>=0)&(ef>0)&(f>=args.multicomp_refine_vwin_sn*ef)
        a,b=pairs[eligible[pairs].all(axis=1)].T
        counts.append(len(a))
        qs.append(np.percentile(abs(v[a]-v[b]),args.multicomp_refine_vwin_q) if len(a) else np.nan)
    adoption,source=[],[]
    for i in range(2):
        j=1-i
        if counts[i]>=30:
            adoption.append(qs[i]);source.append('own')
        elif counts[j]>=30:
            adoption.append(qs[j]);source.append('other')
        else:
            adoption.append(10.);source.append('10 km/s')
    win=[]
    for data,v in zip((p,s),adoption):
        ev=np.where(np.isfinite(data[1])&(data[1]>=0),data[1],0)
        win.append(np.maximum(v,3*ev) if args.multicomp_refine_vwin=='auto'
                   else np.full(len(xyz),float(args.multicomp_refine_vwin)))
    record={}
    for i,k in enumerate(('primary','secondary')):
        record.update({f'refine_{k}_pairs':counts[i],f'refine_{k}_quantile_kms':qs[i],
                       f'refine_{k}_adopted_kms':adoption[i],f'refine_{k}_window_source':source[i]})
    win = np.column_stack(win)
    capped = np.zeros(len(xyz), dtype=bool)
    if args.multicomp_refine_vwin == 'auto':
        separation = np.abs(p[0] - s[0])
        valid = np.isfinite(separation)
        cap = separation[valid, None] / 2
        capped[valid] = np.any(win[valid] > cap, axis=1)
        win[valid] = np.minimum(win[valid], cap)
    return win, capped, record


def profiles(wave,center,sigma):
    """Evaluate unit-area Gaussian profiles at the supplied centres.

    The wavelength sampling and Gaussian sigma are in the same units.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    center : numpy.ndarray
        Line centres in the units of ``wave`` (Å).
    sigma : float or numpy.ndarray
        Gaussian sigma in the same units, broadcastable to ``center``.

    Returns
    -------
    numpy.ndarray
        Unit-area Gaussian profiles, one column per centre.
    """
    sigma=np.asarray(sigma,float)
    return np.exp(-.5*((wave[...,None]-center)/sigma)**2)/(np.sqrt(2*np.pi)*sigma)


def linear(design,y,error):
    """Solve weighted coefficients on the supplied design matrix.

    Weighted linear least squares used by the step-3 pair scan for the line fluxes and background at
    fixed velocities.

    Parameters
    ----------
    design : numpy.ndarray, shape (n_pixel, n_param)
        Profiles and background columns (unweighted).
    y : array-like
        Gas flux density on the supplied grid, in the working fit units.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units. The
        leading axis indexes spectra when the routine consumes an RSS.

    Returns
    -------
    a : numpy.ndarray
        Best-fit coefficients.
    covariance : numpy.ndarray
        Coefficient covariance (inverse of the weighted normal matrix).
    chi : float
        Chi-square of the fit.
    """
    weighted=design/error[:,None]
    if len(y)<=weighted.shape[1]:
        return None
    a,_,rank,_=np.linalg.lstsq(weighted,y/error,rcond=None)
    if rank!=len(a) or not np.all(np.isfinite(a)):
        return None
    u,s,vt=np.linalg.svd(weighted,full_matrices=False)
    covariance=(vt.T/s**2)@vt
    chi=float(np.sum(((y-design@a)/error)**2))
    return a,covariance,chi


def velocity_grid(v, w, step=.5):
    """Generate sampled velocities around a component seed.

    The half-width and step are in km/s.

    Parameters
    ----------
    v : float
        Centre velocity in km/s.
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    step : float
        Grid step in km/s. Defaults to ``0.5``.

    Returns
    -------
    numpy.ndarray
        Velocities from v − w to v + w with spacing of at most ``step``; just ``[v]`` when w =
        0.
    """
    if w == 0:
        return np.array([v])
    return np.linspace(v-w, v+w, 2*int(np.ceil(w/step))+1)


def _scan_velocity_pairs(x, y, e, rest, sigma, grids, background):
    """Score pairs of component velocities over a coarse grid.

    The scoring evaluates weighted fits with fixed Gaussian widths.

    Parameters
    ----------
    x : array-like
        Observed wavelengths in Å for the selected pixels, shape (n_pixel,).
    y : array-like
        Gas flux density on the supplied grid, in the working fit units.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    rest : sequence of numpy.ndarray
        Rest wavelengths in Å of the lines of the primary and secondary component.
    sigma : sequence of numpy.ndarray
        Fixed observed Gaussian sigma in Å of each line, per component.
    grids : sequence of numpy.ndarray
        Velocity grids in km/s of the two components.
    background : numpy.ndarray, shape (n_pixel, n_bg)
        Background columns (constant and linear) included in each linear fit.

    Returns
    -------
    best : tuple or None
        ``(coefficients, covariance, chi2, [v_primary, v_secondary])`` of the pair with the
        lowest chi-square; None when no pair can be solved.
    """
    templates=[profiles(x[None,:],lines[None,None,:]*(1+g[:,None,None]/C),sd)
               for lines,sd,g in zip(rest,sigma,grids)]
    best=None
    # Evaluate every velocity pair. Work one primary grid point at a time.
    for i,a in enumerate(templates[0]):
        designs=np.concatenate((np.broadcast_to(a,(len(grids[1]),*a.shape)),templates[1],
                                np.broadcast_to(background,(len(grids[1]),*background.shape))),axis=2)
        weighted=designs/e[None,:,None]
        if len(grids[1])==1:
            candidates=[0]
        else:
            # Batched QR with an explicit rank check, followed by a robust
            # SVD solve at the best candidate.
            q,r=np.linalg.qr(weighted,mode='reduced')
            diag=abs(np.diagonal(r,axis1=-2,axis2=-1))
            valid=np.min(diag,axis=1)>np.max(diag,axis=1)*1e-12
            score=np.full(len(r),np.inf)
            if np.any(valid):
                projected=np.einsum('kwn,w->kn',q[valid],y/e)
                resid=y/e-np.einsum('kwn,kn->kw',q[valid],projected)
                score[valid]=np.sum(resid**2,axis=1)
            candidates=[int(np.argmin(score))] if np.any(np.isfinite(score)) else []
        for j in candidates:
            record=linear(designs[j],y,e)
            if record is not None and (best is None or record[2]<best[2]):
                best=(*record, np.array([grids[0][i], grids[1][j]]))
    return best


def _bounded_joint(x, y, e, rest, sigma, grids, background, scale, pixel_step,
                   *, scipy_velocity=False):
    """Refine a two-component fit over its allowed velocity intervals.

    The nonlinear or local-grid search retains the best bounded amplitude solution.

    Parameters
    ----------
    x : array-like
        Observed wavelengths in Å for the selected pixels, shape (n_pixel,).
    y : array-like
        Gas flux density on the supplied grid, in the working fit units.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    rest : sequence of numpy.ndarray
        Rest wavelengths in Å of the lines of each component.
    sigma : sequence of numpy.ndarray
        Fixed observed Gaussian sigma in Å of each line, per component.
    grids : sequence of numpy.ndarray
        Velocity grids in km/s; with ``scipy_velocity`` only their ends are used as bounds.
    background : numpy.ndarray, shape (n_pixel, n_bg)
        Unbounded background columns.
    scale : float
        Number of sigma for the flux lower bounds (``flux_lower_nsigma``) passed to
        ``line_limits``.
    pixel_step : float
        Median wavelength step in Å, used by ``line_limits``.
    scipy_velocity : bool
        If True, optimize the two velocities continuously with ``scipy.optimize.least_squares``
        within the grid ends instead of scanning the grid. Defaults to ``False``.

    Returns
    -------
    tuple or None
        ``(fluxes, covariance, chi2, velocities, flux_bound_flags)`` for the best solution;
        covariance entries of fluxes at their bound use the unconstrained diagonal; None when
        the optimizer fails.
    """
    from scipy.optimize import least_squares
    from lvmdap.flux_lower_bound import (
        bounded_coefficients, coefficient_covariance, flags_for_flux, line_limits,
    )

    widths = np.concatenate(sigma)
    rest = np.concatenate(rest)
    n = len(rest)
    labels = np.repeat([0, 1], [len(g) for g in sigma])

    def evaluate(velocity):
        """Evaluate the joint fit at a trial velocity pair.

        The fixed-width profile matrix is assembled for the bounded amplitude solve.

        Parameters
        ----------
        velocity : numpy.ndarray, shape (2,)
            Primary and secondary velocities in km/s.

        Returns
        -------
        tuple
            Weighted residuals, weighted design matrix, coefficients, active-bound flags, flux lower
            limits and upper-limit flags.
        """
        centers = rest * (1 + velocity[labels] / C)
        matrix = np.column_stack((profiles(x, centers, widths), background))
        weighted = matrix / e[:, None]
        lower, upper_flag = line_limits(x, y, e, centers, widths, pixel_step, scale)
        coefficient, active = bounded_coefficients(
            weighted, y / e, np.r_[lower, [-np.inf] * background.shape[1]])
        return weighted @ coefficient - y / e, weighted, coefficient, active, lower, upper_flag

    if scipy_velocity:
        lo, hi = np.array([g[0] for g in grids]), np.array([g[-1] for g in grids])
        free = hi > lo
        velocity = (lo + hi) / 2
        if free.any():
            def objective(trial):
                """Return residuals for the local velocity optimizer.

                The objective calls the current pair evaluation on the shared fit pixels.

                Parameters
                ----------
                trial : numpy.ndarray
                    Values of the free velocities in km/s.

                Returns
                -------
                numpy.ndarray
                    Weighted residuals for ``least_squares``.
                """
                candidate = velocity.copy()
                candidate[free] = trial
                return evaluate(candidate)[0]
            opt = least_squares(objective, velocity[free], bounds=(lo[free], hi[free]))
            if not opt.success:
                return None
            velocity[free] = opt.x
        candidates = [velocity]
    else:
        candidates = (np.array([a, b]) for a in grids[0] for b in grids[1])
    best = None
    for velocity in candidates:
        residual, design, coeff, active, lower, upper_flag = evaluate(velocity)
        chi = float(residual @ residual)
        if best is None or chi < best[0]:
            best = chi, velocity, design, coeff, active, lower, upper_flag
    if best is None:
        return None
    chi, velocity, design, coeff, active, lower, upper_flag = best
    covariance = np.full((len(coeff), len(coeff)), np.nan)
    conditional = coefficient_covariance(design[:, ~active])
    if conditional is not None:
        covariance[np.ix_(~active, ~active)] = conditional
    if active.any():
        unconstrained = coefficient_covariance(design)
        if unconstrained is not None:
            diagonal = np.flatnonzero(active)
            covariance[diagonal, diagonal] = unconstrained[diagonal, diagonal]
    return (coeff[:n], covariance[:n, :n], chi, velocity,
            flags_for_flux(coeff[:n], lower, upper_flag, active[:n]))


def joint_pixels(w, y, e, bad, rest, grids, padding):
    """Select the original fit window and usable input samples.

    Used by ``joint_fit`` and the sequential step-3 fit to choose the pixels of a fit: those between
    the bluest and reddest line positions reachable within the velocity grids, extended by
    ``padding``, that are not bad and have finite flux and positive finite error.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    y : array-like
        Gas flux density on the supplied grid, in the working fit units.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    rest : sequence of numpy.ndarray
        Rest wavelengths in Å of the lines of each component.
    grids : sequence of numpy.ndarray
        Velocity grids in km/s of each component.
    padding : float
        Margin in Å added on both sides.

    Returns
    -------
    numpy.ndarray of bool
        True for the pixels used in the fit.
    """
    ends = np.concatenate([lines*(1+speed/C) for lines, grid in zip(rest, grids)
                           for speed in (grid[0], grid[-1])])
    return ((w >= ends.min() - padding) & (w <= ends.max() + padding)
            & ~bad & np.isfinite(y) & np.isfinite(e) & (e > 0))


def joint_fit(w, y, e, bad, rest, sigma, v, win, padding, *, full_grid=False, flux_lower_nsigma=None, scipy_velocity=False):
    """Fit fixed-width profiles on a coarse grid, then refine locally.

    Used by ``refine`` for each line group of a fiber with two components. Without flux bounds the
    velocity pair is chosen by an unbounded linear scan (``_scan_velocity_pairs``); with
    ``flux_lower_nsigma`` by the bounded solver (``_bounded_joint``). Unless ``full_grid`` or
    ``scipy_velocity`` is set, a 2 km/s coarse scan is followed by a 0.5 km/s scan within ±4 km/s of
    the coarse optimum.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    y : array-like
        Gas flux density on the supplied grid, in the working fit units.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    rest : sequence of numpy.ndarray
        Rest wavelengths in Å of the lines of the primary and secondary component.
    sigma : sequence of numpy.ndarray
        Fixed observed Gaussian sigma in Å of each line, per component.
    v : sequence of float
        Starting velocities in km/s of the two components.
    win : sequence of float
        Velocity half-windows in km/s (0 keeps that velocity fixed).
    padding : float
        Margin in Å around the reachable line positions (``joint_pixels``).
    full_grid : bool
        If True, scan the full 0.5 km/s grid without the coarse stage. Defaults to ``False``.
    flux_lower_nsigma : float or None
        If set, use the bounded solver with flux lower limits at this number of sigma. Defaults
        to ``None``.
    scipy_velocity : bool
        If True (bounded solver only), optimize the velocities continuously. Defaults to
        ``False``.

    Returns
    -------
    tuple or None
        ``(flux, covariance, chi2, velocities, at_window_edge)``, plus the flux-bound flags with
        the bounded solver; None when there are too few pixels or no solution.
    """
    fine_grids = [velocity_grid(a, b) for a, b in zip(v, win)]
    take = joint_pixels(w, y, e, bad, rest, fine_grids, padding)
    x, y, e = w[take], y[take], e[take]
    n = sum(map(len, rest))
    if len(x) <= n + 2:
        return None
    background = np.column_stack((np.ones(len(x)), (x-np.mean(x))/max(np.ptp(x),1)))
    if flux_lower_nsigma is not None:
        dx = np.median(np.diff(w))
        if not (full_grid or scipy_velocity):
            coarse_grids = [velocity_grid(a, b, step=2.) for a, b in zip(v, win)]
            coarse = _bounded_joint(x, y, e, rest, sigma, coarse_grids, background,
                                    flux_lower_nsigma, dx)
            if coarse is None:
                return None
            grids = [grid[np.abs(grid - center) <= 4.]
                     for grid, center in zip(fine_grids, coarse[3])]
        else:
            grids = fine_grids
        best = _bounded_joint(x, y, e, rest, sigma, grids, background,
                              flux_lower_nsigma, dx, scipy_velocity=scipy_velocity)
        if best is None:
            return None
        flux, cov, chi, vel, fbound = best
        edge = any(len(grid) > 1 and np.any(np.isclose(
            speed, grid[[0, -1]], rtol=0, atol=1e-5))
                   for grid, speed in zip(fine_grids, vel))
        return flux, cov, chi, vel, edge, fbound
    grids = fine_grids
    if not full_grid:
        coarse_grids = [velocity_grid(a, b, step=2.) for a, b in zip(v, win)]
        coarse = _scan_velocity_pairs(x, y, e, rest, sigma, coarse_grids, background)
        if coarse is None:
            return None
        grids = [grid[np.abs(grid - center) <= 4.]
                 for grid, center in zip(fine_grids, coarse[-1])]
    best = _scan_velocity_pairs(x, y, e, rest, sigma, grids, background)
    if best is None:
        return None
    flux, cov, chi, vel = best
    edge = any(len(grid)>1 and (speed == grid[0] or speed == grid[-1])
               for grid, speed in zip(fine_grids, vel))
    return flux[:n], cov[:n,:n], chi, vel, edge


def _fit_fixed(w,y,e,bad,centers,width):
    """Batch independent fixed-profile fits on ±4 Å windows.

    Used by ``forced_fit`` for the forced-secondary fluxes and for the null measurements that
    calibrate their errors. Each line is fitted alone with a Gaussian of fixed centre and width plus
    a linear background, using valid pixels within ±4 Å.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    y : array-like
        Gas flux density on the supplied grid, in the working fit units.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    centers : numpy.ndarray, shape (n_line,)
        Line centres in Å.
    width : numpy.ndarray, shape (n_line,)
        Gaussian sigma in Å.

    Returns
    -------
    tuple
        ``(flux, error, n_pixels)`` per line; flux and error are NaN where the fit is not
        possible.
    """
    pix=np.searchsorted(w,centers)
    n=int(np.ceil(4/np.min(np.diff(w))))+1
    idx=np.clip(pix[:,None]+np.arange(-n,n+1),0,len(w)-1)
    x=w[idx]-centers[:,None]
    good=(abs(x)<=4)&~bad[idx]&np.isfinite(y[idx])&np.isfinite(e[idx])&(e[idx]>0)
    # Clipped repeated edge pixels must not acquire duplicate weight.
    good[:,1:] &= np.diff(idx,axis=1)!=0
    g=np.exp(-.5*(x/width[:,None])**2)/(np.sqrt(2*np.pi)*width[:,None])
    A=np.stack((g,np.ones_like(g),x/4),axis=-1)
    weight=np.divide(1.,e[idx],out=np.zeros_like(x),where=good)
    aw=A*weight[:,:,None]
    valid=np.sum(good,axis=1)>=6
    valid &= np.sum(np.where(good,g**2,0),axis=1)>=.6*np.sum(g**2,axis=1)
    flux=np.full(len(centers),np.nan)
    err=flux.copy()
    j=np.flatnonzero(valid)
    if len(j):
        q,r=np.linalg.qr(aw[j],mode='reduced')
        diag=abs(np.diagonal(r,axis1=-2,axis2=-1))
        keep=np.min(diag,axis=1)>np.max(diag,axis=1)*1e-12
        j=j[keep]
        if len(j):
            q,r=q[keep],r[keep]
            yw=np.where(good[j],y[idx[j]],0.)*weight[j]
            flux[j]=np.linalg.solve(r,np.einsum('kwn,kw->kn',q,yw)[...,None])[:,0,0]
            err[j]=np.linalg.norm(np.linalg.inv(r)[:,0,:],axis=1)
    return flux,err,good.sum(axis=1)


def _forced_catalog(catalog):
    """Select catalogue lines for forced-secondary measurements.

    Used by ``forced_fit``: takes from the configured line list exactly one entry within 2 Å of each
    of Hbeta, [OIII] 5007, [NII] 6548, Halpha, [NII] 6583 and [SII] 6716/6731, and raises ValueError
    otherwise.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.

    Returns
    -------
    astropy.table.Table
        The seven selected catalogue rows.

    Raises
    ------
    ValueError
        Reported for ``f'Expected one {name} entry near {hint} Å in the configured line
        list'``.
    """
    ids=np.asarray(catalog['id']).astype(str)
    wave=np.asarray(catalog['wl'],float)
    indices=[]
    for name,hint in zip(LINE_IDS,LINE_HINTS):
        found=np.flatnonzero((ids==name)&(abs(wave-hint)<2))
        if len(found)!=1:
            raise ValueError(f'Expected one {name} entry near {hint} Å in the configured line list')
        indices.append(found[0])
    return catalog[indices]


def forced_fit(w,res,e,bad,lsf,pt,catalog,p,s,xyz,args, *, fiber_workers=1):
    """Forced signed line fluxes and conditional, null-calibrated uncertainties.

    Called by ``dap.py`` when ``multicomp_forced`` is enabled. Fibers with an individually detected
    secondary keep its kinematics (status 1); other fibers use the median of at least
    ``multicomp_forced_min_anchors`` anchors within ``multicomp_forced_radius`` arcsec (status 2),
    else the median of all anchors (status 3). Anchors are detected secondaries with Halpha S/N ≥
    ``multicomp_forced_anchor_sn`` and velocity within ``multicomp_forced_anchor_dv`` of their
    median. The fluxes are then fitted at fixed kinematics (``_fit_fixed``), and the errors are
    scaled by the robust scatter (1.4826 MAD) of flux/error measured at line-free positions in
    6450-6700 Å when at least 100 such samples exist.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    res : numpy.ndarray, shape (n_fiber, n_wave)
        Gas residual after subtracting the current BEST model.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    pt : astropy.table.Table
        Pointing table; uses ``id`` and ``second`` and receives ``forced_status``.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    p : numpy.ndarray, shape (5, n_fiber)
        Primary Halpha measurements (``spectrum_columns``), used to exclude the primary lines
        from the null positions.
    s : numpy.ndarray, shape (5, n_fiber)
        Secondary Halpha measurements: velocity, error, flux, flux error, dispersion.
    xyz : numpy.ndarray, shape (n_fiber, 3)
        Fiber unit vectors from ``coordinates``.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    fiber_workers : int
        Number of processes used for the independent fiber fits. Defaults to ``1``.

    Returns
    -------
    tuple
        ``(table, model, record)``: the FORCED_SEC table (status, velocity, dispersion, number
        of anchors and per-line flux, error and pixel count), the forced model spectra, and a
        dict with the error scale, number of null samples and number of anchors.

    Notes
    -----
    May modify ``pt`` in place.
    """
    from lvmdap.strong_priority import line_keys
    cat=_forced_catalog(catalog)
    rest=np.asarray(cat['wl'],float)
    v,_,f,ef,sigma=s
    individual=np.asarray(pt['second'],bool)
    n=len(pt)
    xyz_ok=np.isfinite(xyz).all(axis=1)
    qualified=individual&np.isfinite(v)&(ef>0)&(f>=args.multicomp_forced_anchor_sn*ef)&(sigma>0)&np.isfinite(sigma)
    anchors=qualified.copy()
    if np.any(anchors):
        anchors &= abs(v-np.median(v[qualified]))<=args.multicomp_forced_anchor_dv
    vel=np.full(n,np.nan); disp=vel.copy(); count=np.zeros(n,int)
    status=np.zeros(n,np.int8)
    flux=np.full((n,len(rest)),np.nan); error=flux.copy(); pixels=np.zeros_like(flux,dtype=int)
    model=np.zeros_like(res,dtype=np.float32)
    null=[]
    if np.any(anchors):
        vel[:]=np.median(v[anchors]); disp[:]=np.median(sigma[anchors]);status[:]=3
        spatial=anchors&xyz_ok
        if np.any(spatial):
            k=min(int(args.multicomp_forced_k),int(spatial.sum()))
            distance,idx=cKDTree(xyz[spatial]).query(xyz[xyz_ok],k=list(range(1,k+1)))
            close=distance<=chord(args.multicomp_forced_radius)
            for j,i in enumerate(np.flatnonzero(xyz_ok)):
                count[i]=close[j].sum()
                if count[i]>=args.multicomp_forced_min_anchors:
                    vel[i]=np.median(v[spatial][idx[j,close[j]]])
                    disp[i]=np.median(sigma[spatial][idx[j,close[j]]])
                    status[i]=2
        status[individual]=1
        with open(args.emission_lines_file_sky) as fsky:
            sky=np.array([float(t.split()[0]) for t in fsky if t.strip() and not t.lstrip().startswith('#')])
        null_grid=w[(w>=6450)&(w<=6700)]
        if len(sky):
            null_grid=null_grid[np.min(abs(null_grid[:,None]-sky),axis=1)>5]
        from lvmdap.fiber_parallel import fiber_results

        def fit_forced_fiber(i):
            """Fit the fixed secondary templates for one fiber.

            Used by the parallel forced-fit stage to return independently measured rows.

            Parameters
            ----------
            i : int
                Fiber index.

            Returns
            -------
            tuple
                ``(fluxes, errors, n_pixels, model_row, null_samples)``: forced-fit results, model row
                (None if no line was fitted) and flux/error values measured at line-free positions.
            """
            centers=rest*(1+vel[i]/C)
            widths=np.maximum(np.interp(centers,w,lsf[i]),disp[i])
            fitted, uncertainty, n_pixels = _fit_fixed(w,res[i],e[i],bad[i],centers,widths)
            ok=np.isfinite(fitted)
            row_model = profiles(w,centers[ok],widths[ok]) @ fitted[ok] if ok.any() else None
            primary_centers=rest*(1+p[0,i]/C)
            primary_width=np.maximum(np.interp(primary_centers,w,lsf[i]),p[4,i])
            null_samples = ()
            if np.isfinite(primary_width).all():
                exclude=np.r_[centers,primary_centers]
                extents=np.r_[widths,primary_width]
                available=np.all(abs(null_grid[:,None]-exclude)>4+3*extents,axis=1)
                nc=null_grid[available]
                nw=np.maximum(np.interp(nc,w,lsf[i]),disp[i])
                nf,ne,_=_fit_fixed(w,res[i],e[i],bad[i],nc,nw)
                null_samples = (nf/ne)[np.isfinite(nf)&(ne>0)]
            return fitted, uncertainty, n_pixels, row_model, null_samples

        for i, result in enumerate(fiber_results(fit_forced_fiber, n, fiber_workers, 'forced_secondary')):
            flux[i], error[i], pixels[i], row_model, null_samples = result
            if row_model is None:
                status[i] = -1
            else:
                model[i] = row_model
            null.extend(null_samples)
    scale=np.nan
    if len(null)>=100:
        x=np.asarray(null)
        scale=1.4826*np.median(abs(x-np.median(x)))
        if scale>0 and np.isfinite(scale):
            error*=scale
        else:
            scale=np.nan
            warnings.warn('Degenerate forced-secondary null scale; errors unscaled')
    elif np.any(anchors):
        warnings.warn('Fewer than 100 forced-secondary null measurements; errors unscaled')
    table=Table(dict(id=pt['id'],forced_status=status,forced_vel=vel,forced_disp=disp,forced_n_anchors=count))
    for j,key in enumerate(line_keys(cat)):
        table[f'flux_{key}_forced']=flux[:,j]
        table[f'e_flux_{key}_forced']=error[:,j]
        table[f'npix_{key}_forced']=pixels[:,j]
    pt['forced_status']=status
    return table,model,dict(forced_err_scale=scale,forced_null_n=len(null),forced_anchor_n=int(anchors.sum()))


def store_measurement(table,idx,suffix,key,flux,error,velocity,continuum):
    """Save the replaced sequential quantities and write the conditional fit.

    Used by ``refine`` to replace a sequential BEST or PEK measurement by the joint fit, keeping the
    previous value in a ``_seq`` column. The equivalent width is −flux/abs(continuum) at the shifted
    line centre (NaN when the continuum is not finite or ≤ 1e-20 in absolute value).

    Parameters
    ----------
    table : astropy.table.Table
        BEST or PEK table, updated in place.
    idx : int
        Row to update.
    suffix : str
        Column suffix (``'_best'`` or ``'_pek'``).
    key : str
        Line key ``name_wavelength``.
    flux : array-like
        Flux density in the working units of the fit.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    velocity : float
        Fitted velocity in km/s.
    continuum : callable
        Returns the stellar continuum at a wavelength in Å.

    Notes
    -----
    May modify ``table`` in place.
    """
    columns=dict(flux=flux,e_flux=error,vel=velocity)
    center=float(key.rsplit('_',1)[1])*(1+velocity/C)
    level=continuum(center)
    columns.update(EW=-flux/abs(level) if np.isfinite(level) and abs(level)>1e-20 else np.nan,
                   e_EW=error/abs(level) if np.isfinite(level) and abs(level)>1e-20 else np.nan)
    for field,value in columns.items():
        name=f'{field}_{key}{suffix}'
        backup=name+'_seq'
        if name not in table.colnames:
            table[name]=np.full(len(table),np.nan)
        if backup not in table.colnames:
            table[backup]=np.full(len(table),np.nan)
        table[backup][idx]=table[name][idx]
        table[name][idx]=value


def refinement_errors(w, gas, error, bad, rest, widths, starts, windows,
                      padding, flux, velocity, at_floor, chi, sequential):
    """Apply the error model on the same pixels as the joint fit.

    Used by ``refine`` for the uncertainties of an adopted joint fit: the joint-fit errors
    (``joint_errors``) and, for comparison, the analytic errors of the sequential solution evaluated
    on the same pixels.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    rest : sequence of numpy.ndarray
        Rest wavelengths in Å per component.
    widths : sequence of numpy.ndarray
        Gaussian sigma in Å per component.
    starts : sequence of float
        Starting velocities in km/s.
    windows : numpy.ndarray
        Velocity half-windows in km/s.
    padding : float
        Margin in Å (``joint_pixels``).
    flux : array-like
        Flux density in the working units of the fit.
    velocity : numpy.ndarray
        Fitted velocities in km/s.
    at_floor : numpy.ndarray of bool
        Fluxes at their lower bound.
    chi : float
        Chi-square of the joint fit.
    sequential : tuple
        ``(fluxes, velocities)`` of the sequential solution.

    Returns
    -------
    e_new : numpy.ndarray
        Joint-fit errors of flux, velocity and dispersion.
    e_linear : numpy.ndarray
        Errors before the residual scaling.
    e_seq : numpy.ndarray
        Analytic errors of the sequential solution on the same pixels.
    dof : int
        Degrees of freedom.
    """
    from lvmdap.joint_uncertainty import analytic_errors, joint_errors

    grids = [velocity_grid(v, win) for v, win in zip(starts, windows)]
    use = joint_pixels(w, gas, error, bad, rest, grids, padding)
    x, e = w[use], error[use]
    labels = np.repeat([0, 1], [len(g) for g in rest])
    wavelengths = np.concatenate(rest)
    widths = np.concatenate(widths)
    dx = np.median(np.diff(w))
    e_new, e_linear, dof = joint_errors(
        x, e, wavelengths, widths, flux, velocity, labels, windows > 0, at_floor, dx, chi)
    seq_flux, seq_velocity = sequential
    seq_centers = wavelengths * (1 + seq_velocity / C)
    seq_model = profiles(x, seq_centers, widths) @ seq_flux
    seq_chi = np.sum(((gas[use] - seq_model) / e)**2)
    e_seq = analytic_errors(x, e, seq_centers, widths, seq_flux, dx, seq_chi,
                            len(x) - 3 * len(wavelengths))
    return e_new, e_linear, e_seq, dof


def store_refinement_errors(table, row, suffix, key, values, raw, sequential):
    """Write raw and calibrated errors for a replaced measurement.

    Used by ``refine`` after ``store_measurement``: the uncalibrated errors go to ``_raw`` columns,
    the sequential analytic errors to ``_analytic_seq`` columns, and the velocity and dispersion
    errors replace the stored ones (previous values in ``_seq``); the flux error is stored by
    ``store_measurement``.

    Parameters
    ----------
    table : astropy.table.Table
        BEST or PEK table, updated in place.
    row : int
        Row to update.
    suffix : str
        Column suffix.
    key : str
        Line key.
    values : sequence of float
        Adopted errors of flux, velocity and dispersion.
    raw : sequence of float
        Errors before calibration.
    sequential : sequence of float
        Analytic errors of the sequential solution.

    Notes
    -----
    May modify ``table`` in place.
    """
    for field, value, original, seq in zip(('e_flux','e_vel','e_disp'), values, raw, sequential):
        name = f'{field}_{key}{suffix}'
        for column, entry in ((name+'_raw', original), (name+'_analytic_seq', seq)):
            if column not in table.colnames:
                table[column] = np.full(len(table), np.nan)
            table[column][row] = entry
        if field == 'e_flux':
            continue
        if name not in table.colnames:
            table[name] = np.full(len(table), np.nan)
        backup = name + '_seq'
        if backup not in table.colnames:
            table[backup] = np.full(len(table), np.nan)
        table[backup][row] = table[name][row]
        table[name][row] = value


DOUBLET_RATIOS = (
    ('oii_doublet_ratio', 3728.82, 3726.03, (0.35, 1.50)),
    ('sii_doublet_ratio', 6716.44, 6730.82, (0.44, 1.45)),
)


def doublet_ratios(rest, args):
    """Make numerator/denominator indices for complete configured doublets.

    Used by ``refine`` and ``overlapping_pair`` to bound the [OII] and [SII] doublet ratios
    (``oii_doublet_ratio``, ``sii_doublet_ratio``) when both lines of a doublet are fitted.

    Parameters
    ----------
    rest : numpy.ndarray
        Rest wavelengths in Å of the fitted lines.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    pairs : dict
        Numerator index → (denominator index, lower bound, upper bound).

    Raises
    ------
    ValueError
        Reported for ``f'{key} requires two increasing positive bounds'``.
    """
    pairs = {}
    for key, numerator, denominator, default in DOUBLET_RATIOS:
        num = np.flatnonzero(np.isclose(rest, numerator, rtol=0, atol=.005))
        den = np.flatnonzero(np.isclose(rest, denominator, rtol=0, atol=.005))
        low, high = map(float, getattr(args, key, default))
        if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high):
            raise ValueError(f'{key} requires two increasing positive bounds')
        if len(num) == len(den) == 1:
            pairs[num[0]] = den[0], low, high
    return pairs


def overlapping_pair(w, gas, error, bad, lsf, rest, group, subset, widths, starts, windows, args):
    """Fit the complete overlapping doublet at the measured component seeds.

    Used by ``refine`` when a doublet is only partly measured in one component: the complete doublet
    is fitted for both components with ``fit_linked_lines`` at the measured velocities and windows,
    and the result is accepted only if every added line is detected at ≥ 3 sigma.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : numpy.ndarray
        Rest wavelengths in Å of the catalogue.
    group : numpy.ndarray of int
        Catalogue indices of the overlapping line group.
    subset : sequence of numpy.ndarray
        Lines measured in each component.
    widths : sequence of numpy.ndarray
        Measured Gaussian sigma in Å for those lines.
    starts : numpy.ndarray, shape (2,)
        Starting velocities in km/s.
    windows : numpy.ndarray, shape (2,)
        Velocity half-windows in km/s (0 = fixed).
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    tuple or None
        ``(candidates, fitted_widths, result, secondary_added)``, where ``result`` has the same
        layout as ``joint_fit`` plus ratio-bound flags and velocity and dispersion errors; None
        when the fit fails or an added line is not significant.
    """
    from lvmdap.linked_line_fitter import fit_linked_lines

    lines = rest[group]
    ratios = doublet_ratios(lines, args)
    if not ratios:
        return None
    centers = lines[None, :] * (1 + starts[:, None]/C)
    sigmas = np.hypot(np.interp(centers, w, lsf), centers * 30/C)
    for component, (measured, measured_widths) in enumerate(zip(subset, widths)):
        group_indices = {index: position for position, index in enumerate(group)}
        sigmas[component, [group_indices[index] for index in measured]] = measured_widths
    profile_radius = np.sqrt(-2*np.log(.1)) * sigmas
    low, high = centers - profile_radius, centers + profile_radius
    valid = ~bad & np.isfinite(gas) & np.isfinite(error) & (error > 0)
    first = (w[:, None] > low[0]) & (w[:, None] < high[0])
    second = (w[:, None] > low[1]) & (w[:, None] < high[1])
    active = []
    for numerator, (denominator, _, _) in ratios.items():
        both = group[[numerator, denominator]]
        measured_pair = all(np.all(np.isin(both, indices)) for indices in subset)
        overlaps = np.any(valid & ((first[:, numerator] & second[:, denominator])
                                  | (first[:, denominator] & second[:, numerator])))
        if measured_pair or overlaps:
            active.extend(both)
    if not active:
        return None
    # Keep measured neighbours in the joint cluster so they cannot leak into
    # the doublet coefficients.
    candidates = [np.union1d(measured, active) for measured in subset]
    lengths = [len(indices) for indices in candidates]
    bounds = {}
    offset = 0
    for indices in candidates:
        bounds.update({offset + n: (offset + d, lo, hi)
                       for n, (d, lo, hi) in doublet_ratios(rest[indices], args).items()})
        offset += len(indices)
    labels = np.repeat([0, 1], lengths)
    fixed = {i: starts[i] for i in range(2) if windows[i] <= 0}
    fitted = fit_linked_lines(
        w, gas, error, rest[np.concatenate(candidates)], lsf, initial_velocity=starts[0],
        velocity_groups=labels, dispersion_groups=labels, bad_pixel_mask=bad,
        component_velocity_starts=dict(enumerate(starts)), fixed_velocities=fixed,
        component_velocity_bounds={i: (starts[i] - windows[i], starts[i] + windows[i])
                                   for i in range(2) if i not in fixed},
        background_degree=1, fit_padding=args.pek_fit_padding,
        bounded_ratios=bounds, flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None))
    if not fitted['success']:
        return None
    offsets = np.r_[0, np.cumsum(lengths)]
    missing = np.concatenate([~np.isin(indices, measured)
                              for indices, measured in zip(candidates, subset)])
    significance = (np.isfinite(fitted['e_flux']) & (fitted['e_flux'] > 0)
                    & (fitted['flux'] >= 3 * fitted['e_flux']))
    if np.any(missing & ~significance):
        return None
    speed = fitted['vel'][offsets[:-1]]
    fitted_widths = [fitted['disp'][a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    # Fit results retain the full marginal errors. The downstream covariance
    # hook uses the original solver's matrix only for its Halpha correlation.
    result = (fitted['flux'], np.diag(fitted['e_flux']**2), fitted['chi2'], speed,
              bool(np.any((windows > 0) & np.isclose(abs(speed - starts), windows))),
              fitted.get('fbound', np.full(len(labels), -1, dtype=np.int8)),
              fitted['rbound'], fitted['e_vel'], fitted['e_disp'])
    return candidates, fitted_widths, result, bool(np.any(missing[offsets[1]:]))


def refine(w,gas,e,bad,stellar,pt,catalog,tab_best,tab_pek,second,p,s,win,capped,args, *, lsf=None):
    """Run the third-stage joint gas refinement.

    Called by ``dap.py`` (and for the integrated spectrum) when ``multicomp_refine`` is enabled. For
    each fiber with two components and each group of lines whose windows overlap, a successful joint
    fit replaces the sequential BEST/PEK measurements; the replaced values are kept in ``_seq``
    columns and step-3 flags are added to ``pt``.

    Parameters
    ----------
    w : array-like
        Observed wavelengths in Å, shape (n_wave,).
    gas : array-like
        Gas flux density on the observed wavelength grid.
    e : array-like
        One-sigma flux-density error on the supplied grid, in the same units as the
        spectrum.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    stellar : numpy.ndarray, shape (n_fiber, n_wave)
        Stellar model, used for the equivalent widths.
    pt : astropy.table.Table
        Pointing table; receives the ``refine_*`` columns.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    tab_best : astropy.table.Table
        Selected BEST emission-line measurements.
    tab_pek : astropy.table.Table
        PEK emission-line measurements.
    second : dict
        Secondary-component tables, keys ``'BEST'`` and ``'PEK'``.
    p : numpy.ndarray, shape (5, n_fiber)
        Primary Halpha measurements (``spectrum_columns``).
    s : numpy.ndarray, shape (5, n_fiber)
        Secondary Halpha measurements.
    win : numpy.ndarray, shape (n_fiber, 2)
        Velocity half-windows from ``windows``.
    capped : numpy.ndarray of bool
        Window-capping flags from ``windows``, stored in ``pt['refine_vcap']``.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid. Defaults to
        ``None``.

    Returns
    -------
    astropy.table.Table
        QA table with one row per refined group: id, cluster, chi2, velocity-bound flag and the
        primary and secondary velocity limits.

    Notes
    -----
    May modify ``p``, ``pt`` in place.
    """
    calibration = joint_flux_calibration(args)
    from lvmdap.strong_priority import line_keys
    from lvmdap.pek_tools import _clusters, print_progress_bar
    keys=line_keys(catalog)
    rest=np.asarray(catalog['wl'],float)
    sec=second.get('BEST')
    pek=second.get('PEK')
    v=np.vstack((p[0],s[0])).T
    if lsf is not None and 'second_vel_det' in pt.colnames:
        fill = ~np.isfinite(v[:, 1])
        v[fill, 1] = pt['second_vel_det'][fill]
    dv=abs(v[:,0]-v[:,1])
    eligible=np.asarray(pt['second'],bool)&np.isfinite(dv)&(dv<args.multicomp_refine_dv)
    flags=np.zeros(len(pt),'i1')
    edges=np.zeros(len(pt),bool)
    rho=np.full(len(pt),np.nan)
    qa=[]
    if sec is not None:
        inverse={i:j for j,i in enumerate(np.asarray(sec['id_fib'],int))}
        pek_index={} if pek is None else {i:j for j,i in enumerate(np.asarray(pek['id_fib'],int))}
        groups=_clusters(catalog,args.pek_max_cluster_span,args.pek_max_adjacent_distance)
        eligible_rows = np.flatnonzero(eligible)
        for progress, i in enumerate(eligible_rows):
            print_progress_bar(progress, len(eligible_rows), label='Step 3 joint refinement')
            j=inverse[i]
            results=[]
            flags[i]=-1
            for gi,group in enumerate(groups):
                subset=[]; widths=[]
                for table,row in ((tab_best,i),(sec,j)):
                    index=np.array([k for k in group if all(
                        f'{field}_{keys[k]}_best' in table.colnames and
                        np.isfinite(table[f'{field}_{keys[k]}_best'][row]) for field in ('flux','disp')) and
                        table[f'disp_{keys[k]}_best'][row]>0],dtype=int)
                    subset.append(index)
                    widths.append(np.array([table[f'disp_{keys[k]}_best'][row] for k in index]))
                joint = (overlapping_pair(w, gas[i], e[i], bad[i], lsf[i], rest,
                                          np.asarray(group), subset, widths, v[i], win[i], args)
                         if lsf is not None else None)
                if joint is not None:
                    results.append((gi, *joint))
                    continue
                if not all(map(len,subset)):
                    continue
                options = {}
                flux_lower_nsigma = getattr(args, 'pek_flux_lower_nsigma', None)
                if flux_lower_nsigma is not None:
                    options['flux_lower_nsigma'] = flux_lower_nsigma
                    options['scipy_velocity'] = getattr(args, 'multicomp_scipy_experiment', False)
                try:
                    result=joint_fit(w,gas[i],e[i],bad[i],tuple(rest[k] for k in subset),
                                     widths,v[i],win[i],args.pek_fit_padding,**options)
                except (FloatingPointError, np.linalg.LinAlgError):
                    if not options:
                        raise
                    result = None
                if result is None:
                    results=[]
                    break
                results.append((gi,subset,widths,result,False))
            if not results:
                continue
            flags[i] = 2 if any(rescued for _, _, _, _, rescued in results) else 1
            for gi,subset,widths,result,rescued in results:
                flux,cov,chi,vel,edge=result[:5]
                errors=np.sqrt(np.maximum(0,np.diag(cov)))
                error_model = None
                if len(result) <= 6 and getattr(args, 'multicomp_analytic_errors', False):
                    fits = [(table, row, k) for (table, row), group in
                            zip(((tab_best, i), (sec, j)), subset) for k in group]
                    sequential = [np.array([table[f'{field}_{keys[k]}_best'][row]
                                            for table, row, k in fits])
                                  for field in ('flux', 'vel')]
                    at_floor = result[5] == 1 if len(result) > 5 else np.zeros(len(flux), bool)
                    e_new, e_raw, e_seq, _ = refinement_errors(
                        w, gas[i], e[i], bad[i], tuple(rest[k] for k in subset),
                        widths, v[i], win[i], args.pek_fit_padding, flux, vel,
                        at_floor, chi, sequential)
                    e_raw[0] = errors
                    error_model = e_new, e_raw, e_seq
                edges[i]|=edge
                qa.append((str(pt['id'][i]),gi,chi,edge,
                           v[i,0]-win[i,0],v[i,0]+win[i,0],v[i,1]-win[i,1],v[i,1]+win[i,1]))
                flat=[keys[k] for group in subset for k in group]
                if len(result) <= 6 and flat.count(HA)==2:
                    a,b=np.flatnonzero(np.asarray(flat)==HA)
                    rho[i]=cov[a,b]/(errors[a]*errors[b]) if errors[a]*errors[b]>0 else np.nan
                def cont(wl):
                    """Interpolate the stellar continuum at a line wavelength.

                    Used when computing a selected line's equivalent width.

                    Parameters
                    ----------
                    wl : array-like
                        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.

                    Returns
                    -------
                    float
                        Stellar continuum of the current fiber at ``wl``.
                    """
                    return np.interp(wl,w,stellar[i])
                offset=0
                for c,group in enumerate(subset):
                    b,srow=(tab_best,i) if c==0 else (sec,j)
                    p,prow=(tab_pek,i) if c==0 else (pek,pek_index.get(i))
                    for local, k in enumerate(group):
                        key=keys[k]
                        reported = errors[offset] if error_model is None else e_new[0, offset]
                        reported = calibrated_flux_error(reported, flux[offset], calibration)
                        store_measurement(b,srow,'_best',key,flux[offset],reported,vel[c],cont)
                        if error_model is not None:
                            store_refinement_errors(b,srow,'_best',key,
                                                    e_new[:,offset],e_raw[:,offset],e_seq[:,offset])
                        if len(result) > 5:
                            flag = f'fbound_{key}_best'
                            if flag not in b.colnames:
                                b[flag] = np.full(len(b), -1, dtype=np.int8)
                            saved = flag + '_seq'
                            if saved not in b.colnames:
                                b[saved] = b[flag].copy()
                            b[flag][srow] = result[5][offset]
                        if len(result) > 6:
                            method_name = f'best_method_{key}_best'
                            if method_name in b.colnames:
                                b[method_name][srow] = 'JNT'
                            for dest, row, suffix in ((b, srow, '_best'), (p, prow, '_pek')):
                                if dest is None or row is None:
                                    continue
                                bound = f'rbound_{key}{suffix}'
                                if bound not in dest.colnames:
                                    dest[bound] = np.full(len(dest), -1, dtype=np.int16)
                                dest[bound][row] = result[6][offset]
                                for field, value in (('disp', widths[c][local]),
                                                     ('e_vel', result[7][offset]),
                                                     ('e_disp', result[8][offset])):
                                    name = f'{field}_{key}{suffix}'
                                    if name not in dest.colnames:
                                        dest[name] = np.full(len(dest), np.nan)
                                    backup = name + '_seq'
                                    if backup not in dest.colnames:
                                        dest[backup] = np.full(len(dest), np.nan)
                                    dest[backup][row] = dest[name][row]
                                    dest[name][row] = value
                        if p is not None and prow is not None:
                            # Serialize the width used in the joint profile.
                            name=f'disp_{key}_pek'
                            if len(result) <= 6 and name in p.colnames:
                                bk=name+'_seq'
                                if bk not in p.colnames:
                                    p[bk]=np.full(len(p),np.nan)
                                p[bk][prow]=p[name][prow]
                                p[name][prow]=b[f'disp_{key}_best'][srow]
                            store_measurement(p,prow,'_pek',key,flux[offset],reported,vel[c],cont)
                            if error_model is not None:
                                store_refinement_errors(p,prow,'_pek',key,
                                                        e_new[:,offset],e_raw[:,offset],e_seq[:,offset])
                            if len(result) > 5:
                                flag = f'fbound_{key}_pek'
                                if flag not in p.colnames:
                                    p[flag] = np.full(len(p), -1, dtype=np.int8)
                                saved = flag + '_seq'
                                if saved not in p.colnames:
                                    p[saved] = p[flag].copy()
                                p[flag][prow] = result[5][offset]
                        offset+=1
    pt['refined']=flags
    pt['refine_vwin']=win
    pt['refine_dv']=dv
    pt['refine_rho_halpha']=rho
    pt['refine_vbound']=edges
    pt['refine_vcap']=capped
    return (Table(rows=qa,names=('id','cluster','chi2','vbound','p_min','p_max','s_min','s_max'))
            if qa else Table(names=('id','cluster','chi2','vbound','p_min','p_max','s_min','s_max'),
                             dtype=('U32','i4','f8','bool','f8','f8','f8','f8')))


def status_hdu(table, name, *, extra_signed=()):
    """Encode signed byte status via FITS B with TZERO = -128.

    Used by ``dap.py`` and ``gaia_live`` to write tables with signed status columns (``refined``,
    ``forced_status`` and ``extra_signed``) as unsigned bytes with TZERO = -128, so readers recover
    the signed values.

    Parameters
    ----------
    table : astropy.table.Table
        Table to write.
    name : str
        EXTNAME of the HDU.
    extra_signed : tuple of str
        Further signed byte columns. Defaults to ``()``.

    Returns
    -------
    hdu : astropy.io.fits.BinTableHDU
        Table HDU with the encoded columns.
    """
    from astropy.io import fits
    signed=[key for key in ('refined', 'forced_status', *extra_signed) if key in table.colnames]
    copy=table.copy(copy_data=False)
    for key in signed:
        copy[key]=(np.asarray(table[key],dtype='i2')+128).astype('u1')
    hdu=fits.BinTableHDU(copy,name=name)
    for key in signed:
        field=hdu.columns.names.index(key)+1
        hdu.header[f'TZERO{field}']=-128
    return hdu
