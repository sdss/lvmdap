"""Stage 1 measurements of a secondary gas component from the V1 scan.

This stage uses component scan candidates to revise the primary and measure the
secondary, including sequential subtraction and masked or partial fits.
"""

from time import perf_counter

import numpy as np
from astropy.table import Table

from lvmdap.table_accumulator import TableAccumulator
from lvmdap.component_scan import C_KMS, HALPHA
from lvmdap.linked_line_fitter import fit_linked_lines
from lvmdap.gas_width import gas_sigma_max_intrinsic_kms
from lvmdap.multicomp_continuum import line_windows
from lvmdap.pek_tools import print_progress_bar, _clusters
from lvmdap.strong_priority import (
    blend_flags, catalog_membership, clear_lines, fixed_group_amplitudes,
    fit_primary_pm, line_keys, measure_np, np_group_seed, set_ratio_flag,
)


def pick_pair(velocities, kinds, scores, seed, wave, lsf, bounds=(-np.inf, np.inf)):
    """Keep the primary in the gas-prior interval; rank remaining peaks by score.

    The preliminary and final component passes use this choice to distinguish a
    prior-supported primary from a separate peak.

    Parameters
    ----------
    velocities : array-like
        Line or component velocities in km/s, indexed as described by the caller.
    kinds : array-like
        Candidate classifications alongside scan velocities, including Hα-only detections.
    scores : array-like
        Detection strengths used to rank candidate velocities.
    seed : float
        Preferred gas velocity in km/s.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    bounds : tuple
        Lower and upper allowed component velocities in km/s. Defaults to ``(-np.inf,
        np.inf)``.

    Returns
    -------
    tuple
        Primary and secondary velocities in km/s, Hα-only flag and prior fallback flag, with
        NaN for missing velocities.
    """
    valid = np.flatnonzero(np.isfinite(velocities))
    candidates = valid[(velocities[valid]>=bounds[0]) & (velocities[valid]<=bounds[1])]
    fallback = not len(candidates)
    if not np.isfinite(seed):
        if fallback:
            return np.nan, np.nan, False, True
        seed=float(np.mean(bounds)) if np.all(np.isfinite(bounds)) else velocities[candidates[0]]
    seed=float(np.clip(seed,*bounds))
    primary=(seed if fallback else velocities[candidates[np.argmin(abs(velocities[candidates]-seed))]])
    center=HALPHA*(1+primary/C_KMS)
    width=np.hypot(np.interp(center,wave,lsf),center*30/C_KMS)
    candidates=valid[abs(velocities[valid]-primary)>2.5*width*C_KMS/center]
    if not len(candidates):
        return primary,np.nan,False,fallback
    secondary=candidates[np.argmax(scores[candidates])]
    return primary,velocities[secondary],bool(kinds[secondary]),fallback


def pick_cloud_pair(velocities, kinds, scores, seed, wave, lsf, cloud, mw):
    """Use the Cloud prior for C01 and classify scan peaks by identity.

    Cloud pointings need the foreground identity as well as a ranking when the two velocity
    windows overlap.

    Parameters
    ----------
    velocities : array-like
        Line or component velocities in km/s, indexed as described by the caller.
    kinds : array-like
        Candidate classifications alongside scan velocities, including Hα-only detections.
    scores : array-like
        Detection strengths used to rank candidate velocities.
    seed : float
        Preferred gas velocity in km/s.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    cloud : tuple
        Cloud or foreground velocity interval in km/s for component assignment.
    mw : tuple
        Cloud or foreground velocity interval in km/s for component assignment.

    Returns
    -------
    tuple
        Ordered velocities in km/s, Hα-only and fallback flags, foreground identity code and
        adopted primary limits in km/s.
    """
    in_cloud = (velocities >= cloud[0]) & (velocities <= cloud[1])
    in_mw = (velocities >= mw[0]) & (velocities <= mw[1])
    if not np.any(in_cloud | in_mw):
        primary, secondary, only, fallback = pick_pair(
            np.asarray([]), np.asarray([]), np.asarray([]), seed, wave, lsf, cloud)
        return primary, secondary, only, fallback, 0, cloud
    choice = np.flatnonzero(in_cloud & ~in_mw)
    if len(choice):
        i = choice[np.argmin(abs(velocities[choice] - seed))]
        v = velocities[i]
        center = HALPHA*(1+v/C_KMS)
        width = np.hypot(np.interp(center,wave,lsf),center*30/C_KMS)
        remaining = np.flatnonzero(in_mw & (abs(velocities-v) > 2.5*width*C_KMS/center))
        if len(remaining):
            j = remaining[np.argmax(scores[remaining])]
            return v, velocities[j], bool(kinds[j]), False, 2, cloud
        return v, np.nan, False, False, -1, cloud
    if not np.any(in_cloud):
        primary, secondary, only, fallback = pick_pair(
            velocities[in_mw], kinds[in_mw], scores[in_mw], seed, wave, lsf, cloud)
        return primary, secondary, only, fallback, 2 if np.isfinite(secondary) else -1, cloud
    candidates = np.flatnonzero(in_cloud | in_mw)
    j = candidates[np.argmax(scores[candidates])]
    if len(candidates) > 1:
        # Without a distinct Cloud anchor, rank by scan strength and leave
        # the Galactic identity unknown.
        limits = cloud if in_cloud[j] else mw
        primary, secondary, only, fallback = pick_pair(
            velocities[candidates], kinds[candidates], scores[candidates],
            velocities[j], wave, lsf, limits)
        return primary, secondary, only, fallback, 0, limits
    return velocities[j], np.nan, False, False, 0, cloud


def primary_component_choice(velocities, kinds, scores, seed, wave, lsf, bounds, mw_bounds):
    """Select the primary and secondary gas identities for a fiber.

    Dispatches between the Cloud/MW windows and the ordinary gas-prior interval.

    Parameters
    ----------
    velocities : array-like
        Line or component velocities in km/s, indexed as described by the caller.
    kinds : array-like
        Candidate classifications alongside scan velocities, including Hα-only detections.
    scores : array-like
        Detection strengths used to rank candidate velocities.
    seed : float
        Preferred gas velocity in km/s.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    bounds : tuple
        Lower and upper allowed component velocities in km/s.
    mw_bounds : tuple
        Cloud or foreground velocity interval in km/s for component assignment.

    Returns
    -------
    tuple
        Ordered velocities in km/s, Hα-only and fallback flags, foreground identity code and
        adopted primary limits in km/s.
    """
    if mw_bounds is None:
        primary, secondary, only, fallback = pick_pair(
            velocities, kinds, scores, seed, wave, lsf, bounds)
        return primary, secondary, only, fallback, 0, bounds
    return pick_cloud_pair(velocities, kinds, scores, seed, wave, lsf, bounds, mw_bounds)


def keep_preliminary_primary(primary, pair, fallback):
    """Decide whether the preliminary primary fit can be kept.

    The decision depends on the selected pair, primary and fallback state.

    Parameters
    ----------
    primary : float
        Primary component velocity in km/s.
    pair : bool
        Whether the scan resolved two components.
    fallback : bool
        Whether component assignment fell back to the prior.

    Returns
    -------
    bool
        True when the component loop retains the preliminary primary fit.
    """
    return not np.isfinite(primary) or (fallback and not pair)


def component_bad(wave, lsf, strong, velocity):
    """Mask strong lines of the other gas component.

    The mask follows strong transitions at a supplied component velocity. Not called within
    lvmdap.

    Combines the strong catalogue and LSF widths at the supplied velocity.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    strong : array-like
        Rest wavelengths of the strong transitions in Å.
    velocity : float
        Line-of-sight velocity in km/s.

    Returns
    -------
    ndarray of bool
        Spectral pixels covered by strong lines at the trial velocity.
    """
    if not np.isfinite(velocity):
        return np.zeros(wave.shape,dtype=bool)
    return line_windows(wave,lsf, np.asarray(strong)*(1+velocity/C_KMS),
                        nsigma=3.,sigma_int=30.)


def _np_measure(wave, gas, err, bad, lsf, catalog, velocity, stellar, hdr, args,
                halfwidth, *, mc_lines=True, direct_names=True):
    """Measure the supplied component with the NP estimator.

    Uses the configured Monte Carlo or intermediate error mode and returns tabular line
    measurements.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    err : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    velocity : float
        Line-of-sight velocity in km/s.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    hdr : astropy.io.fits.Header
        FITS header containing the spectral or exposure metadata.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    halfwidth : float
        Velocity search half-width in km/s.
    mc_lines : ndarray of bool
        Catalogue lines whose reported uncertainties require Monte Carlo draws. Defaults to
        ``True``.
    direct_names : bool
        Return column names directly for per-fiber table assembly. Defaults to ``True``.

    Returns
    -------
    astropy.table.Table
        One NP measurement row with line fluxes, kinematics, equivalent widths and errors.

    Notes
    -----
    May modify ``hdr`` in place.
    """
    from lvmdap.flux_elines_tools import flux_elines_RSS_EW_cl

    if not direct_names:
        hdr = hdr.copy()
        hdr['NAXIS2'] = 1
    data, metadata = flux_elines_RSS_EW_cl(
        gas[None],hdr,max(30,int(args.N_MC)),catalog,[velocity],.8,
        eflux__wyx=err[None],flux_ssp__wyx=stellar[None],w_range=args.w_range_FE,
        sigma_we=1.,template_velocity_range=min(60.,halfwidth),bad_pixel_mask=bad[None],
        _direct_names=direct_names, _mc_lines=mc_lines)
    names = metadata if direct_names else [
        f'{metadata[f"NAME{k}"]}_{metadata[f"WAVE{k}"]}'.replace(' ', '_')
        for k in range(data.shape[0])
    ]
    return Table(data.T, names=names)


def _linfit(wave, gas, err, bad, lsf, rest, starts, labels, fixed=None, primary_bounds=None, *, flux_lower_nsigma=None,
            sigma_limits=None):
    """Fit component amplitudes and kinematics with the linked line solver.

    The supplied starts and optional limits define the component fit.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    err : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    rest : array-like
        Rest wavelength in Å for each fitted line.
    starts : array-like
        Initial component velocities in km/s.
    labels : array-like
        Component identifier for each line in the joint fit.
    fixed : dict
        Kinematic constraints keyed by component. Defaults to ``None``.
    primary_bounds : tuple
        Lower and upper allowed component velocities in km/s. Defaults to ``None``.
    flux_lower_nsigma : float
        Noise multiplier setting the lower bound on fitted line flux. Defaults to ``None``.
    sigma_limits : tuple or None
        ``(sigma[3] [km/s], sigma-gas [Angstrom])`` from the YAML. The fitted intrinsic
        dispersion is bounded above by max(sqrt(LSF**2 + (lambda*sigma[3]/c)**2), sigma-gas)
        converted to km/s; the largest value over the fitted lines is used. ``None`` leaves
        it unbounded.
        Defaults to ``None``.

    Returns
    -------
    dict
        Joint Gaussian fit with per-line amplitudes and kinematics.
    """
    start=dict(enumerate(starts))
    bounds={k:(v-33,v+33) for k,v in start.items()}
    if primary_bounds is not None:
        lo,hi=bounds[0]
        bounds[0]=(max(lo,primary_bounds[0]),min(hi,primary_bounds[1]))
    sigma_bounds=None
    if sigma_limits is not None:
        centers=np.asarray(rest,float)*(1+float(starts[0])/C_KMS)
        cap=float(np.nanmax(gas_sigma_max_intrinsic_kms(
            centers,np.interp(centers,wave,lsf),*sigma_limits)))
        if np.isfinite(cap) and cap>0:
            sigma_bounds=(0.0,cap)
    return fit_linked_lines(
        wave,gas,err,np.asarray(rest),lsf,initial_velocity=starts[0],
        velocity_groups=labels,dispersion_groups=labels,bad_pixel_mask=bad,
        flux_lower_nsigma=flux_lower_nsigma,
        sigma_kms_bounds=sigma_bounds,
        component_velocity_starts=start,
        component_velocity_bounds=bounds,
        fixed_velocities={k:v[0] for k,v in (fixed or {}).items()},
        fixed_sigmas_kms={k:v[1] for k,v in (fixed or {}).items()})


def _kinematics(wave, lsf, fitted, index, rest):
    """Read one line's fitted velocity and wavelength width.

    Uses the fit output and the instrumental profile on the observed grid.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    fitted : dict
        Linked-line fit containing measured velocities and widths.
    index : int
        Zero-based row or element selected for processing.
    rest : float
        Rest wavelength of the selected transition in Å.

    Returns
    -------
    tuple
        Velocity and deconvolved Gaussian sigma in km/s or None for invalid kinematics.
    """
    v=fitted['vel'][index]
    center=rest*(1+v/C_KMS)
    width=fitted['disp'][index]
    if not(np.isfinite(v) and np.isfinite(width) and width>0):
        return None
    intrinsic=np.sqrt(max(0.,width**2-np.interp(center,wave,lsf)**2))*C_KMS/center
    return v,intrinsic


def _store(row, suffix, keys, data, columns, continuum, wave):
    """Store per-line measurements in the component result row.

    The destination fields are identified by their catalogue keys and method suffix.

    Parameters
    ----------
    row : astropy.table.Table
        Single-fiber line measurements for the current component.
    suffix : str
        Measurement method suffix appended to line column names.
    keys : sequence
        Line identifiers in catalogue order.
    data : dict
        Fitted line parameters and uncertainties to store.
    columns : array-like
        Positions of fitted lines in the complete catalogue.
    continuum : array-like
        Stellar continuum on the observed grid in input flux-density units, one spectrum per
        fitted fiber.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.

    Notes
    -----
    May modify ``row`` in place.
    """
    for i,j in enumerate(columns):
        key=keys[j]
        if 'fbound' in data:
            row[f'fbound_{key}{suffix}'] = np.array([data['fbound'][i]], dtype=np.int8)
        for field in ('flux','e_flux','vel','e_vel','disp','e_disp'):
            row[f'{field}_{key}{suffix}'][0]=data[field][i]
        if np.isfinite(data['vel'][i]):
            center=float(key.rsplit('_',1)[-1])*(1+data['vel'][i]/C_KMS)
            level=np.interp(center,wave,continuum)
            if np.isfinite(level) and abs(level)>1e-20:
                row[f'EW_{key}{suffix}'][0]=-data['flux'][i]/abs(level)
                row[f'e_EW_{key}{suffix}'][0]=data['e_flux'][i]/abs(level)


def blank_row(pt, index, keys, suffix):
    """Create an empty measurement row for a pointing-table fiber.

    Populates identifiers and the initial missing measurements for the given keys.

    Parameters
    ----------
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    index : int
        Zero-based row or element selected for processing.
    keys : sequence
        Line identifiers in catalogue order.
    suffix : str
        Measurement method suffix appended to line column names.

    Returns
    -------
    astropy.table.Table
        Fiber identifiers and empty measurement columns for one component.
    """
    identity={name:[pt[name][index]] for name in ('id','fiberid') if name in pt.colnames}
    identity['id_fib']=[index]
    row=Table(identity)
    for key in keys:
        for field in ('flux','e_flux','vel','e_vel','disp','e_disp','EW','e_EW'):
            row[f'{field}_{key}{suffix}']=[np.nan]
    return row


def linked_clusters(wave, gas, err, bad, lsf, stellar, catalog, groups,
                    strong, flag, velocities, rows, suffix, ha_only, bounds, elapsed,
                    sigma_limits=None):
    """Fit both components, then solve weak line amplitudes at fixed kinematics.

    The joint branch of the component fit uses the strong transitions to constrain weaker
    neighbors.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    err : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    groups : sequence
        Groups of catalogue line indices fitted together.
    strong : ndarray of bool
        Strong-line membership in catalogue order.
    flag : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    velocities : array-like
        Line or component velocities in km/s, indexed as described by the caller.
    rows : sequence
        Measurement tables used for component selection.
    suffix : str
        Measurement method suffix appended to line column names.
    ha_only : bool
        Restrict secondary measurements to the Hα-only case.
    bounds : tuple
        Lower and upper allowed component velocities in km/s.
    elapsed : dict
        Timing counters updated for the component fitting stages.
    sigma_limits : tuple or None
        ``(sigma[3] [km/s], sigma-gas [Angstrom])`` upper gas-width limit passed to
        ``_linfit``. Defaults to ``None``.

    Notes
    -----
    May modify ``elapsed`` in place.
    """
    started=perf_counter()
    rest=np.asarray(catalog['wl'],float)
    keys=line_keys(catalog)
    ha=np.flatnonzero(abs(rest-HALPHA)<.05)
    global_anchor=None
    if ha_only and len(ha):
        j=ha[0]
        fit=_linfit(wave,gas,err,bad,lsf,rest[[j,j]],velocities,[0,1],primary_bounds=bounds,
                    sigma_limits=sigma_limits)
        global_anchor=_kinematics(wave,lsf,fit,1,rest[j])
    for group in groups:
        idx=np.asarray(group)
        primary=idx[~flag[0,idx]]
        secondary=idx[~flag[1,idx]]
        if ha_only:
            secondary=secondary[strong[secondary]] if global_anchor else np.empty(0,int)
        active=(primary,secondary)
        first=[members[strong[members]] if strong[members].any() else members for members in active]
        k0,k1=first
        fitting=np.r_[k0,k1]
        if not len(fitting): continue
        label=np.repeat([0,1],[len(k0),len(k1)])
        fixed={1:global_anchor} if global_anchor is not None and len(k1) else {}
        solution=_linfit(wave,gas,err,bad,lsf,rest[fitting],velocities,label,fixed,primary_bounds=bounds,
                         sigma_limits=sigma_limits)
        for comp,k in enumerate(first):
            sl=slice(0,len(k0)) if comp==0 else slice(len(k0),len(fitting))
            _store(rows[comp],suffix,keys,{n:solution[n][sl] for n in
                   ('flux','e_flux','vel','e_vel','disp','e_disp')},k,stellar,wave)
        fixed={}
        weak=[]
        for comp,k in enumerate(first):
            anchor=_kinematics(wave,lsf,solution,0 if comp==0 else len(k0),
                               rest[k[0]]) if len(k) else None
            use=np.setdiff1d(active[comp],k) if anchor is not None else np.empty(0,int)
            if len(use): fixed[comp]=anchor
            weak.append(use)
        if not sum(map(len,weak)): continue
        cols=np.concatenate(weak)
        model_residual=gas-solution['model']
        b3_started=perf_counter()
        second=_linfit(wave,model_residual,err,bad,lsf,rest[cols],velocities,
                        np.repeat([0,1],list(map(len,weak))),fixed,
                        sigma_limits=sigma_limits)
        for comp,k in enumerate(weak):
            sl=slice(0,len(weak[0])) if comp==0 else slice(len(weak[0]),len(cols))
            _store(rows[comp],suffix,keys,{n:second[n][sl] for n in
                   ('flux','e_flux','vel','e_vel','disp','e_disp')},k,stellar,wave)
        elapsed['joint_B3_subset']+=perf_counter()-b3_started
    elapsed['joint_'+suffix[1:]]+=perf_counter()-started


def _fit_sequential_secondary(wave, gas, err, bad, lsf, stellar, catalog,
                              strong, flag, v, pt, i, hdr, args, only, bounds=None, *,
                              intermediate=False, direct_names=True, skip_intermediate_mc=False):
    """Fit the secondary component from the primary-subtracted spectrum.

    Uses the supplied velocity, masks, and supporting lines to build the secondary
    measurements.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    err : array-like
        One-sigma uncertainties matching the spectrum or RSS in flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    strong : ndarray of bool
        Strong-line membership in catalogue order.
    flag : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    v : float
        Line-of-sight velocity in km/s.
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    i : int
        Zero-based spectrum index in the current batch.
    hdr : astropy.io.fits.Header
        FITS header containing the spectral or exposure metadata.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    only : bool
        Restrict secondary measurements to the Hα-only case.
    bounds : tuple
        Lower and upper allowed component velocities in km/s. Defaults to ``None``.
    intermediate : bool
        Mark a provisional measurement that will be superseded. Defaults to ``False``.
    direct_names : bool
        Return column names directly for per-fiber table assembly. Defaults to ``True``.
    skip_intermediate_mc : bool
        Allow analytic errors for provisional measurements. Defaults to ``False``.

    Returns
    -------
    tuple
        Secondary NP and PEK rows including empty fields for unmeasured lines.
    """
    from lvmdap.pek_tools import fit_pek_rss

    keys=line_keys(catalog)
    idx=np.flatnonzero(~flag & (strong if only else True))
    row=blank_row(pt,i,keys,'')
    pek=blank_row(pt,i,keys,'_pek')
    if not len(idx): return row,pek
    flux_lower_nsigma = getattr(args, 'pek_flux_lower_nsigma', None)
    cat=catalog[idx]
    window = (v - 33, v + 33)
    if bounds is not None:
        window = (max(window[0], bounds[0]), min(window[1], bounds[1]))
    if only:
        rest=np.asarray(catalog['wl'],float)
        ha=np.flatnonzero(abs(rest-HALPHA)<.05)
        if not len(ha): return row,pek
        h=_linfit(wave,gas,err,bad,lsf,rest[ha],[v],[0],primary_bounds=bounds,
                  sigma_limits=(float(args.sigma[3]),float(args.sigma_gas)),
                  flux_lower_nsigma=flux_lower_nsigma)
        anchor=_kinematics(wave,lsf,h,0,rest[ha[0]])
        if anchor is None: return row,pek
        _store(pek,'_pek',keys,h,ha,stellar,wave)
        other=idx[np.abs(rest[idx]-HALPHA)>=.05]
        groups=_clusters(catalog,args.pek_max_cluster_span,args.pek_max_adjacent_distance)
        for group in groups:
            subset=np.intersect1d(other,group)
            if len(subset):
                f=_linfit(wave,gas-h['model'],err,bad,lsf,rest[subset],[v],
                          np.zeros(len(subset),int),{0:anchor},
                          flux_lower_nsigma=flux_lower_nsigma,
                          sigma_limits=(float(args.sigma[3]),float(args.sigma_gas)))
                _store(pek,'_pek',keys,f,subset,stellar,wave)
        mc_lines = (np.asarray(line_keys(cat)) == 'Halpha_6562.85'
                    if skip_intermediate_mc and not intermediate else not intermediate)
        active = _np_measure(wave, gas, err, bad, lsf, cat, anchor[0], stellar, hdr, args, 33.,
                             mc_lines=mc_lines, direct_names=direct_names)
    else:
        active = _np_measure(wave, gas, err, bad, lsf, cat, v, stellar, hdr, args, 33.,
                             mc_lines=not intermediate, direct_names=direct_names)
        no_pm=blank_row(pt,i,keys,'_pm')
        out,_=fit_pek_rss(
            gas[None],err[None],[v],[.8],cat,no_pm,active,wl=wave,lsf_spectrum=lsf,
            bad_pixel_mask=bad[None],velocity_tolerance=args.pek_velocity_tolerance,
            dispersion_tolerance=args.pek_dispersion_tolerance,velocity_start=args.pek_velocity_start,
            map_velocity_bounds=window,np_weighted_halfwidth=args.pek_np_weighted_halfwidth,
            max_cluster_span=args.pek_max_cluster_span,
            max_adjacent_distance=args.pek_max_adjacent_distance,
            strong_members=strong[idx],
            show_progress=False, flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None),
            sigma_max_kms=float(args.sigma[3]), sigma_gas=float(args.sigma_gas),
            line_window_n_sigma=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
            fit_validity_n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)))
        for name in out.colnames:
            if name in pek.colnames or name.startswith('fbound_'): pek[name]=out[name]
        for group in _clusters(cat,args.pek_max_cluster_span,args.pek_max_adjacent_distance):
            member=idx[group]
            if strong[member].any() and not strong[member].all():
                fixed_group_amplitudes(wave,gas,err,lsf,bad,stellar,catalog[member],
                                       catalog[member[strong[member]]],pek,'_pek',
                                       flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None))
    for name in active.colnames:
        if name in row.colnames: row[name]=active[name]
    if only:
        lock_halpha_only(row, pek, keys, strong)
    return row,pek


def lock_halpha_only(np_row, pek, keys, strong):
    """Keep the fixed-kinematics measurement of supporting strong lines.

    After a secondary Hα-only detection, preserve the supporting lines measured at its
    kinematics.

    Parameters
    ----------
    np_row : astropy.table.Table
        Single-fiber line measurements for the current component.
    pek : astropy.table.Table
        Single-fiber line measurements for the current component.
    keys : sequence
        Line identifiers in catalogue order.
    strong : ndarray of bool
        Strong-line membership in catalogue order.

    Notes
    -----
    May modify ``np_row`` in place.
    """
    for key, is_strong in zip(keys,strong):
        if not is_strong or key=='Halpha_6562.85':
            continue
        for field in ('flux','e_flux','vel','e_vel','disp','e_disp','EW','e_EW'):
            name=f'{field}_{key}'
            np_row[name]=pek[name+'_pek']



def _primary_sequential(wave, gas, error, lsf, stellar, bad, catalog, groups, pm_groups, strong,
                        flag, v, pt, index, hdr, args, old, bounds, elapsed, *,
                        direct_names=True, skip_intermediate_mc=False):
    """Refit the primary spectrum after accounting for the secondary.

    Keeps the configured PM and NP measurements and the component diagnostics.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    groups : sequence
        Groups of catalogue line indices fitted together.
    pm_groups : sequence
        Groups of catalogue line indices fitted together.
    strong : ndarray of bool
        Strong-line membership in catalogue order.
    flag : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    v : float
        Line-of-sight velocity in km/s.
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    index : int
        Zero-based row or element selected for processing.
    hdr : astropy.io.fits.Header
        FITS header containing the spectral or exposure metadata.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    old : sequence
        Preliminary measurements available for reuse.
    bounds : tuple
        Lower and upper allowed component velocities in km/s.
    elapsed : dict
        Timing counters updated for the component fitting stages.
    direct_names : bool
        Return column names directly for per-fiber table assembly. Defaults to ``True``.
    skip_intermediate_mc : bool
        Allow analytic errors for provisional measurements. Defaults to ``False``.

    Returns
    -------
    tuple
        Primary NP, PM and PEK measurements for this fiber.

    Notes
    -----
    May modify ``elapsed`` in place.
    """
    from lvmdap.dap_core import fit_rss_pm_clusters
    from lvmdap.pek_tools import fit_pek_rss

    keys=line_keys(catalog)
    row,pm,pek=[x.copy() for x in old]
    lo,hi=max(v-33.,bounds[0]),min(v+33.,bounds[1])
    center=(lo+hi)/2.
    halfwidth=(hi-lo)/2.
    started=perf_counter()
    eligible=~flag
    sub=catalog[eligible]
    mc_lines = np.ones(len(catalog), dtype=bool)
    if skip_intermediate_mc:
        for group in groups:
            if np_group_seed(strong[group], flag[group]).any():
                mc_lines[group] = False
    active = _np_measure(wave, gas, error, bad, lsf, sub, v, stellar, hdr, args, halfwidth,
                         mc_lines=mc_lines[eligible], direct_names=direct_names)
    for name in active.colnames:
        if name in row.colnames: row[name]=active[name]
    elapsed['primary_NP']+=perf_counter()-started
    started=perf_counter()
    groups_cat=[catalog[g] for g in groups]
    row = measure_np(hdr, gas, error, stellar, bad, catalog, groups_cat, strong, flag,
                     v, halfwidth, args, row, direct_names=direct_names)
    elapsed['primary_B3']+=perf_counter()-started
    started=perf_counter()
    pm_catalog=[catalog[g] for g in pm_groups]
    strong_groups=[catalog[g] for g in pm_groups if strong[g].all()]
    if strong_groups:
        fit_rss_pm_clusters(wave,gas,error,lsf,stellar,strong_groups,pm,center/C_KMS,args,
                            i_fib=index,gas_fit_halfwidth=halfwidth,z_gas_input=center/C_KMS,
                            bad_pixel_mask=bad)
    elapsed['primary_PM']+=perf_counter()-started
    started=perf_counter()
    pm=fit_primary_pm(wave,gas,error,lsf,stellar,bad,catalog,pm_catalog,strong,flag,
                      center,halfwidth,args,pm,index)
    elapsed['primary_B3']+=perf_counter()-started
    started=perf_counter()
    fit,_=fit_pek_rss(gas[None],error[None],[v],[.8],catalog,pm,row,wl=wave,lsf_spectrum=lsf,
        bad_pixel_mask=bad[None],velocity_tolerance=args.pek_velocity_tolerance,
        dispersion_tolerance=args.pek_dispersion_tolerance,velocity_start=args.pek_velocity_start,
        map_velocity_bounds=[lo,hi],np_weighted_halfwidth=args.pek_np_weighted_halfwidth,
        max_cluster_span=args.pek_max_cluster_span,max_adjacent_distance=args.pek_max_adjacent_distance,
        strong_members=strong,excluded_lines=flag[None],
        show_progress=False, flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None),
            sigma_max_kms=float(args.sigma[3]), sigma_gas=float(args.sigma_gas),
            line_window_n_sigma=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
            fit_validity_n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)))
    for name in fit.colnames:
        if name in pek.colnames or name.startswith('fbound_'): pek[name]=fit[name]
    elapsed['primary_PEK']+=perf_counter()-started
    started=perf_counter()
    for group in groups:
        g=np.asarray(group)
        if strong[g].any() and not strong[g].all():
            fixed_group_amplitudes(wave,gas,error,lsf,bad,stellar,catalog[g[eligible[g]]],
                                   catalog[g[strong[g]]],pek,'_pek',
                                   flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None))
    elapsed['primary_B3']+=perf_counter()-started
    return row,pm,pek


def _best(wave, gas, error, bad, catalog, groups, flag, rows, ratio, priority, *, retain_partial=False):
    """Select the BEST measurements among component methods.

    Applies common-pixel scoring and the configured priority or partial-group rules.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    groups : sequence
        Groups of catalogue line indices fitted together.
    flag : ndarray of bool
        Blended or excluded lines in catalogue order, per component for joint fits.
    rows : sequence
        Measurement tables used for component selection.
    ratio : float
        Line ratio constraint used for strong-line selection.
    priority : bool
        Apply strong-line precedence to blended measurements.
    retain_partial : bool
        Keep eligible partial measurements when fitting is incomplete. Defaults to ``False``.

    Returns
    -------
    astropy.table.Table
        Selected line measurements and winning methods after applying blend restrictions.
    """
    from lvmdap.dap_core import select_best_emission_lines

    keys=line_keys(catalog)
    limits={}
    for name,suffix,table in zip(('NP','PM','PEK'),('','_pm','_pek'),rows):
        if table is None: continue
        clear_lines(table,keys,flag[None],suffix)
        if priority:
            limits[name,'HeII_6560.10']=set_ratio_flag(table,suffix,ratio)
    best=select_best_emission_lines(
        catalog,*rows,wl=wave,gas_spectrum=gas,error_spectrum=error,bad_pixel_mask=bad,
        el_clusters=[catalog[g] for g in groups],excluded_lines=flag[None],
        method_limits=limits, retain_partial=retain_partial)
    return best


def _remove_outside_prior(table, keys, suffix, bounds):
    """Clear line measurements outside the adopted velocity limits.

    Applies the limits to the method-specific fields of the supplied table.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    keys : sequence
        Line identifiers in catalogue order.
    suffix : str
        Measurement method suffix appended to line column names.
    bounds : tuple
        Lower and upper allowed component velocities in km/s.

    Returns
    -------
    bool
        Whether any velocity fell outside the prior and triggered removal.
    """
    outside=np.zeros(len(keys),bool)
    for j,key in enumerate(keys):
        name=f'vel_{key}{suffix}'
        if name in table.colnames:
            velocity=table[name][0]
            outside[j]=np.isfinite(velocity) and not bounds[0]<=velocity<=bounds[1]
    if outside.any():
        clear_lines(table,keys,outside[None],suffix)
    return bool(outside.any())



def _copy_primary_best(target, index, row):
    """Copy a selected BEST row into the primary table.

    Copies only fields available at the specified primary index.

    Parameters
    ----------
    target : astropy.table.Table
        Measurement table with one row per spectrum.
    index : int
        Zero-based row or element selected for processing.
    row : astropy.table.Table
        Single-fiber line measurements for the current component.

    Notes
    -----
    May modify ``target`` in place.
    """
    for name in row.colnames:
        if name not in target.colnames:
            target[name] = np.zeros(len(target), dtype=row[name].dtype)
        target[name][index] = row[name][0]


def subtract_component(wave, observed, error, bad, row, keys, groups, *, qa=None):
    """Subtract every valid BEST profile and add available prediction variance.

    Sequential fitting propagates model uncertainty into the errors used to fit the remaining
    component.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    observed : array-like
        Measured BP and RP fluxes in that order.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units. The
        leading axis indexes spectra when the routine consumes an RSS.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    row : astropy.table.Table
        Single-fiber line measurements for the current component.
    keys : sequence
        Line identifiers in catalogue order.
    groups : sequence
        Groups of catalogue line indices fitted together.
    qa : dict
        Diagnostic counters accumulated during component fitting. Defaults to ``None``.

    Returns
    -------
    tuple of numpy.ndarray
        Residual flux density and its propagated one-sigma errors, in the same units and
        shape as the observed spectrum.

    Notes
    -----
    May modify ``qa`` in place.
    """
    from lvmdap.dap_core import create_best_emission_model
    from lvmdap.flux_lower_bound import coefficient_covariance

    residual = np.asarray(observed, dtype=float) - create_best_emission_model(wave, row)[0]
    variance = np.asarray(error, dtype=float)**2
    valid = ~bad & np.isfinite(error) & (error > 0) & np.isfinite(observed)

    def number(field, key):
        """Read a scalar BEST field for the selected line.

        Missing fields are represented as undefined in the subtraction calculation.

        Parameters
        ----------
        field : str
            Physical quantity prefix of the measurement column.
        key : str
            Line identifier combining name and rest wavelength.

        Returns
        -------
        float
            Requested scalar from the BEST row, or NaN when the field is absent.
        """
        name = f'{field}_{key}_best'
        return float(row[name][0]) if name in row.colnames else np.nan

    for group in groups:
        pek_columns = []
        pek_diagonal = np.zeros_like(variance)
        for index in group:
            key = keys[index]
            flux, velocity, width = (number(field, key) for field in ('flux', 'vel', 'disp'))
            if not np.all(np.isfinite([flux, velocity, width])) or width <= 0:
                continue
            method = f'best_method_{key}_best'
            method = str(row[method][0]).upper() if method in row.colnames else ''
            errors = np.array([number(field, key) for field in ('e_flux', 'e_vel', 'e_disp')])
            available = np.isfinite(errors) & (errors >= 0)
            if qa is not None and not np.all(available):
                qa['lines_missing_errors'] += 1
            rest = float(key.rsplit('_', 1)[-1])
            delta = (wave - rest*(1 + velocity/C_KMS))/width
            profile = np.exp(-0.5 * delta**2) / (np.sqrt(2*np.pi)*width)
            model = flux * profile
            jacobian = np.column_stack((profile, model * delta * rest/(width*C_KMS),
                                        model * (delta**2 - 1)/width))
            fitted = available & (errors > 0)
            diagonal = np.sum((jacobian[:, fitted] * errors[fitted])**2, axis=1)
            if method == 'PEK' and np.any(fitted):
                # BEST carries the selected PEK estimates and marginal errors.
                # Reconstruct a local covariance for the available parameters.
                pek_columns.append(jacobian[:, fitted])
                pek_diagonal += diagonal
            else:
                variance += diagonal
        if pek_columns:
            jacobian = np.column_stack(pek_columns)
            covariance = coefficient_covariance(jacobian[valid] / error[valid, None])
            if covariance is None:
                if qa is not None:
                    qa['pek_diagonal_groups'] += 1
                variance += pek_diagonal
            else:
                variance += np.maximum(np.einsum('ij,jk,ik->i', jacobian, covariance, jacobian), 0)
    return residual, np.sqrt(variance)


def run_two_component(wave, gas, error, lsf, stellar, bad, catalog, strong_cat, pt,
                      hdr, args, primary_tables, velocities, kinds, scores, seeds, el_clusters, bounds=(-np.inf,np.inf), elapsed=None, *, best_table=None, pilot_qa=None, mw_bounds=None, fiber_np=False, fiber_workers=1):
    """Replace qualifying primary fibers and create sparse secondary tables.

    With best_table, update it in place and return the changed-row count.
    Callers without a destination receive the historical mapping of BEST rows.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    stellar : array-like
        Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
        input.
    bad : array-like
        Boolean array aligned with the spectral samples. True excludes a pixel.
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.
    strong_cat : astropy.table.Table
        Reference subset defining strong transitions.
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    hdr : astropy.io.fits.Header
        FITS header containing the spectral or exposure metadata.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    primary_tables : sequence
        First-pass primary measurements by method.
    velocities : array-like
        Line or component velocities in km/s, indexed as described by the caller.
    kinds : array-like
        Candidate classifications alongside scan velocities, including Hα-only detections.
    scores : array-like
        Detection strengths used to rank candidate velocities.
    seeds : array-like
        Initial velocity in km/s for each fiber.
    el_clusters : sequence
        Groups of catalogue line indices fitted together.
    bounds : tuple
        Lower and upper allowed component velocities in km/s. Defaults to ``(-np.inf,
        np.inf)``.
    elapsed : dict
        Timing counters updated for the component fitting stages. Defaults to ``None``.
    best_table : astropy.table.Table
        Measurement table with one row per spectrum. Defaults to ``None``.
    pilot_qa : dict
        Diagnostic counters accumulated during component fitting. Defaults to ``None``.
    mw_bounds : tuple
        Cloud or foreground velocity interval in km/s for component assignment. Defaults to
        ``None``.
    fiber_np : bool
        Select the per-fiber NP measurement path. Defaults to ``False``.
    fiber_workers : int
        Number of processes used for the independent fiber fits. Defaults to ``1``.

    Returns
    -------
    tuple
        Primary fit change flags, sparse secondary tables, the secondary-model RSS, fit
        counters and emission-line keys.

    Notes
    -----
    May modify ``elapsed``, ``pilot_qa``, ``pt`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """
    from lvmdap.dap_core import create_best_emission_model, resolve_pilot_fit
    from lvmdap import memory_diagnostics as _mem

    from collections import Counter, defaultdict
    subtraction_qa = Counter()
    if elapsed is None:
        elapsed=defaultdict(float)
    keys=line_keys(catalog)
    strong=catalog_membership(catalog,strong_cat)
    rest=np.asarray(catalog['wl'],float)
    groups=_clusters(catalog,args.pek_max_cluster_span,args.pek_max_adjacent_distance)
    index={k:i for i,k in enumerate(keys)}
    pm_groups=[[index[k] for k in line_keys(g)] for g in el_clusters]
    joint=args.multicomp_fit_mode=='joint'
    skip_intermediate_mc = fiber_np and args.secondary and not joint
    do_pilot_fit = resolve_pilot_fit(getattr(args, 'do_pilot_fit', False))
    pilot_count = 0
    retain_partial = str(getattr(args, 'retain_partial', True)).lower() == 'true'
    ratio=float(args.heii6560_max_ratio)
    priority=args.strong_priority or args.secondary
    detected=np.zeros(len(pt),bool)
    second_velocity=np.full(len(pt),np.nan)
    second_only=detected.copy()
    nlines=np.zeros(len(pt),int)
    fallback_rows=np.zeros(len(pt),bool)
    mw_component = np.zeros(len(pt), dtype=np.int16)
    primary_best = {} if best_table is None else None
    n_changed = 0

    def save_primary(index, row):
        """Save the revised primary at its original fiber index.

        The callback updates the primary result table using the supplied row.

        Parameters
        ----------
        index : int
            Zero-based row or element selected for processing.
        row : astropy.table.Table
            Single-fiber line measurements for the current component.
        """
        nonlocal n_changed
        if best_table is None:
            primary_best[index] = row
        else:
            _copy_primary_best(best_table, index, row)
        n_changed += 1

    secondary_tables = {}
    model=np.zeros_like(gas,dtype=np.float32) if args.secondary else None
    totals=np.zeros(len(catalog),int)
    suffixes=('','_pm','_pek')
    sigma_limits=(float(args.sigma[3]),float(args.sigma_gas))
    def fit_component_fiber(i):
        """Fit the candidate gas components of one RSS fiber.

        Uses the scan velocities and configured fit mode to return the fiber's component
        results.

        Parameters
        ----------
        i : int
            Zero-based spectrum index in the current batch.

        Returns
        -------
        tuple
            Replacement primary rows, primary BEST, secondary fit, fallback and identity codes,
            blend counts, timings, subtraction diagnostics and pilot flag.
        """
        timing = defaultdict(float)
        subtraction_counts = Counter()
        inst=lsf[i]
        p, s, only, fallback, identity, fit_bounds = primary_component_choice(
            velocities[i], kinds[i], scores[i], seeds[i], wave, inst, bounds, mw_bounds)
        pair=args.secondary and np.isfinite(s)
        secondary_bounds = mw_bounds if identity == 2 else None
        if keep_preliminary_primary(p, pair, fallback):
            # Keep the legacy fit when no secondary needs to be separated.
            # Undefined or out-of-prior kinematics cannot be reclassified as
            # primary merely because another estimator reported them.
            rows=tuple(tab[i:i+1].copy() for tab in primary_tables)
            flag=np.zeros(len(catalog),bool)
            started=perf_counter()
            changed=False
            for suffix,row in zip(suffixes,rows):
                from lvmdap.strong_priority import heii_ratio_limit
                changed |= bool(np.any(heii_ratio_limit(row,suffix,ratio)))
                changed |= _remove_outside_prior(row,keys,suffix,fit_bounds)
            best0 = (_best(wave,gas[i],error[i],bad[i],catalog,pm_groups,
                           flag,rows,ratio,priority,retain_partial=retain_partial)
                     if changed else None)
            timing['fallback_BEST_and_limits'] += perf_counter() - started
            return rows if changed else None, best0, None, fallback, identity, None, timing, subtraction_counts, False
        flags=[]
        for v in (p,s):
            f=np.zeros(len(catalog),bool)
            f[~strong]=blend_flags(wave,inst,rest[~strong],strong_cat['wl'],v,velocities[i])
            flags.append(f)
        flags = np.asarray(flags, dtype=bool)
        blend_counts = flags[0].astype(int)
        if pair:
            blend_counts += flags[1]
        old=tuple(tab[i:i+1] for tab in primary_tables)
        joint_pair=pair and joint and not fallback
        p_bad = s_bad = bad[i]
        p_error = s_error = error[i]
        rows0=None
        overlap=None
        pilot = False
        if joint_pair:
            data_rows=[]
            for suffix in suffixes:
                data_rows.append([blank_row(pt,i,keys,suffix),blank_row(pt,i,keys,suffix)])
            # PM and PEK use the shared linked engine in the joint Stage 1 arm.
            linked_clusters(wave,gas[i],error[i],bad[i],inst,stellar[i],catalog,
                            pm_groups,strong,flags,[p,s],data_rows[1],'_pm',only,bounds,timing,
                            sigma_limits=sigma_limits)
            linked_clusters(wave,gas[i],error[i],bad[i],inst,stellar[i],catalog,
                            groups,strong,flags,[p,s],data_rows[2],'_pek',only,bounds,timing,
                            sigma_limits=sigma_limits)
            started=perf_counter()
            overlap=np.zeros(len(keys),bool)
            for c,v in enumerate((p,s)):
                other=1-c
                # Subtract the other component model, then give each sample to
                # the nearest of the two same-line centroids.
                other_pek=data_rows[2][other].copy()
                for name in list(other_pek.colnames):
                    if name.endswith('_pek'):
                        other_pek.rename_column(name,name[:-4]+'_best')
                residual=gas[i]-create_best_emission_model(wave,other_pek)[0]
                for group in groups:
                    for j in group:
                        if flags[c][j] or (c==1 and only and not strong[j]): continue
                        center=rest[j]*(1+v/C_KMS)
                        other_v=(s,p)[c]
                        other_c=rest[j]*(1+other_v/C_KMS)
                        own_masks=abs(wave-center)>abs(wave-other_c)
                        width=np.hypot(np.interp(center,wave,inst),center*30/C_KMS)
                        other_w=np.hypot(np.interp(other_c,wave,inst),other_c*30/C_KMS)
                        actual=(abs(wave-center) < np.sqrt(-2*np.log(.1))*width)&(
                            abs(wave-other_c)<np.sqrt(-2*np.log(.1))*other_w)
                        overlap[j] |= np.any(actual & ~bad[i])
                        v_window=v
                        if strong[group].any() and not strong[j]:
                            # Keep the scan centre when strong NP provides no
                            # well-defined group velocity.
                            from lvmdap.pek_tools import weighted_np_velocity
                            w,_=weighted_np_velocity(data_rows[0][c], [keys[k] for k in group if strong[k]])
                            if np.isfinite(w[0]): v_window=w[0]
                        np_one=_np_measure(wave,residual,error[i],bad[i]|own_masks,inst,
                                           catalog[j:j+1],v_window,stellar[i],hdr,args,33.,
                                           direct_names=fiber_np)
                        for name in np_one.colnames:
                            data_rows[0][c][name]=np_one[name]
            timing['joint_NP']+=perf_counter()-started
            rows0=tuple(method[0] for method in data_rows)
            rows1=tuple(method[1] for method in data_rows)
            if only:
                lock_halpha_only(rows1[0], rows1[2], keys, strong)
            best1_input=gas[i]-create_best_emission_model(
                wave,_as_best_model(rows0[2],'_pek'))[0]
            best0_input=gas[i]-create_best_emission_model(
                wave,_as_best_model(rows1[2],'_pek'))[0]
        else:
            best0_input = gas[i]
            if pair and do_pilot_fit:
                pilot = True
                initial_np, initial_pek = _fit_sequential_secondary(
                    wave, gas[i], error[i], s_bad, inst, stellar[i], catalog, strong,
                    flags[1], s, pt, i, hdr, args, only, bounds=secondary_bounds,
                    intermediate=skip_intermediate_mc, direct_names=fiber_np)
                if secondary_bounds is not None:
                    _remove_outside_prior(initial_np, keys, '', secondary_bounds)
                    _remove_outside_prior(initial_pek, keys, '_pek', secondary_bounds)
                excluded = flags[1] | (~strong if only else False)
                initial_best = _best(
                    wave, gas[i], error[i], s_bad, catalog, pm_groups, excluded,
                    (initial_np, None, initial_pek), ratio, priority, retain_partial=retain_partial)
                best0_input, p_error = subtract_component(
                    wave, gas[i], error[i], p_bad, initial_best, keys, groups, qa=subtraction_counts)
            rows0=_primary_sequential(wave,best0_input,p_error,inst,stellar[i],p_bad,
                catalog,groups,pm_groups,strong,flags[0],p,pt,i,hdr,args,old,fit_bounds,timing,
                direct_names=fiber_np, skip_intermediate_mc=skip_intermediate_mc)
        started=perf_counter()
        for table,suffix in zip(rows0,suffixes):
            _remove_outside_prior(table,keys,suffix,fit_bounds)
        best0=_best(wave,best0_input,p_error,p_bad,catalog,pm_groups,flags[0],rows0,ratio,priority,
                    retain_partial=retain_partial)
        timing['primary_BEST']+=perf_counter()-started
        for j in np.flatnonzero(~strong):
            best0[f'blend_{keys[j]}']=[flags[0][j]]
        if not pair:
            return rows0, best0, None, fallback, identity, blend_counts, timing, subtraction_counts, pilot
        started=perf_counter()
        if not joint_pair:
            best1_input, s_error = subtract_component(
                wave, gas[i], error[i], s_bad, best0, keys, groups, qa=subtraction_counts)
            np_second,pek_second=_fit_sequential_secondary(
                wave,best1_input,s_error,s_bad,inst,stellar[i],catalog,strong,flags[1],s,
                pt,i,hdr,args,only,bounds=secondary_bounds,
                direct_names=fiber_np, skip_intermediate_mc=skip_intermediate_mc)
            pm_second=blank_row(pt,i,keys,'_pm') if joint else None
            rows1=np_second,pm_second,pek_second
        if secondary_bounds is not None:
            for table, suffix in zip(rows1, suffixes):
                if table is not None:
                    _remove_outside_prior(table, keys, suffix, secondary_bounds)
        suppressed=flags[1] | (~strong if only else False)
        best1=_best(wave,best1_input,s_error,s_bad,catalog,pm_groups,suppressed,rows1,ratio,priority,
                    retain_partial=retain_partial)
        if only and 'flux_Halpha_6562.85_best' in best1.colnames and not np.isfinite(
                best1['flux_Halpha_6562.85_best'][0]):
            # A sparse Halpha-only pass must not fail because a neighboring
            # low-coverage strong line leaves the group unevaluable.
            best1=_best(wave,best1_input,s_error,s_bad,catalog,[[k] for k in range(len(keys))],
                        suppressed,rows1,ratio,priority)
        fitted_model = create_best_emission_model(wave, best1)[0].astype(np.float32)
        detected_lines = 0
        for j,key in enumerate(keys):
            if not strong[j]: best1[f'blend_{key}']=[flags[1][j]]
            f,e=best1[f'flux_{key}_best'][0],best1[f'e_flux_{key}_best'][0]
            detected_lines += bool(strong[j] and np.isfinite(f) and np.isfinite(e) and e>0 and f>=3*e)
            if overlap is not None: rows1[0][f'np_overlap_{key}']=[overlap[j]]
        timing['secondary_loop'] += perf_counter() - started
        secondary_result = (*rows1, best1), fitted_model, s, only, detected_lines
        return rows0, best0, secondary_result, fallback, identity, blend_counts, timing, subtraction_counts, pilot

    from lvmdap.fiber_parallel import fiber_results

    from lvmdap.random_seed import fiber_random_state

    def fit_seeded_fiber(i):
        """Recompute the fiber measurement using its gas seed.

        Used by the ordered component worker when the preliminary row needs revision.

        Parameters
        ----------
        i : int
            Zero-based spectrum index in the current batch.

        Returns
        -------
        tuple
            Replacement primary rows, primary BEST, secondary fit, fallback and identity codes,
            blend counts, timings, subtraction diagnostics and pilot flag.
        """
        if fiber_np:
            with fiber_random_state(3, i):
                return fit_component_fiber(i)
        return fit_component_fiber(i)

    for i, result in enumerate(fiber_results(fit_seeded_fiber, len(pt), fiber_workers, 'component_loop')):
        print_progress_bar(i, len(pt), label='Stage 1 gas-component fits')
        rows, best, secondary_result, fallback, identity, blend_counts, timing, counts, pilot = result
        fallback_rows[i], mw_component[i] = fallback, identity
        pilot_count += int(pilot)
        subtraction_qa.update(counts)
        for stage, seconds in timing.items():
            elapsed[stage] += seconds
        if blend_counts is not None:
            totals += blend_counts
        if rows is not None:
            for dst, src in zip(primary_tables, rows):
                for key in src.colnames:
                    if key not in dst.colnames:
                        dst[key] = np.zeros(len(pt), dtype=src[key].dtype)
                    dst[key][i] = src[key][0]
            save_primary(i, best)
        if secondary_result is None:
            continue
        rows, fitted_model, second, only, detected_lines = secondary_result
        detected[i], second_velocity[i], second_only[i] = True, second, only
        model[i], nlines[i] = fitted_model, detected_lines
        for name, row in zip(('NP', 'PM', 'PEK', 'BEST'), rows):
            if row is not None:
                if 'fiberid' in pt.colnames and 'fiberid' not in row.colnames:
                    row['fiberid'] = [pt['fiberid'][i]]
                if name not in secondary_tables:
                    secondary_tables[name] = TableAccumulator(batch_size=8, metadata_conflicts='silent')
                secondary_tables[name].append(row)
        if _mem.enabled() and secondary_tables['BEST'].memory_summary()['rows'] % _mem.every() == 0:
            _mem.report(f'after_secondary_fiber_{i+1}', arrays={'secondary_model': model},
                        lists=secondary_tables)
    if args.secondary and not joint:
        print(f"# Component subtraction: {subtraction_qa['lines_missing_errors']} line uses "
              f"with incomplete errors; {subtraction_qa['pek_diagonal_groups']} PEK group "
              "uses with diagonal covariance fallback")
    if pilot_qa is not None:
        pilot_qa['count'] = pilot_count
    if mw_bounds is not None:
        pt['MWCOMP'] = mw_component
        pt['MWCOMP'].description = 'MW component: 0 unknown, 1 C01, 2 C02, -1 absent'
    pt['primary_seed_fallback']=fallback_rows
    if args.secondary:
        pt['second']=detected
        pt['second_vel_det']=second_velocity
        pt['second_vel_det'].unit='km/s'
        pt['second_halpha_only']=second_only
        pt['second_nlines']=nlines
    result = primary_best if best_table is None else n_changed
    return result, {name: rows.finish() for name, rows in secondary_tables.items()}, model, totals, keys


def _as_best_model(table, suffix):
    """Adapt component measurements to BEST model columns.

    Converts the component-suffixed schema for spectral model reconstruction.

    Parameters
    ----------
    table : astropy.table.Table
        Measurement table with one row per spectrum.
    suffix : str
        Measurement method suffix appended to line column names.

    Returns
    -------
    astropy.table.Table
        Line measurements renamed to the column convention used for model synthesis.
    """
    renamed=table.copy()
    for key in list(renamed.colnames):
        if key.endswith(suffix):
            renamed.rename_column(key,key.removesuffix(suffix)+'_best')
    return renamed


def mw_result(source):
    """Resolve the exposure-level Milky Way component marker.

    The source label determines the returned component number when the identity is
    established.

    Parameters
    ----------
    source : str
        Gas prior identifying the foreground component.

    Returns
    -------
    int
        Foreground code 1 for Gaia priors, 2 for Cloud or LV priors, otherwise 0.
    """
    if source in ('gaia','gaia-mixed'):
        return 1
    if source in ('LMC','SMC','MagBridge','LV'):
        return 2
    return 0



def mw_lsr_outside(pt, header, velocity):
    """Count fitted Galactic Halpha velocities outside ±100 km/s in LSRK.

    The exposure summary uses this count to flag unusually fast foreground emission.

    Parameters
    ----------
    pt : astropy.table.Table
        Pointing table in the same row order as the spectra.
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    velocity : array-like
        Measured line-of-sight velocities in km/s in fiber or component order.

    Returns
    -------
    int or float
        Count beyond 100 km/s in absolute LSRK velocity, or NaN if unavailable.
    """
    from astropy.coordinates import LSRK, SkyCoord
    from astropy import units as u

    correction = next((header[key] for key in ('WAVE HELIORV_SCI','HELIORV_SCI','HVCOR')
                       if key in header), np.nan)
    valid = np.isfinite(velocity) & np.isfinite(pt['ra']) & np.isfinite(pt['dec'])
    if not np.isfinite(correction):
        return np.nan
    if not valid.any():
        return 0
    n = np.count_nonzero(valid)
    coords = SkyCoord(ra=np.asarray(pt['ra'][valid])*u.deg,
                      dec=np.asarray(pt['dec'][valid])*u.deg,
                      distance=np.ones(n)*u.kpc,
                      pm_ra_cosdec=np.zeros(n)*u.mas/u.yr,
                      pm_dec=np.zeros(n)*u.mas/u.yr,
                      radial_velocity=(np.asarray(velocity)[valid]+correction)*u.km/u.s)
    return int(np.count_nonzero(abs(coords.transform_to(LSRK()).radial_velocity.to_value(u.km/u.s))>100.))
