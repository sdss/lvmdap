"""Linked/fixed Gaussian emission-line fit with empirical instrumental LSF.

Independent of FIT3D and astropy. The default flux coefficients are signed,
independent integrated line fluxes; ties/fixed values are explicit options.
Noise weights and masked samples are always those provided by the caller.
"""

import numpy as np
from scipy.optimize import least_squares

from lvmdap.flux_lower_bound import (
    bounded_coefficients, coefficient_covariance, flags_for_flux, line_limits,
)

_C = 299792.458
_ROOT2PI = np.sqrt(2.0 * np.pi)


def _flux_mapping(n, links, fixed):
    """Linear map F = M @ a + b for fixed and ratio-linked line fluxes.

    The linked solver eliminates dependent amplitudes before solving the weighted linear
    system.

    Parameters
    ----------
    n : int
        Number of line amplitudes in the cluster.
    links : mapping or None
        Maps line indices to a reference line index and fixed flux ratio.
    fixed : mapping or None
        Integrated line flux values specified by line index.

    Returns
    -------
    tuple of numpy.ndarray
        Linear map M of shape (n_line, n_free_amplitude) and offset b of shape (n_line,),
        where the line fluxes are M @ a + b.

    Raises
    ------
    IndexError
        Reported for ``f'Invalid line index {i!r}'``.
    ValueError
        Reported for ``A line cannot be both fixed and ratio-linked``.
    """
    links = {} if links is None else dict(links)
    fixed = {} if fixed is None else dict(fixed)
    for i in list(links) + list(fixed):
        if not isinstance(i, (int, np.integer)) or not 0 <= i < n:
            raise IndexError(f'Invalid line index {i!r}')
    if set(links) & set(fixed):
        raise ValueError('A line cannot be both fixed and ratio-linked')
    memo = {}
    def resolve(i, active):
        """Resolve one line's flux-link constraint.

        Recursively follows ratio links to a free or fixed reference while tracking active
        links.

        Parameters
        ----------
        i : int
            Index of the line whose flux constraint is being resolved.
        active : set
            Line indices already visited while resolving a flux tie.

        Returns
        -------
        tuple
            Resolved amplitude dependence and constant contribution of a tied line.

        Raises
        ------
        ValueError
            Reported for ``Cycle in flux_links``, ``Fixed flux must be finite``, ``Flux link
            ratio must be finite``.
        IndexError
            Reported for ``Flux link references nonexistent line``.
        """
        if i in active:
            raise ValueError('Cycle in flux_links')
        if i in memo:
            return memo[i]
        if i in fixed:
            value = float(fixed[i])
            if not np.isfinite(value):
                raise ValueError('Fixed flux must be finite')
            result = (None, 0.0, value)
        elif i in links:
            j, ratio = links[i]
            j = int(j)
            if not 0 <= j < n:
                raise IndexError('Flux link references nonexistent line')
            ratio = float(ratio)
            if not np.isfinite(ratio):
                raise ValueError('Flux link ratio must be finite')
            root, scale, constant = resolve(j, active | {i})
            result = (root, ratio * scale, ratio * constant)
        else:
            result = (i, 1.0, 0.0)
        memo[i] = result
        return result
    resolved = [resolve(i, set()) for i in range(n)]
    roots = sorted({item[0] for item in resolved if item[0] is not None})
    M = np.zeros((n, len(roots)), dtype=float)
    b = np.zeros(n, dtype=float)
    for i, (root, scale, constant) in enumerate(resolved):
        if root is not None:
            M[i, roots.index(root)] = scale
        b[i] = constant
    return M, b


def fit_linked_lines(wl, flux, eflux, rest_waves, lsf_spectrum, *,
                     initial_velocity, initial_sigma_kms=30.0,
                     velocity_groups=None, dispersion_groups=None,
                     fixed_velocities=None, fixed_sigmas_kms=None,
                     velocity_bounds=None, sigma_kms_bounds=None,
                     flux_links=None, fixed_fluxes=None, bounded_ratios=None,
                     background_degree=0, fit_padding=30.0,
                     bad_pixel_mask=None, max_nfev=150, fit_window_velocity=None,
                     component_velocity_starts=None, component_velocity_bounds=None,
                     flux_lower_nsigma=None):
    """Fit one blend/cluster using separable weighted least squares.

    Emission lines have Gaussian profiles normalized to integrated flux.
    `velocity_groups` and `dispersion_groups` are per-line group identifiers;
    the same ID ties the corresponding parameters (defaults: all tied).
    `fixed_velocities` and `fixed_sigmas_kms` map group IDs to fixed values.
    Optional velocity/sigma bounds are pairs applied to *all* free groups.
    `flux_links={i:(j,ratio)}` enforces F_i=ratio*F_j; `fixed_fluxes`
    maps line indices to known integrated fluxes. Fluxes remain signed.
    `bounded_ratios={i:(j, low, high)}` fits a positive ratio for disjoint
    pairs, with a single signed amplitude per pair.
    Instrumental sigma(Angstrom) is interpolated from `lsf_spectrum` at
    each trial *observed* line wavelength. Intrinsic dispersion is in km/s.
    `background_degree=-1` disables nuisance background; 0 and 1 include
    a constant or affine background, not returned in the gas-only model.

    `fit_window_velocity` can retain a previous fit window for a restart.

    Returns a dict with per-line flux/velocity/observed sigma and 1-sigma
    errors, local gas-only model, full model with nuisance background,
    chi-square, degrees of freedom, and solver status. Failed/degenerate
    fits return NaNs rather than inserting fabricated measurements.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    flux : array-like, shape (n_wave,)
        Gas flux density on the observed wavelength grid.
    eflux : array-like, shape (n_wave,)
        One-sigma errors in the same flux-density units as flux.
    rest_waves : array-like
        Rest-frame line wavelengths in Å, one per line.
    lsf_spectrum : array-like, shape (n_wave,)
        Observed instrumental Gaussian sigma in Å.
    initial_velocity : float or array-like
        Starting component or line velocities, in km/s.
    initial_sigma_kms : float
        Initial intrinsic Gaussian velocity sigma in km/s. Defaults to ``30.0``.
    velocity_groups : array-like or None
        Velocity-sharing group index per line. Defaults to ``None``.
    dispersion_groups : array-like or None
        Intrinsic dispersion-sharing group index per line. Defaults to ``None``.
    fixed_velocities : mapping or None
        Fixed observed velocities in km/s, indexed by velocity group. Defaults to ``None``.
    fixed_sigmas_kms : mapping or None
        Fixed intrinsic velocity sigmas in km/s, indexed by dispersion group. Defaults to
        ``None``.
    velocity_bounds : pair of float or array-like
        Lower and upper velocity bounds in km/s. Defaults to ``None``.
    sigma_kms_bounds : pair of float or array-like
        Lower and upper Gaussian velocity-sigma bounds in km/s. Defaults to ``None``.
    flux_links : dict
        Ties between dependent and reference line fluxes. Defaults to ``None``.
    fixed_fluxes : dict
        Prescribed integrated fluxes indexed by line. Defaults to ``None``.
    bounded_ratios : dict
        Lower and upper limits on tied flux ratios. Defaults to ``None``.
    background_degree : int
        Polynomial order for the fitted local background. Defaults to ``0``.
    fit_padding : float
        Padding in Å around the fitted line wavelengths. Defaults to ``30.0``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    max_nfev : int
        Limit on nonlinear objective evaluations. Defaults to ``150``.
    fit_window_velocity : float
        Velocity in km/s used to place the fitting interval. Defaults to ``None``.
    component_velocity_starts : dict
        Initial velocities or velocity intervals in km/s indexed by component. Defaults to
        ``None``.
    component_velocity_bounds : dict
        Initial velocities or velocity intervals in km/s indexed by component. Defaults to
        ``None``.
    flux_lower_nsigma : float
        Noise multiplier setting the lower bound on fitted line flux. Defaults to ``None``.

    Returns
    -------
    dict
        Status, line fluxes, observed velocities in km/s, Gaussian sigmas and optional
        error diagnostics. The line fields have one element per rest wavelength.
        Unavailable errors and failed measurements use NaN.

    Raises
    ------
    ValueError
        Reported for ``rest_waves must be a nonempty 1D array of positive wavelengths``,
        ``wl, flux, eflux, lsf_spectrum must be same-length 1D arrays``, ``wl must be
        finite and strictly increasing``, ``bad_pixel_mask shape mismatch``,
        ``background_degree must be -1, 0 or 1``, ``fit_padding must be positive``, ``Group
        arrays must have one entry per line``, ``Fixed parameter references an unknown
        group``, ``Fixed intrinsic velocity dispersion must be finite and nonnegative``,
        ``Fixed velocity must be finite``, ``Bounded ratios require disjoint free pairs and
        finite positive bounds``, ``Initial kinematics must be finite, sigma >= 0``,
        ``Invalid kinematic bounds``.
    """
    wave = np.asarray(wl, dtype=float)
    data = np.asarray(flux, dtype=float)
    errs = np.asarray(eflux, dtype=float)
    lsf = np.asarray(lsf_spectrum, dtype=float)
    rest = np.asarray(rest_waves, dtype=float)
    n = rest.size
    if not n or rest.ndim != 1 or not np.all(np.isfinite(rest)) or np.any(rest <= 0):
        raise ValueError('rest_waves must be a nonempty 1D array of positive wavelengths')
    if any(a.ndim != 1 or a.shape != wave.shape for a in (data, errs, lsf)):
        raise ValueError('wl, flux, eflux, lsf_spectrum must be same-length 1D arrays')
    if not np.all(np.isfinite(wave)) or not np.all(np.diff(wave) > 0):
        raise ValueError('wl must be finite and strictly increasing')
    bad = (np.zeros(wave.shape, bool) if bad_pixel_mask is None
           else np.asarray(bad_pixel_mask, bool))
    if bad.shape != wave.shape:
        raise ValueError('bad_pixel_mask shape mismatch')
    if background_degree not in (-1, 0, 1):
        raise ValueError('background_degree must be -1, 0 or 1')
    if not np.isfinite(fit_padding) or fit_padding <= 0:
        raise ValueError('fit_padding must be positive')

    vg = [0] * n if velocity_groups is None else list(velocity_groups)
    sg = [0] * n if dispersion_groups is None else list(dispersion_groups)
    if len(vg) != n or len(sg) != n:
        raise ValueError('Group arrays must have one entry per line')
    vnames = list(dict.fromkeys(vg))
    snames = list(dict.fromkeys(sg))
    vfix = {} if fixed_velocities is None else dict(fixed_velocities)
    sfix = {} if fixed_sigmas_kms is None else dict(fixed_sigmas_kms)
    if set(vfix) - set(vnames) or set(sfix) - set(snames):
        raise ValueError('Fixed parameter references an unknown group')
    for group, value in sfix.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError('Fixed intrinsic velocity dispersion must be finite and nonnegative')
    for group, value in vfix.items():
        if not np.isfinite(value):
            raise ValueError('Fixed velocity must be finite')

    links = dict(flux_links or {})
    ratios = dict(bounded_ratios or {})
    occupied = set(links) | {value[0] for value in links.values()} | set(fixed_fluxes or {})
    pairs = []
    for numerator, (denominator, low, high) in ratios.items():
        if (numerator == denominator or numerator in occupied or denominator in occupied
                or not (np.isfinite(low) and np.isfinite(high) and 0 < low < high)):
            raise ValueError('Bounded ratios require disjoint free pairs and finite positive bounds')
        links[numerator] = denominator, (low + high) / 2
        occupied.update((numerator, denominator))
        pairs.append((numerator, denominator, low, high))
    mapping, offset = _flux_mapping(n, links, fixed_fluxes)
    if pairs:
        ratio_rows, denominators, ratio_lower, ratio_upper = zip(*pairs)
        ratio_rows = np.asarray(ratio_rows, dtype=int)
        ratio_columns = np.argmax(mapping[np.asarray(denominators, dtype=int)], axis=1)
    nratios = len(pairs)

    def flux_mapping(pars):
        """Evaluate the flux constraint map for the current parameters.

        The map incorporates the current bounded ratios before solving amplitudes.

        Parameters
        ----------
        pars : array-like
            Trial fit parameters in optimizer order.

        Returns
        -------
        array-like
            Transformation from independent amplitudes to individual lines.
        """
        if not nratios:
            return mapping
        matrix = mapping.copy()
        matrix[ratio_rows, ratio_columns] = pars[-nratios:]
        return matrix
    nf = mapping.shape[1]
    vfree = [name for name in vnames if name not in vfix]
    sfree = [name for name in snames if name not in sfix]
    nb = background_degree + 1
    v0 = float(initial_velocity)
    s0 = float(initial_sigma_kms)
    if not np.isfinite(v0) or not np.isfinite(s0) or s0 < 0:
        raise ValueError('Initial kinematics must be finite, sigma >= 0')

    # Preserve original mask/errors and select a fixed fit window once.
    window_velocity = v0 if fit_window_velocity is None else float(fit_window_velocity)
    starts = component_velocity_starts or {}
    bounds_by_component = component_velocity_bounds or {}
    centers_initial = rest * (1 + np.array([
        vfix.get(g, starts.get(g, window_velocity)) for g in vg
    ]) / _C)
    window = ((wave >= np.min(centers_initial) - fit_padding)
              & (wave <= np.max(centers_initial) + fit_padding))
    usable = (window & ~bad & np.isfinite(data) & np.isfinite(errs)
              & (errs > 0) & np.isfinite(lsf) & (lsf > 0))
    x = wave[usable]
    y = data[usable]
    ey = errs[usable]
    result = dict(flux=np.full(n, np.nan), e_flux=np.full(n, np.nan),
                  vel=np.full(n, np.nan), e_vel=np.full(n, np.nan),
                  disp=np.full(n, np.nan), e_disp=np.full(n, np.nan),
                  model=np.zeros_like(wave), model_full=np.zeros_like(wave),
                  success=False, chi2=np.nan, chi2_red=np.nan,
                  dof=0, n_pixels=len(x), message='')
    if pairs:
        result['rbound'] = np.full(n, -1, dtype=np.int8)
    if flux_lower_nsigma is not None:
        result['fbound'] = np.full(n, -1, dtype=np.int8)
        roots = np.array([i for i in range(n) if i not in links and np.any(mapping[i])], dtype=int)
        pixel_step = np.median(np.diff(wave))

    npar = len(vfree) + len(sfree) + nf + nb + nratios
    if len(x) <= npar:
        result['message'] = 'Insufficient valid pixels'
        return result

    # Only restrict centroids to the measured wavelength range, with no
    # additional astrophysical velocity prior unless explicitly supplied.
    vlow, vhigh = (-np.inf, np.inf) if velocity_bounds is None else map(float, velocity_bounds)
    slow, shigh = (0.0, np.inf) if sigma_kms_bounds is None else map(float, sigma_kms_bounds)
    slow = max(0.0, slow)
    if slow >= shigh or vlow >= vhigh:
        raise ValueError('Invalid kinematic bounds')
    lower, upper = [], []
    for group in vfree:
        selected = rest[np.array([g == group for g in vg])]
        lower_group, upper_group = bounds_by_component.get(group, (vlow, vhigh))
        bound_lo = max(lower_group, float(np.max(_C * (wave[0] / selected - 1))))
        bound_hi = min(upper_group, float(np.min(_C * (wave[-1] / selected - 1))))
        if bound_lo >= bound_hi:
            result['message'] = 'No velocity interval within wavelength grid'
            return result
        lower.append(bound_lo)
        upper.append(bound_hi)
    lower.extend([slow] * len(sfree))
    upper.extend([shigh] * len(sfree))
    if pairs:
        lower.extend(ratio_lower)
        upper.extend(ratio_upper)
    lower = np.array(lower, float)
    upper = np.array(upper, float)
    start = np.array([starts.get(g, v0) for g in vfree] + [s0] * len(sfree), float)
    if pairs:
        start = np.r_[start, mapping[ratio_rows, ratio_columns]]
    if len(start):
        start = np.minimum(np.maximum(start, lower + 1e-8), upper - 1e-8)

    def kinematics(pars):
        """Expand grouped velocities and sigmas into per-line values.

        The result applies the configured fixed values and shared groups.

        Parameters
        ----------
        pars : array-like
            Trial fit parameters in optimizer order.

        Returns
        -------
        tuple
            Per-line velocities and intrinsic Gaussian dispersions in km/s.
        """
        vs = dict(vfix)
        ss = dict(sfix)
        vs.update(zip(vfree, pars[:len(vfree)]))
        ss.update(zip(sfree, pars[len(vfree):len(vfree) + len(sfree)]))
        return (np.array([vs[g] for g in vg], float),
                np.array([ss[g] for g in sg], float))

    def profiles(grid, pars):
        """Evaluate the per-line Gaussian profile matrix.

        Profiles use the requested grid and the instrumental widths of the current kinematic
        trial.

        Parameters
        ----------
        grid : array-like
            Sample coordinates on the fitting grid.
        pars : array-like
            Trial fit parameters in optimizer order.

        Returns
        -------
        tuple
            Unit-integral profiles by pixel and line, and observed Gaussian sigmas in Å.
        """
        v, s = kinematics(pars)
        cen = rest * (1 + v / _C)
        instrumental = np.interp(cen, wave, lsf)
        observed = np.sqrt(instrumental**2 + (cen * s / _C)**2)
        dx = (grid[:, None] - cen[None, :]) / observed[None, :]
        return np.exp(-0.5 * dx * dx) / (_ROOT2PI * observed[None, :]), observed

    xscale = max(float(np.ptp(x)), 1.0)
    def local_matrices(pars):
        """Build profile and design matrices on the fit pixels.

        The matrices include linked flux constraints and the background model.

        Parameters
        ----------
        pars : array-like
            Trial fit parameters in optimizer order.

        Returns
        -------
        tuple
            Linear design and fixed model contribution on the selected pixels.
        """
        p, _ = profiles(x, pars)
        t = [np.ones(len(x))] if nb else []
        if nb == 2:
            t.append((x - np.mean(x)) / xscale)
        bkg = np.column_stack(t) if nb else np.empty((len(x), 0))
        A = np.column_stack((p @ flux_mapping(pars), bkg))
        constant = p @ offset
        return A, constant

    def linear_solution(pars):
        """Solve the weighted flux and background coefficients.

        Evaluates the linear part of the current kinematic trial.

        Parameters
        ----------
        pars : array-like
            Trial fit parameters in optimizer order.

        Returns
        -------
        tuple
            Linear coefficients, normalized residuals, rank and bound diagnostics.

        Raises
        ------
        FloatingPointError
            Reported for ``Nonfinite or zero weighted design column``, ``Nonfinite weighted
            data``, ``Nonfinite weighted model residual``.
        """
        A, constant = local_matrices(pars)
        wA = A / ey[:, None]
        rhs = (y - constant) / ey
        if not A.shape[1]:
            return np.empty(0), (constant - y) / ey, 0, None
        # Normalize every weighted design column and the right-hand side.
        # This does NOT alter the least-squares objective or the signed flux
        # solution, but prevents a mix of tiny Gaussian basis functions and
        # high-contrast continua from destabilizing the SVD.
        col_scale = np.max(np.abs(wA), axis=0)
        if np.any(~np.isfinite(col_scale)) or np.any(col_scale == 0):
            raise FloatingPointError('Nonfinite or zero weighted design column')
        rhs_scale = max(float(np.max(np.abs(rhs))), 1.0)
        if not np.isfinite(rhs_scale):
            raise FloatingPointError('Nonfinite weighted data')
        normalized = wA / col_scale[None, :]
        coeff_norm, _, rank, _ = np.linalg.lstsq(
            normalized, rhs / rhs_scale, rcond=None)
        bound_info = None
        if flux_lower_nsigma is not None and nf:
            vel, _ = kinematics(pars)
            _, widths = profiles(x, pars)
            lower_flux, upper_flag = line_limits(
                x, y, ey, rest * (1 + vel / _C), widths, pixel_step, flux_lower_nsigma)
            lower_amplitudes = lower_flux[roots]
            if pairs:
                lower_amplitudes[ratio_columns] = np.maximum(
                    lower_amplitudes[ratio_columns], lower_flux[ratio_rows] / pars[-nratios:])
            lower_coeff = np.r_[lower_amplitudes, np.full(nb, -np.inf)]
            coeff_norm, active = bounded_coefficients(
                normalized, rhs / rhs_scale, lower_coeff * col_scale / rhs_scale)
            bound_info = lower_flux, upper_flag, active
        with np.errstate(over='raise', invalid='raise'):
            coefs = (coeff_norm * rhs_scale) / col_scale
            resid = (A @ coefs + constant - y) / ey
        if not np.all(np.isfinite(resid)):
            raise FloatingPointError('Nonfinite weighted model residual')
        return coefs, resid, rank, bound_info

    def objective(pars):
        """Return weighted residuals to the optimizer.

        The nonlinear search evaluates its current trial through the linear solution.

        Parameters
        ----------
        pars : array-like
            Trial fit parameters in optimizer order.

        Returns
        -------
        array-like
            Model residuals divided by one-sigma errors, one per fitted pixel.
        """
        return linear_solution(pars)[1]

    try:
        if len(start):
            opt = least_squares(objective, start, bounds=(lower, upper),
                                method='trf', loss='linear',
                                max_nfev=int(max_nfev), x_scale='jac')
            solution = opt.x
            result['message'] = str(opt.message)
            result['success'] = bool(opt.success)
        else:
            solution = start
            result['success'] = True
            result['message'] = 'All kinematics fixed'
        coeffs, residuals, rank, bound_info = linear_solution(solution)
        if rank != (nf + nb):
            result['success'] = False
            result['message'] = 'Linearly dependent flux/background columns'
            return result
        amps = coeffs[:nf]
        effective_mapping = flux_mapping(solution)
        f = effective_mapping @ amps + offset
        if pairs:
            fitted_ratios = solution[-nratios:]
            hit = np.select((np.isclose(fitted_ratios, ratio_lower, atol=1e-6, rtol=0),
                             np.isclose(fitted_ratios, ratio_upper, atol=1e-6, rtol=0)),
                            (1, 2), default=0)
            result['rbound'][ratio_rows] = hit
            result['rbound'][list(denominators)] = hit
        vel, sig_v = kinematics(solution)
        prof_all, obs_sigma = profiles(wave, solution)
        gas_model = prof_all @ f
        background = np.zeros_like(wave)
        if nb:
            background += coeffs[nf]
        if nb == 2:
            background += coeffs[nf+1] * (wave - np.mean(x)) / xscale
        result.update(flux=f, vel=vel, disp=obs_sigma,
                      model=gas_model, model_full=gas_model + background,
                      chi2=float(np.dot(residuals, residuals)),
                      dof=int(len(x) - npar))
        if flux_lower_nsigma is not None:
            result['fbound'].fill(0)
            if bound_info is not None:
                lower_flux, upper_flag, active = bound_info
                line_active = np.any(mapping[:, active[:nf]] != 0, axis=1)
                result['fbound'] = flags_for_flux(f, lower_flux, upper_flag, line_active)
                result['fbound'][~np.any(mapping != 0, axis=1)] = 0
        if result['dof'] > 0:
            result['chi2_red'] = result['chi2'] / result['dof']

        if npar == 0:
            # Fully fixed models have no inferred parameter errors.
            return result

        # Full local covariance: kinetic/line-flux/background correlations.
        # Unlike a conditional linear covariance, this includes the uncertainty
        # of fitted shared centroids/widths (when locally identifiable).
        A, _ = local_matrices(solution)
        jac_cols = [A / ey[:, None]]
        if len(solution):
            derivs = []
            for j in range(len(solution)):
                step = 1e-4 * max(abs(solution[j]), 1.0)
                hi = solution.copy()
                lo = solution.copy()
                hi[j] = min(hi[j] + step, upper[j])
                lo[j] = max(lo[j] - step, lower[j])
                delta = hi[j] - lo[j]
                if delta == 0:
                    derivs.append(np.zeros(len(x)))
                    continue
                ph, _ = profiles(x, hi)
                pl, _ = profiles(x, lo)
                if pairs and j >= len(solution) - nratios:
                    df = (flux_mapping(hi) - flux_mapping(lo)) @ amps / delta
                    derivs.append((ph @ df) / ey)
                else:
                    derivs.append(((ph - pl) @ f / delta) / ey)
            jac_cols.append(np.column_stack(derivs))
        # Columns correspond to (independent flux, background, nonlinear).
        J = np.column_stack(jac_cols)
        _, sval, vt = np.linalg.svd(J, full_matrices=False)
        if len(sval) == npar and sval[-1] > sval[0] * 1e-10:
            cov = (vt.T * (1.0 / sval**2)) @ vt
            if pairs:
                flux_jac = np.zeros((n, npar))
                flux_jac[:, :nf] = effective_mapping
                flux_jac[ratio_rows, np.arange(npar - nratios, npar)] = amps[ratio_columns]
                var_f = np.einsum('ik,kl,il->i', flux_jac, cov, flux_jac)
            else:
                var_f = np.einsum('ik,kl,il->i', mapping, cov[:nf, :nf], mapping)
            result['e_flux'] = np.sqrt(np.maximum(var_f, 0))
            result['e_flux'][~np.any(mapping != 0, axis=1)] = np.nan
            # Numerical Jacobians of output velocities and observed sigmas.
            Dv = np.zeros((n, len(solution)))
            Ds = np.zeros((n, len(solution)))
            for j in range(len(solution)):
                step = 1e-4 * max(abs(solution[j]), 1.0)
                hi = solution.copy(); lo = solution.copy()
                hi[j] = min(hi[j]+step, upper[j]); lo[j] = max(lo[j]-step, lower[j])
                delta = hi[j] - lo[j]
                if delta:
                    vh, _ = kinematics(hi); vl, _ = kinematics(lo)
                    _, sh = profiles(x[:1], hi); _, sl = profiles(x[:1], lo)
                    Dv[:, j] = (vh-vl)/delta
                    Ds[:, j] = (sh-sl)/delta
            Cnon = cov[nf+nb:, nf+nb:]
            if len(solution):
                result['e_vel'] = np.sqrt(np.maximum(np.einsum('ik,kl,il->i', Dv, Cnon, Dv), 0))
                result['e_disp'] = np.sqrt(np.maximum(np.einsum('ik,kl,il->i', Ds, Cnon, Ds), 0))
                result['e_vel'][np.array([g in vfix for g in vg])] = np.nan
                result['e_disp'][np.array([g in sfix for g in sg])] = np.nan
            else:
                # Exact fixed parameters are not fitted: zero uncertainty is
                # a mathematical conditional error, not a measurement error.
                result['e_vel'] = np.full(n, np.nan)
                result['e_disp'] = np.full(n, np.nan)
        else:
            result['message'] += '; joint covariance rank deficient'
        if bound_info is not None and np.any(bound_info[2]):
            active = bound_info[2]
            free = np.r_[~active, np.ones(len(solution), dtype=bool)]
            conditional = coefficient_covariance(J[:, free])
            line_active = np.any(mapping[:, active[:nf]] != 0, axis=1)
            variable = np.any(mapping != 0, axis=1) & ~line_active
            result['e_flux'][variable] = np.nan
            if conditional is not None:
                free_flux = np.count_nonzero(~active[:nf])
                if pairs:
                    flux_jac = np.zeros((n, npar))
                    flux_jac[:, :nf] = effective_mapping
                    flux_jac[ratio_rows, np.arange(npar - nratios, npar)] = amps[ratio_columns]
                    mapped = flux_jac[variable][:, free]
                    var = np.einsum('ik,kl,il->i', mapped, conditional, mapped)
                else:
                    mapped = mapping[variable][:, ~active[:nf]]
                    var = np.einsum('ik,kl,il->i', mapped,
                                    conditional[:free_flux, :free_flux], mapped)
                result['e_flux'][variable] = np.sqrt(np.maximum(var, 0))
        return result
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        result['message'] = f'Fit failed: {exc}'
        result['success'] = False
        return result
