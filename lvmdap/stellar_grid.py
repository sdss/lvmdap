"""Stellar velocity and dispersion from a 2D (v*, sigma*) template grid (owner 2026-12-19).

``stellar_kinematics_method: grid``. One fixed template, the RSP mixture of a previous fit
(LV: the brightest continuum spectrum; otherwise the integrated spectrum), dust attenuated with
that fit's A_V, is compared with the observed spectrum on a grid of v* and sigma*:

* wavelength window ``w-range-nl`` (rest frame) shifted by the starting redshift; the caller's
  mask (bad pixels, strong lines plus clearly detected components) is excluded;
* the template is broadened by a Gaussian of sigma* only (at 3975 A), then shifted to v*; no LSF
  convolution: the RSP templates already have the LVM instrumental resolution (owner 2026-12-19);
* only the shape is compared: the model is multiplied by a smooth curve, a weighted
  least-squares cubic spline with knots every ``dw`` A (5 A, as the CCF continuum), so the
  continuum level and slope do not enter the chi2;
* the minimum of the chi2 grid is refined with a 2D quadratic over its 3x3 neighbourhood.

Two passes when ``refine_bad`` is given (owner 2026-12-19; in the DAP only with YAML
``stellar_grid_two_pass: true``, default false): the pass-1 template (best v*, sigma*)
is matched to the observed spectrum by inverting the 5 A shape removal (template x C_obs/C_model,
C = 5 A median-bin continuum) and subtracted, leaving the emission lines; residual peaks above 5 sigma of the residual's robust RMS over a running 21 A
window are masked (+-3 sigma_obs), and the grid is repeated masking only ``refine_bad``
(bad pixels, general/sky mask) and those lines.

Errors: Delta chi2 = 1 from the quadratic's curvature, scaled by the minimum reduced chi2.
A minimum at the edge of an axis is reported at the edge, flagged, with half of that axis's
range as its error.
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d

from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust
from lvmdap.stellar_nnls import SIGMA_REFERENCE, C_KMS, _parabola

_DEGREE = 3
# Second-pass emission detection (owner 2026-12-19): default 5 sigma (raised from 3 by the owner) over a
# running 21 A window; YAML stellar_grid_detect_nsigma overrides it.
DETECT_NSIGMA = 5.
DETECT_WIDTH = 21.
SIGMA_INT_KMS = 30.  # as multicomp_sigma_int_kms, for the mask width


def _knots(x, dw):
    """Cubic B-spline knots every ``dw`` over the range of ``x``."""
    lo, hi = float(x.min()), float(x.max())
    n_inner = max(1, int(np.ceil((hi - lo) / float(dw))))
    return np.r_[[lo] * _DEGREE, np.linspace(lo, hi, n_inner + 1), [hi] * _DEGREE]


def _spline_basis(x, dw):
    """Cubic B-spline design matrix (dense) with knots every ``dw`` over ``x``."""
    return BSpline.design_matrix(x, _knots(x, dw), _DEGREE).toarray()


def _shape_chi2(models, flux, error, basis, products):
    """Total chi2 of flux ~ model * spline for each row of ``models`` (n_models, n_pix)."""
    w = models / error[None, :]
    w2 = w * w
    b = flux / error
    rhs = (w * b[None, :]) @ basis
    n_basis = basis.shape[1]
    chi2 = np.empty(len(models))
    for i in range(len(models)):
        band = np.zeros((_DEGREE + 1, n_basis))
        for d, product in enumerate(products):
            band[d, :n_basis - d] = w2[i] @ product
        ridge = 1e-10 * max(float(band[0].max()), 1e-300)
        band[0] += ridge
        coefficients = solveh_banded(band, rhs[i], lower=True)
        chi2[i] = float(b @ b - coefficients @ rhs[i])
    return chi2


def _quadratic_2d(chi, i, j, hz, hs):
    """Refine the minimum at (i, j) of chi[sigma, z] with a 3x3 quadratic; None if not convex."""
    di, dj = np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing='ij')
    values = chi[i - 1:i + 2, j - 1:j + 2]
    if not np.all(np.isfinite(values)):
        return None
    s, z = (di * hs).ravel(), (dj * hz).ravel()
    design = np.c_[np.ones(9), z, s, z * z, z * s, s * s]
    a, bz, bs, czz, czs, css = np.linalg.lstsq(design, values.ravel(), rcond=None)[0]
    hessian = np.array([[2 * czz, czs], [czs, 2 * css]])
    if not (hessian[0, 0] > 0 and np.linalg.det(hessian) > 0):
        return None
    dz, ds = np.linalg.solve(hessian, -np.array([bz, bs]))
    if abs(dz) > hz or abs(ds) > hs:
        return None
    return dz, ds, hessian


def fit_stellar_kinematics_grid(wl, flux, eflux, lsf, bad, *, template, w_range_nl, z0,
                                z_range, sigma_range, av, step_kms=5., dw=5., refine_bad=None,
                                detect_nsigma=DETECT_NSIGMA):
    """Return v* (as redshift) and sigma* (km/s) of the 2D grid fit, with errors.

    ``template`` is (rest wavelength, flux) without dust and stellar broadening. ``z_range`` and
    ``sigma_range`` are (low, high); equal values fix the parameter.
    """
    if template is None:
        raise ValueError('no template')
    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    bad = (np.asarray(bad, dtype=bool) | ~np.isfinite(flux) | ~np.isfinite(eflux) | ~(eflux > 0))
    w0, w1 = map(float, w_range_nl)
    window = (w0 * (1 + z0), w1 * (1 + z0))
    in_window = (wl >= window[0]) & (wl <= window[1])
    ok = in_window & ~bad
    if ok.sum() < 20:
        raise ValueError('fewer than 20 usable pixels in the grid window')
    lsf = np.asarray(lsf, dtype=float)
    lsf_obs = float(np.nanmedian(np.where(ok & (lsf > 0), lsf, np.nan)))
    if not (np.isfinite(lsf_obs) and lsf_obs > 0):
        raise ValueError('no valid LSF in the grid window')

    tw, tf = (np.asarray(v, dtype=float) for v in template)
    z_lo, z_hi = map(float, z_range)
    s_lo, s_hi = map(float, sigma_range)
    keep = ((tw > w0 / (1 + max(z_hi - z0, 0)) - 60) & (tw < w1 * (1 + max(z_hi - z0, 0)) + 60)
            & np.isfinite(tf))
    tw, tf = tw[keep], tf[keep]
    if tw.size < 20:
        raise ValueError('template does not cover the grid window')
    dtw = float(np.median(np.diff(tw)))
    uniform = np.arange(tw[0], tw[-1], dtw)
    tf = np.interp(uniform, tw, tf)
    tw = uniform
    tf = spec_apply_dust(tw, tf, float(av))
    tf = tf / np.nanmedian(np.abs(tf))

    # Both ends included; step as close as possible to step_kms.
    z_grid = (np.linspace(z_lo, z_hi, max(3, int(round((z_hi - z_lo) * C_KMS / step_kms)) + 1))
              if z_hi > z_lo else np.array([z_lo]))
    s_grid = (np.linspace(s_lo, s_hi, max(3, int(round((s_hi - s_lo) / step_kms)) + 1))
              if s_hi > s_lo else np.array([s_lo]))

    def broadened(sigma):
        # Owner 2026-12-19: sigma* only; the RSP templates already have the LVM LSF.
        pixels = sigma * SIGMA_REFERENCE / C_KMS / dtw
        return gaussian_filter1d(tf, pixels, mode='nearest') if pixels > 0 else tf.copy()

    def grid_pass(use):
        """One grid fit over the pixels ``use``."""
        if use.sum() < 20:
            raise ValueError('fewer than 20 usable pixels in the grid window')
        x, f, e = wl[use], flux[use], eflux[use]
        basis = _spline_basis(x, dw)
        products = [basis[:, :basis.shape[1] - d] * basis[:, d:] for d in range(_DEGREE + 1)]
        chi = np.empty((s_grid.size, z_grid.size))
        for i, sigma in enumerate(s_grid):
            b = broadened(sigma)
            models = np.array([np.interp(x / (1 + z), tw, b) for z in z_grid])
            chi[i] = _shape_chi2(models, f, e, basis, products)
        n_dof = max(1, use.sum() - basis.shape[1] - 2)
        chi_red = chi / n_dof
        i, j = np.unravel_index(int(np.nanargmin(chi_red)), chi_red.shape)
        chi_min = float(chi_red[i, j])
        z_edge = z_grid.size > 1 and j in (0, z_grid.size - 1)
        s_edge = s_grid.size > 1 and i in (0, s_grid.size - 1)
        z_best, s_best = float(z_grid[j]), float(s_grid[i])
        e_z = e_s = np.nan
        hz = z_grid[1] - z_grid[0] if z_grid.size > 1 else 0.
        hs = s_grid[1] - s_grid[0] if s_grid.size > 1 else 0.
        refined = (_quadratic_2d(chi_red, i, j, hz, hs)
                   if not (z_edge or s_edge) and z_grid.size > 2 and s_grid.size > 2 else None)
        if refined is not None:
            dz, ds, hessian = refined
            z_best, s_best = z_best + dz, s_best + ds
            covariance = 2 * np.linalg.inv(hessian * n_dof) * chi_min
            e_z, e_s = np.sqrt(np.maximum(np.diag(covariance), 0))
        else:
            # Edge or non-convex: 1D parabola along each axis through the grid minimum.
            if z_grid.size > 1:
                z_best, e_z, z_edge = _parabola(z_grid, chi_red[i], n_dof)
            if s_grid.size > 1:
                s_best, e_s, s_edge = _parabola(s_grid, chi_red[:, j], n_dof)
        s_best = float(max(s_best, 0.))
        return dict(z=float(z_best), e_z=float(e_z), z_at_edge=bool(z_edge),
                    sigma=s_best, e_sigma=float(e_s), sigma_at_edge=bool(s_edge),
                    chi2=chi_min, n_pixels=int(use.sum()), av=float(av),
                    n_grid=(int(z_grid.size), int(s_grid.size)))

    result = grid_pass(ok)
    result['lines_masked'] = []
    if refine_bad is None:
        return result
    # Owner 2026-12-19: second pass. Emission = residual > detect_nsigma x its robust RMS over a running DETECT_WIDTH
    # window (positive, runs of >= 2 pixels), each run widened by +-3 sigma_obs.
    # Pass 2 masks only refine_bad (bad pixels, general/sky mask) and these lines.
    base = (np.asarray(refine_bad, dtype=bool) | ~np.isfinite(flux) | ~np.isfinite(eflux)
            | ~(eflux > 0))
    # Owner 2026-12-19: emission-only spectrum = observed - template(v*, sigma*) x C_obs / C_model,
    # C = the 5 A median-bin continuum (median_fit_spectrum, as the CCF) of each spectrum, so the
    # template is matched to the original spectrum by inverting the 5 A shape removal.
    from lvmdap.dap_tools import median_fit_spectrum
    clean = in_window & ~base
    template_obs = np.full(wl.shape, np.nan)
    template_obs[in_window] = np.interp(wl[in_window] / (1 + result['z']), tw,
                                        broadened(result['sigma']))
    c_obs = np.full(wl.shape, np.nan)
    c_mod = np.full(wl.shape, np.nan)
    c_obs[in_window] = median_fit_spectrum(wl[in_window], np.where(clean, flux, np.nan)[in_window],
                                           float(dw), method='spline')
    c_mod[in_window] = median_fit_spectrum(wl[in_window],
                                           np.where(clean, template_obs, np.nan)[in_window],
                                           float(dw), method='spline')
    with np.errstate(all='ignore'):
        residual = flux - template_obs * c_obs / c_mod
    usable = clean & np.isfinite(residual) & (c_mod > 0)
    local = np.full(wl.shape, np.nan)
    wu, ru = wl[usable], residual[usable]
    for k in np.flatnonzero(usable):
        a, b = np.searchsorted(wu, [wl[k] - DETECT_WIDTH / 2, wl[k] + DETECT_WIDTH / 2])
        if b - a >= 5:
            near = ru[a:b]
            local[k] = 1.4826 * np.median(np.abs(near - np.median(near)))
    high = usable & np.isfinite(local) & (local > 0) & (residual > float(detect_nsigma) * local)
    edges = np.flatnonzero(np.diff(np.r_[False, high, False]))
    detected = np.zeros(wl.shape, dtype=bool)
    found = []
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 2:
            continue
        peak = a + int(np.argmax(residual[a:b]))
        width = 3 * np.hypot(lsf_obs, wl[peak] * SIGMA_INT_KMS / C_KMS)
        detected |= (wl >= wl[a] - width) & (wl <= wl[b - 1] + width)
        found.append(round(float(wl[peak] / (1 + result['z'])), 2))
    second = in_window & ~base & ~detected
    result2 = grid_pass(second)
    result2['lines_masked'] = found
    result2['pass1'] = result
    return result2


def fit_stellar_kinematics_grid_self(wl, flux, eflux, lsf, bad, *, SPS, w_range_nl, vel_range,
                                     sigma_range, z_bounds, sigma_bounds, dw=5., max_shifts=3):
    """Narrow grid around a spectrum's own first fit, with its own RSP mixture (owner 2026-12-30).

    ``SPS`` is the finished FIT3D fit: its positive coefficients, A_V, v* and sigma* set the
    template and the centre. ``vel_range`` and ``sigma_range`` are half widths in km/s (``None``
    for sigma: the whole ``sigma_bounds``). A velocity at the edge of the grid moves the grid
    there, at most ``max_shifts`` times and never beyond ``z_bounds``.
    """
    coefficients = np.asarray(SPS.coeffs_ssp_MC, dtype=float)
    positive = np.isfinite(coefficients) & (coefficients > 0)
    if not positive.any():
        raise ValueError('no positive RSP coefficient')
    template = (SPS.models.wavelength, coefficients[positive] @ SPS.models.flux_models[positive])
    z0, sigma0, av = float(SPS.best_redshift), float(SPS.best_sigma), float(SPS.best_AV)
    if not (np.isfinite([z0, sigma0, av]).all() and vel_range > 0):
        raise ValueError('invalid first fit or velocity range')
    half = float(vel_range) / C_KMS
    s_lo, s_hi = map(float, sigma_bounds)
    if sigma_range is not None:
        sigma0 = min(max(sigma0, s_lo), s_hi)
        s_lo, s_hi = max(s_lo, sigma0 - float(sigma_range)), min(s_hi, sigma0 + float(sigma_range))
    centre = z0
    for shift in range(int(max_shifts) + 1):
        low, high = max(centre - half, z_bounds[0]), min(centre + half, z_bounds[1])
        if not low < high:
            raise ValueError('first velocity outside the redshift bounds')
        result = fit_stellar_kinematics_grid(
            wl, flux, eflux, lsf, bad, template=template, w_range_nl=w_range_nl, z0=z0,
            z_range=(low, high), sigma_range=(s_lo, s_hi), av=av, dw=dw)
        result['shifts'] = shift
        at_bound = (result['z'] <= z_bounds[0]) or (result['z'] >= z_bounds[1])
        if not result['z_at_edge'] or at_bound:
            break
        centre = result['z']
    return result
