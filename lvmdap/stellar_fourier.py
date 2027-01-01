"""Stellar velocity and dispersion by direct fitting with a Gaussian LOSVD (version 2.1.7).

``stellar_kinematics_method: fourier`` and ``fourier_grid``. The spectrum and the templates of
``rsp-nl-file`` are rebinned to ln(lambda), and the templates are convolved with a Gaussian
line-of-sight velocity distribution (LOSVD) through its analytic Fourier transform, which is valid
also for dispersions below one pixel. It follows the method published by Cappellari & Emsellem
(2004, PASP 116, 138) and Cappellari (2017, MNRAS 466, 798). This is an independent
implementation, the same as ``stellar_fourier.rs`` of the Rust version: it contains no code of pPXF.

Model for the pixel j of a uniform ln(lambda) grid of step d:

    G(j) = P(x_j) sum_k w_k [T_k * L](j),   w_k >= 0,   P(x) = 1 + sum_l c_l P_l(x)

with L the Gaussian of mean V = c ln(1 + z) and dispersion sigma, and P_l the Legendre polynomials.
The weights are solved by NNLS at every evaluation; V, sigma and c_l by bounded non-linear least
squares. As in the rest of the DAP, the templates are not convolved with the LSF, so sigma is the
broadening in excess of that of the templates.
"""
from types import SimpleNamespace

import numpy as np
from scipy.fft import irfft, rfft
from scipy.optimize import least_squares, nnls
from scipy.sparse import csr_matrix

C_KMS = 299792.458
FOURIER_METHODS = ('fourier', 'fourier_grid')


def _edges(x):
    return np.r_[x[0] - 0.5 * (x[1] - x[0]), 0.5 * (x[:-1] + x[1:]), x[-1] + 0.5 * (x[-1] - x[-2])]


def _rebin(e_in, values, bad, e_out):
    """Flux-conserving rebinning of the rows of ``values`` from bins ``e_in`` to bins ``e_out``.

    Output bins that are not fully covered, or that overlap a bad or non-finite input bin, are bad.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    a, b = e_out[:-1], e_out[1:]
    outside = (a < e_in[0]) | (b > e_in[-1])
    first = np.maximum(np.searchsorted(e_in, a, side='right') - 1, 0)
    last = np.minimum(np.searchsorted(e_in, b, side='left'), e_in.size - 1)
    counts = np.where(outside, 0, np.maximum(last - first, 0))
    rows = np.repeat(np.arange(a.size), counts)
    cols = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(first, counts)
    overlap = np.minimum(e_in[cols + 1], b[rows]) - np.maximum(e_in[cols], a[rows])
    keep = overlap > 0
    shape = (a.size, e_in.size - 1)
    weights = csr_matrix((overlap[keep], (rows[keep], cols[keep])), shape=shape)
    touched = csr_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=shape)
    invalid = np.asarray(bad, dtype=bool) | ~np.isfinite(values)
    out = (weights @ np.where(np.isfinite(values), values, 0.).T).T / (b - a)
    return out, outside | ((touched @ invalid.T.astype(float)).T > 0)


def _upper_median(x):
    """Upper middle element, as the Rust version (not the mean of the two central values)."""
    return float(np.sort(x)[x.size // 2])


def _legendre(x, degree):
    rows = [np.ones_like(x), x]
    for l in range(2, degree + 1):
        rows.append(((2 * l - 1) * x * rows[l - 1] - (l - 1) * rows[l - 2]) / l)
    return np.array(rows[:degree + 1])


def fit_stellar_kinematics_fourier(wl, flux, eflux, bad, *, templates, w_range_nl, z_start,
                                   sigma_start, z_bounds, sigma_bounds, mdegree=4):
    """Return v* (as redshift) and sigma* (km/s) of the direct fit, with errors.

    ``templates`` is (rest wavelength, fluxes of shape (n_templates, n_wave)), not broadened;
    ``w_range_nl`` the fitted observed range; ``z_bounds`` and ``sigma_bounds`` the limits;
    ``mdegree`` the degree of the multiplicative Legendre polynomial (0: none).
    """
    wl, flux, eflux = (np.asarray(v, dtype=float) for v in (wl, flux, eflux))
    mdegree = max(int(mdegree), 0)
    z_lo, z_hi = map(float, z_bounds)
    sigma_lo, sigma_hi = map(float, sigma_bounds)
    sel = (wl >= w_range_nl[0]) & (wl <= w_range_nl[1])
    n = int(sel.sum())
    if n < 20:
        raise ValueError('fourier: fewer than 20 pixels in the fitted range')
    f, e = flux[sel], eflux[sel]
    b_in = np.asarray(bad, dtype=bool)[sel] | ~np.isfinite(f) | ~(e > 0) | ~np.isfinite(e)

    # Uniform ln(lambda) grid with the same number of pixels.
    e_lin = _edges(wl[sel])
    l0, l1 = np.log(e_lin[0]), np.log(e_lin[-1])
    step = (l1 - l0) / n
    velscale = C_KMS * step
    e_log = np.exp(l0 + step * np.arange(n + 1))
    (g,), (gb,) = _rebin(e_lin, f, b_in, e_log)
    # Mean variance: the log bins are about one input pixel wide; correlations are neglected.
    (var,), _ = _rebin(e_lin, e * e, b_in, e_log)
    good = np.flatnonzero(~gb & (var > 0) & np.isfinite(g))
    if good.size < 20:
        raise ValueError('fourier: fewer than 20 good pixels')
    norm = _upper_median(g[good])
    if not (np.isfinite(norm) and norm > 0):
        raise ValueError('fourier: non-positive median flux in the fitted range')
    noise = np.sqrt(var[good]) / norm
    target = g[good] / norm / noise

    # Templates on the same grid, extended to cover the velocity range and five times sigma_max.
    v_lo, v_hi = C_KMS * np.log(1 + z_lo), C_KMS * np.log(1 + z_hi)
    margin = int(np.ceil((max(abs(v_lo), abs(v_hi)) + 5 * sigma_hi) / velscale)) + 2
    nt = n + 2 * margin
    tw, tf = np.asarray(templates[0], dtype=float), np.atleast_2d(np.asarray(templates[1], dtype=float))
    te = _edges(tw)
    e_t = np.exp(l0 + step * (np.arange(nt + 1) - margin))
    if e_t[0] < te[0] or e_t[-1] > te[-1]:
        raise ValueError('fourier: templates do not cover the fitted range and the velocity limits')
    t, tb = _rebin(te, tf, np.zeros(tw.size, bool), e_t)
    if tb.any():
        raise ValueError('fourier: non-finite template values in the range')
    level = np.array([_upper_median(row) for row in t])
    level = np.where(np.isfinite(level) & (level > 0), level, 1.)
    npad = 1 << int(np.ceil(np.log2(2 * nt)))
    transforms = rfft(t / level[:, None], npad, axis=1)
    omega = 2 * np.pi * np.arange(npad // 2 + 1) / npad
    legendre = _legendre(-1 + 2 * good / (n - 1), mdegree)
    pixels = good + margin

    def residuals(p):
        shift, width = p[0] / velscale, p[1] / velscale
        kernel = np.exp(-0.5 * omega ** 2 * width ** 2) * (np.cos(omega * shift) - 1j * np.sin(omega * shift))
        columns = irfft(transforms * kernel, npad, axis=1)[:, pixels]
        design = (columns * (1 + p[2:] @ legendre[1:]) / noise).T
        weights, _ = nnls(design, target)
        return target - design @ weights

    s_lo, s_hi = max(sigma_lo, 0.01 * velscale), sigma_hi
    if not s_hi > s_lo or not v_hi > v_lo:
        raise ValueError('fourier: empty parameter range')

    def inside(x, a, b):
        return min(max(x, a + 1e-3 * (b - a)), b - 1e-3 * (b - a))

    start = [inside(C_KMS * np.log(1 + float(z_start)), v_lo, v_hi),
             inside(max(float(sigma_start), 0.5 * velscale) if np.isfinite(sigma_start)
                    else 0.5 * velscale, s_lo, s_hi)]
    free = np.full(mdegree, np.inf)
    fit = least_squares(residuals, np.r_[start, np.zeros(mdegree)],
                        bounds=(np.r_[v_lo, s_lo, -free], np.r_[v_hi, s_hi, free]))
    res = residuals(fit.x)
    chi2 = float(res @ res) / max(good.size - fit.x.size - tf.shape[0], 1)
    try:
        covariance = np.linalg.inv(fit.jac.T @ fit.jac)
        e_v, e_sigma = np.sqrt(np.maximum(np.diag(covariance)[:2], 0) * chi2)
    except np.linalg.LinAlgError:
        e_v = e_sigma = np.nan
    v, sigma = map(float, fit.x[:2])
    z = float(np.exp(v / C_KMS) - 1)

    def at_edge(x, a, b):
        return bool(min(abs(x - a), abs(b - x)) <= 1e-3 * (b - a))

    return dict(z=z, e_z=float(e_v / C_KMS * (1 + z)), z_at_edge=at_edge(v, v_lo, v_hi),
                sigma=sigma, e_sigma=float(e_sigma), sigma_at_edge=at_edge(sigma, s_lo, s_hi),
                chi2=chi2, n_pixels=int(good.size), nfev=int(fit.nfev))


def fit_stellar_kinematics_fourier_grid(wl, flux, eflux, lsf, bad, *, SPS, vel_range=5., sigma_range,
                                        w_range_nl, z_bounds, sigma_bounds, dw=5., mdegree=4,
                                        method='fourier_grid'):
    """Direct fit started at the finished FIT3D fit ``SPS``; ``fourier_grid`` takes sigma* from the grid.

    With ``fourier_grid`` v* and its error are those of the direct fit, and sigma* and its error
    those of ``fit_stellar_kinematics_grid_self`` centred on the direct fit, with the velocity
    limited to +-``vel_range`` km/s and the RSP mixture and A_V of ``SPS``.
    """
    models = SPS.models_nl_fit
    result = fit_stellar_kinematics_fourier(
        wl, flux, eflux, bad, templates=(models.wavelength, models.flux_models), w_range_nl=w_range_nl,
        z_start=float(SPS.best_redshift), sigma_start=float(SPS.best_sigma), z_bounds=z_bounds,
        sigma_bounds=sigma_bounds, mdegree=mdegree)
    if method == 'fourier':
        return result
    from lvmdap.stellar_grid import fit_stellar_kinematics_grid_self
    centre = SimpleNamespace(coeffs_ssp_MC=SPS.coeffs_ssp_MC, models=SPS.models, best_AV=SPS.best_AV,
                             best_redshift=result['z'], best_sigma=result['sigma'])
    grid = fit_stellar_kinematics_grid_self(
        wl, flux, eflux, lsf, bad, SPS=centre, w_range_nl=w_range_nl, vel_range=float(vel_range),
        sigma_range=sigma_range, z_bounds=z_bounds, sigma_bounds=sigma_bounds, dw=dw, max_shifts=0)
    for key in ('sigma', 'e_sigma', 'sigma_at_edge'):
        result[key] = grid[key]
    return result
