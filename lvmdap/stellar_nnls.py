"""Stellar velocity and dispersion from an NNLS template fit (owner 2026-12-19).

Port of the offline CCF/NNLS prototype (reviews/audit_packets/CCF-NNLS-PROTOTYPE/proto.py,
``refit`` and ``detect_lines``), restricted to the nonlinear RSP library (``rsp-nl-file``):

* wavelength window ``w-range-nl`` (rest frame) shifted by the starting redshift;
* templates broadened by a Gaussian of sigma* only (at 3975 A); no LSF convolution, the RSP
  templates already have the LVM instrumental resolution (owner 2026-12-19);
* dust attenuation fixed (``AV``), non-negative least squares of all templates;
* sigma* start: best of a coarse grid at the starting redshift; then a redshift grid
  (10 km/s), then a sigma* grid (10 km/s), each minimum refined with a parabola;
* line mask: in the DAP the caller's mask (strong lines plus clearly detected components,
  ``line_rest=None``); the prototype's two-pass residual detection is kept for ``line_rest``.

Errors come from the curvature of the same parabola (Delta chi2 = 1, scaled by the minimum
reduced chi2). When the minimum is at the edge of a grid the parabola is impossible: the value is
the edge and its error is half of the scanned range.
"""
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls

from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust

C_KMS = 299792.458
SIGMA_REFERENCE = 3975.
_TEMPLATES = {}


def load_templates(path, w_min, w_max):
    """Rest-frame wavelength, flux and step of the RSP library inside [w_min, w_max] (cached)."""
    key = (str(path), float(w_min), float(w_max))
    if key not in _TEMPLATES:
        with fits.open(path) as hdus:
            header = hdus[0].header
            data = np.asarray(hdus[0].data, dtype=float)
        wave = header['CRVAL1'] + header['CDELT1'] * (np.arange(header['NAXIS1']) + 1 - header['CRPIX1'])
        keep = (wave > w_min) & (wave < w_max)
        _TEMPLATES[key] = (wave[keep], data[:, keep], float(header['CDELT1']))
    return _TEMPLATES[key]


def _parabola(grid, chi, n_dof):
    """Minimum of chi(grid) refined with a parabola; error from its curvature."""
    i = int(np.nanargmin(chi))
    best, error, at_edge = grid[i], np.nan, False
    half_range = 0.5 * (grid[-1] - grid[0])
    if 0 < i < len(grid) - 1 and np.all(np.isfinite(chi[i - 1:i + 2])):
        a, b, c = chi[i - 1:i + 2]
        h = grid[1] - grid[0]
        curvature = a - 2 * b + c
        if curvature > 0:
            best = grid[i] + h * (a - c) / (2 * curvature)
            # chi is a reduced chi2: total = chi * n_dof. Delta chi2_total = chi_min (scaled).
            a_total = curvature / (2 * h * h) * n_dof
            error = np.sqrt(max(b, 1e-12) / a_total) if a_total > 0 else np.nan
    else:
        at_edge = len(grid) > 1
        error = half_range if len(grid) > 1 else np.nan
    return float(best), float(error), at_edge


class _Fitter:
    def __init__(self, wl, flux, eflux, bad, lsf_obs, av, templates, ratio_dw=None):
        self.wl, self.flux, self.eflux, self.bad = wl, flux, eflux, bad
        self.lsf_obs, self.av, self.ratio_dw = lsf_obs, av, ratio_dw
        self.tw, self.tf, self.dtw = templates

    def broadened(self, sigma, z):
        # Owner 2026-12-19: sigma* only; the RSP templates already have the LVM LSF.
        pixels = sigma * SIGMA_REFERENCE / C_KMS / self.dtw
        return gaussian_filter1d(self.tf, pixels, axis=1, mode='nearest') if pixels > 0 else self.tf.copy()

    def fit(self, ok, z, broadened):
        rest = self.wl / (1 + z)
        models = np.array([np.interp(rest, self.tw, t) for t in broadened])
        models = models * spec_apply_dust(rest, np.ones_like(rest), self.av)[None, :]
        a = (models[:, ok] / self.eflux[ok]).T
        b = self.flux[ok] / self.eflux[ok]
        x, residual_norm = nnls(a, b, maxiter=2000)
        model = x @ models
        if self.ratio_dw:
            # Owner 2026-12-19: model x 5 A spline of the data/model ratio (as the CCF
            # continuum and the FIT3D nonlinear fit with stellar_ratio_smooth_dw).
            from lvmdap.dap_tools import median_fit_spectrum
            usable = ok & (model != 0)
            ratio = np.full(model.shape, np.nan)
            ratio[usable] = self.flux[usable] / model[usable]
            smooth = np.asarray(median_fit_spectrum(self.wl[ok], ratio[ok], float(self.ratio_dw),
                                                    method='spline'), dtype=float)
            factor = np.ones(model.shape)
            factor[ok] = np.where(np.isfinite(smooth) & (smooth > 0), smooth, 1.)
            model = model * factor
            residual_norm = np.sqrt(np.sum(((self.flux[ok] - model[ok]) / self.eflux[ok]) ** 2))
        return x, residual_norm ** 2 / max(1, ok.sum() - 1), model

    def run(self, ok, z0, z_grid, sigma_grid):
        coarse = [s for s in (0., 50., 100., 150., 200., 250., 300.)
                  if sigma_grid[0] <= s <= sigma_grid[-1]] or [float(sigma_grid[0])]
        start = {s: self.broadened(s, z0) for s in coarse}
        s0 = min(start, key=lambda s: self.fit(ok, z0, start[s])[1])
        n_dof = max(1, ok.sum() - 1)
        chi_z = np.array([self.fit(ok, z, start[s0])[1] for z in z_grid])
        z_best, e_z, z_edge = _parabola(z_grid, chi_z, n_dof)
        chi_s = np.array([self.fit(ok, z_best, self.broadened(s, z_best))[1] for s in sigma_grid])
        s_best, e_s, s_edge = _parabola(sigma_grid, chi_s, n_dof)
        x, chi2, model = self.fit(ok, z_best, self.broadened(s_best, z_best))
        return dict(z=z_best, e_z=e_z, z_at_edge=z_edge, sigma=s_best, e_sigma=e_s,
                    sigma_at_edge=s_edge, chi2=chi2, coeffs=x, model=model)


def detect_lines(wl, flux, eflux, model, bad, lsf_obs, rest, z, tol_kms, window):
    """Prototype ``detect_lines``: mask catalogue lines with residual sum > 3 sigma."""
    mask = np.zeros(wl.shape, dtype=bool)
    found = []
    residual = flux - model
    for line in np.asarray(rest, dtype=float):
        centre = line * (1 + z)
        if not (window[0] - 10 < centre < window[1] + 10):
            continue
        half = 3 * lsf_obs + centre * tol_kms / C_KMS
        near = np.abs(wl - centre) <= half
        use = near & ~bad
        if use.sum() < 3:
            continue
        if np.sum(residual[use]) > 3 * np.sqrt(np.sum(eflux[use] ** 2)):
            mask |= near
            found.append(round(float(line), 2))
    return mask, found


def fit_stellar_kinematics_nnls(wl, flux, eflux, lsf, bad, *, rsp_file, w_range_nl, z0,
                                z_range, sigma_range, av, line_rest, tol_kms,
                                z_step_kms=10., sigma_step=10., ratio_dw=None):
    """Return the NNLS stellar redshift and dispersion (km/s) with their errors.

    ``z_range`` and ``sigma_range`` are (low, high); equal values fix the parameter.
    """
    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    bad = (np.asarray(bad, dtype=bool) | ~np.isfinite(flux) | ~np.isfinite(eflux) | ~(eflux > 0))
    w0, w1 = map(float, w_range_nl)
    window = (w0 * (1 + z0), w1 * (1 + z0))
    sel = (wl >= window[0]) & (wl <= window[1])
    if (sel & ~bad).sum() < 20:
        raise ValueError('fewer than 20 usable pixels in the NNLS window')
    lsf = np.asarray(lsf, dtype=float)
    lsf_obs = float(np.nanmedian(np.where(sel & (lsf > 0), lsf, np.nan)))
    if not (np.isfinite(lsf_obs) and lsf_obs > 0):
        raise ValueError('no valid LSF in the NNLS window')
    templates = load_templates(rsp_file, w0 - 200., w1 + 200.)

    z_lo, z_hi = map(float, z_range)
    if z_hi > z_lo:
        n = max(5, int(np.floor((z_hi - z_lo) * C_KMS / z_step_kms)) + 1)
        z_grid = np.linspace(z_lo, z_hi, n)
    else:
        z_grid = np.array([z_lo])
    s_lo, s_hi = map(float, sigma_range)
    if s_hi > s_lo:
        n = max(5, int(np.floor((s_hi - s_lo) / sigma_step)) + 1)
        sigma_grid = np.linspace(s_lo, s_hi, n)
    else:
        sigma_grid = np.array([s_lo])

    fitter = _Fitter(wl, flux, eflux, bad, lsf_obs, float(av), templates, ratio_dw=ratio_dw)
    if line_rest is None:
        # DAP use: ``bad`` already holds the line mask (strong + clearly detected lines).
        line_mask, found = np.zeros(wl.shape, dtype=bool), []
        result = fitter.run(sel & ~bad, z0, z_grid, sigma_grid)
    else:
        # Prototype two-pass detection (kept for reference).
        first = fitter.run(sel & ~bad, z0, z_grid, sigma_grid)
        line_mask, found = detect_lines(wl, flux, eflux, first['model'], bad, lsf_obs, line_rest,
                                        first['z'], tol_kms, window)
        result = fitter.run(sel & ~bad & ~line_mask, first['z'], z_grid, sigma_grid)
    result.update(lines_masked=found, n_pixels=int((sel & ~bad & ~line_mask).sum()), av=float(av))
    return result
