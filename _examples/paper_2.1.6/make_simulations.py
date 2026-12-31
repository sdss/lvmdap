#!/usr/bin/env python
"""Simulated LVM frames of the article on version 2.1.6 of the LVM-DAP (section "Reliability of the method").

The input is a native frame (lvmSFrame) and the DAP products of the same frame. The inverse variance, mask, LSF and
positions of the frame are kept, and only the flux of the science fibers is replaced by the sum of:

* stars: N_STARS templates of the RSP library, selected randomly, with random weights. The dust attenuation, velocity
  and velocity dispersion are random for each fiber. The median between 5450 and 5550 A is SN times the median error;
* gas: BEST fluxes of the first component times LINES. Lines with S/N < 5 adopt the median ratio to Halpha. All the lines
  of a fiber share velocity and intrinsic dispersion, and they are broadened with the LSF of the fiber;
* noise: Gaussian, following the errors of the frame.

The gas and the noise are the same for all the values of N_STARS and SN (fixed random seeds).

Main simulation:          make_simulations.py FRAME DAP RSP OUTDIR --n-stars 5 --sn 20
Grid (215 fibers):        --n-stars 1|5|25|125  --sn 1|5|20  --rings 9
Without emission lines:   --lines 0
Wide range of dispersion: --sigma-stars 10 200

It writes OUTDIR/lvmSFrame-LABEL.fits, an input of lvm-dap-run or lvm-dap-conf, and OUTDIR/truth_LABEL.npz, with the
injected values.
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust

C = 299792.458                                    # km/s
WAVE = 3600 + 0.5 * np.arange(12401)              # LVM wavelength grid (A)
FWHM_TO_SIGMA = 2.3548
LOG_STEP = 5.0                                    # km/s per pixel of the grid used to broaden the stars


def read_lines(dap):
    """Names, fluxes and errors (lines x fibers) of the BEST tables of the first component, and Halpha velocity."""
    names, flux, error, velocity = [], [], [], None
    for hdu in dap:
        if not (hdu.name.startswith('BEST_ELINES') and hdu.name.endswith('_C01')):
            continue
        for column in hdu.columns.names:
            if column.startswith('flux_'):
                names.append(column[5:-9])
                flux.append(np.array(hdu.data[column], float))
                error.append(np.array(hdu.data['e_' + column], float))
                if column.startswith('flux_Halpha'):
                    velocity = np.array(hdu.data[column.replace('flux_', 'vel_')], float)
    return names, np.array(flux), np.array(error), velocity


def injected_fluxes(names, flux, error, scale):
    """Measured fluxes where S/N >= 5, median ratio to Halpha elsewhere, and zero for the lines not present."""
    halpha = names.index('Halpha_6562.85')
    reference = np.where(flux[halpha] > 0, flux[halpha], np.nanmedian(flux[halpha]))
    ratio = np.nanmedian(flux / reference, 1)
    sn = flux / error
    good = np.isfinite(sn) & (sn >= 5) & (flux > 0)
    present = np.nanmedian(sn, 1) >= 1.5
    result = np.where(good, flux, np.clip(ratio, 0, None)[:, None] * reference)
    result[~present] = 0
    if 'HeII_6560.10' in names:
        result[names.index('HeII_6560.10')] = 0
    return result * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('frame', help='lvmSFrame of the exposure')
    parser.add_argument('dap', help='DAP products (.dap.fits.gz) of the same exposure')
    parser.add_argument('rsp', help='RSP library, with the wavelength grid 3600 + 0.5 i')
    parser.add_argument('outdir', type=Path)
    parser.add_argument('--n-stars', type=int, default=5)
    parser.add_argument('--sn', type=float, default=20)
    parser.add_argument('--lines', type=float, default=1, help='factor applied to the fluxes of the lines')
    parser.add_argument('--rings', type=int, default=0, help='use only the inner rings of the IFU (0: all)')
    parser.add_argument('--sigma-stars', type=float, nargs=2, default=(3, 28), metavar=('MIN', 'MAX'))
    args = parser.parse_args()
    label = f'st{args.n_stars}_sn{args.sn:g}_el{args.lines:g}' + (f'_r{args.rings}' if args.rings else '')
    if tuple(args.sigma_stars) != (3, 28):
        label = f'sig{args.sigma_stars[1]:g}_' + label

    frame, dap = fits.open(args.frame), fits.open(args.dap)
    fiber = np.asarray(dap['PT'].data['fiberid']).astype(int)
    row = {int(f): i for i, f in enumerate(frame['SLITMAP'].data['fiberid'])}
    index = np.array([row[f] for f in fiber])
    n = len(index)
    ivar = frame['IVAR'].data[index]
    error = 1e16 / np.sqrt(np.where(ivar > 0, ivar, np.nan)).astype(float)
    lsf = frame['LSF'].data[index].astype(float) / FWHM_TO_SIGMA

    # Gas and noise: the same for all the cases.
    rng = np.random.default_rng(6109)
    names, flux, e_flux, v_halpha = read_lines(dap)
    flux = injected_fluxes(names, flux, e_flux, args.lines)
    rest = np.array([float(name.rsplit('_', 1)[1]) for name in names])
    ra, dec = (np.array(dap['PT'].data[key], float) for key in ('ra', 'dec'))
    gradient = (dec - np.nanmedian(dec)) / np.nanmax(abs(dec - np.nanmedian(dec)))
    v_gas = np.where(np.isfinite(v_halpha), v_halpha, np.nanmedian(v_halpha)) + 20 * gradient
    sigma_gas = rng.uniform(5, 40, n)
    noise = rng.normal(size=(n, WAVE.size))

    # Stars.
    rng = np.random.default_rng([args.n_stars, 342])
    templates = np.nan_to_num(fits.getdata(args.rsp).astype(float))
    parameters = fits.getdata(args.rsp, 1)
    w_rsp = 3600 + 0.5 * np.arange(templates.shape[1])
    a_v = np.clip(rng.normal(0.5, 0.35, n), 0, 1.5)
    v_star = rng.normal(0, 30, n)
    sigma_star = rng.uniform(*args.sigma_stars, n)
    step = LOG_STEP / C
    w_log = w_rsp[0] * np.exp(step * np.arange(int(np.log(w_rsp[-1] / w_rsp[0]) / step)))
    ring = np.asarray(frame['SLITMAP'].data['ringnum'])[index]
    used = np.flatnonzero(ring <= args.rings) if args.rings else np.arange(n)
    selected = set(used.tolist())
    continuum = (WAVE >= 5450) & (WAVE <= 5550)
    coefficients = np.zeros((n, len(templates)), 'f4')
    stars = np.full((n, WAVE.size), np.nan)
    for i in range(n):
        weight = rng.random(args.n_stars)
        choice = rng.choice(len(templates), args.n_stars)
        np.add.at(coefficients[i], choice, weight / weight.sum())
        if i not in selected:
            continue
        spectrum = (weight / weight.sum()) @ templates[choice]
        spectrum = gaussian_filter1d(np.interp(w_log, w_rsp, spectrum), sigma_star[i] / LOG_STEP)
        spectrum = spec_apply_dust(w_log, spectrum, a_v[i], R_V=3.1, extlaw='CCM')
        spectrum = np.interp(WAVE, w_log * (1 + v_star[i] / C), spectrum)
        stars[i] = spectrum / np.median(spectrum[continuum]) * args.sn * np.nanmedian(error[i, continuum])

    # Emission lines.
    lsf_ok = np.where(lsf > 0, lsf, 0.0)
    lsf_fiber = np.nanmedian(np.where(lsf > 0, lsf, np.nan)[:, ::20], 1)
    gas = np.zeros((n, WAVE.size))
    sigma, sn, ew = (np.full(flux.shape, np.nan) for _ in range(3))
    for j in np.flatnonzero(flux.max(1) > 0):
        for i in used:
            center = rest[j] * (1 + v_gas[i] / C)
            k = int(round((center - 3600) * 2))
            if not 12 <= k < WAVE.size - 12:
                continue
            near = lsf_ok[i, k - 5:k + 6]
            near = near[near > 0]
            width = np.hypot(np.median(near) if near.size else lsf_fiber[i], rest[j] * sigma_gas[i] / C)
            window = slice(k - 12, k + 13)
            profile = np.exp(-0.5 * ((WAVE[window] - center) / width)**2) / (width * np.sqrt(2 * np.pi))
            gas[i, window] += flux[j, i] * profile
            sigma[j, i] = width
            sn[j, i] = flux[j, i] * np.sqrt(np.nansum((profile / error[i, window])**2))
            ew[j, i] = flux[j, i] / np.median(stars[i, window])

    if args.rings:                                # flag the science fibers that are not simulated
        slitmap = frame['SLITMAP'].data
        off = np.ones(len(slitmap), bool)
        off[index[used]] = False
        off &= np.asarray(slitmap['targettype']) == 'science'
        slitmap['fibstatus'][off] = 1
    total = np.nan_to_num(stars) + gas + noise * np.nan_to_num(error)
    total[~np.isfinite(error)] = 0
    frame['FLUX'].data[index] = (total * 1e-16).astype('f4')
    frame[0].header['SIMUL'] = (label, 'simulated spectra: DESI RSPs')
    args.outdir.mkdir(parents=True, exist_ok=True)
    keep = ('PRIMARY', 'FLUX', 'IVAR', 'MASK', 'WAVE', 'LSF', 'SKY', 'SLITMAP', 'GAIA')
    fits.HDUList([hdu for hdu in frame if hdu.name in keep]).writeto(
        args.outdir / f'lvmSFrame-{label}.fits', overwrite=True)
    np.savez(args.outdir / f'truth_{label}.npz', id=np.asarray(dap['PT'].data['id']).astype(str), fiberid=fiber,
             ra=ra, dec=dec, lines=np.array(names), wave=rest, flux=flux, sigma=sigma, sn=sn, ew=ew, v=v_gas,
             s_int=sigma_gas, av=a_v, vstar=v_star, sstar=sigma_star, coef=coefficients,
             teff=parameters['TEFF'] if 'TEFF' in parameters.columns.names else np.arange(len(templates)),
             used=used, star=stars[used[:60]].astype('f4'), gas=gas[used[:60]].astype('f4'))
    print(label, 'fibers:', len(used), 'lines injected:', int((flux.max(1) > 0).sum()), 'of', len(names),
          'measurements with S/N >= 10:', int((sn >= 10).sum()))


if __name__ == '__main__':
    main()
