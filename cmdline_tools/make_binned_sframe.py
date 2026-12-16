#!/usr/bin/env python
"""Bin the science fibers of an lvmSFrame into hexagonal apertures.

Owner rules (2026-12-14, reviews/tasks/BINNED-SFRAME-EXAMPLES_2.1.5_CODEX_TASK.md): science fibers only;
hexagons tiling the IFU lattice; per pixel, sums over the good members only (MASK == 0, finite FLUX,
finite IVAR > 0, fibstatus == 0): FLUX = sum, IVAR = 1/sum(1/ivar), SKY = sum, LSF = mean. Mask the aperture
pixel if any member with fibstatus == 0 has a bad pixel, or if no member is good.
Output lvmSFrame-bin-EXPNUM.fits with PRIMARY, FLUX, IVAR, MASK, WAVE, LSF, SKY, SLITMAP.

Usage: python make_binned_sframe.py lvmSFrame-EXPNUM.fits OUTPUT_DIR [--hex-radius RINGS]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

DEFAULT_HEX_RADIUS = 2


def axial(xy):
    """Axial lattice coordinates (q, r) of points on a hexagonal lattice."""
    from scipy.spatial import cKDTree
    centred = xy - xy[np.argmin(np.hypot(*(xy - xy.mean(0)).T))]
    pitch = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    # Orientation from the nearest neighbours of the central fiber.
    d = np.hypot(*centred.T)
    first = centred[(d > 0.5 * pitch) & (d < 1.5 * pitch)]
    theta = np.min(np.mod(np.arctan2(first[:, 1], first[:, 0]), np.pi / 3))
    a1 = pitch * np.array([np.cos(theta), np.sin(theta)])
    a2 = pitch * np.array([np.cos(theta + np.pi / 3), np.sin(theta + np.pi / 3)])
    qr = np.linalg.solve(np.column_stack([a1, a2]), centred.T).T
    rounded = np.rint(qr).astype(int)
    if np.max(np.abs(qr - rounded)) > 0.1:
        raise ValueError('fiber positions are not on a single hexagonal lattice')
    return rounded, centred, a1, a2


def hexdist(dq, dr):
    return (np.abs(dq) + np.abs(dr) + np.abs(dq + dr)) // 2


def assign(qr, radius=DEFAULT_HEX_RADIUS):
    """Return each fiber's aperture index and the axial coordinates of the centres."""
    if not isinstance(radius, (int, np.integer)) or radius < 1:
        raise ValueError('hex radius must be a positive integer')
    g1 = np.array([2 * radius + 1, -radius])
    g2 = np.array([radius, radius + 1])
    basis = np.column_stack([g1, g2]).astype(float)
    ab = np.linalg.solve(basis, qr.T.astype(float)).T
    best = np.full(len(qr), -1)
    centres = []
    keys = {}
    base = np.floor(ab).astype(int)
    for i, (q, r) in enumerate(qr):
        for da in (-1, 0, 1, 2):
            for db in (-1, 0, 1, 2):
                a, b = base[i, 0] + da, base[i, 1] + db
                c = a * g1 + b * g2
                if hexdist(q - c[0], r - c[1]) <= radius:
                    key = (a, b)
                    if key not in keys:
                        keys[key] = len(centres)
                        centres.append(c)
                    best[i] = keys[key]
                    break
            if best[i] >= 0:
                break
    if np.any(best < 0):
        raise ValueError('some fibers were not assigned to a hexagon')
    return best, np.array(centres)


def main(argv):
    parser = argparse.ArgumentParser(description='Bin an LVM SFrame into hexagonal apertures.')
    parser.add_argument('source', type=Path, metavar='lvmSFrame-EXPNUM.fits')
    parser.add_argument('outdir', type=Path, metavar='OUTPUT_DIR')
    parser.add_argument(
        '--hex-radius', type=int, default=DEFAULT_HEX_RADIUS, metavar='RINGS',
        help='Rings around each bin centre: 1 = 7 fibers, 2 = 19 (default), 3 = 37',
    )
    args = parser.parse_args(argv)
    if args.hex_radius < 1:
        parser.error('--hex-radius must be a positive integer')
    source, outdir = args.source, args.outdir
    aperture_size = 1 + 3 * args.hex_radius * (args.hex_radius + 1)
    expnum = re.search(r'(\d{8})', source.name).group(1)
    out = outdir / f'lvmSFrame-bin-{expnum}.fits'
    with fits.open(source, memmap=False) as h:
        slit = Table(h['SLITMAP'].data)
        science = np.where(slit['targettype'] == 'science')[0]
        xy = np.column_stack([slit['xpmm'][science], slit['ypmm'][science]]).astype(float)
        qr, centred, a1, a2 = axial(xy)
        group, centres = assign(qr, radius=args.hex_radius)
        flux, ivar = h['FLUX'].data[science], h['IVAR'].data[science]
        mask, lsf, sky = h['MASK'].data[science], h['LSF'].data[science], h['SKY'].data[science]
        fiber_ok = np.asarray(slit['fibstatus'][science]) == 0
        good = (mask == 0) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0) & fiber_ok[:, None]

        order = np.unique(group)
        n, nw = len(order), flux.shape[1]
        bflux = np.zeros((n, nw), flux.dtype)
        bivar = np.zeros((n, nw), ivar.dtype)
        bsky = np.zeros((n, nw), sky.dtype)
        blsf = np.zeros((n, nw), lsf.dtype)
        bmask = np.zeros((n, nw), mask.dtype)
        rows = []
        for k, g in enumerate(order):
            m = np.where(group == g)[0]
            gm = good[m]
            ngood = gm.sum(0)
            ok = ngood > 0
            with np.errstate(divide='ignore', invalid='ignore'):
                var = np.where(gm, 1.0 / ivar[m], 0.0).sum(0)
                bflux[k] = np.where(ok, np.where(gm, flux[m], 0).sum(0), 0)
                bivar[k] = np.where(ok & (var > 0), 1.0 / var, 0)
                bsky[k] = np.where(ok, np.where(gm, sky[m], 0).sum(0), 0)
                blsf[k] = np.where(ok, np.where(gm, lsf[m], 0).sum(0) / np.maximum(ngood, 1),
                                   np.nanmean(lsf[m], axis=0))
            bmask[k] = np.where(ok & (ngood == np.count_nonzero(fiber_ok[m])), 0, 1)
            c = centres[g]
            centre = m[np.argmin(hexdist(qr[m, 0] - c[0], qr[m, 1] - c[1]))]
            row = {name: slit[name][science[centre]] for name in slit.colnames}
            members_ok = m[fiber_ok[m]] if fiber_ok[m].any() else m
            for name in ('ra', 'dec', 'xpmm', 'ypmm'):
                row[name] = np.mean(np.asarray(slit[name][science[members_ok]], dtype=float))
            row['fiberid'] = k + 1
            row['targettype'] = 'science'
            row['fibstatus'] = 0 if ok.any() else 1
            row['nmember'] = len(m)
            row['members'] = ','.join(str(slit['fiberid'][science[j]]) for j in m)
            rows.append(row)
        table = Table(rows=rows, names=slit.colnames + ['nmember', 'members'])
        for name in slit.colnames:
            table[name] = table[name].astype(slit[name].dtype)

        primary = fits.PrimaryHDU(header=h[0].header.copy())
        primary.header['BINNED'] = (aperture_size, 'fibers per complete hexagonal aperture')
        primary.header['BINSRC'] = (source.name, 'unbinned input frame')
        primary.header['NBIN'] = (n, 'number of apertures')
        primary.header['BINRULE'] = ('mask if any member is bad', 'members with fibstatus == 0')

        def image(name, data):
            return fits.ImageHDU(data, header=h[name].header.copy(), name=name)

        slit_hdu = fits.BinTableHDU(table, name='SLITMAP')
        hdus = fits.HDUList([primary, image('FLUX', bflux), image('IVAR', bivar), image('MASK', bmask),
                             image('WAVE', h['WAVE'].data), image('LSF', blsf), image('SKY', bsky), slit_hdu])
        outdir.mkdir(parents=True, exist_ok=True)
        hdus.writeto(out, overwrite=True)
    sizes = np.array([r['nmember'] for r in rows])
    print(f'{out}: {n} apertures (members per aperture: min {sizes.min()}, median {int(np.median(sizes))}, '
          f'max {sizes.max()}; {np.sum(sizes == aperture_size)} complete)')


if __name__ == '__main__':
    main(sys.argv[1:])
