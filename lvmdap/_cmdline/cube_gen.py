"""Reconstruct a named-extension LVM cube from one or more lvmSFrames."""

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
import warnings

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import numpy as np
from scipy.spatial import cKDTree

from lvmdap.fiber_parallel import fiber_results, worker_count


FIBER_RADIUS = 35.3 / 2.0
KERNEL_SIGMA = 18.5
C_KMS = 299792.458
MAX_BLOCK_WAVE = 256
BLOCK_ACCUMULATOR_BYTES = 64 * 2**20
SPECTRAL_IMAGES = ('FLUX', 'IVAR', 'MASK', 'LSF', 'SKY')


@dataclass
class Frame:
    path: Path
    header: fits.Header
    rows: np.ndarray
    positions: SkyCoord
    wave: np.ndarray
    shift: float
    flux_unit: u.UnitBase
    wave_type: str


def read_frame(path):
    with fits.open(path) as hdus:
        names = (*SPECTRAL_IMAGES, 'WAVE', 'SLITMAP')
        missing = [name for name in names if name not in hdus]
        if missing:
            raise ValueError(f'{path}: missing HDUs {", ".join(missing)}')
        shape = hdus['FLUX'].shape
        if len(shape) != 2 or any(hdus[name].shape != shape for name in SPECTRAL_IMAGES):
            raise ValueError(f'{path}: expected equally shaped two-dimensional SFrame images')
        slit = hdus['SLITMAP'].data
        if len(slit) != shape[0]:
            raise ValueError(f'{path}: FLUX rows and SLITMAP rows differ')
        ra, dec = np.asarray(slit['ra'], float), np.asarray(slit['dec'], float)
        science = np.char.lower(np.char.strip(np.asarray(slit['targettype'], str))) == 'science'
        rows = np.flatnonzero(science & (slit['fibstatus'] == 0) &
                              np.isfinite(ra) & np.isfinite(dec) & (np.abs(dec) <= 90))
        if not rows.size:
            raise ValueError(f'{path}: no usable science fibers')
        header = hdus[0].header.copy()
        flux_header = hdus['FLUX'].header
        wave_hdu = hdus['WAVE']
        stored_wave = np.asarray(wave_hdu.data)
        if stored_wave.shape != (shape[1],) or len(stored_wave) < 2:
            raise ValueError(f'{path}: WAVE must have one sample per spectral column')
        spectral_header = flux_header if 'CRVAL1' in flux_header else header
        if 'CRVAL1' not in spectral_header or 'CDELT1' not in spectral_header:
            raise ValueError(f'{path}: wavelength header needs CRVAL1 and CDELT1')
        grid_unit = u.Unit(spectral_header.get('CUNIT1') or 'Angstrom')
        wave_unit = u.Unit(wave_hdu.header.get('BUNIT') or grid_unit)
        pixels = np.arange(1, shape[1] + 1, dtype=float)
        grid = (spectral_header['CRVAL1'] +
                (pixels - spectral_header.get('CRPIX1', 1)) * spectral_header['CDELT1']) * grid_unit
        wave = grid.to_value(u.AA)
        if not np.all(np.isfinite(wave)) or not np.all(np.diff(wave) > 0):
            raise ValueError(f'{path}: the wavelength grid must be finite, increasing and linear')
        tolerance = (np.spacing(np.abs(stored_wave))
                     if np.issubdtype(stored_wave.dtype, np.floating) else 0)
        if not np.all(np.abs(stored_wave - grid.to_value(wave_unit)) <= tolerance):
            raise ValueError(f'{path}: WAVE disagrees with the wavelength header beyond its stored precision')
        wave_type = flux_header.get('CTYPE1', 'WAVE').strip().upper()
        if wave_type not in ('WAVE', 'AWAV'):
            raise ValueError(f'{path}: unsupported wavelength type {wave_type}')
        correction = header.get('WAVE HELIORV_SCI', header.get('HELIORV_SCI', header.get('HVCOR')))
        spectral_frame = str(flux_header.get('SPECSYS', header.get('SPECSYS', ''))).strip().upper()
        if spectral_frame == 'HELIOCEN':
            shift = 1.0
        elif correction is None or not np.isfinite(float(correction)):
            raise ValueError(f'{path}: no finite heliocentric velocity correction')
        else:
            shift = 1.0 + float(correction) / C_KMS
        if shift <= 0.0:
            raise ValueError(f'{path}: invalid heliocentric velocity correction')
        if not flux_header.get('BUNIT'):
            raise ValueError(f'{path}: missing FLUX BUNIT')
        flux_unit = u.Unit(flux_header['BUNIT'])
        positions = SkyCoord(ra[rows], dec[rows], unit=u.deg, frame='icrs')
    return Frame(path, header, rows, positions, wave, shift, flux_unit, wave_type)


def make_spatial_grid(frames, pixel_size):
    positions = SkyCoord(
        np.concatenate([frame.positions.ra.deg for frame in frames]),
        np.concatenate([frame.positions.dec.deg for frame in frames]),
        unit=u.deg,
    )
    xyz = positions.cartesian.xyz.value.mean(axis=1)
    reference = SkyCoord(x=xyz[0] * u.one, y=xyz[1] * u.one, z=xyz[2] * u.one,
                         representation_type='cartesian', frame='icrs').spherical
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.radesys = 'ICRS'
    wcs.wcs.crval = [reference.lon.deg, reference.lat.deg]
    wcs.wcs.crpix = [1.0, 1.0]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    projected = np.column_stack(wcs.world_to_pixel(positions))
    if not np.all(np.isfinite(projected)):
        raise ValueError('Input positions cannot be projected onto a single tangent plane')

    distinct = np.unique(projected, axis=0)
    aperture_radius = FIBER_RADIUS * math.sqrt(min(
        int(frame.header.get('BINNED', 1) or 1) for frame in frames
    ))
    if len(distinct) >= 2:
        distances = cKDTree(distinct).query(distinct, k=2)[0][:, 1]
        min_spacing = float(np.min(distances))
        default = min(aperture_radius, 0.5 * min_spacing)
    else:
        min_spacing = 0.0
        default = aperture_radius
    kernel_radius = 1.2 * max(2.0 * FIBER_RADIUS, min_spacing)
    if pixel_size is None:
        pixel_size = default
    else:
        if not np.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError('Spaxel size must be finite and positive')
        warnings.warn(f'Using {pixel_size:g} arcsec spaxels. The sampling rule gives '
                      f'{default:g} arcsec for these input frames.', stacklevel=2)

    minimum = [math.floor((value - kernel_radius) / pixel_size) for value in projected.min(axis=0)]
    maximum = [math.ceil((value + kernel_radius) / pixel_size) for value in projected.max(axis=0)]
    nx, ny = (last - first + 1 for first, last in zip(minimum, maximum))
    wcs.wcs.cdelt *= pixel_size
    wcs.wcs.crpix -= minimum
    return wcs, (ny, nx), projected / pixel_size - minimum, pixel_size, kernel_radius


def fiber_footprints(positions, shape, pixel_size, kernel_radius):
    ny, nx = shape
    radius = kernel_radius / pixel_size
    for x, y in positions:
        x0, x1 = max(0, int(np.ceil(x - radius))), min(nx, int(np.floor(x + radius)) + 1)
        y0, y1 = max(0, int(np.ceil(y - radius))), min(ny, int(np.floor(y + radius)) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        distance_sq = ((xx - x)**2 + (yy - y)**2) * pixel_size**2
        within = distance_sq <= kernel_radius**2
        yield (yy[within] * nx + xx[within],
               np.exp(-0.5 * distance_sq[within] / KERNEL_SIGMA**2))


def resample_frame(frame, wave, unit):
    source_wave = frame.wave * frame.shift
    inside = (wave >= source_wave[0]) & (wave <= source_wave[-1])
    right = np.clip(np.searchsorted(source_wave, wave, side='right'), 1, source_wave.size - 1)
    left = right - 1
    fraction = np.where(inside, (wave - source_wave[left]) / (source_wave[right] - source_wave[left]), 0.0)
    begin, end = int(left.min()), int(right.max()) + 1
    with fits.open(frame.path) as hdus:
        flux, ivar, mask, lsf, sky = (
            np.asarray(hdus[name].section[:, begin:end][frame.rows])
            for name in SPECTRAL_IMAGES
        )
    factor = frame.flux_unit.to(unit)
    valid = (mask == 0) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    variance = np.divide(factor**2, ivar, out=np.zeros_like(ivar, dtype=float), where=valid)
    left, right = left - begin, right - begin
    good = inside & ((fraction == 1) | valid[:, left]) & ((fraction == 0) | valid[:, right])

    def interpolate(values, *, independent=False):
        exponent = 2 if independent else 1
        a = (1.0 - fraction)**exponent
        b = fraction**exponent
        return a * np.where(a > 0, values[:, left], 0) + b * np.where(b > 0, values[:, right], 0)

    width_sq = np.where(lsf > 0, (np.asarray(lsf, dtype=float) * frame.shift)**2, np.nan)
    return (good, interpolate(flux) * factor, interpolate(variance, independent=True),
            interpolate(width_sq), interpolate(sky) * factor)


def reconstruct_block(frames, footprints, wave, shape, pixel_size):
    n_pixels = int(np.prod(shape))
    dimensions = (n_pixels, len(wave))
    flux_sum = np.zeros(dimensions)
    variance_sum = np.zeros(dimensions)
    weights = np.zeros(dimensions)
    lsf_sum = np.zeros(dimensions)
    lsf_weights = np.zeros(dimensions)
    sky_sum = np.zeros(dimensions)
    sky_weights = np.zeros(dimensions)
    unit = frames[0].flux_unit

    for frame, frame_footprints in zip(frames, footprints):
        good, flux, variance, lsf, sky = resample_frame(frame, wave, unit)
        for i, (pixels, spatial_weight) in enumerate(frame_footprints):
            valid = good[i]
            weight = spatial_weight[:, None] * valid
            flux_sum[pixels] += weight * np.where(valid, flux[i], 0)
            variance_sum[pixels] += weight**2 * np.where(valid, variance[i], 0)
            weights[pixels] += weight

            lsf_valid = valid & np.isfinite(lsf[i]) & (lsf[i] > 0)
            lsf_sum[pixels] += spatial_weight[:, None] * np.where(lsf_valid, lsf[i], 0)
            lsf_weights[pixels] += spatial_weight[:, None] * lsf_valid
            sky_valid = valid & np.isfinite(sky[i])
            sky_sum[pixels] += spatial_weight[:, None] * np.where(sky_valid, sky[i], 0)
            sky_weights[pixels] += spatial_weight[:, None] * sky_valid

    covered = (weights > 0) & (variance_sum > 0)
    area = pixel_size**2 / (np.pi * FIBER_RADIUS**2)
    flux = np.divide(area * flux_sum, weights, out=np.full(dimensions, np.nan), where=covered)
    ivar = np.divide(weights**2, variance_sum * area**2, out=np.zeros(dimensions), where=covered)
    lsf = np.sqrt(np.divide(lsf_sum, lsf_weights, out=np.zeros(dimensions), where=lsf_weights > 0))
    sky = np.divide(area * sky_sum, sky_weights, out=np.full(dimensions, np.nan), where=sky_weights > 0)
    return tuple(value.T.reshape((len(wave), *shape))
                 for value in (flux, ivar, ~covered, lsf, sky))


def generate_cube(inputs, output, pixel_size=None, workers=1):
    output_path = output.resolve()
    if any(output_path == path.resolve() for path in inputs):
        raise ValueError('Cube output must be separate from the input lvmSFrames')
    frames = [read_frame(path) for path in inputs]
    first = frames[0]
    for frame in frames[1:]:
        if frame.wave_type != first.wave_type or not frame.flux_unit.is_equivalent(first.flux_unit):
            raise ValueError(f'{frame.path}: inconsistent wavelength convention or flux units')
    wcs, shape, xy, pixel_size, kernel_radius = make_spatial_grid(frames, pixel_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    n_bytes = shape[0] * shape[1] * len(first.wave) * (4 * 4 + 1)
    if n_bytes > disk_usage(output.parent).free:
        raise ValueError(f'The {shape[1]} × {shape[0]} grid requires at least '
                         f'{n_bytes / 2**30:.1f} GiB of scratch space. Specify --spaxel-size.')
    bounds = np.cumsum([len(frame.rows) for frame in frames])[:-1]
    footprints = [list(fiber_footprints(coords, shape, pixel_size, kernel_radius))
                  for coords in np.split(xy, bounds)]
    wave = first.wave[0] + np.arange(len(first.wave)) * (first.wave[1] - first.wave[0])
    bytes_per_plane = shape[0] * shape[1] * 7 * np.dtype(float).itemsize
    block_size = min(MAX_BLOCK_WAVE, max(1, BLOCK_ACCUMULATOR_BYTES // bytes_per_plane))
    blocks = [slice(start, min(start + block_size, len(wave)))
              for start in range(0, len(wave), block_size)]

    def block(index):
        return reconstruct_block(frames, footprints, wave[blocks[index]], shape, pixel_size)

    print(f'# Reconstructing {len(xy)} fibers onto {shape[1]} × {shape[0]} spaxels '
          f'at {pixel_size:g} arcsec with a {kernel_radius:g} arcsec cutoff '
          f'and {workers} worker(s)')
    with TemporaryDirectory(prefix='.lvmdap-cubegen-', dir=output.parent) as scratch:
        cubes = [np.memmap(Path(scratch) / name, mode='w+', shape=(len(wave), *shape),
                           dtype=np.uint8 if name == 'MASK' else np.float32)
                 for name in SPECTRAL_IMAGES]
        has_data = np.zeros(shape, dtype=bool)
        for section, result in zip(blocks, fiber_results(block, len(blocks), workers, 'cube_reconstruction')):
            for cube, plane in zip(cubes, result):
                cube[section] = plane
            has_data |= np.any(~result[2], axis=0)

        primary = first.header.copy()
        for key in ('WAVE HELIORV_SCI', 'HELIORV_SCI', 'HVCOR'):
            primary.remove(key, ignore_missing=True, remove_all=True)
        if len(frames) > 1:
            for key in ('EXPOSURE', 'EXPNUM', 'TILE_ID', 'MJD', 'DATE-OBS', 'EXPTIME', 'POSCIPA'):
                primary.remove(key, ignore_missing=True, remove_all=True)
        primary['HVCOR'] = 0.0
        primary['SPECSYS'] = 'HELIOCEN'
        primary['POSCIRA'], primary['POSCIDE'] = wcs.wcs.crval
        primary['LVMCUBE'] = True
        primary['PIXSCALE'] = (pixel_size, 'arcsec per spatial pixel')
        primary['KERSIGMA'] = (KERNEL_SIGMA, 'Gaussian kernel sigma in arcsec')
        primary['KERRAD'] = (kernel_radius, 'kernel cutoff radius in arcsec')
        for frame in frames:
            primary.add_history(f'Input {frame.path.name}; wavelength factor {frame.shift:.12g}')

        header = wcs.to_header()
        header['WCSAXES'] = 3
        header['CRPIX3'], header['CRVAL3'] = 1.0, float(wave[0])
        header['CDELT3'] = float(wave[1] - wave[0])
        header['CTYPE3'], header['CUNIT3'] = first.wave_type, 'Angstrom'
        header['SPECSYS'] = 'HELIOCEN'
        units = (first.flux_unit, first.flux_unit**-2, None, u.AA, first.flux_unit)
        hdus = [fits.PrimaryHDU(header=primary)]
        for name, cube, unit in zip(SPECTRAL_IMAGES, cubes, units):
            image = fits.ImageHDU(cube, header=header, name=name)
            if unit is not None:
                image.header['BUNIT'] = unit.to_string('fits')
            hdus.append(image)
        wave_hdu = fits.ImageHDU(wave, name='WAVE')
        wave_hdu.header['BUNIT'] = 'Angstrom'
        hdus.insert(4, wave_hdu)

        yy, xx = np.indices(shape)
        ra, dec = wcs.all_pix2world(xx, yy, 0)
        slit = Table(dict(
            fiberid=np.arange(1, xx.size + 1, dtype=np.int64),
            xpix=xx.ravel(), ypix=yy.ravel(), ra=ra.ravel(), dec=dec.ravel(),
            targettype=np.full(xx.size, 'science'), telescope=np.full(xx.size, 'Sci'),
            fibstatus=(~has_data).ravel().astype(np.uint8),
        ))
        hdus.append(fits.BinTableHDU(slit, name='SLITMAP'))
        staged = Path(scratch) / f'staged-{output.name}'
        fits.HDUList(hdus).writeto(staged)
        os.replace(staged, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lvm_sframes', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--spaxel-size', type=float, help='spatial pixel size in arcsec')
    parser.add_argument('--fiber-workers', type=int, default=1)
    args = parser.parse_args(argv)
    try:
        generate_cube(args.lvm_sframes, args.output, args.spaxel_size, worker_count(args.fiber_workers))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
