# Example data: the Rosette nebula, exposure 6109

Small files to test LVM-DAP 2.1.6 and to run the notebooks, without the full LVM frame.

| File | Content |
|---|---|
| `lvmSFrame-bin-00006109.fits.gz` | Frame binned in hexagonal apertures of radius 3 (up to 37 fibers, 49 apertures) |
| `lvmCube-00006109.fits.gz` | Cube with spaxels of 240 arcsec |
| `gaia_cache/` | Gaia stars of the field, so that no internet connection is needed |
| `products/rosette-bin.*` | Products of `lvm-dap-conf` for the binned frame, compact profile |
| `products/rosette-cube.*` | Products of `lvm-dap-conf --in-cube` for the cube, compact profile |
| `products/m_*` | Products of the integrated spectra |

**Origin.** The frame is `lvmSFrame-00006109.fits` of the LVM Data Reduction Pipeline 1.2.0, tile 11111, MJD 60222, in the
[SDSS Data Release 20](https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/0011XX/11111/60222/lvmSFrame-00006109.fits).
If these data are used in a publication, please follow the acknowledgements of the SDSS.

**How they were created.**

```sh
python tools/make_example_rosette.py lvmSFrame-00006109.fits
```

The script uses `lvm-dap-bin-frame --hex-radius 3`, `lvm-dap-3dcube-gen --spaxel-size 240`, `lvm-dap-yaml-set-z` and
`lvm-dap-conf`, with the configuration of the survey and two changes: the small template libraries of `_rsp`
(version 57, 36 and 4 spectra; the survey used version 48 with 342 and 36) and a fixed random seed.

**These products are an example, not for science.** The apertures and spaxels are much larger than the fibers, and the template libraries are small.
