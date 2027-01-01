# LVM-DAP 2.1.6 reconstruction and fitting notes for the manuscript

2026-12-16. This handoff records the changes prepared against `e1dfbe2`, the
LVM-DAP 2.1.5 distribution source with nspline and SIMBAD mirror failover.
Keep the task scope, owner-selected scientific settings, and validation status
with the methods record. The owner authorizes DAP runs, installs, and release
publication separately.

LVM-DAP 2.1.6 adds the packaged binning and reconstruction commands and the
named-extension cube input format. The existing `2.1.5` tag remains at
`0dfd6d2`. New DAP and MODEL products record `DAP_VER=2.1.6` and
`PRODVER=2.1.6`.

## Hexagonal binning of lvmSFrames

`lvm-dap-bin-frame INPUT.fits OUTDIR --hex-radius R` groups the science fibers
using the hexagonal lattice. A complete aperture contains `1 + 3R(R + 1)`
fibers. The default `R=2` gives 19 fibers. Edge apertures can contain fewer.
The standalone script `cmdline_tools/make_binned_sframe.py` is also available.

- For a sample with finite flux, positive finite inverse variance, a clear
  input mask, and a good fiber status, the binner sums flux and sky, adds
  variances, and averages LSF widths. It masks an output sample if an eligible
  member was masked or invalid, or if there were no good samples.
- The packaged command records the original field centre as `BINRA` and
  `BINDEC`. The Gaia lookup uses those coordinates to reuse the original
  exposure's catalogue. The DAP model viewer can represent binned apertures
  at their measured spacing.

## Reconstructing spatial cubes

`lvm-dap-3dcube-gen INPUT1.fits [INPUT2.fits ...] --output CUBE.fits --fiber-workers N`
accepts one lvmSFrame or a set of exposures. It constructs a common tangent
plane from the science-fiber sky coordinates. The wavelength array is rebuilt
from the linear FITS header, allowing for rounding in the stored `WAVE`
array. Spectra are resampled onto the first exposure's grid in the common
heliocentric frame, using the velocity correction conventions of 3DCubeGen.

- The outer spatial operation is on input fibers. Each fiber contributes to
  spaxels within a truncated Gaussian of standard deviation 18.5 arcsec.
  The cutoff is `1.2 × max(original fiber diameter, minimum centre spacing)`.
  The original fiber diameter is 35.3 arcsec. The minimum spacing is measured
  across distinct projected centers in the complete set of exposures. Exact
  duplicates are ignored for the spacing calculation and still contribute
  samples to the cube.
- The default spaxel size is the smaller of half that spacing and the nominal
  input aperture radius. For a binned input with `BINNED=N`, the nominal
  radius is the original fiber radius times `sqrt(N)`. The smallest nominal
  radius is used when input frames differ. `--spaxel-size` overrides this
  value and reports the calculated default.
- `MASK` and positive finite `IVAR` determine eligibility along with valid
  flux. Signed flux is retained. The spatial estimator is a normalized
  Gaussian-weighted mean. Spectral interpolation uses squared coefficients
  to propagate the variance of independent input samples. For spatial weights
  `w` and input variances `V`, the variance of the weighted mean is
  `sum(w²V) / sum(w)²` before conversion to flux per spaxel. LSF uses the
  weighted second moment of the available widths. Workers process disjoint
  wavelength blocks with the same fiber order within each block.
- The inherited flux-area conversion uses `spaxel area / original fiber
  area`. This exactly describes the current implementation for unbinned
  input. Binned input fluxes are sums over their contributing fibers. The
  generator currently uses the same original-fiber area conversion for those
  summed fluxes. A surface-brightness comparison between binned and unbinned
  reconstructions therefore needs to account for the input aperture area.
  Per-voxel inverse variance records marginal errors. The reconstruction also
  introduces covariance between neighboring samples.
- Core HDUs are `PRIMARY`, `FLUX`, `IVAR`, `MASK`, `WAVE`, `LSF`, `SKY`, and
  `SLITMAP`. The spectral images have NumPy order `(wavelength, y, x)`.
  `WAVE` is one-dimensional and `SLITMAP` carries one sky position and pair
  of pixel coordinates per spaxel. The generator replaces an existing cube
  after successfully writing the new product.

## Shared analysis

- Generic RSS input uses `lvm-dap-conf --in_rss`. The existing fix in
  `0dfd6d2` reads `ERR` or `ERROR` and propagates the supplied `MASK` and
  per-spectrum `LSF`. That is especially important for the PM and PEK fits.
- Cube input uses `lvm-dap-conf --in-cube`. The reader accepts the original
  3DCubeGen layout and the new named-extension LVM cube. The latter uses the
  stored `IVAR`, `MASK`, `LSF`, and `SLITMAP` directly. Keep
  `cube_input_scale` and `cube_lsf_sigma` unset to use the generated cube's
  flux units and instrumental LSF. Parameter products use the celestial WCS,
  while `SPAXEL_INDEX` maps MODEL rows back onto the cube.
- The shared fitting path covers the integrated spectrum and per-spectrum
  stellar and gas analysis with NP, PM, PEK, and BEST. Cubes use the integrated
  two-component fit and the sequential Step 3 path when enabled. The compact
  and full cube products retain `FORCED_SEC`. The full profile also retains
  `REFINE_QA`. `--fiber-workers` controls the existing worker pool, including
  forced secondary fitting. Joint refinement remains serial, as in RSS.
- The distribution retains the production nspline settings and SIMBAD mirror
  failover. The approved Magellanic Gaia fallback skips star cleaning if
  catalogue acquisition fails. The Local Volume cleaner masks a fitted MW
  line's `±3σ` wavelength window in affected fibers if its BEST flux error is
  unusable, and continues. The separate Local Volume refit still requires an
  lvmSFrame and an identifiable MW component.

## Evidence and limits

- For the binned `00052296` frame, read-only geometry checks gave a minimum
  projected spacing of 94.86 arcsec, a default spaxel size of 47.43 arcsec,
  and a cutoff of 113.83 arcsec. The binned and original `WAVE` arrays both
  agreed with the 0.5 Angstrom header grid within float32 storage precision.
- The owner previously ran the generic RSS fix on the Maren SMC spectra.
  The integration step checked the cube changes statically. Runtime validation
  and numerical comparison across spatial samplings remain pending.
- The fitting and selection algorithms are shared with the production
  lvmSFrame path. Binning, resampling, input masks, and instrumental profiles
  change which data reach those algorithms and can change measured results.
- The local runner and scheduler of 2.1.7 use
  `_legacy/lvm-dap_SN5_general_2.1.7.yaml`. It carries the same fit settings as
  that of 2.1.6, except for the stellar kinematics method (`fourier`), and has a
  separate default output directory.
