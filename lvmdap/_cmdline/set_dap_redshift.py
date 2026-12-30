#!/usr/bin/env python3

"""Derive redshift settings for an LVM exposure.

Set-z reads the pointing and Gaia velocity information and writes the derived priors
into an exposure YAML file.
"""

import sys, os
os.environ["OMP_NUM_THREADS"] = "1" # export OMP_NUM_THREADS=1
os.environ["OPENBLAS_NUM_THREADS"] = "1" # export OPENBLAS_NUM_THREADS=1
os.environ["MKL_NUM_THREADS"] = "1" # export MKL_NUM_THREADS=1
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" # export VECLIB_MAXIMUM_THREADS=1
os.environ["NUMEXPR_NUM_THREADS"] = "1" # export NUMEXPR_NUM_THREADS=1

import argparse
import time
import numpy as np
import yaml
from pprint import pprint

from astropy.io import fits

# lvmdap dependencies
from lvmdap.dap_tools import read_PT

try:
  from lvmdap.gaia_velocity_lookup import CLOUD_FOOTPRINTS, cloud_map_region, load_velocity_map
except ImportError:
  from gaia_velocity_lookup import CLOUD_FOOTPRINTS, cloud_map_region, load_velocity_map

try:
  from lvmdap.yaml_edit import edit_yaml
except ImportError:
  from yaml_edit import edit_yaml


CWD = os.path.abspath(".")

# Speed of light in km/s, matching the value used elsewhere in the DAP.
__c__ = 299792.00

# Header card holding the heliocentric velocity correction of the science
# telescope, written by the LVM DRP.
HVCOR_KEY = "HIERARCH WAVE HELIORV_SCI"


def cloud_stellar_sigma(config, source):
  """Return the YAML entries of the sigma* search for a Magellanic Cloud pointing.

  Owner 2026-12-30: ``stellar_sigma_cloud`` ([start, step, min, max], km/s) of the general YAML
  becomes ``stellar_sigma`` in the LMC, SMC and Bridge, and the ``grid_self`` half width covers
  its range. Explicit ``stellar_sigma`` and ``stellar_grid_self_sigma_range`` are kept.

  Parameters
  ----------
  config : dict
    General configuration.
  source : str or None
    Source of the gas prior (``gas_prior_source``).

  Returns
  -------
  dict
    Entries to override; empty outside the Clouds or without ``stellar_sigma_cloud``.

  Raises
  ------
  ValueError
    Reported for ``stellar_sigma_cloud needs start, step, min, max with 0 <= min <= start <= max``.
  """
  values = config.get('stellar_sigma_cloud') if isinstance(config, dict) else None
  if source not in ('LMC', 'SMC', 'MagBridge') or values is None or config.get('stellar_sigma') is not None:
    return {}
  try:
    values = [float(value) for value in values]
    valid = (len(values) == 4 and np.isfinite(values).all() and values[1] >= 0
             and 0 <= values[2] <= values[0] <= values[3])
  except (TypeError, ValueError):
    valid = False
  if not valid:
    raise ValueError('stellar_sigma_cloud needs start, step, min, max with 0 <= min <= start <= max')
  entries = {'stellar_sigma': values}
  if config.get('stellar_grid_self_sigma_range') is None:
    entries['stellar_grid_self_sigma_range'] = values[3]
  return entries


def gas_region_prior(rules, ra, dec, gaia_velocity, gaia_sigma, correction):
  """Return the observed gas center, half-width, and its source.

  The redshift configuration command converts the selected regional or Gaia prior to the
  observed frame.

  Parameters
  ----------
  rules : sequence
      Region definitions for assigning gas velocity priors.
  ra : float or array-like
      Right ascension in degrees.
  dec : float or array-like
      Declination in degrees.
  gaia_velocity : float
      Radial velocity from the Gaia map in km/s.
  gaia_sigma : float
      Local velocity scatter from the Gaia map in km/s.
  correction : float
      Additive velocity correction in km/s to obtain the observed-frame prior.

  Returns
  -------
  tuple
      Observed velocity center and half-width in km/s with prior provenance or foreground
      limits.

  Raises
  ------
  ValueError
      Reported for ``f"Invalid gas prior in region {region['name']}"``, ``The raw Gaia
      dispersion is required outside configured gas regions``, ``Invalid default gas
      window settings``.
  """
  for region in rules['regions']:
    region_ra, region_dec = np.deg2rad([region['ra_deg'], region['dec_deg']])
    ra_rad, dec_rad = np.deg2rad([ra, dec])
    hav = (np.sin((dec_rad-region_dec)/2)**2 +
           np.cos(dec_rad)*np.cos(region_dec)*np.sin((ra_rad-region_ra)/2)**2)
    distance = np.rad2deg(2*np.arcsin(np.sqrt(np.clip(hav, 0, 1))))
    if distance <= float(region['radius_deg']):
      center = float(region['center_kms']) + correction
      halfwidth = float(region['half_range_kms'])
      if not np.isfinite(center) or not np.isfinite(halfwidth) or halfwidth <= 0:
        raise ValueError(f"Invalid gas prior in region {region['name']}")
      return center, halfwidth, str(region['name'])

  default = rules['default']
  if not np.isfinite(gaia_sigma) or gaia_sigma < 0:
    raise ValueError('The raw Gaia dispersion is required outside configured gas regions')
  factor = float(default['half_range_nsigma'])
  lo = float(default['half_range_min_kms'])
  hi = float(default['half_range_max_kms'])
  mixed = float(default['sigma_gaia_mixed_kms'])
  if not np.all(np.isfinite([factor, lo, hi, mixed])) or not (factor > 0 and 0 < lo <= hi and mixed > 0):
    raise ValueError('Invalid default gas window settings')
  source = 'gaia-mixed' if gaia_sigma > mixed else 'gaia'
  return gaia_velocity + correction, float(np.clip(factor*gaia_sigma, lo, hi)), source


def cloud_map_windows(gaia_velocity, gaia_sigma, correction):
  """Return the Cloud centre and half-width, plus the observed MW limits.

  For a Cloud exposure the configuration writer records distinct search ranges for Cloud and
  foreground emission.

  Parameters
  ----------
  gaia_velocity : float
      Radial velocity from the Gaia map in km/s.
  gaia_sigma : float
      Local velocity scatter from the Gaia map in km/s.
  correction : float
      Additive velocity correction in km/s to obtain the observed-frame prior.

  Returns
  -------
  tuple
      Observed velocity center and half-width in km/s with prior provenance or foreground
      limits.

  Raises
  ------
  ValueError
      Reported for ``A finite Gaia velocity and nonnegative dispersion are required for
      Cloud windows``.
  """
  if not np.all(np.isfinite([gaia_velocity, gaia_sigma, correction])) or gaia_sigma < 0:
    raise ValueError('A finite Gaia velocity and nonnegative dispersion are required for Cloud windows')
  return (gaia_velocity + correction, float(np.clip(2*gaia_sigma, 40, 100)),
          -60.0 + correction, 80.0 + correction)


def _no_traceback(type, value, traceback):
  """The command-line exception hook prints the exception message without expanding the Python
  stack.

  Parameters
  ----------
  type : type
      Exception class supplied by the interpreter.
  value : BaseException
      Exception instance whose message is printed.
  traceback : types.TracebackType
      Interpreter traceback omitted from the concise diagnostic.

  Notes
  -----
  May print progress, diagnostics, or the result to the terminal.
  """
  print(value)


####################################################
# MAIN script. Set the redshift prior of a DAP
# config YAML from the Gaia all-sky velocity map
####################################################

def _main(cmd_args=sys.argv[1:]):

  """The configuration command selects a gas prior from the pointing and updates the exposure
  YAML.

  Parameters
  ----------
  cmd_args : sequence of str or None
      Command-line tokens to parse, in argument order. Defaults to ``sys.argv[1:]``.

  Returns
  -------
  int
      Zero on normal command completion.

  Raises
  ------
  SystemExit
      Reported for ``f"No good fibres in the PT table of '{lvm_file}'. Pass --ra/--dec
      explicitly."``.

  Notes
  -----
  May print progress, diagnostics, or the result to the terminal.
  """
  parser = argparse.ArgumentParser(
    description="lvm-dap-set-z LVM_FILE GAIA_RV_MAP.fits CONFIG_IN.YAML CONFIG_OUT.YAML"
  )

  parser.add_argument(
    "lvm_file", metavar="lvm_file",
    help="input LVM spectrum, used for the pointing and the heliocentric correction"
  )

  parser.add_argument(
    "gaia_rv_file",
    help="Gaia velocity map (FITS or ECSV) built by gaia_velocity_map.py"
  )

  parser.add_argument(
    "config_yaml",
    help="config_yaml with the fitting parameters (input)"
  )

  parser.add_argument(
    "output_yaml",
    help="config_yaml with the updated redshift prior (output)"
  )

  parser.add_argument(
    "-d", "--debug",
    help="debugging mode. Defaults to false.",
    action="store_true"
  )

  parser.add_argument(
    "--ra", type=np.float64, default=None,
    help="RA in degrees, overriding the mean of the good fibres"
  )
  parser.add_argument(
    "--dec", type=np.float64, default=None,
    help="DEC in degrees, overriding the mean of the good fibres"
  )
  parser.add_argument(
    "--hvcor", type=np.float64, default=None,
    help=f"heliocentric velocity correction in km/s, overriding "
         f"'{HVCOR_KEY}'. Pass 0 to disable the correction."
  )
  parser.add_argument(
    "--hvcor-sign", type=np.float64, default=-1.0, choices=[+1.0, -1.0],
    help="sign applied to HVCOR when converting Gaia heliocentric "
         "velocity to the observed spectral frame. Use -1 for standard "
         "LVM SFrames without heliocentric wavelength correction. "
         "Defaults to -1."
  )
  parser.add_argument(
    "--ny-range", type=np.int64, nargs=2, default=None,
    help="fibre range passed to read_PT, as in gen_output_model"
  )

  parser.add_argument(
    "--nsigma", type=np.float64, default=3.0,
    help="half-width of the search range, in units of the velocity "
         "dispersion of the cell. Defaults to 3."
  )
  parser.add_argument(
    "--sigma-floor", type=np.float64, default=20.0,
    help="minimum velocity dispersion in km/s, applied when the cell value "
         "is NaN or unusably small. Defaults to 20."
  )
  parser.add_argument(
    "--sigma-max", type=np.float64, default=None,
    help="cap on the velocity dispersion in km/s, to stop contaminated "
         "cells opening an enormous search range. Defaults to no cap."
  )
  parser.add_argument(
    "--z-del", type=np.float64, default=None,
    help="step of the redshift grid. Defaults to the range divided by "
         "--n-steps."
  )
  parser.add_argument(
    "--auto-z-del", type=np.float64, default=None,
    help="step of the auto_z grid. Defaults to --z-del."
  )
  parser.add_argument(
    "--n-steps", type=np.int64, default=40,
    help="number of steps across the full range, used when --z-del is not "
         "given. Defaults to 40."
  )
  parser.add_argument(
    "--weighted", action="store_true",
    help="use avg_vel_w / std_vel_intr (inverse-variance weighted mean and "
         "error-corrected dispersion) instead of avg_vel / std_vel"
  )
  parser.add_argument(
    "--min-stars", type=np.int64, default=1,
    help="cells with fewer stars are treated as empty. Defaults to 1."
  )
  parser.add_argument(
    "--max-sep", type=np.float64, default=None,
    help="fail if the nearest populated cell is farther than this, in "
         "degrees. Defaults to no limit."
  )
  parser.add_argument(
    "--create-missing", action="store_true",
    help="create the YAML keys if they are absent, instead of failing"
  )
  parser.add_argument(
    "--dry-run", action="store_true",
    help="report the values but do not write the output YAML"
  )

  parser.add_argument("--gas-velocity-scale", type=float, default=None)
  parser.add_argument("--gas-half-range-kms", type=float, default=None)
  parser.add_argument("--gas-regions", metavar="FILE",
                      help="YAML rules for observed-frame gas discovery windows")
  args = parser.parse_args(cmd_args)
  if args.gas_regions is not None and (args.gas_velocity_scale is not None
                                      or args.gas_half_range_kms is not None):
    parser.error("--gas-regions is mutually exclusive with the explicit gas scale and half-range")
  if args.gas_velocity_scale is not None and (
      not np.isfinite(args.gas_velocity_scale) or args.gas_velocity_scale <= 0
      or args.gas_half_range_kms is None or
      not np.isfinite(args.gas_half_range_kms) or args.gas_half_range_kms <= 0
  ):
    parser.error("a gas scale and half-range must be finite and positive")
  print(cmd_args)
  print(args)
  if not args.debug:
    sys.excepthook = _no_traceback
  else:
    pprint("COMMAND LINE ARGUMENTS")
    pprint(f"{args}\n")

  lvm_file = args.lvm_file

  print("##############################################")
  print("# Reading input files...")

  ##################################################################
  # Heliocentric velocity correction
  ##################################################################
  header_hvcor = None
  if args.hvcor is None or os.path.isfile(lvm_file):
    header_hvcor = fits.getheader(lvm_file).get(HVCOR_KEY)
  if args.hvcor is not None:
    HVCOR = float(args.hvcor)
    print(f"# Heliocentric velocity correction (command line): {HVCOR:.2f} km/s")
  else:
    if header_hvcor is None:
      raise SystemExit(
        f"'{HVCOR_KEY}' not found in the primary header of '{lvm_file}'.\n"
        f"  Pass --hvcor VALUE, or --hvcor 0 to skip the correction."
      )
    HVCOR = float(header_hvcor)
    print(f"Heliocentric velocity correction: {HVCOR:.2f} km/s")
  hvcor_zero = header_hvcor is not None and float(header_hvcor) == 0
  if hvcor_zero:
    print(f"# WARNING: {HVCOR_KEY} is zero in the input header; recording hvcor_zero.")

  ##################################################################
  # Pointing: mean of the good fibres in the PT table
  ##################################################################
  if (args.ra is not None) and (args.dec is not None):
    ra_sci, dec_sci = float(args.ra), float(args.dec)
    print("# RA/DEC given on the command line")
  else:
    ny_range = tuple(args.ny_range) if args.ny_range is not None else None
    pt_table = read_PT(lvm_file, 'none', ny_range=ny_range)
    mask_good = pt_table['mask'] == True
    n_good = int(np.sum(mask_good))
    print(len(pt_table), "spectra in the PT table")
    print(n_good, "good spectra in the PT table")
    if n_good == 0:
      raise SystemExit(
        f"No good fibres in the PT table of '{lvm_file}'. "
        f"Pass --ra/--dec explicitly."
      )
    ra_sci = np.mean(pt_table['ra'][mask_good])
    dec_sci = np.mean(pt_table['dec'][mask_good])

  print(f"Mean RA: {ra_sci:.6f}, Mean DEC: {dec_sci:.6f}")
  print("# Done...")
  print("##############################################")

  ##################################################################
  # Look up the Gaia velocity map
  ##################################################################
  value_col = "avg_vel_w" if args.weighted else "avg_vel"
  sigma_col = "std_vel_intr" if args.weighted else "std_vel"
  vel = load_velocity_map(args.gaia_rv_file, min_stars=int(args.min_stars),
                          value_col=value_col, sigma_col=sigma_col)
  print(f"# Map: {args.gaia_rv_file}  nside={vel.nside}  "
        f"{vel.n_valid}/{vel.npix} valid cells")

  cell = vel(ra_sci, dec_sci, max_sep_deg=args.max_sep, full=True)
  a_vel_pos = (float(cell[value_col]), float(cell[sigma_col]))
  n_stars = int(cell["n_stars"])
  sep = float(cell["sep_deg"])
  print(f"Mean Gaia RV at position (RA: {ra_sci:.6f}, DEC: {dec_sci:.6f}): "
        f"{a_vel_pos} km/s")

  if not np.isfinite(a_vel_pos[0]):
    raise SystemExit(
      f"No velocity available at RA={ra_sci:.6f}, DEC={dec_sci:+.6f} "
      f"(nearest valid cell is {sep:.3f} deg away, beyond --max-sep). "
      f"Relax --max-sep or lower --min-stars."
    )

  # The dispersion is the spread of stellar velocities inside the cell, not
  # the error on the mean: it is the spread that says how far the true
  # line-of-sight velocity may sit from the average.
  v_std = a_vel_pos[1]
  note = ""
  if not np.isfinite(v_std):
    v_std = float(args.sigma_floor)
    note = f" (was NaN, n_stars={n_stars}; floored)"
  elif v_std < args.sigma_floor:
    v_std = float(args.sigma_floor)
    note = " (raised to --sigma-floor)"
  if (args.sigma_max is not None) and (v_std > args.sigma_max):
    v_std = float(args.sigma_max)
    note = " (capped at --sigma-max)"
  if note:
    print(f"# Dispersion {a_vel_pos[1]:.3f} -> using {v_std:.3f} km/s{note}")

  print(f"# Cell hpx={cell['hpx']}  n_stars={n_stars}  sep={sep:.4f} deg")
  print("##############################################")


  ##################################################################
  # Velocity -> redshift
  ##################################################################
  v_tot = a_vel_pos[0] + args.hvcor_sign * HVCOR
  z_guess = v_tot / __c__
  d_z_guess = v_std / __c__
  print(f"Redshift guess: {z_guess:.6f}, Redshift uncertainty: {d_z_guess:.6f}")

  dz = args.nsigma * d_z_guess
  z_min = z_guess - dz
  z_max = z_guess + dz

  z_del = float(args.z_del) if args.z_del is not None else (2 * dz) / args.n_steps
  auto_z_del = float(args.auto_z_del) if args.auto_z_del is not None else z_del

  sgn = "+" if args.hvcor_sign > 0 else "-"
  print("##############################################")
  print("# Redshift prior")
  print(f"#   v_gaia {sgn} HVCOR = {a_vel_pos[0]:+9.3f} {sgn} "
        f"{abs(HVCOR):.3f} = {v_tot:+9.3f} km/s")
  print(f"#   z              = {z_guess:+.7f}")
  print(f"#   sigma          = {v_std:9.3f} km/s  ->  d_z = {d_z_guess:.7f}")
  print(f"#   {args.nsigma:g} sigma range  = [{z_min:+.7f}, {z_max:+.7f}]"
        f"  = [{v_tot - args.nsigma * v_std:+.1f}, "
        f"{v_tot + args.nsigma * v_std:+.1f}] km/s")
  print(f"#   step           = {z_del:.7f} ({z_del * __c__:.2f} km/s), "
        f"auto step = {auto_z_del:.7f}")
  print("##############################################")

  ##################################################################
  # Patch the YAML
  ##################################################################
  # redshift is the 4-element list [input, delta, min, max].
  overrides = {
    "redshift[0]": float(z_guess),
    "redshift[1]": float(z_del),
    "redshift[2]": float(z_min),
    "redshift[3]": float(z_max),
    "auto-redshift": True,
    "auto_z_min": float(z_min),
    "auto_z_max": float(z_max),
    "auto_z_del": float(auto_z_del),
  }

  cloud = cloud_map_region(ra_sci, dec_sci) if "prior_source" in cell else None
  if "prior_source" in cell:
    overrides["gaia_prior_source"] = int(cell["prior_source"])
    print(f"# Gaia cell prior source: {overrides['gaia_prior_source']}")

  if cloud is not None:
    gas_v, gas_half, mw_min, mw_max = cloud_map_windows(
        a_vel_pos[0], v_std, args.hvcor_sign * HVCOR)
    overrides.update({
        "gas_prior_source": cloud,
        "gas_prior_sigma_gaia_kms": a_vel_pos[1] if np.isfinite(a_vel_pos[1]) else None,
        "gas_prior_secondary_min_kms": mw_min,
        "gas_prior_secondary_max_kms": mw_max,
    })
    print(f"# Gas priors: {cloud} {gas_v:+.2f} ± {gas_half:.2f} km/s; "
          f"MW [{mw_min:+.2f}, {mw_max:+.2f}] km/s")
  elif args.gas_regions is not None:
    with open(args.gas_regions) as stream:
      rules = yaml.safe_load(stream)
    gas_v, gas_half, source = gas_region_prior(
        rules, ra_sci, dec_sci, *a_vel_pos, args.hvcor_sign * HVCOR)
    region_center = source not in ('gaia', 'gaia-mixed')
    overrides.update({
        "gas_prior_source": source,
        "gas_prior_sigma_gaia_kms": a_vel_pos[1] if np.isfinite(a_vel_pos[1]) else None,
    })
    if region_center:
      # Translate the stellar interval without changing its width or step.
      shift = gas_v / __c__ - z_guess
      overrides.update({"redshift[0]": float(gas_v / __c__),
                        "redshift[2]": float(z_min + shift),
                        "redshift[3]": float(z_max + shift)})
    print(f"# Gas prior: {source}, {gas_v:+.2f} ± {gas_half:.2f} km/s "
          f"(raw Gaia sigma {a_vel_pos[1]:.2f} km/s)")
  elif args.gas_velocity_scale is not None:
    gas_v = args.gas_velocity_scale * a_vel_pos[0] + args.hvcor_sign * HVCOR
    gas_half = args.gas_half_range_kms
  if cloud is not None or args.gas_regions is not None or args.gas_velocity_scale is not None:
    overrides.update({
        "gas_prior_redshift": float(gas_v / __c__),
        "gas_map_velocity_half_range_kms": float(gas_half),
        "auto_z_min": float((gas_v - gas_half) / __c__),
        "auto_z_max": float((gas_v + gas_half) / __c__),
    })

  with open(args.config_yaml, "r") as f:
    before = yaml.safe_load(f)
  cloud_sigma = cloud_stellar_sigma(before, overrides.get("gas_prior_source"))
  overrides.update(cloud_sigma)
  if hvcor_zero or isinstance(before, dict) and "hvcor_zero" in before:
    overrides["hvcor_zero"] = bool(hvcor_zero)

  print("##############################################")
  print("# YAML entries")
  for k, v_new in overrides.items():
    key = k.split("[")[0]
    old = before.get(key, "<absent>") if isinstance(before, dict) else "<absent>"
    if "[" in k and isinstance(old, list):
      idx = int(k.split("[")[1].rstrip("]"))
      old = old[idx] if idx < len(old) else "<absent>"
    print(f"#   {k:16s} {str(old):>14s}  ->  {v_new}")

  if args.dry_run:
    print("# --dry-run: nothing written")
    print("##############################################")
    return 0

  config = edit_yaml(args.config_yaml, None, overrides,
                     create_missing=args.create_missing or args.gas_regions is not None or hvcor_zero
                     or "gaia_prior_source" in overrides or bool(cloud_sigma))
  if "random_seed" not in config:
    try:
      with open(args.output_yaml, "r", encoding="utf-8") as stream:
        previous = yaml.safe_load(stream)
    except FileNotFoundError:
      previous = None
    if isinstance(previous, dict) and "random_seed" in previous:
      config["random_seed"] = previous["random_seed"]
    else:
      config["random_seed"] = int(time.strftime("%y%m%d%H%M"))
  with open(args.output_yaml, "w", encoding="utf-8") as stream:
    yaml.safe_dump(config, stream, sort_keys=False, default_flow_style=False, allow_unicode=True)
  print(f"#   random_seed              {config['random_seed']}")
  print(f"# Written: {args.output_yaml}")
  print("##############################################")

  print("#############################")
  print('# ALL DONE !!! ')
  print("#############################")
  return 0


if __name__ == "__main__":
  sys.exit(_main())
