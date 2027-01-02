#!/usr/bin/env python3
"""LVM-DAP command-line entry points.

Core functions and their shared dependencies live in lvmdap.dap_core.
Importing the core performs the one-time BLAS threading initialization
before any of its NumPy/FIT3D imports.
"""

import re
import warnings
from base64 import b64encode

from lvmdap.dap_core import *  # noqa: F401,F403 - preserve original CLI namespace

import lvmdap
from lvmdap import __version__
from lvmdap import memory_diagnostics as _mem
from lvmdap.fiber_parallel import fiber_results, copy_stellar_fit
from lvmdap.random_seed import fiber_random_state
from lvmdap.cube_io import write_dap_parameter_cubes
from lvmdap.pek_tools import add_weighted_np_velocities
from lvmdap.output_precision import resolve_output_precision, write_dap_tables
from lvmdap.random_seed import resolve_random_seed, run_random_seed

from lvmdap.production_products import (
    combined_secondary_best, dap_product_hdus, model_product_hdus, resolve_output_profile,
)

def _resolve_multicomp_forced(args, secondary):
    """Use the normalized secondary switch when no override is supplied.

    The exposure driver resolves forced measurements before deciding which secondary rows to
    generate.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    secondary : bool
        Enable fitting of the secondary component.

    Returns
    -------
    bool
        Whether forced secondary measurements are enabled.
    """
    return str_to_bool(getattr(args, 'multicomp_forced', secondary))


def _stamp_pilot_header(header, configured, qa):
    """Write the effective secondary-pilot settings and QA to a header.

    The output records the configured pilot state and any available diagnostics.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    configured : bool
        Pilot fitting choice from the run configuration.
    qa : dict
        Diagnostic counters accumulated during component fitting.

    Notes
    -----
    May modify ``header`` in place.
    """
    header['PILOTFIT'] = (configured, 'Secondary pilot configured')
    header['NPILOT'] = (qa.get('count', 0), 'Number of spectra fitted with a pilot')


def _cloud_scan_windows(args):
    """Use the two observed velocity windows stamped for a Cloud pointing.

    For a Cloud exposure the scan separates the foreground interval from the primary gas
    prior.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.

    Returns
    -------
    tuple
        Cloud and MW velocity limits in km/s or None without a Cloud prior.

    Raises
    ------
    ValueError
        Reported for ``Cloud secondary bounds must be finite and increasing``.
    """
    if getattr(args, 'gas_prior_source', None) not in ('LMC', 'SMC', 'MagBridge'):
        return None
    limits = (getattr(args, 'gas_prior_secondary_min_kms', None),
              getattr(args, 'gas_prior_secondary_max_kms', None))
    if limits == (None, None):
        return None
    mw = tuple(map(float, limits))
    if not np.all(np.isfinite(mw)) or mw[0] >= mw[1]:
        raise ValueError('Cloud secondary bounds must be finite and increasing')
    center = float(args.gas_prior_redshift) * 299792.458
    width = float(args.gas_map_velocity_half_range_kms)
    return (center - width, center + width), mw


def _cap_cloud_refinement(win, capped, primary, secondary, cloud_windows, mw_component):
    """Keep the existing symmetric Step 3 search inside both stamped limits.

    The refinement stage limits each velocity search according to the assigned foreground
    identity.

    Parameters
    ----------
    win : array-like
        Symmetric half-widths in km/s by fiber and component, narrowed in place to the
        permitted intervals.
    capped : ndarray of bool
        Entries whose refinement bounds were limited.
    primary : array-like
        Component measurement arrays with radial velocities in km/s in the first row.
    secondary : array-like
        Component measurement arrays with radial velocities in km/s in the first row.
    cloud_windows : tuple
        Velocity windows in km/s for the Cloud and foreground.
    mw_component : array-like
        Foreground component assignment per fiber.

    Returns
    -------
    None
        This routine returns no value.
    """
    if cloud_windows is None:
        return
    starts = np.column_stack((primary[0], secondary[0]))
    limits = np.asarray(cloud_windows)
    room = np.minimum(starts - limits[:, 0], limits[:, 1] - starts)
    available = np.isfinite(room) & (room >= 0) & (np.asarray(mw_component)[:, None] == 2)
    capped |= np.any(available & (win > room), axis=1)
    np.minimum(win, room, out=win, where=available)


def _main(cmd_args=sys.argv[1:]):
    """Print the placeholder command output.

    This entry point has no fitting workflow.

    Parameters
    ----------
    cmd_args : sequence of str or None
        Command-line tokens to parse, in argument order. Defaults to ``sys.argv[1:]``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    print("########################################")
    print("### Do nothing")


#########################################################################
# MAIN script. Uses the entries from commands lines and the YAML file
#########################################################################
def _dap_yaml(cmd_args=sys.argv[1:]):
    """Run the YAML-configured DAP with a scoped random seed.

    The lvm-dap-conf entry point runs the YAML analysis inside the run-level random-seed
    context.

    The wrapper establishes the run's reproducibility context around the fitting workflow.

    Parameters
    ----------
    cmd_args : sequence of str or None
        Command-line tokens to parse, in argument order. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Command exit status, zero for success.
    """
    token = run_random_seed.set(None)
    try:
        with warnings.catch_warnings():
            return _run_dap_yaml(cmd_args)
    finally:
        run_random_seed.reset(token)


def _run_dap_yaml(cmd_args):
    """Fit the configured exposure and write DAP products.

    The run prepares the integrated fit, individual spectra, gas diagnostics and product
    serialization.

    Parameters
    ----------
    cmd_args : sequence of str or None
        Command-line tokens to parse, in argument order.

    Returns
    -------
    int
        Zero on normal command completion.

    Raises
    ------
    ValueError
        Reported for ``secondary requires multicomp_continuum_mask: true``,
        ``multicomp_fit_mode must be sequential or joint``, ``heii6560_max_ratio must be
        finite and nonnegative``, ``Stage 1 measurements require fit_PEK: true``, ``f'{key}
        must be positive and finite'``, ``Halpha-weighted seeds require the spatial gas
        prepass``, ``Halpha-weighted seeds require joint spatial settings``, ``f'{key} must
        be positive when spatial gas seeds are enabled'``, ``gas_map_spatial_fit_fraction
        cannot exceed 1``, ``velocity_tolerance must be positive when spatial gas seeds are
        enabled``, ``pek_flux_lower_nsigma must be finite and positive or null``,
        ``random_seed must be an integer from 0 to 4294967295``, ``f'Unexpected integrated
        MODEL shape: {m_planes.shape}'``, ``Stage 1 requires a positive finite gas-prior
        half-width``, ``Step 3 requires sequential two-component RSS fitting``, ``f"MODEL
        shape {getattr(output_model, 'shape', None)} is inconsistent with MASK shape
        {bad_pixels.shape}"``, ``Average MODEL has an unexpected spectral shape``.

    Notes
    -----
    Writes the exposure and integrated products and requested diagnostic plots.

    May print progress, diagnostics, or the result to the terminal.
    """
    if list(cmd_args) == ['--version']:
        print(f'lvm-dap {__version__} ({lvmdap.__file__})')
        return 0

    print(f'##############################################################')
    print(f'# LVM-DAP Started ...')
    print(f'##############################################################')
    PLATESCALE = 112.36748321030637
    empirical_errors = True
    #####################################################################
    # LVM DAP version and date
    #####################################################################
    dap_ver = __version__
    dap_date = '2026-12-16'
    from lvmdap._provenance import dap_git_sha

    dap_sha = dap_git_sha()

    #####################################################################
    # START: Initialize DAP configuration
    #####################################################################
    _mem.report('after_imports')
    args = parse_dap_arguments(cmd_args)
    replay_config = {key: value for key, value in vars(args).items()
                     if key not in ('lvm_file', 'label', 'config_yaml')}
    args = initialize_dap_parameters(args)
    fiber_workers = vars(args).pop('fiber_workers')
    stellar_workers = 1 if args.plot else fiber_workers
    args.output_profile = resolve_output_profile(args.output_profile, args.debug)
    output_profile = args.output_profile
    args.output_float_precision = resolve_output_precision(
        getattr(args, 'output_float_precision', 64))
    from lvmdap.residual_continuum import metadata
    args.retain_partial = str_to_bool(getattr(args, 'retain_partial', True))
    smooth_metadata = metadata(args)
    smooth_metadata['dap_git_sha'] = dap_sha
    from lvmdap.multicomp_continuum import MASK_DEFAULTS
    multicomp_enabled = str_to_bool(vars(args).pop('multicomp_continuum_mask', False))
    two_settings = {key: vars(args).pop(key, default) for key,default in (
        ('secondary',False),('strong_priority',False),
        ('multicomp_fit_mode','sequential'),('heii6560_max_ratio',.1))}
    for key in ('secondary','strong_priority'):
        two_settings[key] = str_to_bool(two_settings[key])
    secondary = two_settings['secondary']
    args.multicomp_forced = _resolve_multicomp_forced(args, secondary)
    cloud_windows = _cloud_scan_windows(args) if secondary else None
    mw_bounds = None if cloud_windows is None else cloud_windows[1]
    strong_priority = two_settings['strong_priority']
    stage1 = secondary or strong_priority
    if stage1:
        from collections import defaultdict
        from time import perf_counter
        stage_times = defaultdict(float)
        pipeline_start = perf_counter()

    if secondary and not multicomp_enabled:
        raise ValueError('secondary requires multicomp_continuum_mask: true')
    if stage1:
        if two_settings['multicomp_fit_mode'] not in ('sequential','joint'):
            raise ValueError('multicomp_fit_mode must be sequential or joint')
        two_settings['heii6560_max_ratio'] = float(two_settings['heii6560_max_ratio'])
        if not np.isfinite(two_settings['heii6560_max_ratio']) or two_settings['heii6560_max_ratio']<0:
            raise ValueError('heii6560_max_ratio must be finite and nonnegative')
        if not getattr(args,'fit_PEK',True):
            raise ValueError('Stage 1 measurements require fit_PEK: true')
        vars(args).update(two_settings)
        if strong_priority:
            args.strong_priority_blend_active = multicomp_enabled
            if not multicomp_enabled:
                print('# strong_priority: blend protection inactive without multicomp_continuum_mask: true')

    mask_settings = {}
    for key, default in MASK_DEFAULTS.items():
        value = vars(args).pop(key, default)
        if multicomp_enabled:
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite')
            mask_settings[key] = value
    if multicomp_enabled:
        args.multicomp_continuum_mask = True
        vars(args).update(mask_settings)

    spatial_seeds = (str_to_bool(args.gas_map_spatial_peak_seed)
                     and str_to_bool(args.gas_map_enabled))
    weighted_halpha = str_to_bool(args.gas_map_halpha_weighted_seed)
    if weighted_halpha and not spatial_seeds:
        raise ValueError('Halpha-weighted seeds require the spatial gas prepass')
    if spatial_seeds:
        from lvmdap.spatial_gas_seed import joint_spatial_settings
        joint = joint_spatial_settings(args)
        settings = ('gas_map_spatial_peak_sn_cut', 'gas_map_spatial_fit_fraction')
        if weighted_halpha and joint is None:
            raise ValueError('Halpha-weighted seeds require joint spatial settings')
        if joint is None:
            settings += ('gas_map_spatial_difference_kms',)
        for key in settings:
            value = getattr(args, key)
            if value is None or not np.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f'{key} must be positive when spatial gas seeds are enabled')
        fraction = float(args.gas_map_spatial_fit_fraction)
        if fraction > 1:
            raise ValueError('gas_map_spatial_fit_fraction cannot exceed 1')
        original_width = float(getattr(args, 'velocity_tolerance', 30.0))
        if not np.isfinite(original_width) or original_width <= 0:
            raise ValueError('velocity_tolerance must be positive when spatial gas seeds are enabled')
    # Keep runtime numerical warnings visible only in verbose runs.
    if not args.verbose:
        warnings.filterwarnings('ignore', category=RuntimeWarning)
    if not (str_to_bool(args.verbose) or str_to_bool(args.full_verbose)):
        warnings.filterwarnings(
            'ignore', message=r"^'where' used without 'out'",
            category=UserWarning, module=r'^lvmdap\.',
        )
    flux_lower_nsigma = getattr(args, 'pek_flux_lower_nsigma', None)
    if flux_lower_nsigma is not None:
        from lvmdap.flux_lower_bound import DEFINITION

        flux_lower_nsigma = float(flux_lower_nsigma)
        if not np.isfinite(flux_lower_nsigma) or flux_lower_nsigma <= 0:
            raise ValueError('pek_flux_lower_nsigma must be finite and positive or null')
        args.pek_flux_lower_nsigma = flux_lower_nsigma
        args.pek_flux_sigma_definition = DEFINITION
    from lvmdap.gaia_live import SETTINGS as gaia_defaults
    gaia_options = {key: vars(args).pop(key, default) for key, default in gaia_defaults.items()}
    gaia_enabled = str_to_bool(gaia_options.pop('gaia_foreground'))
    seed = (args.random_seed if hasattr(args, 'random_seed')
            else print_time(print_seed=False, get_time_only=True))
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('random_seed must be an integer from 0 to 4294967295')
    args.random_seed = seed
    run_random_seed.set((seed, 0))
    np.random.seed(resolve_random_seed(None))
    if not gaia_enabled:
        smooth_metadata.update(gaia_foreground=gaia_enabled, **gaia_options)
    hdu_info = create_dap_info_hdu(args, extra=smooth_metadata)
    replay_config.update(random_seed=seed, gaia_foreground=gaia_enabled, **gaia_options)
    replay_yaml = yaml.safe_dump(_info_yaml_value(replay_config), sort_keys=False)
    replay_header = b64encode(replay_yaml.encode('utf-8')).decode('ascii')

    ny_range = args.ny_range
    nx_range = args.nx_range
    out_plot_format = args.out_plot_format
    fits_suffix = ".fits.gz" if args.gzip else ".fits"
    only_integrated = args.only_integrated
    sky_hack = args.sky_hack
    mask_to_val = args.mask_to_val

    auto_redshift = args.auto_redshift
    auto_z_min = args.auto_z_min
    auto_z_max = args.auto_z_max
    auto_z_del = args.auto_z_d
    dump_model = args.dump_model

    SN_CUT = args.SN_CUT
    SN_CUT_INT = args.SN_CUT_INT
    # Stellar S/N cut; equals SN_CUT unless the YAML sets SN_CUT_ST (LV refit).
    SN_CUT_ST = float(getattr(args, 'SN_CUT_ST', args.SN_CUT))
    auto_z_bg = args.auto_z_bg
    auto_z_sc = args.auto_z_sc

    kin_fixed = args.kin_fixed
    N_MC = args.N_MC
    n_loops = args.n_loops
    w_range_FE = args.w_range_FE
    smooth_size = args.smooth_size
    n_leg = args.n_leg
    flux_scaling = float(getattr(args, "flux_scaling", 1e16))
    print(f'# Flux scaling factor: {flux_scaling}')
    #####################################################################
    # END: Initialize DAP configuration
    #####################################################################
    print(f'# Input parameters initialized ...')


    #####################################################################
    # START: Reading the input data to be analyzed
    #####################################################################
    print(f'# Reading input data ...')
    (wl__w, rss_flux_org, rss_eflux_org,
     hdr_flux_org, hdr_0, LSF_rss_org,
     tab_PT_org, LSF_mean, input_mask_org, bad_pixels_org) = load_input_data(
         args,
         ny_range=ny_range,
         nx_range=nx_range,
         sky_hack=sky_hack,
         mask_to_val=mask_to_val,
         flux_scale=flux_scaling
     )
    _mem.report('after_load_input', arrays={'rss_flux_org': rss_flux_org, 'rss_eflux_org': rss_eflux_org, 'LSF_rss_org': LSF_rss_org, 'input_mask_org': input_mask_org, 'bad_pixels_org': bad_pixels_org})
    ###############################################################################
    # This is the default tab_el_strong. We dynamically select later a better list
    ###############################################################################
    configured_strong_lines = read_tab_EL(args.emission_lines_file)
    tab_el_strong = configured_strong_lines
    ######################################################################
    # We mask the non-science spectra and broken fibers ones
    ######################################################################
    rss_flux = rss_flux_org[tab_PT_org['mask']]
    rss_eflux = rss_eflux_org[tab_PT_org['mask']]
    tab_PT = tab_PT_org[tab_PT_org['mask']]
    LSF_rss = LSF_rss_org[tab_PT_org['mask']]
    input_mask = input_mask_org[tab_PT_org['mask']]
    bad_pixels = bad_pixels_org[tab_PT_org['mask']]
    hdr_flux=copy(hdr_flux_org)
    # Combine DRP and configured observed-frame wavelength exclusions once.
    # This mask is shared by integrated weighting, redshift search and RSS fits.
    general_wave_mask = load_general_wavelength_mask(
        wl__w,
        mask_file=getattr(args, 'mask_file', None),
        sky_lines_file=getattr(args, 'emission_lines_file_sky', None),
        sky_half_width=getattr(args, 'sky_mask_half_width', None),
        sky_lsf=LSF_mean,
        sky_lsf_factor=float(getattr(args, 'sky_mask_lsf_factor', 1.0)),
    )
    bad_pixels |= general_wave_mask[np.newaxis, :]
    # load_input_data repaired only DRP/invalid pixels, before the sky mask
    # existed. Rebuild fitting arrays with the COMPLETE mask. Synthetic values
    # maintain continuity; their inflated errors prevent them from carrying
    # statistical weight. Preserve bad_pixels for all subsequent measurements.
    if np.any(general_wave_mask):
        if mask_to_val:
            rss_flux, rss_eflux = repair_masked_rss_spectra(
                rss_flux, rss_eflux, bad_pixels)
        else:
            rss_flux = np.asarray(rss_flux, dtype=float).copy()
            rss_eflux = np.asarray(rss_eflux, dtype=float).copy()
            rss_flux[bad_pixels] = np.nan
            rss_eflux[bad_pixels] = np.nan
    print(f'# General wavelength mask: {np.count_nonzero(general_wave_mask)} '
          f'/ {general_wave_mask.size} wavelength samples excluded')
    hdr_flux['NAXIS2']=len(tab_PT)
    print(f'# Number of spectra to analyze : {len(tab_PT)}')
    _mem.report('after_fiber_selection', arrays={'rss_flux_org': rss_flux_org, 'rss_flux': rss_flux, 'rss_eflux_org': rss_eflux_org, 'rss_eflux': rss_eflux, 'LSF_rss_org': LSF_rss_org, 'LSF_rss': LSF_rss, 'input_mask': input_mask, 'bad_pixels': bad_pixels})
    # Boolean fiber selection made independent copies of these arrays.
    # The selected rss_flux/rss_eflux/LSF_rss/masks are retained unchanged.
    del rss_flux_org, rss_eflux_org, LSF_rss_org, input_mask_org, bad_pixels_org
    _mem.report('after_original_rss_release', arrays={'rss_flux': rss_flux, 'rss_eflux': rss_eflux, 'LSF_rss': LSF_rss})

    #####################################################################################
    # Reading the emission lines file and identify the instrumental LSF and blended lines
    #####################################################################################
    tab_el=read_tab_EL(args.emission_lines_file_long)
    lsf = []
    blended = []
    for wl_el in tab_el['wl']:
      i_wl_el = find_closest_indices(wl__w, wl_el)
      lsf_now = LSF_mean[i_wl_el[0]]
      lsf.append(lsf_now)
      i_wl_near = find_closest_indices_different(tab_el['wl'], wl_el)
      dist_abs = np.abs(wl_el-tab_el['wl'][i_wl_near[0]])
      if (dist_abs<4*args.sigma_gas):
        blended.append(1)
      else:
        blended.append(0)
    blended = np.array(blended)    
    tab_el['blended'] = blended
    lsf = np.array(lsf)
    tab_el['lsf'] = lsf


    ########################################################
    # Clusters of emission lines for future fitting
    ########################################################

    el_clusters, el_cluster_id = cluster_emission_lines(
        tab_el,
        max_cluster_span=float(getattr(args, "max_cluster_span", 300.0)),
        max_adjacent_distance=float(getattr(args, "max_adjacent_distance", 100.0)),
    )
    pm_strong_clusters = select_pm_strong_clusters(
        tab_el, tab_el_strong,
        max_cluster_span=float(getattr(args, "max_cluster_span", 300.0)),
        max_adjacent_distance=float(getattr(args, "max_adjacent_distance", 100.0)),
    )
    integrated_line_clusters = pm_strong_clusters
    integrated_lines = tab_vstack(integrated_line_clusters)
    print(f'# PM strong lines: {sum(len(c) for c in pm_strong_clusters)} '
          f'/ {len(tab_el)} long-list lines')


    #####################################################################
    # END: Reading the input data to be analyzed
    #####################################################################


    #####################################################################
    # START: Generate integrated spectra
    #####################################################################

    lsf_mean = LSF_mean if hdr_0.get('LVMCUBE', False) else np.mean(LSF_rss, axis=0)
    multicomp_masks = None
    if multicomp_enabled:
        from lvmdap.multicomp_continuum import (assert_mask_superset, catalogue_prior_mask,
                                              make_masks)
        gas_prior_z = getattr(args, 'gas_prior_redshift', None)
        stellar_prior_z = float(args.redshift[0])
        mask_lsf = np.where(np.isfinite(LSF_rss) & (LSF_rss > 0), LSF_rss, lsf_mean)
        if stage1: scan_start = perf_counter()
        scan_result = make_masks(
            wl__w, rss_flux, rss_eflux, bad_pixels, mask_lsf, configured_strong_lines['wl'],
            configured_strong_lines['wl'], stellar_prior_z, gas_prior_z, mask_settings,
            return_scan_metadata=stage1, windows=cloud_windows)
        multicomp_masks, reference_mask, multicomp_velocities = scan_result[:3]
        if stage1:
            multicomp_kinds, multicomp_scores = scan_result[3:]
            stage_times['V1_fiber_scan_and_mask'] += perf_counter()-scan_start

        count = np.sum(np.isfinite(multicomp_velocities), axis=1)
        tab_PT['ncomp_scan'] = count
        for j in range(multicomp_velocities.shape[1]):
            tab_PT[f'vcomp_scan_{j+1}'] = multicomp_velocities[:, j]
            tab_PT[f'vcomp_scan_{j+1}'].unit = 'km/s'
            tab_PT[f'vcomp_scan_{j+1}'].description = (
                'Observed frame, positive redshift c*z, same convention as BEST')
        args.multicomp_n_fibers_ge1 = int(np.count_nonzero(count >= 1))
        args.multicomp_n_fibers_ge2 = int(np.count_nonzero(count >= 2))
        print(f'# Component scan: {args.multicomp_n_fibers_ge2} of {len(count)} '
              'fibers have multiple velocity candidates')

    integrated = create_integrated_spectra(
        wl__w,
        rss_flux,
        rss_eflux,
        LSF_rss,
        auto_z_min=args.auto_z_min,
        auto_z_max=args.auto_z_max,
        SN_threshold=args.SN_CUT,
        we_range=(6500, 6600),
        cw_range=(6400, 6500),
        bad_pixels=bad_pixels,
        z_guess=args.redshift[0],
    )
    # LV refit: the integrated spectrum uses only the galaxy fibers classified by
    # lvm-dap-clean-st-mw (YAML integrated_fiberids); per-fiber maps keep all fibers.
    int_bad_pixels = bad_pixels
    integrated_fiberids = getattr(args, 'integrated_fiberids', None)
    if integrated_fiberids:
        int_rows = np.isin(np.asarray(tab_PT['fiberid']), np.asarray(integrated_fiberids))
        if int_rows.any():
            galaxy_integrated = create_integrated_spectra(
                wl__w, rss_flux[int_rows], rss_eflux[int_rows], LSF_rss[int_rows],
                auto_z_min=args.auto_z_min, auto_z_max=args.auto_z_max,
                SN_threshold=args.SN_CUT, we_range=(6500, 6600), cw_range=(6400, 6500),
                bad_pixels=bad_pixels[int_rows], z_guess=args.redshift[0])
            for key, value in galaxy_integrated.items():
                if key.startswith('int_') or key == 'rat_flux_cw':
                    integrated[key] = value
            int_bad_pixels = bad_pixels[int_rows]
            print(f'# Integrated spectrum from {np.count_nonzero(int_rows)} galaxy fibers '
                  '(LV foreground classification)')
        else:
            print('# Integrated spectrum: no listed galaxy fiber found; using all fibers')

    int_flux = integrated['int_flux']
    int_eflux = integrated['int_eflux_mean']
    int_flux_we = integrated['int_flux_we']
    int_eflux_we = integrated['int_eflux_we']
    int_flux_mean = integrated['int_flux_mean']
    int_nvalid = integrated['int_nvalid']
    # The integrated average is NaN wherever *all* fibers were masked.
    # pyFIT3D/RSP receives a finite interpolation with inflated uncertainty
    # at exactly those positions; the measured integrated arrays stay intact.
    # The unchanged boolean mask is still passed into NP/PM/PEK/BEST.
    bad_integrated = (np.all(int_bad_pixels, axis=0)
                      | ~np.isfinite(int_flux_mean)
                      | ~np.isfinite(int_eflux)
                      | (int_eflux <= 0))
    int_fit_flux, int_fit_eflux = repair_masked_rss_spectra(
        np.asarray(int_flux_mean, dtype=float)[np.newaxis, :],
        np.asarray(int_eflux, dtype=float)[np.newaxis, :],
        bad_integrated[np.newaxis, :])
    int_fit_flux = int_fit_flux[0]
    int_fit_eflux = int_fit_eflux[0]
    print(f'# Integrated fit: {np.count_nonzero(bad_integrated)} '
          f'wavelength samples repaired with inflated errors')
    SN_map = integrated['SN_map']
    high_SN_mask = integrated['high_SN_mask']
    m_flux, e_flux, s_flux, m_flux_SN, m_flux_rss = \
      prepare_integrated_spectrum(int_flux_mean, int_eflux, smooth_box=51)
    m_flux_rss = m_flux[np.newaxis, :].copy()

    if ((args.flux_scale[0]==-1) and (args.flux_scale[1]==1)):
      args.flux_scale[0]=-0.1*np.abs(np.median(m_flux_rss))
      args.flux_scale[1]=3*np.abs(np.median(m_flux_rss))+10*np.std(m_flux_rss)

    #####################################################################
    # END: Generate integrated spectra
    #####################################################################
    _mem.report('after_integrated', arrays={'rss_flux': rss_flux, 'rss_eflux': rss_eflux, 'LSF_rss': LSF_rss, 'bad_pixels': bad_pixels, 'int_flux': int_flux, 'int_eflux': int_eflux})

    # Initialize kinematics
    vel__yx = np.zeros(1)
    sigma__yx = 0.8


    #####################################################################
    # START: Automatic search of the guess redshift
    #####################################################################

    gas_args = copy(args)
    if getattr(args, 'gas_prior_redshift', None) is not None:
        gas_args.redshift = list(args.redshift)
        gas_args.redshift[0] = args.gas_prior_redshift
    (gas_args,
     out_decompose_flux_rss,
     find_z_out_w,
     z_guess) = estimate_integrated_redshift(
         wl__w,
         int_flux_we,
         int_eflux_we,
         gas_args,
         m_flux_SN=m_flux_SN,
         gas_region_only=True,
         wavelength_mask=general_wave_mask,
     )


    # The emission-line-weighted decomposition establishes the gas seed;
    # the stellar RSP fit below independently determines z_stars.
    z_gas = float(z_guess)
    print(f'# Integrated gas redshift: {z_gas:.8f}')

    #####################################################################
    # END: Automatic redefine the guess redshift
    #####################################################################


    ###########################################################################
    #
    # START: Removing the emission lines and fitting just the stellar continuum 
    #
    ###########################################################################



    #########################################################
    # We fit the mean/integrated spectrum with RSPs 
    #
    # (1) We define and remove the output files.
    #     We try to minimize the reading/writing of files to speed up the process in version 2.0.0
    #
    try:
        os.makedirs(args.output_path)
        print(f'# dir {args.output_path} created')
    except:
        print(f'# dir {args.output_path} alrady exists')
    out_file_PT = os.path.join(args.output_path, f"m_{args.label}.PT.ecsv")
    out_file_fe = os.path.join(args.output_path, f"m_{args.label}.fe.ecsv")
    out_file_elines = os.path.join(args.output_path, f"m_{args.label}.elines.txt")
    out_file_single = os.path.join(args.output_path, f"m_{args.label}.single.txt")
    out_file_coeffs = os.path.join(args.output_path, f"m_{args.label}.coeffs.txt")
    out_file_fit = os.path.join(args.output_path, f"m_{args.label}.output.fits")
    out_file_ps = os.path.join(args.output_path, f"m_{args.label}.rsp.txt")

    if args.clear_outputs:
        clean_preview_results_files(out_file_ps, out_file_elines, out_file_single, out_file_coeffs, out_file_fit)
        clean_preview_results_files(out_file_fe, out_file_elines, out_file_single, out_file_coeffs, out_file_fit)
    # ----------------------------------------------------------------------------------------------

    #
    # (3) We fit the integrated spectrum with RSPs
    #

    integrated_continuum_mask = None
    if multicomp_enabled:
        # Scan the weighted spectrum to avoid masking the union of distinct
        # velocities/noise peaks across hundreds of individual sightlines.
        if stage1: scan_start = perf_counter()
        masks, _, m_velocities, m_kinds, m_scores = make_masks(
            wl__w, int_fit_flux[None], int_fit_eflux[None], bad_integrated[None],
            lsf_mean[None], configured_strong_lines['wl'], configured_strong_lines['wl'],
            float(args.redshift[0]), gas_prior_z, mask_settings,
            return_scan_metadata=True, windows=cloud_windows)
        integrated_continuum_mask = masks[0]
        if stage1: stage_times['V1_integrated_scan_and_mask'] += perf_counter()-scan_start

    # LV analysis only (owner 2026-12-19): first fit the brightest continuum spectrum
    # (galaxy fibers, excluding fibers with an uncleaned Gaia MW star). Its velocity
    # restricts the integrated stellar velocity to +-velocity_tolerance and centres the
    # per-bin search; its RSP mixture is the CCF template; 1.2 x its sigma* caps the
    # per-bin sigma*. The integrated sigma* stays free. Any failure keeps the previous chain.
    lv_tracer = {}
    if str(getattr(args, 'gas_prior_source', '')) == 'LV':
        # Owner 2026-12-19: LV galaxies use one template (the brightest spectrum):
        # grid_self (per-spectrum template) becomes grid.
        if str(getattr(args, 'stellar_kinematics_method', None) or 'fourier').lower() == 'grid_self':
            args.stellar_kinematics_method = 'grid'
            print('# Stellar kinematics: LV analysis, grid_self -> grid (brightest-spectrum template)')
        saved_redshift = list(args.redshift)
        try:
            w1 = args.w_range_nl[0]*(1+args.redshift[0])
            w2 = args.w_range_nl[1]*(1+args.redshift[0])
            window = (wl__w >= w1) & (wl__w <= w2)
            with np.errstate(all='ignore'):
                continuum = np.nanmean(np.where(~bad_pixels[:, window], rss_flux[:, window], np.nan),
                                       axis=-1)
            fiberids = np.asarray(tab_PT['fiberid'])
            candidates = np.isfinite(continuum)
            if integrated_fiberids:
                candidates &= np.isin(fiberids, np.asarray(integrated_fiberids))
            uncleaned = getattr(args, 'gaia_uncleaned_fiberids', None)
            if uncleaned:
                candidates &= ~np.isin(fiberids, np.asarray(uncleaned))
            if not candidates.any():
                raise ValueError('no candidate spectrum')
            i_bright = int(np.flatnonzero(candidates)[np.argmax(continuum[candidates])])
            lsf_bright = np.where(np.isfinite(LSF_rss[i_bright]) & (LSF_rss[i_bright] > 0),
                                  LSF_rss[i_bright], lsf_mean)
            with fiber_random_state(4, i_bright):
                z_bright = fit_individual_rss_spectrum_or_adopt_result(
                    wl=wl__w, flux=rss_flux[i_bright], eflux=rss_eflux[i_bright], lsf=lsf_bright,
                    tab_PT=tab_PT, i_fib=i_bright, tab_el=integrated_lines,
                    el_clusters=integrated_line_clusters, hdr_flux=hdr_flux,
                    args_copy=args, z_guess=float(args.redshift[0]), z_gas_input=z_gas,
                    bad_pixel_mask=bad_pixels[i_bright],
                    continuum_lines=configured_strong_lines, SN_cut_st_z=SN_CUT_ST,
                    stellar_redshift_only=True, ccf_template_out=lv_tracer)
            args.redshift[:] = saved_redshift
            if not np.isfinite(z_bright):
                raise ValueError('non-finite redshift')
            lv_tracer['z'] = float(z_bright)
            half = stellar_velocity_tolerance(args) / __c__
            low, high = max(args.redshift[2], z_bright - half), min(args.redshift[3], z_bright + half)
            if not low < high:
                low, high = z_bright - half, z_bright + half
            args.redshift[2], args.redshift[3] = low, high
            print(f'# LV brightest continuum spectrum: fiberid {int(fiberids[i_bright])}, '
                  f'v*={z_bright*__c__:.1f} km/s, sigma*={lv_tracer.get("sigma", np.nan):.1f} km/s; '
                  f'integrated stellar range {low*__c__:.1f}..{high*__c__:.1f} km/s')
        except Exception as exc:
            args.redshift[:] = saved_redshift
            message = ' '.join(str(exc).splitlines())
            print(f'# LV brightest continuum spectrum: failed ({type(exc).__name__}: {message}); '
                  f'previous chain kept')
            lv_tracer = {}

    # The continuum-weighted spectrum sets only the stellar redshift.
    z_flux = integrated['int_flux_cw']
    z_error = integrated['int_eflux_cw']
    z_bad = ~np.isfinite(z_flux) | ~np.isfinite(z_error) | (z_error <= 0)
    z_stars = float(lv_tracer.get('z', args.redshift[0]))
    # Receives the redshift-only fit's RSP mixture: the integrated CCF template.
    integrated_ccf = {}
    if not z_bad.all():
        repaired, repaired_error = repair_masked_rss_spectra(
            z_flux[None], z_error[None], z_bad[None])
        z_stars = fit_individual_rss_spectrum_or_adopt_result(
            wl=wl__w, flux=repaired[0], eflux=repaired_error[0], lsf=lsf_mean,
            tab_PT=tab_PT, i_fib=0, tab_el=integrated_lines,
            el_clusters=integrated_line_clusters, hdr_flux=hdr_flux,
            args_copy=args, z_guess=z_stars, z_gas_input=z_gas,
            bad_pixel_mask=z_bad, continuum_mask=integrated_continuum_mask,
            continuum_lines=configured_strong_lines, SN_cut_st_z=args.SN_CUT_INT,
            stellar_redshift_only=True, ccf_template_out=integrated_ccf)
    cw_fallback = integrated['int_cw_fallback']
    print(f'# Integrated stellar redshift: {z_stars:.8f} '
          f'(unweighted redshift fallback: {cw_fallback})')

    print(f'### START RSP fitting the integrated spectrum ###')
 
    n_narrow = int(getattr(args, "n_narrow", 3))
    n_medium = int(getattr(args, "n_medium", 5))
    n_broad = int(getattr(args, "n_broad", 21)) 
    n_iter = int(getattr(args, "n_iter", 5))

    i_fib = 0 

    tab_m_rsp, tab_m_coeffs, \
    tab_m_elines, tab_m_PM, \
    tab_m_fe, hdu_m_sps, SPS = fit_individual_rss_spectrum_or_adopt_result(
        wl=wl__w,
        flux=int_fit_flux,
        eflux=int_fit_eflux,
        lsf=lsf_mean,
        tab_PT=tab_PT,
        i_fib=i_fib,
        tab_el=integrated_lines,
        el_clusters=integrated_line_clusters,
        hdr_flux=hdr_flux,
        args_copy=args,
        z_guess=z_stars,
        z_gas_input=z_gas,
        gas_velocity_fixed=False,
        plot=args.plot,
        adopt_st_z = True,
        SN_cut_st_z = args.SN_CUT_INT, 
        SPS_master=None,
        verbose=args.verbose,
        fit_PM=True,
        fit_NP=True,
        bad_pixel_mask=bad_integrated,
        continuum_mask=(bad_integrated if integrated_continuum_mask is None
                        else integrated_continuum_mask | bad_integrated),
        empirical_errors = empirical_errors,
        pm_strong_clusters=integrated_line_clusters,
        continuum_lines=configured_strong_lines,
        fixed_stellar_redshift=True,
        stellar_kinematics=(lv_tracer.get('template', integrated_ccf.get('template')), z_gas),
        stellar_template_av=(lv_tracer.get('AV') if 'template' in lv_tracer
                             else integrated_ccf.get('AV')),
        spectrum_label='Integrated spectrum (unweighted science-fiber mean)',
    )
    # Keep distinct stellar and gas estimates, in absolute redshift units.
    # Widen only the search bounds; preserve the configured step and all fits.
    # Owner 2027-01-01: stellar_velocity_tolerance, when set, replaces velocity_tolerance here.
    delta_z = stellar_velocity_tolerance(args) / __c__
    if args.auto_redshift:
        args.redshift[0] = z_stars
    args.redshift[2] = min(z_stars, z_gas) - delta_z
    args.redshift[3] = max(z_stars, z_gas) + delta_z
    print(f'# Combined stellar/gas redshift range: '
          f'{args.redshift[2]:.8f} .. {args.redshift[3]:.8f} '
          + (f'(tolerance={getattr(args, "velocity_tolerance", 100.0)} km/s)'
             if getattr(args, 'stellar_velocity_tolerance', None) is None else
             f'(tolerance={stellar_velocity_tolerance(args)} (stellar_velocity_tolerance) km/s)'))
    print(f'### END RSP fitting the integrated spectrum ###')

    label_strongest_line = 'Halpha_6562.85'
    # In 'both' mode, use the original FIT3D-only integrated bootstrap for
    # choosing the RSS strong-line list and the shared PEK reference line.
    # The official PM table and MODEL still contain the chi-square winners.
    tab_m_PM_anchor = getattr(SPS, '_pm_fit3d_bootstrap', tab_m_PM)

    f_strongest = []
    name_strongest = []
    for column in tab_m_PM_anchor.colnames:
        if (column.startswith('flux_') and column.endswith('_pm')) and (column.find('[OI]') == -1):
            f_strongest.append(tab_m_PM_anchor[column][0])
            name_strongest.append(column)
    f_strongest = np.array(f_strongest)
    name_strongest = np.array(name_strongest)
    if np.any(np.isfinite(f_strongest)):
        arg_strongest = np.nanargmax(f_strongest)
        label_strongest_line = name_strongest[arg_strongest]
        label_strongest_line = label_strongest_line.replace('flux_', '').replace('_pm', '')
        print(f'# Strongest PM line label: {label_strongest_line}')
    else:
        # No integrated PM emission-line flux was measurable.  Retain the
        # pre-existing Halpha reference for downstream RSS selection; its
        # measurements remain NaN where fitting was not possible.
        print(f'# No finite integrated PM line flux; using reference line: {label_strongest_line}')

    tab_el_strong_dynamic = select_tab_el_strong(
        tab_el, tab_m_PM_anchor,
        sn_min=float(getattr(args, "pm_strong_sn_min", 10.0)),
        max_lines=float(getattr(args, "pm_strong_max_lines", 10.0)),
        min_separation=float(getattr(args, "pm_strong_min_separation", 5.0)),
    )
    if len(tab_el_strong_dynamic):
        # This is the RSS FIT3D anchor selection.  The integrated fit above
        # deliberately used the original bootstrap clusters: tab_m_PM was not
        # available until that fit finished.  Rebuild for both RSS fitting paths.
        tab_el_strong = tab_el_strong_dynamic
        pm_strong_clusters = select_pm_strong_clusters(
            tab_el, tab_el_strong,
            max_cluster_span=float(getattr(args, "max_cluster_span", 300.0)),
            max_adjacent_distance=float(getattr(args, "max_adjacent_distance", 100.0)),
        )
        print(f'# RSS PM dynamically selected {len(tab_el_strong_dynamic)} / '
              f'{len(tab_el)} strong lines; FIT3D cluster members: '
              f'{sum(len(c) for c in pm_strong_clusters)}')
    else:
        # Preserve the existing predefined FIT3D strong-line clusters when
        # nothing meets the requested S/N and separation selection criteria.
        print(f'# RSS PM: no dynamic strong lines satisfy selection; using '
              f'{sum(len(c) for c in pm_strong_clusters)} predefined '
              f'FIT3D cluster members')
    # ------------------------------------------------------------
    # PEK fit of the integrated spectrum, using its own Halpha PM kinematics.
    # The independent RSS PEK algorithm and all fitted PM/NP parameters remain
    # unchanged; SPS is deliberately not modified (used later as SPS_master).
    # ------------------------------------------------------------
    tab_m_PEK = None
    m_pek_model = None
    if (getattr(args, 'fit_PEK', True) and
            f'vel_{label_strongest_line}_pm' in tab_m_PM.colnames):
        ha_vel = float(tab_m_PM[f'vel_{label_strongest_line}_pm'][0])
        ha_disp = float(tab_m_PM[f'disp_{label_strongest_line}_pm'][0])
        if not (np.isfinite(ha_vel) and np.isfinite(ha_disp) and ha_disp > 0):
            print('# Integrated PEK: invalid Halpha velocity/dispersion; retaining PM model')
        else:
            bad_m_pek = (
                np.all(int_bad_pixels, axis=0)
                | ~np.isfinite(int_flux_mean)
                | ~np.isfinite(int_eflux)
                | (int_eflux <= 0)
            )
            tab_m_PEK, m_pek_model = fit_pek_rss(
                gas_spectrum=np.asarray(SPS.spectra['res_ssp'], dtype=float),
                error_spectrum=int_eflux,
                vel_interp=ha_vel,
                disp_interp=ha_disp,
                tab_el=integrated_lines,
                tab_PM=tab_m_PM,
                tab_fe=tab_m_fe,
                reference_line=label_strongest_line,
                wl=wl__w,
                lsf_spectrum=lsf_mean,  # same wavelength-dependent LSF as integrated PM
                bad_pixel_mask=bad_m_pek,
                velocity_tolerance=getattr(args, 'pek_velocity_tolerance', None),
                dispersion_tolerance=getattr(args, 'pek_dispersion_tolerance', None),
                sigma_max_kms=float(args.sigma[3]), sigma_gas=float(args.sigma_gas),
                line_window_n_sigma=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
                fit_validity_n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)),
                # Integrated BEST can supply weights to the gas prepass.
                # Preserve that upstream input when changing fiber PEK.
                velocity_start='pm',
                flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None),
                fit_padding=float(getattr(args, 'pek_fit_padding', 20.0)),
                max_cluster_span=float(getattr(args, 'pek_max_cluster_span', 75.0)),
                max_adjacent_distance=float(getattr(args, 'pek_max_adjacent_distance', 25.0)),
                verbose=args.verbose,
            )
            add_emission_fit_quality(
                tab_m_PEK, wl__w, SPS.spectra['res_ssp'], m_pek_model,
                int_eflux, bad_pixel_mask=bad_m_pek, suffix='_pek')
            # With no successful cluster, the PEK routine returns a zero model.
            # Do not silently erase the original integrated emission model.
            valid_pek_flux = any(
                np.isfinite(tab_m_PEK[column][0])
                for column in tab_m_PEK.colnames
                if column.startswith('flux_') and column.endswith('_pek')
            )
            if not valid_pek_flux:
                print('# Integrated PEK: no fitted lines; retaining PM model')
                tab_m_PEK = None
                m_pek_model = None
            else:
                # Same convention as RSS: 7=PEK gas, 2=updated joint,
                # 4=updated residual, 8=explicit PEK joint spectrum.
                m_planes = np.asarray(hdu_m_sps[0].data, dtype=float).copy()
                if (m_planes.ndim != 2 or m_planes.shape[0] < 8 or
                        m_planes.shape[1] != len(wl__w)):
                    raise ValueError(f'Unexpected integrated MODEL shape: {m_planes.shape}')
                # SPS.output_fits_hdu currently has 8 planes (0..7).
                # Append plane 8 for the PEK joint spectrum; preserve 0..7.
                if m_planes.shape[0] == 8:
                    m_planes = np.concatenate((m_planes, m_planes[2:3, :].copy()), axis=0)
                old_m_gas = m_planes[7, :].copy()
                m_planes[7, :] = m_pek_model
                m_planes[2, :] = m_planes[2, :] - old_m_gas + m_pek_model
                m_planes[4, :] = m_planes[0, :] - m_planes[2, :]
                m_planes[8, :] = m_planes[2, :]
                for plane in (2, 4, 7, 8):
                    m_planes[plane, bad_m_pek] = np.nan
                hdu_m_sps[0].data = m_planes
                hdu_m_sps[0].header['NAME7'] = 'gas_model_PEK'
                hdu_m_sps[0].header['NAME8'] = 'mod_joint_spec_PEK'


    # Select BEST on common pixels. Jointly fitted line clusters are
    # selected as units; isolated lines remain independent. Source tables are unchanged.
    add_gas_sigma_kms(tab_m_fe, wl__w, lsf_mean, suffix='')
    add_gas_sigma_kms(tab_m_PM, wl__w, lsf_mean, suffix='_pm')
    if tab_m_PEK is not None:
        add_gas_sigma_kms(tab_m_PEK, wl__w, lsf_mean, suffix='_pek')
    bad_m_best = (np.all(int_bad_pixels, axis=0) |
                  ~np.isfinite(int_flux_mean) | ~np.isfinite(int_eflux) |
                  (int_eflux <= 0))
    m_best_input_gas = (np.asarray(hdu_m_sps[0].data[0], dtype=float) -
                        np.asarray(hdu_m_sps[0].data[1], dtype=float))
    tab_m_best = select_best_emission_lines(
        integrated_lines, tab_m_fe, tab_m_PM, tab_m_PEK,
        wl=wl__w, gas_spectrum=m_best_input_gas, error_spectrum=int_eflux,
        bad_pixel_mask=bad_m_best,
        el_clusters=integrated_line_clusters, retain_partial=args.retain_partial)
    m_pt = None
    integrated_pilot_qa = {}
    m_second_model = None
    m_second_tables = {}
    m_extra_planes = []
    m_refine_qa = None
    m_calibration = {}
    if secondary:
        from lvmdap import step3_refine as step3
        from lvmdap.two_component import run_two_component
        from lvmdap.strong_priority import rebuild_model
        from lvmdap.flux_lower_bound import DEFINITION

        m_args = copy(args)
        ident = tab_m_best['id'][0] if 'id' in tab_m_best.colnames else tab_PT['id'][0]
        m_pt = Table({'id': [ident], 'ra': [np.nan], 'dec': [np.nan]})
        for table in (tab_m_fe, tab_m_PM, tab_m_best):
            if 'id' not in table.colnames:
                table['id'] = [ident]
        if tab_m_PEK is None:
            tab_m_PEK = Table({'id': [ident], 'id_fib': [0]})
        prior = getattr(args, 'gas_prior_redshift', None)
        prior = float(args.redshift[0]) if prior is None else float(prior)
        center = prior * 299792.458
        half_range = float(args.gas_map_velocity_half_range_kms)
        if not np.isfinite(half_range) or half_range <= 0:
            raise ValueError('Stage 1 requires a positive finite gas-prior half-width')
        m_gas = m_best_input_gas[None]
        m_error = int_eflux[None]
        m_bad = bad_m_best[None]
        m_stellar = hdu_m_sps[0].data[1][None]
        changed, m_second_tables, m_second_model, _, _ = run_two_component(
            wl__w, m_gas, m_error, lsf_mean[None], m_stellar, m_bad,
            integrated_lines, configured_strong_lines, m_pt, hdr_flux, m_args,
            (tab_m_fe, tab_m_PM, tab_m_PEK), m_velocities, m_kinds, m_scores,
            np.array([z_gas * 299792.458]), integrated_line_clusters,
            bounds=(center - half_range, center + half_range), pilot_qa=integrated_pilot_qa,
            mw_bounds=mw_bounds)
        if changed:
            tab_m_best = changed[0]
            hdu_m_sps[0].data[6] = rebuild_model(wl__w, tab_m_fe, '')[0]
            hdu_m_sps[0].data[7] = rebuild_model(wl__w, tab_m_PEK, '_pek')[0]
        m_sec = m_second_tables.get('BEST')
        if str_to_bool(getattr(args, 'multicomp_refine', False)):
            if args.multicomp_fit_mode != 'sequential':
                raise ValueError('Step 3 requires sequential two-component RSS fitting')
            vars(m_args).update({k: getattr(args, k, d) for k, d in step3.DEFAULTS.items()})
            if getattr(m_args, 'pek_flux_lower_nsigma', None) is None:
                m_args.pek_flux_lower_nsigma = 1.
            m_args.multicomp_scipy_experiment = str_to_bool(
                getattr(args, 'multicomp_scipy_experiment', True))
            m_args.multicomp_analytic_errors = hasattr(step3, 'refinement_errors')
            m_calibration = step3.joint_flux_calibration(m_args)
            for key, value in m_calibration.items():
                hdu_m_sps[0].header['HIERARCH ' + key] = value
            m_extra_planes.extend((
                ('gas_model_best_seq', create_best_emission_model(wl__w, tab_m_best)[0]),
                ('gas_model_second_seq', m_second_model[0].copy()),
            ))
            for table in (tab_m_best, m_sec):
                if table is None:
                    continue
                for name in list(table.colnames):
                    if name.endswith('_best') and name.startswith((
                            'flux_', 'vel_', 'disp_', 'e_flux_', 'e_vel_', 'e_disp_', 'fbound_')):
                        table[name + '_seq'] = table[name].copy()
            starts_p = step3.spectrum_columns(tab_m_best, '_best', 1, slice(None))
            starts_s = step3.spectrum_columns(m_sec, '_best', 1, np.flatnonzero(m_pt['second']))
            win, capped, _ = step3.windows(step3.coordinates(m_pt), starts_p, starts_s, m_args)
            _cap_cloud_refinement(win, capped, starts_p, starts_s, cloud_windows, m_pt['MWCOMP'] if mw_bounds else None)
            m_refine_qa = step3.refine(
                wl__w, m_gas, m_error, m_bad, m_stellar, m_pt, integrated_lines,
                tab_m_best, tab_m_PEK, m_second_tables, starts_p, starts_s, win, capped, m_args, lsf=lsf_mean[None])
            if m_sec is not None:
                m_second_model = create_best_emission_model(wl__w, m_sec)
            if m_pt['refined'][0] > 0:
                hdu_m_sps[0].data[7] = rebuild_model(wl__w, tab_m_PEK, '_pek')[0]
            hdu_m_sps[0].header['INTOPT'] = 'scipy' if m_args.multicomp_scipy_experiment else 'grid'
            hdu_m_sps[0].header['PEKFSIG'] = DEFINITION
            hdu_m_sps[0].header['INTFLOOR'] = m_args.pek_flux_lower_nsigma
        m_extra_planes.insert(0, ('gas_model_second', m_second_model[0]))
        hdu_m_sps[0].header['INTSEC'] = (bool(m_pt['second'][0]), 'Integrated secondary detected')
        hdu_m_sps[0].header['INTREF'] = (int(m_pt['refined'][0]) if 'refined' in m_pt.colnames else 0,
                                         'Integrated joint-refit status')

    m_best_gas = create_best_emission_model(wl__w, tab_m_best)
    # The integrated spectrum is 1D while the BEST model builder returns
    # (n_spectra, n_wave).  Select its only row for this single-spectrum QA;
    # the RSS path below correctly passes the full 2D BEST model.
    add_best_global_quality(
        tab_m_best, wl__w, m_best_input_gas, m_best_gas[0],
        int_eflux, bad_m_best)
    hdu_m_sps[0].data = adopt_best_model_planes(
        hdu_m_sps[0].data, m_best_gas, secondary=m_second_model)
    hdu_m_sps[0].header['NAME8'] = 'gas_model_best'
    if m_extra_planes:
        for index, (name, _) in enumerate(m_extra_planes, start=9):
            hdu_m_sps[0].header[f'NAME{index}'] = name
        hdu_m_sps[0].data = np.vstack((hdu_m_sps[0].data,
                                     *(plane for _, plane in m_extra_planes)))
    hdu_m_sps[0].data[:, bad_m_best] = np.nan
    del m_best_input_gas


    #####################################################################
    # Test plot
    ##################################################################### 
    if (args.verbose == True):
        import matplotlib
        matplotlib.use('TkAgg')  # Must be set BEFORE importing pyplot
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(wl__w, int_flux_mean, color='black', lw=2.0, label='Integrated Spectrum')
        #ax.plot(wl__w, out_decompose_flux_rss['st_flux_cw'], color='yellow', lw=1.5,  alpha = 0.9, label='Decomposed Stellar')
        ax.plot(wl__w, hdu_m_sps[0].data[2], color='tab:blue', lw=1.5,  alpha = 0.9, label='RSP + PEK Model' if tab_m_PEK is not None else 'RSP + Emission Model')
        ax.plot(wl__w, SPS.spectra['model_ssp_min'], color='tab:red', lw=1.5,  alpha = 0.9, label='RSP Model (Smoothed)')
        ax.plot(wl__w, hdu_m_sps[0].data[4], color='tab:orange', lw=1.5,  alpha = 0.9, label='Residual Spectrum')
        ax.plot(wl__w, int_eflux, color='grey', lw=3,  alpha = 0.75, label='Error Spectrum')
        ax.set_xlabel('Wavelength (Angstrom)')
        ax.set_ylabel('Flux')
        ax.set_title('Integrated Spectrum Decomposition')
        ax.legend()
        plt.tight_layout()
        fig.savefig(f'{args.output_path}/output_m.{args.label}.decompose.{out_plot_format}', dpi=300)
        plt.show(block=True)  # Wait until the window is manually closed
        plt.close(fig)

#    exit(0)
    ####################################################################
    # Preliminar version of the output plot
    if (args.do_plots==1):
        y_off = -1.09
        y_off2 = -2.18
        plot_spec_art_hdu(dir='',hdu=hdu_m_sps,\
                      name=args.label,text=args.label,output=f'{args.output_path}/output_m.{args.label}.{out_plot_format}',\
                      c_map='CMRmap',\
                      insets=((0.00, y_off, 0.09, 0.9,3715,3739,-1,35,'[OII]'),\
                              (0.107, y_off, 0.09, 0.9,4088,4118,-0.5,10,r'H$\delta$'),\
                              (0.213, y_off, 0.09, 0.9,4324,4357,-0.5,18,r'H$\gamma$'),\
                              (0.320, y_off, 0.09, 0.9,4851,4872,-1.0,38,r'H$\beta$'),\
                              (0.425, y_off, 0.09, 0.9,4998,5015,-1.0,50,'[OIII]'),\
                              (0.530, y_off, 0.155, 0.9,6543,6590,-2,220,r'H$\alpha$+[NII]'),\
                              (0.700, y_off, 0.09, 0.9,6709,6737,-0.5,20,'[SII]'),\
                              (0.807, y_off, 0.09, 0.9,9062,9076,-1.0,28,'[SIII]'),\
                              (0.910, y_off, 0.09, 0.9,9526,9537,-1.5,82,'[SIII]'),\
                              (0.00, y_off2, 0.22, 0.9,3801,4099,-0.5,3.2,'3800-4100'),\
                              (0.23, y_off2, 0.22, 0.9,4801,5099,-0.2,2.8,'4800-5100'),\
                              (0.46, y_off2, 0.10, 0.9,4363-8.1,4363+7.9,-0.25,0.8,'[OIII]'),\
                              (0.57, y_off2, 0.10, 0.9,4472-8.1,4472+7.9,-0.25,0.8,'HeI'),\
                              (0.68, y_off2, 0.10, 0.9,7320-8,7320+8,-0.2,1.7,'[OII]'),\
                              (0.79, y_off2, 0.10, 0.9,5755-6,5755+6,-0.25,2.5,'[NII]'),\
                              (0.90, y_off2, 0.10, 0.9,6312-6,6312+6,-0.25,2.5,'[SIII]')
                              ),
                      y_min=-0.5,y_max=30,y0_d=0.3,y1_d=2.9,\
                      x_min=3600,x_max=9600,plot_el=True, tab_el=tab_el,plot_res=True,show_scale=False,n_ord=2,gamma=0.5)#,x_min=3600,x_max=9600)



    add_weighted_np_velocities(
        tab_m_fe, integrated_lines, float(args.pek_max_cluster_span),
        float(args.pek_max_adjacent_distance))
    tab_m_fe_B, tab_m_fe_R, tab_m_fe_I = split_fe_table(tab_m_fe, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    tab_m_PM_B, tab_m_PM_R, tab_m_PM_I = split_fe_table(tab_m_PM, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    hdr_0['HIERARCH OUTPUT_FLOAT_PRECISION'] = args.output_float_precision
    if getattr(args, 'pek_flux_lower_nsigma', None) is not None:
        hdr_0['HIERARCH pek_flux_lower_nsigma'] = args.pek_flux_lower_nsigma
        hdr_0['PEKFSIG'] = args.pek_flux_sigma_definition
    for key, value in smooth_metadata.items():
        hdr_0['HIERARCH ' + key.upper()] = value
    hdr_0['SPLITBR'] = (FIT_QUALITY_W_BR, 'B/R table wavelength boundary [A]')
    hdr_0['SPLITRI'] = (FIT_QUALITY_W_RI, 'R/I table wavelength boundary [A]')
    hdr_0['RETPART'] = (args.retain_partial, 'BEST allows partial groups')
    hdr_0['DAP_SHA'] = dap_sha
    hdr_0['dap_ver']=dap_ver
    hdr_0['dap_date']=dap_date   
    hdr_0['INTWGT'] = ('uniform', 'Integrated science-fiber weighting')
    hdr_0['ZCWFBACK'] = (cw_fallback, 'Unweighted fallback for stellar redshift')
    hdu_m_hdr_0 = fits.PrimaryHDU(header=hdr_0)
    _stamp_pilot_header(hdu_m_hdr_0.header, args.do_pilot_fit, integrated_pilot_qa)
    tab_m_best_B, tab_m_best_R, tab_m_best_I = split_fe_table(
        tab_m_best, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    hdu_m_RSP = fits.BinTableHDU(tab_m_rsp,name='RSP')
    hdu_m_COEFFS = fits.BinTableHDU(tab_m_coeffs,name='COEFFS')
    hdu_m_dap = fits.HDUList([hdu_m_hdr_0, hdu_m_RSP, hdu_m_COEFFS])
    if m_pt is not None:
        for key in ('INTSEC', 'INTREF', 'INTOPT', 'INTFLOOR', 'PEKFSIG'):
            if key in hdu_m_sps[0].header:
                hdu_m_hdr_0.header[key] = hdu_m_sps[0].header[key]
        hdu_m_dap.insert(1, step3.status_hdu(m_pt, 'PT'))
    else:
        identifiers = tab_m_rsp['id']
        integrated_pt = Table({'id': identifiers, 'ra': np.full(len(identifiers), np.nan),
                               'dec': np.full(len(identifiers), np.nan)})
        hdu_m_dap.insert(1, fits.BinTableHDU(integrated_pt, name='PT'))
    for method, bands in (
        ('NP', (tab_m_fe_B, tab_m_fe_R, tab_m_fe_I)),
        ('PM', (tab_m_PM_B, tab_m_PM_R, tab_m_PM_I)),
    ):
        for band, table in zip(('B', 'R', 'I'), bands):
            hdu_m_dap.extend(split_fits_emission_hdus(
                table, f'{method}_ELINES_{band}'))
    if m_calibration:
        previous = Table(hdu_info.data)
        keep = np.array([key not in m_calibration for key in previous['param']])
        rows = dap_info_table(m_calibration)
        hdu_m_dap.append(fits.BinTableHDU(tab_vstack([previous[keep], rows]), name='INFO'))
        for key, value in m_calibration.items():
            hdu_m_hdr_0.header['HIERARCH ' + key] = value
    else:
        hdu_m_dap.append(hdu_info)
    hdu_m_dap['INFO'].header['REPLAY'] = replay_header
    coverage = fits.ImageHDU(data=int_nvalid.astype(np.int32), name='NVALID')
    for key in ('CRPIX1', 'CRVAL1', 'CDELT1', 'CTYPE1', 'CUNIT1'):
        if key in hdr_flux:
            coverage.header[key] = hdr_flux[key]
    coverage.header['COMMENT'] = 'Science fibers contributing to the unweighted mean'
    hdu_m_dap.append(coverage)
    for band, table in (('B', tab_m_best_B), ('R', tab_m_best_R),
                        ('I', tab_m_best_I)):
        hdu_m_dap.extend(split_fits_emission_hdus(table, f'BEST_ELINES_{band}'))
    if tab_m_PEK is not None:
        tab_m_PEK_B, tab_m_PEK_R, tab_m_PEK_I = split_fe_table(
            tab_m_PEK, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
        for band, table in (('B', tab_m_PEK_B), ('R', tab_m_PEK_R), ('I', tab_m_PEK_I)):
            hdu_m_dap.extend(split_fits_emission_hdus(
                table, f'PEK_ELINES_{band}'))
    for method, table in m_second_tables.items():
        bands = split_fe_table(table, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
        for band, sub in zip(('B', 'R', 'I'), bands):
            for name in list(sub.colnames):
                if name not in ('id', 'id_fib', 'fiberid', 'ID'):
                    sub.rename_column(name, name + '_sec')
            hdu_m_dap.extend(split_fits_emission_hdus(sub, f'{method}_ELINES_{band}_SEC'))
    if m_refine_qa is not None:
        hdu_m_dap.append(fits.BinTableHDU(m_refine_qa, name='REFINE_QA'))
    out_file_m_dap = os.path.join(args.output_path, f"m_{args.label}.dap{fits_suffix}")

    def append_gaia(stellar):
        """Append Gaia foreground information for the current exposure.

        The annotation updates the pointing diagnostics and accumulates the Gaia output
        extensions.

        Parameters
        ----------
        stellar : array-like
            Stellar flux density sampled at each observed wavelength, one row per spectrum for RSS
            input.

        Returns
        -------
        tuple
            Configuration values, product extensions and Gaia provenance.
        """
        from types import SimpleNamespace
        from lvmdap import gaia_live

        for key in ('gaia_refresh', 'gaia_offline'):
            gaia_options[key] = str_to_bool(gaia_options[key])
        gaia_args = SimpleNamespace(**gaia_options, lvm_file=args.lvm_file,
                                    output_path=args.output_path)
        values, hdus, info = gaia_live.annotate(
            gaia_args, tab_PT, wl__w, rss_flux, rss_eflux, bad_pixels,
            flux_scaling, f'{dap_ver}+{dap_sha}', stellar=stellar, rsp_file=args.rsp_file)
        settings = {key: value for key, value in gaia_options.items()
                    if key not in ('gaia_refresh', 'gaia_offline')}
        metadata = dap_info_table({
            **settings, **info, 'gaia_foreground': gaia_enabled,
            'gaia_refresh': gaia_options['gaia_refresh'],
            'gaia_offline': gaia_options['gaia_offline'],
        })
        gaia_live.write_header(hdr_0, info)
        gaia_live.write_header(hdu_m_dap[0].header, info)
        hdu_m_dap['INFO'] = fits.BinTableHDU(
            tab_vstack([Table(hdu_m_dap['INFO'].data), metadata]),
            header=hdu_m_dap['INFO'].header.copy(), name='INFO')
        gaia_pt = tab_PT[['id', 'fiberid']].copy()
        for key, value in values.items():
            gaia_pt[key] = value
        hdu_m_dap.append(gaia_live.status_table(gaia_pt, 'GAIA_PT'))
        hdu_m_dap.extend(hdus)
        write_dap_tables(dap_product_hdus(hdu_m_dap, output_profile),
                         out_file_m_dap, args.output_float_precision)
        return values, hdus, metadata

    if gaia_enabled and only_integrated:
        append_gaia(None)
    elif not gaia_enabled:
        write_dap_tables(dap_product_hdus(hdu_m_dap, output_profile),
                         out_file_m_dap, args.output_float_precision)

    if args.dump_model == True:
        out_file_m_model = os.path.join(args.output_path, f"m_{args.label}.model{fits_suffix}")
        integrated_model_header = hdu_m_sps[0].header.copy()
        _stamp_pilot_header(integrated_model_header, args.do_pilot_fit, integrated_pilot_qa)
        integrated_model_header['DAP_VER'] = dap_ver
        integrated_model_header['INTWGT'] = hdr_0['INTWGT']
        integrated_model_header['ZCWFBACK'] = cw_fallback
        integrated_model_header['DAP_SHA'] = dap_sha
        integrated_model_header['DAP_DATE'] = dap_date
        integrated_model_header['RETPART'] = args.retain_partial
        integrated_data = hdu_m_sps[0].data
        if output_profile == 'full':
            describe_model_gas_subtraction(integrated_model_header)
            integrated_data = append_primary_model(integrated_data, integrated_model_header)
        else:
            integrated_data = integrated_data.copy()
        integrated_data[:, bad_m_best] = np.nan
        model_product_hdus(
            integrated_data, integrated_model_header,
            np.where(bad_m_best, np.nan, int_eflux).astype(np.float32),
            bad_m_best, output_profile,
            secondary_accepted=bool(integrated_model_header.get('INTSEC', False)),
        ).writeto(out_file_m_model, overwrite=True)

    if (only_integrated == True):
      #
      # ***** NEED TO ADD WRITTING RESULTS FOR INTEGRATED SPECTRUM!!!!!
      #
      print("# Only mean spectrum analyzed: END ALL")
      quit()
    

    print("##############################################")
    print("# End fitting the integrated spectrum ########")
    print("##############################################")
    print("\n")


    _mem.report('after_integrated_fit', arrays={'rss_flux': rss_flux, 'rss_eflux': rss_eflux, 'SPS_model': hdu_m_sps[0].data}, sps=SPS)
    cleaned = None
    if str_to_bool(getattr(args, 'gaia_star_cleaning', False)):
        from lvmdap.magellanic_star_cleaning import clean_magellanic_star_fibers

        cleaning_options = {**gaia_options,
                            'gaia_refresh': str_to_bool(gaia_options['gaia_refresh']),
                            'gaia_offline': str_to_bool(gaia_options['gaia_offline']),
                            'verbose': str_to_bool(getattr(args, 'verbose', False))}
        cleaning_method = args.gaia_star_cleaning_method
        subtraction_args = {}
        if cleaning_method == 'subtract':
            from lvmdap.multicomp_continuum import catalogue_prior_mask

            def star_emission_mask(i):
                """Mask emission lines when fitting the foreground star in one fiber.

                Combines the stellar and gas prior windows and the available multi-component mask.

                Parameters
                ----------
                i : int
                    Zero-based spectrum index in the current batch.

                Returns
                -------
                ndarray of bool
                    Emission-line exclusion mask for the stellar fit.
                """
                instrument = np.where(np.isfinite(LSF_rss[i]) & (LSF_rss[i] > 0),
                                      LSF_rss[i], lsf_mean)
                mask = catalogue_prior_mask(wl__w, instrument, tab_el['wl'], float(args.redshift[0]))
                mask |= catalogue_prior_mask(wl__w, instrument, tab_el['wl'], z_gas)
                if multicomp_masks is not None:
                    mask |= multicomp_masks[i]
                return mask

            subtraction_args = dict(wave=wl__w, rsp_file=args.rsp_file,
                                    emission_mask=star_emission_mask)
        cleaned = clean_magellanic_star_fibers(
            args.lvm_file, cleaning_options, tab_PT, rss_flux, rss_eflux, bad_pixels,
            f'{dap_ver}+{dap_sha}', method=cleaning_method, **subtraction_args)
        if cleaned is not None and cleaned.any():
            invalid = cleaned[:, None] & ~bad_pixels & (rss_eflux <= 0)
            if invalid.any():
                bad_pixels |= invalid
                if mask_to_val:
                    rss_flux, rss_eflux = repair_masked_rss_spectra(rss_flux, rss_eflux, bad_pixels)
                else:
                    rss_flux[invalid] = rss_eflux[invalid] = np.nan
    print(f'### START analyzing the RSS for the strong stellar component ###')

    #
    #  We find the spectra with strong stellar component to be fitted with RSPs
    #     
    w1 = args.w_range_nl[0]*(1+args.redshift[0])
    w2 = args.w_range_nl[1]*(1+args.redshift[0])
    i1 = np.argmin(np.abs(wl__w-w1))
    i2 = np.argmin(np.abs(wl__w-w2))
    # Ignore repaired pixels when selecting reliable stellar fits.
    flux_c = np.nanmean(np.where(~bad_pixels[:, i1:i2],
                                 rss_flux[:, i1:i2], np.nan), axis=-1)
    flux_e = np.nanmean(np.where(~bad_pixels[:, i1:i2],
                                 rss_eflux[:, i1:i2], np.nan), axis=-1)
    mask_st = (flux_c>SN_CUT_ST*flux_e) & (flux_c>0)
    len_mask_st = np.sum(mask_st)
    print(f'# Number of spectra with strong stellar component: {len_mask_st} / {len(rss_flux)}')
    print(f'### END analyzing the RSS for the strong stellar component ###')

    if (len_mask_st==0):
        print("# No spectra with strong stellar component: END ALL")
        tab_rsp_interp = TableAccumulator(batch_size=64)
        tab_coeffs_interp = TableAccumulator(batch_size=64)
        for (i,id_fib) in enumerate(tab_PT['id']):
            tab_m_rsp_now = tab_m_rsp.copy()
            tab_m_coeffs_now = tab_m_coeffs.copy()
            tab_m_rsp_now['id'] = np.repeat(id_fib, len(tab_m_rsp))
            tab_m_coeffs_now['id'] = np.repeat(id_fib, len(tab_m_coeffs))
            tab_rsp_interp.append(tab_m_rsp_now)
            tab_coeffs_interp.append(tab_m_coeffs_now)

        tab_rsp_interp = tab_rsp_interp.finish()
        tab_coeffs_interp = tab_coeffs_interp.finish()
        ############################################################
        # We will assume that all spaxels have as similar stellar component as the integrated spectrum
        ############################################################
    else:
        print("##########################################################################")
        print("# Start fitting the RSS spectra of bright stellar components with RSPs ##")
        print("##########################################################################")
        rss_flux_st = rss_flux[mask_st]
        rss_eflux_st = rss_eflux[mask_st]
        lsf_rss_st = LSF_rss[mask_st]
        tab_PT_st = tab_PT[mask_st]
        tab_rsp_st = TableAccumulator(batch_size=64)
        tab_coeffs_st = TableAccumulator(batch_size=64)
        tab_elines_st = TableAccumulator(batch_size=64)
        tab_PM_st = TableAccumulator(batch_size=64)
        nspec = rss_flux_st.shape[0]
        bright_fibers = np.flatnonzero(mask_st)
        parallel_stellar = stellar_workers > 1 and nspec > 1
        stellar_master = SPS
        # LV: the brightest-spectrum template; otherwise the integrated mixture.
        ccf_template = lv_tracer.get('template')
        if ccf_template is None:
            try:
                mixture = np.asarray(tab_m_coeffs['N.Coeff'], dtype=float)
                rsp_indices = np.asarray(tab_m_coeffs['rsp'], dtype=int)
                positive = np.isfinite(mixture) & (mixture > 0)
                if positive.any():
                    models = SPS.models
                    ccf_template = (models.wavelength,
                                    mixture[positive] @ models.flux_models[rsp_indices[positive]])
            except Exception as exc:
                message = ' '.join(str(exc).splitlines())
                print(f'# Stellar CCF integrated template: failed ({type(exc).__name__}: {message}); Ca H+K fallback')

        def fit_bright_fiber(i):
            """Fit the stellar continuum for a bright RSS fiber.

            The result supplies template and population measurements for spatial interpolation.

            Parameters
            ----------
            i : int
                Index in the bright-fiber subset before mapping to the input RSS.

            Returns
            -------
            tuple
                Stellar, coefficient and emission measurements for the bright fiber.
            """
            nonlocal SPS
            master = copy_stellar_fit(stellar_master) if parallel_stellar else SPS
            with fiber_random_state(1, int(bright_fibers[i])):
                result = fit_individual_rss_spectrum_or_adopt_result(
                    wl=wl__w,
                    flux=rss_flux_st[i],
                    eflux=rss_eflux_st[i],
                    # DRP per-fiber LSF where available; fall back to mean LSF
                    # for generic RSS/simulator inputs without an LSF extension.
                    lsf=np.where(np.isfinite(lsf_rss_st[i]) & (lsf_rss_st[i] > 0),
                                 lsf_rss_st[i], lsf_mean),
                    tab_PT=tab_PT_st,
                    i_fib=i,
                    tab_el=tab_el,
                    continuum_lines=configured_strong_lines,
                    el_clusters=el_clusters,
                    gas_velocity_search_lines=configured_strong_lines,
                    hdr_flux=hdr_flux,
                    args_copy=args,
                    z_guess=lv_tracer.get('z', args.redshift[0]),
                    plot=args.plot,
                    adopt_st_z = True,
                    SN_cut_st_z=SN_CUT_ST,
                    stellar_kinematics=(ccf_template, z_gas),
                    max_stellar_sigma=(1.2 * lv_tracer['sigma'] if 'sigma' in lv_tracer else None),
                    stellar_template_av=(lv_tracer.get('AV') if 'template' in lv_tracer else None),
                    SPS_master=master,
                    verbose=args.verbose,
                    fit_NP=False,
                    fit_PM=True,
                    bad_pixel_mask=bad_pixels[bright_fibers[i]],
                    continuum_mask=(None if multicomp_masks is None
                                    else multicomp_masks[bright_fibers[i]]),
                    empirical_errors = empirical_errors,
                    pm_strong_clusters=pm_strong_clusters,
                )
            if not parallel_stellar:
                SPS = result[-1]
            return result[:4]

        for i, (tab_i_rsp, tab_i_coeffs, tab_i_elines, tab_i_PM) in enumerate(
                fiber_results(fit_bright_fiber, nspec, stellar_workers, 'bright_stellar')):
            if (args.verbose==True):
                print(f"\n### Fitting spaxel {i+1}/{nspec} (ID: {tab_PT_st['id'][i]})")
            else:
                print_progress_bar(i, nspec, label="St. Fit. progress", bar_width=40)
            tab_rsp_st.append(tab_i_rsp)
            tab_coeffs_st.append(tab_i_coeffs)
            tab_elines_st.append(tab_i_elines)
            tab_PM_st.append(tab_i_PM)


        tab_rsp_st = tab_rsp_st.finish()
        tab_coeffs_st = tab_coeffs_st.finish()
        tab_elines_st = tab_elines_st.finish()
        tab_PM_st = tab_PM_st.finish()
        ####################################################################################
        # Now we propagate the velocity map for the remaining spaxels with low stellar S/N
        ####################################################################################
        
        #############################################################################
        # We create the interpolated RSP and coefficients tables for the remaining spaxels
        #############################################################################        
        tab_rsp_interp, tab_coeffs_interp = interpolate_rsp_coeffs(
            tab_PT_st=tab_PT_st,
            tab_rsp_st=tab_rsp_st,
            tab_coeffs_st=tab_coeffs_st,
            tab_PT=tab_PT,
            method="spline",
            smoothing=0,
            decimals=8,
             min_spline_points=10,
            k=4,
            power=2.0,
            verbose=args.verbose
        )


        tab_rsp_interp, tab_coeffs_interp = preserve_rsp_coeffs_samples(
            tab_PT_st,
            tab_rsp_st,
            tab_coeffs_st,
            tab_PT,
            tab_rsp_interp,
            tab_coeffs_interp
        )

        #####################################################
        # Comparison plots if required
        #####################################################

        if (args.do_plots==1):
            vmin = args.redshift[2] * __c__
            vmax = args.redshift[3] * __c__
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12.5, 6))
            ax[0].scatter(tab_PT_st['ra'], tab_PT_st['dec'], c = tab_rsp_st['z']*__c__, \
                s= 150, cmap='Spectral', vmin=vmin, vmax=vmax, alpha = 0.5 , edgecolor='none')
            ax[1].scatter(tab_PT['ra'], tab_PT['dec'], c = tab_rsp_interp['z']*__c__, \
                s= 150, cmap='Spectral', vmin=vmin, vmax=vmax, alpha = 0.5 , edgecolor='none')
            ax[0].scatter(tab_PT['ra'], tab_PT['dec'], color='None', alpha = 0.5 , s = 150, edgecolor='Black')
            ax[1].scatter(tab_PT['ra'], tab_PT['dec'], color='None', alpha = 0.5 , s = 150,edgecolor='Black')
            fig.savefig(os.path.join(args.output_path, f'vel_map_interp_{args.label}.png'), dpi=300)
            plt.close(fig)
        #plt.show()

        print("##########################################################################")
        print("# End fitting the RSS spectra with bright stellar components with RSPs ##")
        print("##########################################################################")


    if (args.verbose==True):
        print("##############################################")
        print("# Interpolated RSP and coefficients tables ###")
        print("##############################################")
        print(tab_rsp_interp.colnames)
        print(tab_coeffs_interp.colnames)
        print(tab_rsp_interp[0:5])
        print(tab_coeffs_interp[0:108])


    # Gas-velocity map from the original RSS before the full EL fitting pass.
    gas_map = None
    gas_fit_widths = np.full(len(tab_PT), np.nan)
    pek_map_bounds = None
    hdu_gas_seeds = None
    if str_to_bool(getattr(args, 'gas_map_enabled', True)):
        print('# Gas-velocity prepass: [NII] 6548 to [SII] 6731')
        gas_map = estimate_rss_gas_velocity_map(
            wl__w, rss_flux, rss_eflux, LSF_rss, tab_el, tab_PT,
            np.asarray(tab_rsp_interp['z'], float), args,
            bad_pixels=bad_pixels, integrated_gas_z=z_gas,
            integrated_lines=tab_m_best if weighted_halpha else None,
            spatial_search_lines=configured_strong_lines)
        if 'spatial_anchor' in gas_map:
            usable = (gas_map['spatial_anchor'] | gas_map['spatial_supported'])
            center = gas_map['z_gas_interpolated'] * 299792.458
            narrow = usable & np.isfinite(center)
            gas_fit_widths[narrow] = original_width * fraction
            pek_map_bounds = np.column_stack((center - gas_fit_widths,
                                              center + gas_fit_widths))
            seeds = tab_PT[['id', 'ra', 'dec']].copy()
            seeds['rss_row'] = np.arange(len(seeds))
            for name in ('z_gas_measured', 'z_gas_interpolated', 'source',
                         'sn_gas', 'peak_wave', 'peak_flux', 'neighbor_z',
                         'spatial_anchor', 'spatial_rejected', 'spatial_supported'):
                seeds[name] = gas_map[name]
            for name in ('neighbor_peak_flux', 'neighbor_velocity_std', 'neighbor_peak_flux_std',
                         'z_before_halpha_guard', 'halpha_identity_replaced',
                         'halpha_flux_guess', 'halpha_peak_sn',
                         'neighbor_halpha_flux_guess', 'neighbor_halpha_flux_std',
                         'spatial_rejected_iteration'):
                if name in gas_map:
                    seeds[name] = gas_map[name]
            if 'neighbor_velocity_std' in seeds.colnames:
                seeds['neighbor_velocity_std'].unit = 'km/s'
            seeds['peak_wave'].unit = 'Angstrom'
            seeds['raw_velocity'] = seeds['z_gas_measured'] * 299792.458
            seeds['seed_velocity'] = seeds['z_gas_interpolated'] * 299792.458
            seeds['raw_velocity'].unit = seeds['seed_velocity'].unit = 'km/s'
            seeds['seed_minus_integrated'] = (seeds['z_gas_interpolated'] - z_gas) * 299792.458
            seeds['seed_minus_integrated'].unit = 'km/s'
            seeds['fit_halfwidth'] = gas_fit_widths
            seeds['fit_halfwidth'].unit = 'km/s'
            hdu_gas_seeds = fits.BinTableHDU(seeds, name='GAS_SPATIAL_SEED')
            if np.isfinite(z_gas):
                hdu_gas_seeds.header['GASZINT'] = (float(z_gas), 'Integrated gas redshift')
        sources = np.asarray(gas_map['source']).astype(str)
        n_measured = int(np.count_nonzero(sources == 'measured'))
        n_halpha_only = int(np.count_nonzero(sources == 'halpha_only'))
        n_direct = n_measured + n_halpha_only
        n_interpolated = int(np.count_nonzero(sources == 'interpolated'))
        n_stellar = int(np.count_nonzero(sources == 'stellar'))
        print(f'# Gas-velocity prepass completed: {len(tab_PT)} fibers')
        measured_label = 'Halpha-primary' if weighted_halpha else 'multi-line'
        print(f'# Gas redshifts measured ({measured_label}): {n_measured}; '
              f'Halpha-only: {n_halpha_only}; '
              f'spatially interpolated: {n_interpolated}; '
              f'stellar-map fallback: {n_stellar}')
        if n_direct:
            direct = (sources == 'measured') | (sources == 'halpha_only')
            delta_v = 299792.458 * (
                np.asarray(gas_map['z_gas_measured'], float)[direct]
                - np.asarray(tab_rsp_interp['z'], float)[direct])
            delta_v = delta_v[np.isfinite(delta_v)]
            if delta_v.size:
                print(f'# Direct gas minus stellar velocity (km/s): '
                      f'median={np.median(delta_v):.2f}, '
                      f'5th/95th percentile='
                      f'{np.percentile(delta_v, 5):.2f}/'
                      f'{np.percentile(delta_v, 95):.2f}')
            direct_sn = np.asarray(gas_map['sn_gas'], float)[direct]
            direct_sn = direct_sn[np.isfinite(direct_sn)]
            if direct_sn.size:
                sn_label = ('Supporting peak S/N' if 'spatial_anchor' in gas_map
                            else 'Weakest qualifying matched gas-line S/N')
                if weighted_halpha:
                    sn_label = 'Matched Halpha S/N'
                print(f'# {sn_label}: '
                      f'median={np.median(direct_sn):.2f}, '
                      f'min={np.min(direct_sn):.2f}, '
                      f'max={np.max(direct_sn):.2f}')
        if n_direct == len(tab_PT):
            print('# Gas-map interpolation not needed: all fibers have '
                  'qualifying direct gas-redshift estimates')
        elif n_direct == 0 and 'spatial_anchor' in gas_map:
            print('# Spatial gas map has no direct estimates; using the existing unseeded fit path')
        elif n_direct == 0:
            print('# Gas-map interpolation unavailable: no anchors; '
                  'using the interpolated stellar-redshift map')
        else:
            print(f'# Gas-map spatial interpolation used for '
                  f'{n_interpolated} fibers')
        print('# Full-RSS gas-velocity mode: '
              + ('fixed' if str_to_bool(getattr(args, 'gas_map_fixed_velocity', False))
                 else 'initial guess'))

    ##############################################################################
    # START: Fitting the full RSS spectra using the interpolated RSPs and coefficients
    ##############################################################################

    _mem.report('before_full_rss', arrays={'rss_flux': rss_flux, 'rss_eflux': rss_eflux, 'LSF_rss': LSF_rss, 'bad_pixels': bad_pixels, 'tab_rsp_interp': tab_rsp_interp, 'tab_coeffs_interp': tab_coeffs_interp}, sps=SPS)
    print("##############################################")
    print("# Start fitting full RSS spectra with interpolated RSPs and coefficients ##")
    print("##############################################")

    if multicomp_masks is not None:
        for i, instrument in enumerate(mask_lsf):
            reference_mask[i] |= catalogue_prior_mask(
                wl__w, instrument, configured_strong_lines['wl'], float(args.redshift[0]))
            if gas_map is not None:
                reference_mask[i] |= catalogue_prior_mask(
                    wl__w, instrument, configured_strong_lines['wl'], gas_map['z_gas_interpolated'][i])
        multicomp_masks |= reference_mask
        args.multicomp_v0_pixels_unmasked = assert_mask_superset(
            reference_mask, multicomp_masks)
        band = (wl__w >= 6500.) & (wl__w <= 6800.)
        if band.any():
            args.multicomp_mask_fraction_v0 = float(np.median(np.mean(reference_mask[:, band], axis=1)))
            args.multicomp_mask_fraction_v1 = float(np.median(np.mean(multicomp_masks[:, band], axis=1)))
        else:
            args.multicomp_mask_fraction_v0 = args.multicomp_mask_fraction_v1 = np.nan
        print(f'# V0 continuum pixels unmasked in V1: {args.multicomp_v0_pixels_unmasked}')
        # Append only the diagnostics to the original configuration snapshot.
        info_table = Table(hdu_info.data)
        rows = {key: value for key, value in vars(args).items()
                if key.startswith('multicomp_') and key not in info_table['param']}
        info_table = tab_vstack([info_table, dap_info_table(rows)])
        hdu_info = fits.BinTableHDU(info_table,name='INFO')

    tab_rsp = TableAccumulator(batch_size=64)
    tab_coeffs = TableAccumulator(batch_size=64)
    tab_elines = TableAccumulator(batch_size=64)
    tab_PM = TableAccumulator(batch_size=64)
    tab_fe = TableAccumulator(batch_size=64)
    output_model = None
    model_storage = None
    write_rss_model = dump_model == True
    reserve_primary = write_rss_model and output_profile == 'full'
    extra_capacity = (
        int(secondary) + 2 * int(str_to_bool(getattr(args, 'multicomp_refine', False)))
        + int(args.multicomp_forced) + int(reserve_primary)
    )
    gas_spectra_for_pek = None
    halpha_velocity_checks = []  # in-memory diagnostics, no files
    nspec = len(rss_flux)
    if getattr(args, 'fit_PEK', True):
        gas_spectra_for_pek = np.empty((nspec, len(wl__w)), dtype=float)
    preliminary_prior = getattr(args, 'gas_prior_redshift', None)
    classify_preliminary_np = (
        secondary and two_settings['multicomp_fit_mode'] == 'sequential'
        and preliminary_prior is not None and gas_map is not None
        and multicomp_masks is not None
    )
    if classify_preliminary_np:
        from lvmdap.two_component import keep_preliminary_primary, primary_component_choice

        preliminary_prior_kms = float(preliminary_prior) * 299792.458
        preliminary_half_range = float(args.gas_map_velocity_half_range_kms)
        preliminary_bounds = (
            preliminary_prior_kms - preliminary_half_range,
            preliminary_prior_kms + preliminary_half_range,
        )
        preliminary_seeds = gas_map['z_gas_interpolated'] * 299792.458
        preliminary_seeds = np.where(
            np.isfinite(preliminary_seeds), preliminary_seeds, preliminary_prior_kms)

    if stage1: rss_start = perf_counter()
    parallel_stellar = stellar_workers > 1 and nspec > 1
    stellar_master = SPS

    def fit_rss_fiber(i):
        """Fit the DAP measurements for a single science RSS row.

        Uses the per-row stellar interpolation, gas seed and masks prepared for the exposure.

        Parameters
        ----------
        i : int
            Zero-based spectrum index in the current batch.

        Returns
        -------
        tuple
            Measurement tables, spectral model data and header, and fiber fit diagnostics.
        """
        nonlocal SPS
        f__w, ef__w = rss_flux[i], rss_eflux[i]
        master = copy_stellar_fit(stellar_master) if parallel_stellar else SPS
        instrument = np.where(
            np.isfinite(LSF_rss[i]) & (LSF_rss[i] > 0), LSF_rss[i], lsf_mean)
        np_monte_carlo = True
        if classify_preliminary_np:
            primary, second, _, fallback, _, _ = primary_component_choice(
                multicomp_velocities[i], multicomp_kinds[i], multicomp_scores[i],
                preliminary_seeds[i], wl__w, instrument, preliminary_bounds, mw_bounds)
            np_monte_carlo = keep_preliminary_primary(primary, np.isfinite(second), fallback)

        with fiber_random_state(2, i):
            result = fit_individual_rss_spectrum_or_adopt_result(
                wl=wl__w,
                flux=f__w,
                eflux=ef__w,
                lsf=instrument,
                tab_PT=tab_PT,
                i_fib=i,
                tab_el=tab_el,
                continuum_lines=configured_strong_lines,
                el_clusters=el_clusters,
                gas_velocity_search_lines=configured_strong_lines,
                hdr_flux=hdr_flux,
                args_copy=args,
                z_guess=args.redshift[0],
                z_gas_input=(float(gas_map['z_gas_interpolated'][i])
                             if gas_map is not None and
                             np.isfinite(gas_map['z_gas_interpolated'][i]) else None),
                gas_velocity_fixed=str_to_bool(getattr(args, 'gas_map_fixed_velocity', False)),
                gas_fit_halfwidth=(gas_fit_widths[i] if np.isfinite(gas_fit_widths[i]) else None),
                plot=args.plot,
                adopt_st_z = True,
                SN_cut_st_z=SN_CUT_ST,
                SPS_master=master,
                verbose=args.verbose,
                fit_NP=True,
                np_direct_names=True,
                np_monte_carlo=np_monte_carlo,
                fit_PM=True,
                tab_rsp_adopt=tab_rsp_interp,
                tab_coeffs_adopt=tab_coeffs_interp,
                bad_pixel_mask=bad_pixels[i],
                continuum_mask=None if multicomp_masks is None else multicomp_masks[i],
                empirical_errors = empirical_errors,
                pm_strong_clusters=pm_strong_clusters,
            )
        fitted_sps = result[-1]
        if not parallel_stellar:
            SPS = fitted_sps
        fiber_model = result[5][0]
        return (*result[:5], fiber_model.data, fiber_model.header,
                fitted_sps.spectra['model_ssp_min'])

    for i, result in enumerate(fiber_results(fit_rss_fiber, nspec, stellar_workers, 'preliminary_RSS_stellar_NP_PM')):
        (tab_i_rsp, tab_i_coeffs, tab_i_elines, tab_i_PM, tab_i_fe,
         model_fiber, last_fiber_model_header, fitted_stellar) = result
        f__w, ef__w = rss_flux[i], rss_eflux[i]
        if _mem.enabled() and (i % _mem.every() == 0 or i+1 == nspec):
            _mem.report(f'before_rss_fiber_{i+1}_of_{nspec}',
                lists={'output_model': output_model,
                       'gas_spectra_for_pek': gas_spectra_for_pek,
                       'tab_rsp': tab_rsp, 'tab_coeffs': tab_coeffs,
                       'tab_elines': tab_elines, 'tab_PM': tab_PM, 'tab_fe': tab_fe},
                sps=SPS)
        if (args.verbose==True):
            print(f"\n### EL Fitting spaxel {i+1}/{nspec} (ID: {tab_PT['id'][i]})")
        else:
            print_progress_bar(i, nspec, label="EL fit progress", bar_width=40)

        if _mem.enabled() and (i % _mem.every() == 0 or i+1 == nspec):
            _mem.report(f'after_fit_before_retain_{i+1}_of_{nspec}',
                arrays={'last_model_hdu': model_fiber},
                lists={'output_model': output_model,
                       'gas_spectra_for_pek': gas_spectra_for_pek,
                       'tab_rsp': tab_rsp, 'tab_PM': tab_PM, 'tab_fe': tab_fe},
                sps=SPS)
        if (gas_map is not None and
                str_to_bool(getattr(args, 'gas_map_compare_halpha', True))):
            v_gas = float(gas_map['z_gas_interpolated'][i])*299792.458
            sigma_ha = (float(tab_i_PM['disp_Halpha_6562.85_pm'][0])
                        if 'disp_Halpha_6562.85_pm' in tab_i_PM.colnames
                        else np.nan)
            diag = compare_halpha_fixed_refined(
                wl__w,
                np.asarray(f__w, float) -
                np.asarray(fitted_stellar, float),
                ef__w, LSF_rss[i], v_gas,
                velocity_range=30.0, sigma_observed=sigma_ha,
                bad_pixel_mask=bad_pixels[i])
            halpha_velocity_checks.append((v_gas, diag))
        tab_rsp.append(tab_i_rsp)
        tab_coeffs.append(tab_i_coeffs)
        tab_elines.append(tab_i_elines)
        tab_PM.append(tab_i_PM)
        tab_fe.append(tab_i_fe)
        # Keep FIT3D/RSP/PEK calculations in their original precision;
        # store each completed MODEL fiber as float32 to halve cube RAM.
        if output_model is None:
            if extra_capacity:
                model_storage = np.empty(
                    (9 + extra_capacity, nspec, model_fiber.shape[1]), dtype=np.float32)
                output_model = model_storage[:model_fiber.shape[0]]
            else:
                output_model = np.empty((nspec, *model_fiber.shape), dtype=np.float32).swapaxes(0, 1)
        output_model[:, i, :] = model_fiber
        if gas_spectra_for_pek is not None:
            # PEK uses the final stellar model; res_ssp can be stale.
            gas_spectra_for_pek[i] = (np.asarray(f__w, float) -
                                      np.asarray(fitted_stellar, float))
        if _mem.enabled() and (i % _mem.every() == 0 or i+1 == nspec):
            _mem.report(f'rss_fiber_{i+1}_of_{nspec}',
                arrays={'last_model_hdu': model_fiber, 'fitted_flux': f__w,
                        'fitted_eflux': ef__w, 'lsf_row': LSF_rss[i]},
                lists={'output_model': output_model,
                       'gas_spectra_for_pek': gas_spectra_for_pek,
                       'tab_rsp': tab_rsp, 'tab_coeffs': tab_coeffs,
                       'tab_elines': tab_elines, 'tab_PM': tab_PM, 'tab_fe': tab_fe},
                sps=SPS)


    if halpha_velocity_checks:
        checks = [(v, d) for v, d in halpha_velocity_checks
                  if np.isfinite(d['chi2_fixed']) and np.isfinite(d['chi2_refined'])]
        print(f'# Halpha fixed/refined velocity diagnostics (in memory): '
              f'{len(checks)}/{len(halpha_velocity_checks)} valid fibers')
        if checks:
            delta_v = np.array([d['velocity_refined']-v for v, d in checks])
            delta_chi2 = np.array([d['chi2_fixed']-d['chi2_refined']
                                   for _, d in checks])
            f_fixed = np.array([d['flux_ha_fixed'] for _, d in checks])
            f_free = np.array([d['flux_ha_refined'] for _, d in checks])
            print(f'# Halpha refined minus gas-map velocity [km/s]: '
                  f'median={np.median(delta_v):.2f}, '
                  f'5th/95th={np.percentile(delta_v, 5):.2f}/'
                  f'{np.percentile(delta_v, 95):.2f}')
            print(f'# Halpha fixed minus refined chi2: '
                  f'median={np.median(delta_chi2):.3g}; '
                  f'fixed/refined median flux={np.median(f_fixed):.3g}/'
                  f'{np.median(f_free):.3g}')
            print('# Halpha comparison is diagnostic only: no second PM pass')

    if gaia_enabled:
        from lvmdap import gaia_live

        gaia_flags, gaia_hdus, gaia_metadata = append_gaia(output_model[1])
        hdu_info = fits.BinTableHDU(
            tab_vstack([Table(hdu_info.data), gaia_metadata]), name='INFO')

    _mem.report('after_rss_fits_before_stack', arrays={'rss_flux': rss_flux}, lists={'output_model': output_model, 'gas_spectra_for_pek': gas_spectra_for_pek, 'tab_rsp': tab_rsp, 'tab_coeffs': tab_coeffs, 'tab_elines': tab_elines, 'tab_PM': tab_PM, 'tab_fe': tab_fe}, sps=SPS)
    if stage1: stage_times['preliminary_RSS_stellar_NP_PM'] += perf_counter()-rss_start
    tab_rsp = tab_rsp.finish()
    tab_coeffs = tab_coeffs.finish()
    tab_elines = tab_elines.finish()
    tab_fe = tab_fe.finish()
    tab_PM = tab_PM.finish()

    ########################################################################
    # START: Interpolating the velocity map of the emission lines for the spaxels with low S/N
    ########################################################################





    vel_Ha = tab_PM[f'vel_{label_strongest_line}_pm']
    disp_Ha = tab_PM[f'disp_{label_strongest_line}_pm']
    SN_Ha = tab_PM[f'flux_{label_strongest_line}_pm']/tab_PM[f'e_flux_{label_strongest_line}_pm']
    vel_mask_Ha = (np.asarray(SN_Ha > args.SN_CUT, bool)
                   & np.isfinite(vel_Ha) & np.isfinite(disp_Ha)
                   & (np.asarray(disp_Ha) > 0)
                   & np.isfinite(tab_PT['ra']) & np.isfinite(tab_PT['dec']))
    if np.sum(vel_mask_Ha) >= 4:
        # Preserve the spline map introduced in dap(8).py.
        try:
            vel_map_Ha_interp = interp2d_scattered(
                tab_PT['ra'][vel_mask_Ha], tab_PT['dec'][vel_mask_Ha],
                vel_Ha[vel_mask_Ha], tab_PT['ra'], tab_PT['dec'],
                method='spline', smoothing=0)
            disp_map_Ha_interp = interp2d_scattered(
                tab_PT['ra'][vel_mask_Ha], tab_PT['dec'][vel_mask_Ha],
                disp_Ha[vel_mask_Ha], tab_PT['ra'], tab_PT['dec'],
                method='spline', smoothing=0)
        except (ValueError, RuntimeError):
            vel_map_Ha_interp, disp_map_Ha_interp = interpolate_ha_kinematics(
                tab_PT, tab_PM, sn_cut=float(args.SN_CUT),
                line_key=label_strongest_line)
    elif np.any(vel_mask_Ha):
        # The spline requires sufficient anchors; use linear/nearest interpolation.
        vel_map_Ha_interp, disp_map_Ha_interp = interpolate_ha_kinematics(
            tab_PT, tab_PM, sn_cut=float(args.SN_CUT),
                line_key=label_strongest_line)
    else:
        vel_map_Ha_interp = vel_Ha.copy()
        disp_map_Ha_interp = disp_Ha.copy()
    # A spline may extrapolate invalid or nonphysical values: replace only those.
    vel_map_Ha_interp = np.asarray(vel_map_Ha_interp, dtype=float)
    disp_map_Ha_interp = np.asarray(disp_map_Ha_interp, dtype=float)
    if (np.any(~np.isfinite(vel_map_Ha_interp)) or
            np.any(~np.isfinite(disp_map_Ha_interp) | (disp_map_Ha_interp <= 0))):
        v_fallback, s_fallback = interpolate_ha_kinematics(
            tab_PT, tab_PM, sn_cut=float(args.SN_CUT),
                line_key=label_strongest_line)
        bad_v = ~np.isfinite(vel_map_Ha_interp)
        bad_s = ~np.isfinite(disp_map_Ha_interp) | (disp_map_Ha_interp <= 0)
        vel_map_Ha_interp[bad_v] = v_fallback[bad_v]
        disp_map_Ha_interp[bad_s] = s_fallback[bad_s]

    




    _mem.report('after_rss_table_stack', arrays={'tab_rsp': tab_rsp, 'tab_coeffs': tab_coeffs, 'tab_elines': tab_elines, 'tab_PM': tab_PM, 'tab_fe': tab_fe}, lists={'output_model': output_model, 'gas_spectra_for_pek': gas_spectra_for_pek}, sps=SPS)
    # Apply the ORIGINAL mask to every plane only AFTER all computations.
    if output_model is None or output_model.shape[1:] != bad_pixels.shape:
        raise ValueError(f'MODEL shape {getattr(output_model, "shape", None)} is inconsistent '
                         f'with MASK shape {bad_pixels.shape}')
    output_model[:, bad_pixels] = np.nan

#    print(tab_rsp_interp.colnames)
#    print(tab_coeffs_interp.colnames)
#    print(tab_rsp_interp[0:5])
#    print(tab_coeffs_interp[0:108])
#    print(tab_elines.colnames)
#    print(tab_elines[0:20])
#    print(tab_fe.colnames)
#    print(tab_fe[0:20])
#    print(tab_PM.colnames)
#    print(tab_PM[0:20])



    _mem.report('after_model_cube', arrays={'output_model': output_model, 'rss_flux': rss_flux, 'rss_eflux': rss_eflux}, lists={'gas_spectra_for_pek': gas_spectra_for_pek})
    # PEK: SciPy refinement of PM using PM/NP error-defined kinematic bounds.
    # Reuse the Halpha velocity/dispersion maps computed immediately above.
    if stage1: pek_start = perf_counter()
    tab_PEK = None
    pek_model = None
    if getattr(args, 'fit_PEK', True):
        tab_PEK, pek_model = fit_pek_rss(
            gas_spectrum=gas_spectra_for_pek,
            error_spectrum=rss_eflux,
            vel_interp=vel_map_Ha_interp,
            disp_interp=disp_map_Ha_interp,
            tab_el=tab_el,
            tab_PM=tab_PM,
            tab_fe=tab_fe,
            reference_line=label_strongest_line,
            fixed_velocity=(gas_map['z_gas_interpolated'] * 299792.458
                            if gas_map is not None and
                            str_to_bool(getattr(args, 'gas_map_fixed_velocity', False))
                            else None),
            wl=wl__w,
            lsf_spectrum=LSF_rss,       # per-fiber Gaussian sigma [Angstrom]
            map_velocity_bounds=pek_map_bounds,
            restart_velocity=(gas_map['z_gas_interpolated'] * 299792.458
                              if pek_map_bounds is not None
                              and str_to_bool(getattr(args, 'pek_halpha_restart', False))
                              else None),
            bad_pixel_mask=bad_pixels,
            velocity_tolerance=getattr(args, 'pek_velocity_tolerance', None),
            dispersion_tolerance=getattr(args, 'pek_dispersion_tolerance', None),
            velocity_start=args.pek_velocity_start,
            np_weighted_halfwidth=args.pek_np_weighted_halfwidth,
            flux_lower_nsigma=getattr(args, 'pek_flux_lower_nsigma', None),
            fit_padding=float(getattr(args, 'pek_fit_padding', 20.0)),
            max_cluster_span=float(getattr(args, 'pek_max_cluster_span', 75.0)),
            max_adjacent_distance=float(getattr(args, 'pek_max_adjacent_distance', 25.0)),
            verbose=args.verbose, fiber_workers=fiber_workers,
            sigma_max_kms=float(args.sigma[3]), sigma_gas=float(args.sigma_gas),
            line_window_n_sigma=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
            fit_validity_n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)),
        )
        add_emission_fit_quality(
            tab_PEK, wl__w, gas_spectra_for_pek, pek_model,
            rss_eflux, bad_pixel_mask=bad_pixels, suffix='_pek')
        add_gas_sigma_kms(tab_PEK, wl__w, LSF_rss, suffix='_pek')
        tab_PEK_B, tab_PEK_R, tab_PEK_I = split_fe_table(
            tab_PEK, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)

    # PEK has finished both fitting and computing per-line quality metrics.
    # No later stage needs these full-resolution gas residual spectra.
    if stage1: stage_times['preliminary_PEK'] += perf_counter()-pek_start
    del gas_spectra_for_pek
    _mem.report('after_pek_input_release', arrays={'pek_model': pek_model})

    #################################################################################
    # Writting DAP file
    #################################################################################
    if (args.verbose==True):
        print("##############################################")
        print("# Writing output DAP file           ##########")
        print("##############################################")


    # Restored from the pre-2.0 legacy outputs: LSF-deconvolved velocity
    # dispersions, stored per line in the existing wide NP/PM FITS tables.
    # Unlike the old block below exit(0), this uses each fiber's actual LSF
    # at the observed wavelength and does not fabricate resolved dispersions.
    add_gas_sigma_kms(tab_fe, wl__w, LSF_rss, suffix='')
    add_gas_sigma_kms(tab_PM, wl__w, LSF_rss, suffix='_pm')

    # Select BEST on common pixels; jointly fitted clusters share one winning
    # method per fiber, while isolated lines remain independent.
    # One shared gas-spectrum temporary is used for both common-window BEST
    # selection and final BEST QA, then released immediately.  The three
    # candidate methods are scored with local 1-D models, not duplicate RSS cubes.
    if stage1: best_start = perf_counter()
    best_input_gas = np.asarray(rss_flux, dtype=float) - output_model[1]
    tab_best = select_best_emission_lines(
        tab_el, tab_fe, tab_PM, tab_PEK,
        wl=wl__w, gas_spectrum=best_input_gas, error_spectrum=rss_eflux,
        bad_pixel_mask=bad_pixels, el_clusters=el_clusters,
        retain_partial=args.retain_partial)
    second_tables = {}
    second_model = None
    rss_pilot_qa = {}
    if stage1:
        stage_times['preliminary_BEST'] += perf_counter()-best_start
        from lvmdap.two_component import run_two_component, pick_pair, pick_cloud_pair, mw_result, mw_lsr_outside
        from lvmdap.multicomp_continuum import scan_before_continuum
        stage_lsf = np.where(np.isfinite(LSF_rss) & (LSF_rss>0),LSF_rss,lsf_mean)
        seeds = (gas_map['z_gas_interpolated'] * 299792.458 if gas_map is not None
                 else np.full(len(tab_PT),float(args.redshift[0])*299792.458))
        gas_prior = getattr(args,'gas_prior_redshift',None)
        if gas_prior is None:
            gas_prior = float(args.redshift[0])
        prior_kms = float(gas_prior)*299792.458
        half_range = float(args.gas_map_velocity_half_range_kms)
        if not np.isfinite(half_range) or half_range<=0:
            raise ValueError('Stage 1 requires a positive finite gas-prior half-width')
        primary_bounds = prior_kms-half_range,prior_kms+half_range
        seeds = np.where(np.isfinite(seeds),seeds,prior_kms)
        args.primary_gas_prior_min_kms,args.primary_gas_prior_max_kms = primary_bounds
        if multicomp_masks is None:
            multicomp_velocities = np.full((len(tab_PT),3),np.nan)
            multicomp_kinds = np.zeros(multicomp_velocities.shape,bool)
            multicomp_scores = multicomp_velocities.copy()
        _mem.report('before_component_loop', arrays={
            'rss_flux': rss_flux, 'rss_eflux': rss_eflux, 'LSF_rss': LSF_rss,
            'bad_pixels': bad_pixels, 'output_model': output_model,
            'best_input_gas': best_input_gas, 'pek_model': pek_model,
            'tab_rsp': tab_rsp, 'tab_coeffs': tab_coeffs,
            'tab_fe': tab_fe, 'tab_PM': tab_PM, 'tab_PEK': tab_PEK, 'tab_best': tab_best,
        })
        component_start = perf_counter()
        changed,second_tables,second_model,tallies,keys = run_two_component(
            wl__w,best_input_gas,rss_eflux,stage_lsf,output_model[1],bad_pixels,
            tab_el,configured_strong_lines,tab_PT,hdr_flux,args,(tab_fe,tab_PM,tab_PEK),
            multicomp_velocities,multicomp_kinds,multicomp_scores,seeds,el_clusters,
            bounds=primary_bounds,elapsed=stage_times,best_table=tab_best,pilot_qa=rss_pilot_qa,
            mw_bounds=mw_bounds, fiber_np=True, fiber_workers=fiber_workers)
        _mem.report('after_component_loop', arrays={
            'output_model': output_model, 'best_input_gas': best_input_gas,
            'second_model': second_model, 'tab_best': tab_best,
            'secondary_BEST': second_tables.get('BEST'),
        })
        print(f'# Stage 1 BEST rows updated in place: {changed}')
        stage_times['component_loop_total'] += perf_counter()-component_start
        args.primary_seed_fallback_n = int(np.count_nonzero(tab_PT['primary_seed_fallback']))
        output_start = perf_counter()
        if changed:
            from lvmdap.strong_priority import rebuild_model
            for table,suffix in ((tab_fe,''),(tab_PM,'_pm'),(tab_PEK,'_pek')):
                add_gas_sigma_kms(table,wl__w,stage_lsf,suffix=suffix)
                fitted_model = rebuild_model(wl__w,table,suffix)
                if suffix == '':
                    output_model[6] = fitted_model
                elif suffix == '_pm':
                    output_model[7] = fitted_model
                else:
                    pek_model = fitted_model
        del changed
        stage_times['model_and_BEST_assembly'] += perf_counter()-output_start
        args.blend_lines_n = int(tallies.sum())
        args.blend_affected_lines = ','.join(k for k,n in zip(keys,tallies) if n)
        if secondary:
            print('# Stage 1 negative control: scanning sign-reversed stellar-subtracted RSS')
            negative_start = perf_counter()
            negative_signal,neg_multi,neg_ha,ms,hs = scan_before_continuum(
                wl__w,best_input_gas,rss_eflux,bad_pixels,stage_lsf,configured_strong_lines['wl'],
                gas_prior*299792.458,half_range=args.multicomp_scan_half_range_kms,
                halpha_sn=args.multicomp_scan_sn_cut,return_scores=True, negate=True, windows=cloud_windows)
            del negative_signal
            args.secondary_negative_input = 'observed_minus_stellar'
            args.secondary_negative_count = 0
            args.secondary_negative_halpha_only_count = 0
            for i, (multi,ha) in enumerate(zip(neg_multi,neg_ha)):
                cat=np.r_[multi,ha]
                active=np.flatnonzero(np.isfinite(cat))[:3]
                candidates = (cat[active], active>=len(multi), np.r_[ms[i],hs[i]**2][active],
                              seeds[i], wl__w, stage_lsf[i], primary_bounds)
                if mw_bounds is None:
                    _,negative,only,_ = pick_pair(*candidates)
                else:
                    _,negative,only,*_ = pick_cloud_pair(*candidates, mw_bounds)
                args.secondary_negative_count += int(np.isfinite(negative))
                args.secondary_negative_halpha_only_count += int(np.isfinite(negative) and only)
            stage_times['negative_control'] += perf_counter()-negative_start
            args.secondary_n_detected = int(np.count_nonzero(tab_PT['second']))
            nature = mw_result(str(getattr(args,'gas_prior_source','undetermined')))
            col = 'vel_Halpha_6562.85_best'
            mw_velocities = np.full(len(tab_PT),np.nan)
            if nature==1 and col in tab_best.colnames:
                mw_velocities[:] = tab_best[col]
            if nature==2 and 'BEST' in second_tables and col in second_tables['BEST'].colnames:
                mw_velocities[np.asarray(second_tables['BEST']['id_fib'],int)] = second_tables['BEST'][col]
            args.mw_vlsr_outside_n = (mw_lsr_outside(tab_PT,hdr_0,mw_velocities)
                                      if nature else np.nan)
        previous = Table(hdu_info.data)
        keys_new = ('blend_lines_n','blend_affected_lines','secondary_negative_count',
                    'secondary_negative_halpha_only_count','secondary_negative_input','secondary_n_detected','mw_vlsr_outside_n',
                    'primary_seed_fallback_n','primary_gas_prior_min_kms','primary_gas_prior_max_kms')
        info_rows = {key: getattr(args, key) for key in keys_new if hasattr(args, key)}
        hdu_info = fits.BinTableHDU(tab_vstack(
            [previous, dap_info_table(info_rows)]), name='INFO')
    step3_planes = []
    step3_hdus = []
    step3_info = {}
    if str_to_bool(getattr(args,'multicomp_refine',False)) or args.multicomp_forced:
        from lvmdap import step3_refine as step3
        if not secondary or args.multicomp_fit_mode!='sequential':
            raise ValueError('Step 3 requires sequential two-component fitting')
        step3_start = perf_counter()
        values = {k:getattr(args,k,d) for k,d in step3.DEFAULTS.items()}
        for key in ('multicomp_refine','multicomp_forced'):
            values[key]=str_to_bool(values[key])
        vars(args).update(values)
        xyz = step3.coordinates(tab_PT)
        sec = second_tables.get('BEST')
        rows = np.asarray(sec['id_fib'],int) if sec is not None else np.array([],int)
        prior_best = step3.spectrum_columns(tab_best,'_best',len(tab_PT),slice(None))
        prior_sec = step3.spectrum_columns(sec,'_best',len(tab_PT),rows)
        win,capped,record = step3.windows(xyz,prior_best,prior_sec,args)
        _cap_cloud_refinement(win, capped, prior_best, prior_sec, cloud_windows, tab_PT['MWCOMP'] if mw_bounds else None)
        step3_info.update(values,**record)
        if args.multicomp_refine:
            args.pek_flux_lower_nsigma = getattr(args, 'pek_flux_lower_nsigma', None)
            if args.pek_flux_lower_nsigma is None:
                args.pek_flux_lower_nsigma = 1.
            args.multicomp_scipy_experiment = str_to_bool(
                getattr(args, 'multicomp_scipy_experiment', True))
            args.multicomp_analytic_errors = True
            step3_info.update(
                **step3.joint_flux_calibration(args),
                joint_error_model='analytic_residual_scaled',
                multicomp_optimizer='scipy' if args.multicomp_scipy_experiment else 'grid',
                multicomp_method='bounded_joint', pek_flux_lower_nsigma=args.pek_flux_lower_nsigma)
            from lvmdap.flux_lower_bound import DEFINITION

            args.pek_flux_sigma_definition = DEFINITION
        if args.multicomp_refine:
            step3_planes.extend((
                ('gas_model_best_seq',create_best_emission_model(wl__w,tab_best)),
                ('gas_model_second_seq',second_model.copy()),
            ))
            _mem.report('before_joint_refine', arrays={
                'output_model': output_model, 'best_input_gas': best_input_gas,
                'second_model': second_model, 'tab_best': tab_best, 'secondary_BEST': sec,
            })
            qa=step3.refine(wl__w,best_input_gas,rss_eflux,bad_pixels,output_model[1],
                            tab_PT,tab_el,tab_best,tab_PEK,second_tables,prior_best,prior_sec,win,capped,args,lsf=stage_lsf)
            step3_hdus.append(fits.BinTableHDU(qa,name='REFINE_QA'))
            if sec is not None:
                second_model[rows]=create_best_emission_model(wl__w,sec)
            from lvmdap.strong_priority import rebuild_model
            add_gas_sigma_kms(tab_PEK,wl__w,stage_lsf,suffix='_pek')
            pek_model=rebuild_model(wl__w,tab_PEK,'_pek')
            tab_PEK_B,tab_PEK_R,tab_PEK_I=split_fe_table(tab_PEK,w_br=FIT_QUALITY_W_BR,w_ri=FIT_QUALITY_W_RI)
        if args.multicomp_forced:
            latest=create_best_emission_model(wl__w,tab_best)
            forced,model,record=step3.forced_fit(
                wl__w,best_input_gas-latest,rss_eflux,bad_pixels,stage_lsf,
                tab_PT,tab_el,prior_best,prior_sec,xyz,args, fiber_workers=fiber_workers)
            step3_info.update(record)
            forced_hdu=step3.status_hdu(forced,'FORCED_SEC')
            step3_hdus.append(forced_hdu)
            combined_best = combined_secondary_best(sec, forced, tab_PT)
            if combined_best is not None:
                second_tables['BEST'] = combined_best
            step3_planes.append(('gas_model_forced',model))
            del latest, model
        # Replace explicitly supplied Step 3 config rows with effective values.
        prior=Table(hdu_info.data)
        keep=np.array([k not in step3_info for k in prior['param']])
        rows=dap_info_table(step3_info)
        hdu_info=fits.BinTableHDU(tab_vstack([prior[keep],rows]),name='INFO')
        if args.multicomp_refine and 'pek_flux_sigma_definition' not in prior['param']:
            extra = dap_info_table({'pek_flux_sigma_definition': DEFINITION})
            hdu_info = fits.BinTableHDU(tab_vstack([Table(hdu_info.data), extra]), name='INFO')
        for k,value in step3_info.items():
            hdr_0['HIERARCH '+k]=str(value) if isinstance(value,float) and not np.isfinite(value) else value
        _mem.report('after_step3', arrays={
            'output_model': output_model, 'best_input_gas': best_input_gas,
            'second_model': second_model, 'tab_best': tab_best, 'secondary_BEST': sec,
        })
        stage_times['step3_total'] = perf_counter()-step3_start
    if secondary:
        detected = np.asarray(tab_PT['second'], dtype=bool)
        forced_only = 0
        if 'forced_status' in tab_PT.colnames:
            forced_only = np.count_nonzero(
                ~detected & np.isin(tab_PT['forced_status'], (2, 3)))
        print(f'# Secondary fits: {np.count_nonzero(detected)} detected, '
              f'{forced_only} forced-only, out of {len(tab_PT)} fibers')
    if stage1:
        del stage_lsf
    # Degenerate blend groups (opposite-sign fluxes cancelling beyond the noise)
    # are replaced by the aperture flux of the gas spectrum in the group window.
    from lvmdap.gas_width import correct_degenerate_best_groups
    from lvmdap.strong_priority import line_keys as _best_line_keys
    _anchor = (np.ma.asarray(tab_best['vel_Halpha_6562.85_best'], dtype=float).filled(np.nan)
               if 'vel_Halpha_6562.85_best' in tab_best.colnames
               else np.full(len(tab_best), np.nan))
    _prior = getattr(args, 'gas_prior_redshift', None)
    _prior = float(args.redshift[0] if _prior is None else _prior) * 299792.458
    _anchor = np.where(np.isfinite(_anchor), _anchor, _prior)
    n_degenerate = correct_degenerate_best_groups(
        tab_best, _best_line_keys(tab_el), wl__w, best_input_gas, rss_eflux, bad_pixels,
        np.where(np.isfinite(LSF_rss) & (LSF_rss > 0), LSF_rss, lsf_mean), _anchor,
        (float(args.sigma[3]), float(args.sigma_gas)),
        n_resolution=float(getattr(args, 'line_group_n_resolution', 3.0)),
        n_width=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
        n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)),
        min_visible=float(getattr(args, 'best_degenerate_min_visible', 0.1)))
    print(f'# BEST degenerate blend groups replaced by aperture flux: {n_degenerate}')
    gas_model_best = create_best_emission_model(wl__w, tab_best)
    add_best_global_quality(
        tab_best, wl__w, best_input_gas, gas_model_best, rss_eflux, bad_pixels)
    del best_input_gas
    tab_best_B, tab_best_R, tab_best_I = split_fe_table(
        tab_best, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    print(f'# BEST selected lines per method: ' + ', '.join(
        f'{method}={sum(np.count_nonzero(np.asarray(tab_best[c]) == method) for c in tab_best.colnames if c.startswith("best_method_"))}'
        for method in ('NP', 'PM', 'PEK')))

    add_weighted_np_velocities(
        tab_fe, tab_el, float(args.pek_max_cluster_span),
        float(args.pek_max_adjacent_distance))
    tab_fe_B, tab_fe_R, tab_fe_I = split_fe_table(tab_fe, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    tab_PM_B, tab_PM_R, tab_PM_I = split_fe_table(tab_PM, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    if tab_PEK is not None:
        # The component loop updates PEK in place: split it again, as NP and PM.
        tab_PEK_B, tab_PEK_R, tab_PEK_I = split_fe_table(
            tab_PEK, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI)
    if getattr(args, 'pek_flux_lower_nsigma', None) is not None:
        hdr_0['HIERARCH pek_flux_lower_nsigma'] = args.pek_flux_lower_nsigma
        hdr_0['PEKFSIG'] = args.pek_flux_sigma_definition
    hdr_0['SPLITBR'] = (FIT_QUALITY_W_BR, 'B/R table wavelength boundary [A]')
    hdr_0['SPLITRI'] = (FIT_QUALITY_W_RI, 'R/I table wavelength boundary [A]')
    hdr_0['RETPART'] = (args.retain_partial, 'BEST allows partial groups')
    hdr_0['DAP_SHA'] = dap_sha
    if getattr(args, 'pointing_note', None):
        hdr_0['PNTNOTE'] = (str(args.pointing_note)[:68], 'Pointing classification note')
    hdr_0['dap_ver']=dap_ver
    hdr_0['dap_date']=dap_date   
    if secondary:
        from lvmdap.two_component import mw_result
        mw_rule = str(getattr(args,'gas_prior_source','undetermined'))
        mw = mw_result(mw_rule)
        hdr_0['MWRESULT'] = mw
        hdr_0['MWRULE'] = mw_rule
    _stamp_pilot_header(hdr_0, args.do_pilot_fit, rss_pilot_qa)
    hdu_hdr_0 = fits.PrimaryHDU(header=hdr_0)
    avg_pt = tab_PT
    avg_tables = {'PT': tab_PT, 'RSP': tab_rsp, 'COEFFS': tab_coeffs,
                  'NP': tab_fe, 'PM': tab_PM, 'PEK': tab_PEK, 'BEST': tab_best}
    avg_quality_tables = {'NP': tab_fe, 'PM': tab_PM, 'PEK': tab_PEK, 'BEST': tab_best}
    avg_bad_pixels = bad_pixels
    avg_include = None
    if cleaned is not None and cleaned.any():
        avg_include = ~cleaned
        avg_pt = tab_PT[avg_include]
        ids = np.asarray(avg_pt['id'])
        avg_tables = {
            key: table[np.isin(table['id'], ids)] if table is not None else None
            for key, table in avg_tables.items()
        }
        avg_quality_tables = {key: avg_tables[key] for key in avg_quality_tables}
        avg_bad_pixels = bad_pixels | cleaned[:, None]
    # Averages of all scalar measurements with an associated error column.
    # COEFFS is split by template (rsp); source tables are not modified.
    tab_avg_param_stats = build_average_measurement_statistics_table(
        avg_pt, avg_tables,
        get_input_expnum(hdr_0, hdr_flux_org, tab_PT),
    )
    # Fit-quality columns have no paired e_* uncertainties, but should also
    # appear in both average-parameter products as fiber-averaged statistics.
    add_average_xsq_statistics(
        tab_avg_param_stats, avg_quality_tables)
    hdu_avg_param_stats = fits.BinTableHDU(
        tab_avg_param_stats, name='AVG_PARAM_STATS')
    hdu_avg_param_stats.header['COMMENT'] = (
        'Fiber mean, sample std and combined mean error per measured parameter')
    # Compare the masked mean RSS gas spectrum to NP, PM and (when
    # available) PEK gas models. This QA is stored in every RSS DAP file,
    # even when plots and separate model output are disabled.
    tab_avg_el_fit_qa = build_average_emission_quality_table(
        wl__w, np.asarray(rss_flux, float) - output_model[1],
        rss_eflux, avg_bad_pixels,
        {'np': output_model[6], 'pm': output_model[7],
         **({'pek': pek_model} if pek_model is not None else {}),
         'best': gas_model_best},
        tab_el, tab_m_PM)
    hdu_avg_el_fit_qa = fits.BinTableHDU(
        tab_avg_el_fit_qa, name='AVG_EL_FIT_QA')
    hdu_avg_el_fit_qa.header['COMMENT'] = (
        'Mean RSS gas-spectrum quality by line; NP, PM, PEK compared')
    hdu_info.header['REPLAY'] = replay_header
    if stage1: write_start = perf_counter()
    if getattr(args, 'in_cube', False):
        # Same measured scalar columns as the normal DAP, now arranged as
        # WCS-registered [parameter, y, x] image cubes. The integrated and
        # averaged products remain in their existing formats.
        parameter_tables = {
            'PT_MAP': tab_PT,
            'RSP': tab_rsp,
            'COEFFS': tab_coeffs,
            'NP_ELINES_B': tab_fe_B,
            'NP_ELINES_R': tab_fe_R,
            'NP_ELINES_I': tab_fe_I,
            'PM_ELINES_B': tab_PM_B,
            'PM_ELINES_R': tab_PM_R,
            'PM_ELINES_I': tab_PM_I,
        }
        if tab_PEK is not None:
            parameter_tables.update({
                'PEK_ELINES_B': tab_PEK_B,
                'PEK_ELINES_R': tab_PEK_R,
                'PEK_ELINES_I': tab_PEK_I,
            })
        parameter_tables.update({
            'BEST_ELINES_B': tab_best_B,
            'BEST_ELINES_R': tab_best_R,
            'BEST_ELINES_I': tab_best_I,
        })
        if second_tables:
            for method, table in second_tables.items():
                for band, band_table in zip(('B', 'R', 'I'), split_fe_table(table)):
                    parameter_tables[f'{method}_ELINES_{band}_SEC'] = band_table
        out_file_dap = os.path.join(
            args.output_path, f'{args.label}.cube.dap{fits_suffix}')
        write_dap_parameter_cubes(
            out_file_dap, args.lvm_file, tab_PT, parameter_tables,
            primary_header=hdr_0, info=hdu_info,
            avg_param_stats=tab_avg_param_stats,
            avg_el_fit_qa=tab_avg_el_fit_qa,
            bad_pixel_mask=bad_pixels, output_precision=args.output_float_precision,
            output_profile=output_profile, step3_hdus=step3_hdus,
        )
        print(f'# Wrote WCS-registered parameter cubes: {out_file_dap}')
    else:
        if gaia_enabled:
            gaia_pt = tab_PT.copy(copy_data=False)
            for key, values in gaia_flags.items():
                gaia_pt[key] = values
            hdu_PT = gaia_live.status_table(gaia_pt)
        else:
            hdu_PT = (step3.status_hdu(tab_PT,'PT') if step3_info
                      else fits.BinTableHDU(tab_PT,name='PT'))
        if secondary:
            hdu_PT.header['MWRESULT'] = mw
            hdu_PT.header['MWRULE'] = mw_rule
        hdu_RSP = fits.BinTableHDU(tab_rsp,name='RSP')
        hdu_COEFFS = fits.BinTableHDU(tab_coeffs,name='COEFFS')
        hdu_mask = fits.ImageHDU(data=input_mask, name='MASK')
        hdu_mask.header['COMMENT'] = 'Original DRP bitmask; nonzero marks a flagged pixel'
        hdu_badpix = fits.ImageHDU(data=bad_pixels.astype(np.uint8), name='BADPIX')
        hdu_badpix.header['COMMENT'] = 'Effective bad-pixel mask; 1=excluded/filled'
        hdu_dap = fits.HDUList([hdu_hdr_0, hdu_PT, hdu_RSP, hdu_COEFFS])
        for method, bands in (
            ('NP', (tab_fe_B, tab_fe_R, tab_fe_I)),
            ('PM', (tab_PM_B, tab_PM_R, tab_PM_I)),
        ):
            for band, table in zip(('B', 'R', 'I'), bands):
                hdu_dap.extend(split_fits_emission_hdus(
                    table, f'{method}_ELINES_{band}'))
        out_file_dap = os.path.join(args.output_path, f"{args.label}.dap{fits_suffix}")
        if tab_PEK is not None:
            for band, table in (('B', tab_PEK_B), ('R', tab_PEK_R), ('I', tab_PEK_I)):
                hdu_dap.extend(split_fits_emission_hdus(
                    table, f'PEK_ELINES_{band}'))
        for band, table in (('B', tab_best_B), ('R', tab_best_R),
                            ('I', tab_best_I)):
            hdu_dap.extend(split_fits_emission_hdus(
                table, f'BEST_ELINES_{band}'))
        if second_tables:
            for j,(method,table) in enumerate(second_tables.items()):
                for band,sub in zip(('B','R','I'),split_fe_table(table)):
                    for name in list(sub.colnames):
                        if name not in ('id','id_fib','fiberid','ID'):
                            sub.rename_column(name,name+'_sec')
                    hdu_dap.extend(split_fits_emission_hdus(sub,f'{method}_ELINES_{band}_SEC'))
                print_progress_bar(j,len(second_tables),label='Write Stage 1 secondary tables')
        if secondary:
            for hdu in hdu_dap:
                if '_ELINES_' in hdu.name:
                    hdu.header['MW'] = mw == (2 if '_SEC' in hdu.name else 1)
        hdu_dap.append(hdu_avg_el_fit_qa)
        hdu_dap.append(hdu_avg_param_stats)
        hdu_dap.append(hdu_mask)
        hdu_dap.append(hdu_badpix)
        if hdu_gas_seeds is not None:
            hdu_dap.append(hdu_gas_seeds)
        hdu_dap.extend(step3_hdus)
        if gaia_enabled:
            hdu_dap.extend(gaia_hdus)
        if step3_info:
            for key in ('forced_err_scale','forced_null_n'):
                if key in step3_info:
                    value=step3_info[key]
                    hdu_PT.header['HIERARCH '+key]=value if np.isfinite(value) else 'NaN'
        hdu_dap.append(hdu_info)
        write_dap_tables(dap_product_hdus(hdu_dap, output_profile),
                         out_file_dap, args.output_float_precision)

    if stage1: stage_times['DAP_assembly_and_write'] += perf_counter()-write_start

    # A standalone, compact summary with the same primary header as the
    # full DAP file.  Both the per-fiber X_sq statistics (AVG_PARAM_STATS)
    # and the fit quality of the averaged gas spectrum (AVG_EL_FIT_QA)
    # are retained, including all global NP/PM/PEK X_sq measurements.
    out_file_avg_dap = os.path.join(
        args.output_path, f"avg_{args.label}.dap{fits_suffix}")
    hdu_avg_dap = fits.HDUList([
        fits.PrimaryHDU(header=hdu_hdr_0.header.copy()),
        fits.BinTableHDU(tab_avg_param_stats, name='AVG_PARAM_STATS'),
        fits.BinTableHDU(tab_avg_el_fit_qa, name='AVG_EL_FIT_QA'),
        hdu_info.copy(),
    ])
    write_dap_tables(dap_product_hdus(hdu_avg_dap, output_profile),
                         out_file_avg_dap, args.output_float_precision)

    # Restored final spatial maps. Keep independent of --dump_model and avoid
    # executing the legacy RSS analysis that remains below exit(0).
    if args.do_plots == 1 and not getattr(args, 'in_cube', False):
        try:
            tab_DAP = read_DAP_file(out_file_dap, verbose=False)
        except Exception as exc:
            print(f'# Unable to read DAP output for final maps: {exc}')
        else:
            components = sorted({
                match[1] for field in tab_DAP.colnames
                if (match := re.fullmatch(r'flux_.*_best_(C[0-9]{2})', field))
            })
            bin_size = hdr_0.get('BINNED', 1) or 1
            halpha_fields = [f'flux_Halpha_6562.85_best_{component}'
                             for component in components]
            for field in (*halpha_fields, 'med_flux_st'):
                if field not in tab_DAP.colnames:
                    print(f'# Final map skipped: missing {field}')
                    continue
                try:
                    map_plot_DAP(
                        tab_DAP, line=field, bin_size=bin_size, vmin=0, vmax=0, title=None,
                        filename=f'{args.label}_{field}', cmap='plasma',
                        fsize=8, figs_dir=args.output_path,
                        fig_type=out_plot_format, gamma=0.3)
                except Exception as exc:
                    print(f'# Unable to plot {field}: {exc}')

            for component in components:
                rgb_keys = tuple(f'flux_{line}_best_{component}' for line in
                                 ('[NII]_6583.45', 'Halpha_6562.85', '[OIII]_5006.84'))
                missing = [key for key in rgb_keys if key not in tab_DAP.colnames]
                if missing:
                    print(f'# RGB BEST map skipped: missing {missing}')
                    continue
                try:
                    map_plot_DAP_rgb(
                        tab_DAP,
                        rgb_key=rgb_keys, bin_size=bin_size,
                        rgb_scale=(1, 1, 6),
                        vmin=0, vmax=0.0,
                        titles=('[NII]', r'H$\alpha$', '[OIII]'),
                        filename=f'{args.label}_{component}',
                        fsize=6, figs_dir=args.output_path,
                        gamma=0.35, fig_type='png', fs=15)
                except Exception as exc:
                    print(f'# Unable to plot BEST RGB map for {component}: {exc}')

    _mem.report('after_pm_pek_best', arrays={'output_model': output_model, 'pek_model': pek_model, 'gas_model_best': gas_model_best, 'tab_PEK': tab_PEK, 'tab_best': tab_best})
    # Optional first/last RSS diagnostic spectra.  The average-RSS quality
    # comparison above is always stored in the AVG_EL_FIT_QA FITS extension.
    if args.do_plots == 1:
        try:
            files = plot_first_last_rss_diagnostics(
                wl__w, rss_flux, rss_eflux, bad_pixels, output_model,
                pek_model, args.output_path, args.label,
                fig_type=out_plot_format, best_model=gas_model_best)
            print(f'# Saved {len(files)} first/last RSS diagnostic figures')
        except Exception as exc:
            print(f'# Unable to write first/last RSS diagnostic figures: {exc}')

    #######################################################
    # Finalize the existing MODEL planes, and save the averaged spectrum.
    # Only the full RSS MODEL file remains controlled by --dump_model.
    #######################################################
    # Preserve channel 6=NP. Channel 7 holds PEK if available, otherwise PM.
    # The previous ninth channel redundantly duplicated the PEK joint model;
    # it now contains the independent, per-line selected BEST gas model.
    if pek_model is not None:
        output_model[7, :, :] = pek_model
        last_fiber_model_header['NAME7'] = 'gas_model_PEK'
    if model_storage is not None and output_model.shape[0] == 8:
        output_model = model_storage[:9]
    output_model = adopt_best_model_planes(output_model, gas_model_best, secondary=second_model)
    last_fiber_model_header['NAME8'] = 'gas_model_best'
    # Both gas-model arrays have been consumed by the final MODEL planes.
    # PEK/BEST quality statistics and optional plots were completed above.
    del pek_model, gas_model_best
    _mem.report('after_final_gas_model_release', arrays={'output_model': output_model})
    # Original DRP masks must apply to every final MODEL channel, including
    # the PEK-replaced and newly constructed BEST channels.
    output_model[:, bad_pixels] = np.nan

    # Mean each channel over valid fibers, without a full-sized temporary cube.
    # The original bad-pixel mask has already been applied to output_model.
    _mem.report('before_average_model', arrays={'output_model': output_model, 'bad_pixels': bad_pixels})
    if stage1: model_write_start = perf_counter()
    model_extra_planes = list(step3_planes)
    if second_model is not None:
        model_extra_planes.insert(0, ('gas_model_second', second_model))
    model_header = last_fiber_model_header
    _stamp_pilot_header(model_header, args.do_pilot_fit, rss_pilot_qa)
    n_base_planes = output_model.shape[0]
    n_mean_planes = n_base_planes + len(model_extra_planes)
    if model_extra_planes or reserve_primary:
        n_write_planes = n_mean_planes + int(reserve_primary)
        model_dtype = np.result_type(output_model, *(plane for _, plane in model_extra_planes))
        if (model_storage is None or n_write_planes > len(model_storage)
                or model_dtype != model_storage.dtype):
            # Preserve the existing promotion rule if a producer needs wider storage.
            model_storage = np.empty((n_write_planes, *output_model.shape[1:]), dtype=model_dtype)
            model_storage[:n_base_planes] = output_model
        output_model = model_storage[:n_write_planes]
        for index, (name, plane) in enumerate(model_extra_planes, start=n_base_planes):
            output_model[index] = plane
            output_model[index, bad_pixels] = np.nan
            model_header[f'NAME{index}'] = name
    avg_output_model = average_model_channels(output_model[:n_mean_planes], include=avg_include)
    if avg_output_model.shape != (n_mean_planes, len(wl__w)):
        raise ValueError('Average MODEL has an unexpected spectral shape')
    avg_model_header = model_header.copy()
    avg_model_header['DAP_VER'] = dap_ver
    avg_model_header['DAP_SHA'] = dap_sha
    avg_model_header['DAP_DATE'] = dap_date
    avg_model_header['RETPART'] = args.retain_partial
    avg_model_header['NFIBERS'] = (len(avg_pt), 'Number of averaged RSS fibers')

    # The integrated plot uses the pre-flux-scaled model, so draw the
    # matching average-spectrum figure before converting physical units.
    if args.do_plots == 1:
        y_off = -1.09
        y_off2 = -2.18
        avg_plot_hdu = fits.HDUList([
            fits.PrimaryHDU(data=avg_output_model, header=avg_model_header.copy())])
        try:
            plot_spec_art_hdu(
                dir='', hdu=avg_plot_hdu,
                name=args.label, text=args.label,
                output=f'{args.output_path}/output_avg.{args.label}.{out_plot_format}',
                c_map='CMRmap',
                insets=((0.00, y_off, 0.09, 0.9,3715,3739,-1,35,'[OII]'),
                        (0.107, y_off, 0.09, 0.9,4088,4118,-0.5,10,r'H$\delta$'),
                        (0.213, y_off, 0.09, 0.9,4324,4357,-0.5,18,r'H$\gamma$'),
                        (0.320, y_off, 0.09, 0.9,4851,4872,-1.0,38,r'H$\beta$'),
                        (0.425, y_off, 0.09, 0.9,4998,5015,-1.0,50,'[OIII]'),
                        (0.530, y_off, 0.155, 0.9,6543,6590,-2,220,r'H$\alpha$+[NII]'),
                        (0.700, y_off, 0.09, 0.9,6709,6737,-0.5,20,'[SII]'),
                        (0.807, y_off, 0.09, 0.9,9062,9076,-1.0,28,'[SIII]'),
                        (0.910, y_off, 0.09, 0.9,9526,9537,-1.5,82,'[SIII]'),
                        (0.00, y_off2, 0.22, 0.9,3801,4099,-0.5,3.2,'3800-4100'),
                        (0.23, y_off2, 0.22, 0.9,4801,5099,-0.2,2.8,'4800-5100'),
                        (0.46, y_off2, 0.10, 0.9,4363-8.1,4363+7.9,-0.25,0.8,'[OIII]'),
                        (0.57, y_off2, 0.10, 0.9,4472-8.1,4472+7.9,-0.25,0.8,'HeI'),
                        (0.68, y_off2, 0.10, 0.9,7320-8,7320+8,-0.2,1.7,'[OII]'),
                        (0.79, y_off2, 0.10, 0.9,5755-6,5755+6,-0.25,2.5,'[NII]'),
                        (0.90, y_off2, 0.10, 0.9,6312-6,6312+6,-0.25,2.5,'[SIII]')),
                y_min=-0.5, y_max=30, y0_d=0.3, y1_d=2.9,
                x_min=3600, x_max=9600, plot_el=True, tab_el=tab_el,
                plot_res=True, show_scale=False, n_ord=2, gamma=0.5)
        except Exception as exc:
            print(f'# Unable to plot averaged RSS spectrum: {exc}')

    # Scale both products in place.  Neither operation creates a float64
    # copy of the full MODEL cube.
    output_model[:n_mean_planes] /= flux_scaling
    avg_output_model /= flux_scaling
    # Close the stored totals using the independently rounded component
    # planes. Keep the existing arithmetic for samples without secondary gas.
    secondary_plane = next(
        (index for index in range(n_mean_planes)
         if model_header.get(f'NAME{index}') == 'gas_model_second'), None)
    if secondary_plane is not None:
        include_secondary_model(output_model, output_model[secondary_plane])
        include_secondary_model(avg_output_model, avg_output_model[secondary_plane])
    out_file_avg_model = os.path.join(
        args.output_path, f"avg_{args.label}.model{fits_suffix}")
    model_error = np.empty(rss_eflux.shape, dtype=np.float32)
    np.divide(rss_eflux, flux_scaling, out=model_error)
    model_error[bad_pixels] = np.nan
    counts = np.zeros(len(wl__w), dtype=np.int32)
    variance = np.zeros(len(wl__w), dtype=np.float64)
    for i, (observed, error) in enumerate(zip(output_model[0], model_error)):
        if avg_include is not None and not avg_include[i]:
            continue
        finite = np.isfinite(observed)
        counts += finite
        variance[finite] += error[finite].astype(np.float64)**2
    avg_error = np.divide(np.sqrt(variance), counts,
                          out=np.full(counts.shape, np.nan, dtype=np.float32), where=counts > 0)
    avg_mask = counts == 0
    secondary_accepted = 'second' in tab_PT.colnames and np.any(tab_PT['second'] == 1)
    if output_profile == 'full':
        describe_model_gas_subtraction(avg_model_header)
        avg_output_model = append_primary_model(avg_output_model, avg_model_header)
    model_product_hdus(
        avg_output_model, avg_model_header, avg_error, avg_mask, output_profile,
        secondary_accepted=('second' in avg_pt.colnames and np.any(avg_pt['second'] == 1)),
    ).writeto(out_file_avg_model, overwrite=True)

    if write_rss_model:
        if args.verbose == True:
            print("# Writing output model to FITS file")
        out_file_model = os.path.join(args.output_path, f"{args.label}.model{fits_suffix}")
        model_header = last_fiber_model_header.copy()
        model_header['DAP_VER'] = dap_ver
        model_header['DAP_SHA'] = dap_sha
        model_header['DAP_DATE'] = dap_date
        model_header['RETPART'] = args.retain_partial
        if reserve_primary:
            model_header[f'NAME{n_mean_planes}'] = 'mod_primary_best'
            np.add(output_model[1], output_model[8], out=output_model[n_mean_planes])
            describe_model_gas_subtraction(model_header)
        if getattr(args, 'in_cube', False):
            # Avoid an extra multi-GiB allocation for a dense 4-D image.
            # (plane,RSS row,wavelength) is indexed via SPAXEL_INDEX in
            # the companion parameter cube; no model pixels are rearranged.
            model_header['CUBEMODE'] = True
            model_header['MAPFILE'] = os.path.basename(out_file_dap)
            model_header['COMMENT'] = ('MODEL is plane/RSS-row/wave; '
                                       'SPAXEL_INDEX provides xpix/ypix mapping')
        hdu_model = model_product_hdus(
            output_model, model_header, model_error, bad_pixels, output_profile,
            secondary_accepted=secondary_accepted,
        )
        hdu_model.writeto(out_file_model, overwrite=True)

    if stage1:
        stage_times['MODEL_assembly_and_write'] += perf_counter()-model_write_start
        stage_times['pipeline_total'] = perf_counter()-pipeline_start
        with open(os.path.join(args.output_path,f'{args.label}.stage1-timing.tsv'),'w') as record:
            record.write('step\telapsed_s\n')
            for key,value in stage_times.items():
                record.write(f'{key}\t{value:.6f}\n')
    print("#******   ALL DONE ******#")


    
