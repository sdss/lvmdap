#!/usr/bin/env python3

"""##############################################################################
#                                                                            #
#                 LVM-DAP core functions and shared imports                 #
#                                                                            #
##############################################################################

The command-line workflow uses these routines for input preparation, integrated and
fiber-level fitting, emission-line measurements, and product assembly.
"""


'''
##############################################################################
#                                                                            #
# START: Import required packages                                            #
##############################################################################
'''

#################################################################
# Configure numerical-library threads BEFORE any NumPy/BLAS import.
# NumPy is also imported transitively by pyFIT3D and dap_tools.
# Later `import numpy` statements reuse the same Python module and
# do not re-read these environment variables.
#################################################################
import os
import sys

_LVMDAP_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _configure_lvmdap_threads():
    """Apply early process-wide numerical-library thread configuration.

    LVMDAP_NUM_THREADS, when set, overrides the library-specific settings.
    Otherwise, preserve every existing library setting and default each
    unspecified one to 1, as intended for one-core-per-tile processing.

    Raises
    ------
    ValueError
        Reported for ``LVMDAP_NUM_THREADS must be a positive integer``.
    """
    master = os.environ.get("LVMDAP_NUM_THREADS")
    if master is not None:
        if not master.isdecimal() or int(master) < 1:
            raise ValueError("LVMDAP_NUM_THREADS must be a positive integer")
        for key in _LVMDAP_THREAD_ENV_VARS:
            os.environ[key] = str(int(master))
    else:
        for key in _LVMDAP_THREAD_ENV_VARS:
            os.environ.setdefault(key, "1")


_configure_lvmdap_threads()

from email import parser
from logging import config
from tabnanny import verbose
from unittest import result

from lvmdap import config
from lvmdap.pyFIT3D.common.stats import shift_convolve
from lvmdap.pyFIT3D.common.tools import peak_finder

import wave

from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust


##################################################################
# Import required general packages                               #
##################################################################
import time
import numpy as np
import argparse
from copy import deepcopy as copy
from pprint import pprint

from scipy.ndimage import median_filter
from astropy.table import Table
from astropy.table import join as tab_join
from astropy.io import fits
import yaml

###################################################################
# Import required lvmdap packages                                 #
###################################################################
from lvmdap.pyFIT3D.common.io import clean_preview_results_files, print_time
from lvmdap.modelling.auto_rsp_tools import auto_rsp_elines_single_main
from lvmdap.pyFIT3D.common.io import trim_waves, write_img_header
from lvmdap.pyFIT3D.common.gas_tools import detect_create_ConfigEmissionModel, kin_rss_elines_main_return
from lvmdap.pyFIT3D.common.io import create_ConfigAutoSSP_from_lists
from lvmdap.pyFIT3D.common.io import create_emission_lines_file_from_list
from lvmdap.pyFIT3D.common.io import create_emission_lines_mask_file_from_list
from lvmdap.pyFIT3D.common.gas_tools import kin_rss_elines_main
from lvmdap.pyFIT3D.common.constants import __c__, __Ha_central_wl__, _MODELS_ELINE_PAR
from lvmdap.gas_width import gas_sigma_max_observed, invalid_line_fit
from lvmdap.modelling.synthesis import StellarSynthesis
from lvmdap.dap_tools import find_redshift_elines, load_LVM_rss, print_solution, read_PT, plot_spec, read_rsp
from lvmdap.dap_tools import plot_spec_art, plot_spec_art_hdu, Table_mean_rows
from lvmdap.dap_tools import load_LVMSIM_rss, read_LVMSIM_PT
from lvmdap.dap_tools import load_in_rss, read_MaStar_PT
from lvmdap.dap_tools import plot_spectra, read_coeffs_RSP, read_elines_RSP, read_tab_EL
from lvmdap.dap_tools import find_redshift_spec, repair_masked_rss_spectra
from lvmdap.dap_masking import detect_lvm_artifacts
from lvmdap.dap_tools import find_continuum
from lvmdap.dap_tools import fit_legendre_polynomial
from lvmdap.dap_tools import read_RSS_PT
from lvmdap.dap_tools import sort_table_by_id
from lvmdap.dap_tools import find_closest_indices_different
from lvmdap.dap_tools import get_DAP_tab
from lvmdap.flux_elines_tools import flux_elines_RSS_EW_cl
from lvmdap.pek_tools import fit_pek_rss, interpolate_ha_kinematics
from lvmdap.dap_tools import read_DAP_file, map_plot_DAP, map_plot_DAP_rgb, nanaverage, find_closest_indices
from lvmdap.pyFIT3D.common.io import array_to_fits, trim_waves, write_img_header, array_to_hdu
from lvmdap.dap_tools import eline, get_X_sq_out_mod
from lvmdap.modelling.auto_rsp_tools import auto_rsp_elines_rnd
from lvmdap.stellar_ccf import CCF_COLUMNS, measure_stellar_ccf
from lvmdap.dap_tools import decompose_spectrum, decompose_spectrum_masked_iterative
from lvmdap.dap_tools import find_redshift_elines,print_solution
from lvmdap.dap_tools import find_redshift_weights,running_std_spec
from lvmdap.dap_tools import (median_fit_spectrum, fit_emission_line_system,
                              emission_line_data_issue, InsufficientEmissionLineDataError)
from lvmdap.pyFIT3D.common.io import print_verbose
from lvmdap.dap_tools import (process_elines_spec, cluster_emission_lines,
                              interpolate_emission_line_regions)
from lvmdap.dap_tools import interp2d_scattered
from lvmdap.pyFIT3D.common.stats import shift_convolve
from lvmdap.pyFIT3D.modelling.dust import scale_to_observed_flux, spec_apply_dust
from lvmdap.residual_continuum import stellar_model_for_negative_flux
from lvmdap.pek_tools import print_progress_bar
from lvmdap.linked_line_fitter import fit_linked_lines
from astropy.table import vstack as tab_vstack
from lvmdap.table_accumulator import TableAccumulator
from lvmdap.cube_io import load_3dcubegen_cube

from scipy.spatial import cKDTree, Delaunay

import re


def _close_fit_diagnostic_figure(result):
    """Release pyplot-owned FIT3D diagnostic figures after values are copied.

    Called after each integrated or per-fiber FIT3D call in the main fitting path (integrated
    absorption-line fit, per-fiber stellar fits, second-component fits) so that figures created by
    pyplot during the fit do not accumulate in memory over the ~1800 fibers of a frame.

    Parameters
    ----------
    result : dict or None
        Result dictionary returned by a FIT3D fitting helper; if it holds a ``'figure'`` entry,
        that matplotlib figure is closed. ``None`` is accepted and ignored.
    """
    fig = result.get('figure') if result is not None else None
    if fig is not None:
        import matplotlib.pyplot as plt
        plt.close(fig)


####################################################################
# Apply thread limits to BLAS/OpenMP pools that may have been loaded
# before the early environment-variable setup (e.g., by a launcher
# or lvmdap/__init__.py).  The environment controls future imports.
# Keep the limiter alive for the entire DAP process.
####################################################################
def _limit_lvmdap_loaded_threadpools():
    """Apply the configured thread limits to *already loaded* libraries.

    LVMDAP_NUM_THREADS overrides all supported BLAS/OpenMP libraries. If unset, respect each
    library's environment variable independently. threadpoolctl does not manage NumExpr or Apple's
    Accelerate library; their environment variables are configured above, before imports.

    Returns
    -------
    threadpoolctl.threadpool_limits or None
        Active limiter object (kept alive in the module global ``_lvmdap_threadpool_limiter`` so
        the limits stay in force), or None when threadpoolctl is not installed or no library
        limit applies.
    """
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError:
        import warnings
        warnings.warn(
            'threadpoolctl is not installed: already-loaded BLAS/OpenMP '
            'thread pools cannot be adjusted dynamically. Install '
            'threadpoolctl to enable this safeguard.',
            RuntimeWarning, stacklevel=2,
        )
        return None

    master = os.environ.get('LVMDAP_NUM_THREADS')
    if master is not None:
        # Already validated and normalized in _configure_lvmdap_threads().
        return threadpool_limits(limits=int(master))

    # A single global threadpool_limits(1) here would incorrectly override
    # individually configured library limits.  Target each loaded library.
    env_by_api = {
        'openblas': 'OPENBLAS_NUM_THREADS',
        'mkl': 'MKL_NUM_THREADS',
        'blis': 'BLIS_NUM_THREADS',
        'openmp': 'OMP_NUM_THREADS',
    }
    limits_by_prefix = {}
    for pool in threadpool_info():
        env_name = env_by_api.get(pool.get('internal_api'))
        prefix = pool.get('prefix')
        if not env_name or not prefix:
            continue
        value = os.environ.get(env_name)
        try:
            n_threads = int(value)
        except (ValueError, TypeError):
            # Preserve valid library-specific syntax we cannot represent
            # via threadpoolctl (e.g., OMP_NUM_THREADS='4,2').
            continue
        if n_threads > 0:
            limits_by_prefix[prefix] = n_threads

    if limits_by_prefix:
        return threadpool_limits(limits=limits_by_prefix)
    return None


_lvmdap_threadpool_limiter = _limit_lvmdap_loaded_threadpools()

####################################################################
# Define the default values for the fitting using pyFIT3D          #
####################################################################
CWD = os.path.abspath(".")
EXT_CHOICES = ["CCM", "CAL"]
EXT_CURVE = EXT_CHOICES[0]
EXT_RV = 3.1
N_MC = 20



##############################################################################
# START: LVM-DAP main functions
##############################################################################

def select_tab_el_strong(tab_el, tab_m_PM, sn_min=10.0,
                         max_lines=10, min_separation=5.0):
    """Select strong FIT3D lines from integrated PM measurements.

    The long line list ``tab_el`` supplies the candidate IDs/wavelengths. Use signed integrated
    ``flux_<id>_<wl:.2f>_pm / e_flux_..._pm`` as S/N; retain only finite values strictly greater
    than ``sn_min``. Exclude *both* members of every adjacent pair in the FULL rest-wavelength list
    separated by less than ``min_separation`` Angstrom. Among the survivors, take up to
    ``max_lines`` with the highest S/N. Return the subset in its original ``tab_el`` order (same
    IDs, wavelengths, columns).

    The initial integrated FIT3D fit must run before this selection, because it produces
    ``tab_m_PM``; the returned subset is used for RSS fibers. This does not add a flux-sign
    constraint to any fitting operation.

    Parameters
    ----------
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    tab_m_PM : astropy.table.Table
        Parametric measurements of the integrated spectrum.
    sn_min : float
        Minimum signed S/N (``flux_<line>_pm / e_flux_<line>_pm``) of the integrated PM
        measurement for a line to be selected. Defaults to ``10.0`` (YAML ``pm_strong_sn_min``).
    max_lines : int
        Maximum number of lines returned, taken in order of decreasing S/N. Must be at least 1.
        Defaults to ``10``.
    min_separation : float
        Minimum separation in Å between catalogue wavelengths; lines closer than this to any
        other catalogue line are excluded as blended. Defaults to ``5.0``.

    Returns
    -------
    astropy.table.Table
        Subset of ``tab_el`` with the selected strong lines (same columns); empty when
        ``tab_el`` is empty or no line passes.

    Raises
    ------
    ValueError
        Reported for ``pm_strong_sn_min must be finite``, ``pm_strong_max_lines must be at
        least 1``, ``pm_strong_min_separation must be nonnegative and finite``,
        ``Integrated tab_m_PM must have exactly one row``, ``tab_el contains nonfinite line
        wavelengths``.
    """
    sn_min = float(sn_min)
    max_lines = int(max_lines)
    min_separation = float(min_separation)
    if not np.isfinite(sn_min):
        raise ValueError('pm_strong_sn_min must be finite')
    if max_lines < 1:
        raise ValueError('pm_strong_max_lines must be at least 1')
    if not np.isfinite(min_separation) or min_separation < 0:
        raise ValueError('pm_strong_min_separation must be nonnegative and finite')
    if len(tab_m_PM) != 1:
        raise ValueError('Integrated tab_m_PM must have exactly one row')
    if not len(tab_el):
        return tab_el[:0].copy()

    waves = np.asarray(tab_el['wl'], dtype=float)
    if not np.all(np.isfinite(waves)):
        raise ValueError('tab_el contains nonfinite line wavelengths')
    order = np.argsort(waves, kind='stable')
    too_close = np.zeros(len(tab_el), dtype=bool)
    if len(order) > 1:
        close_pairs = np.diff(waves[order]) < min_separation
        too_close[order[:-1][close_pairs]] = True
        too_close[order[1:][close_pairs]] = True

    candidates = []
    for i, line in enumerate(tab_el):
        if too_close[i]:
            continue
        key = f"{line['id']}_{waves[i]:.2f}"
        f_col = f'flux_{key}_pm'
        ef_col = f'e_flux_{key}_pm'
        if f_col not in tab_m_PM.colnames or ef_col not in tab_m_PM.colnames:
            continue
        f, ef = tab_m_PM[f_col][0], tab_m_PM[ef_col][0]
        if np.ma.is_masked(f) or np.ma.is_masked(ef):
            continue
        try:
            flux = float(f)
            e_flux = float(ef)
        except (ValueError, TypeError):
            continue
        if not np.isfinite(e_flux) or e_flux <= 0:
            continue
        sn = flux / e_flux
        if np.isfinite(sn) and sn > sn_min:
            candidates.append((i, sn))

    # Rank by decreasing S/N, then increasing wavelength for exact ties.
    candidates.sort(key=lambda item: (-item[1], waves[item[0]], item[0]))
    selected = sorted(i for i, _ in candidates[:max_lines])
    return tab_el[selected].copy()



def select_best_emission_lines(tab_el, tab_fe, tab_PM, tab_PEK=None, *,
                               wl, gas_spectrum, error_spectrum,
                               bad_pixel_mask=None, el_clusters=None, excluded_lines=None, method_limits=None,
                               retain_partial=False):
    """Select NP/PM/PEK on common pixels, choosing whole clusters together.

    BEST is selected with a method-independent *cluster* reduced chi-square: every candidate for a
    given cluster is evaluated on exactly the same spectral pixels, with the same gas spectrum,
    original errors and mask. Multi-line clusters use the complete-cluster winner when available.
    With retain_partial, a group without a winner can retain lines scored locally against each
    method's available neighboring profiles.

    The public per-line ``X_sq_<line>`` columns remain genuinely local line diagnostics. For each
    line, all methods are evaluated on the same union of +/-3 observed-sigma windows for that line,
    while the complete model of its fitted cluster is used inside that local window so
    neighbouring/blended lines are not misclassified as residuals. The nominal local dof is N-3,
    matching the historical per-line diagnostic convention.

    The cluster score used for selection is kept only in memory. It is not duplicated into output
    columns because it is an internal selection metric; the stored ``X_sq_<line>`` values remain the
    non-redundant local diagnostics.

    Parameters
    ----------
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    tab_fe : astropy.table.Table
        Wide nonparametric emission-line measurements.
    tab_PM : astropy.table.Table
        PM emission-line measurements for the input fiber rows.
    tab_PEK : astropy.table.Table or None
        PEK emission-line measurements for the input fibers, when available. Defaults to
        ``None``.
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spectrum : array-like
        Stellar-subtracted flux density on the observed wavelength grid.
    error_spectrum : array-like
        One-sigma flux-density error aligned with the gas spectrum.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    el_clusters : list of astropy.table.Table or None
        Groups of catalogue lines fitted together (e.g. Halpha+[NII]); every line of a group is
        taken from the same winning method. Lines not in any group are treated as single-line
        groups. Defaults to ``None`` (every line on its own).
    excluded_lines : numpy.ndarray of bool, shape (n_fiber, n_line) or None
        Per-fiber flags, in ``tab_el`` order, for lines deliberately not measured (e.g.
        secondary-component lines turned off); an excluded line does not invalidate its method
        and is skipped in the cluster metric. Defaults to ``None``.
    method_limits : dict or None
        Per-fiber boolean flags keyed by ``(method, line_key)`` marking measurements fixed by a
        ratio limit (e.g. the He II 6560 / Halpha limit set in ``two_component``); a limited
        measurement counts as valid but its pixels are left out of the cluster metric. Defaults
        to ``None``.
    retain_partial : bool
        If True, a line group with no complete winning method keeps the lines that can be scored
        locally against each method's neighbouring profiles; if False such groups get NaN BEST
        values (YAML/CLI ``retain_partial``, recorded as ``RETPART``). Defaults to ``False``.

    Returns
    -------
    best : astropy.table.Table
        One row per fiber with the ``*_best`` flux, velocity, dispersion and error columns of
        every line, the method chosen for each line (``best_method_<line>_best``) and its local
        reduced chi-square.

    Raises
    ------
    ValueError
        Reported for ``BEST gas and error spectra must have matching shapes``, ``BEST
        wavelength grid must be increasing and match spectra``, ``BEST bad-pixel mask must
        match spectra``, ``No emission-line tables supplied for BEST selection``,
        ``f'{method} table fiber count does not agree'``.
    """
    from astropy.table import Table

    wave = np.asarray(wl, dtype=float)
    gas = np.asarray(gas_spectrum, dtype=float)
    errors = np.asarray(error_spectrum, dtype=float)
    single = gas.ndim == 1
    if single:
        gas = gas[None, :]
        errors = errors[None, :]
    if gas.ndim != 2 or errors.shape != gas.shape:
        raise ValueError('BEST gas and error spectra must have matching shapes')
    if wave.ndim != 1 or wave.size != gas.shape[1] or not np.all(np.diff(wave) > 0):
        raise ValueError('BEST wavelength grid must be increasing and match spectra')
    if bad_pixel_mask is None:
        bad = np.zeros(gas.shape, dtype=bool)
    else:
        bad = np.asarray(bad_pixel_mask, dtype=bool)
        if single and bad.ndim == 1:
            bad = bad[None, :]
        if bad.shape != gas.shape:
            raise ValueError('BEST bad-pixel mask must match spectra')

    methods = [('NP', tab_fe, ''), ('PM', tab_PM, '_pm'),
               ('PEK', tab_PEK, '_pek')]
    available = [(name, tab, suffix) for name, tab, suffix in methods
                 if tab is not None]
    if not available:
        raise ValueError('No emission-line tables supplied for BEST selection')
    nf = gas.shape[0]
    for method, tab, _ in available:
        if len(tab) != nf:
            raise ValueError(f'{method} table fiber count does not agree')

    def line_key(line):
        """Build the canonical key for a catalogue line.

        The BEST selector uses this key to find the NP, PM and PEK measurement columns.

        Parameters
        ----------
        line : astropy.table.Row
            Row of the line catalogue with ``id`` (str or bytes) and ``wl`` (rest wavelength in Å).

        Returns
        -------
        str
            Key ``'<id>_<wl:.2f>'`` used in all NP/PM/PEK column names (e.g. ``'Halpha_6562.85'``).
        """
        line_id = line['id']
        if isinstance(line_id, bytes):
            line_id = line_id.decode('utf-8')
        return f'{str(line_id).strip()}_{float(line["wl"]):.2f}'

    def fetch(tab, field, key, suffix):
        """Read a method-specific line measurement.

        This accessor handles fields that are unavailable in a candidate table.

        Parameters
        ----------
        tab : astropy.table.Table
            Measurement table of one method (NP, PM or PEK), one row per fiber.
        field : str
            Quantity prefix of the column, e.g. ``'flux'``, ``'e_flux'``, ``'vel'``, ``'disp'`` or
            ``'X_sq'``.
        key : str
            Line key ``'<id>_<wl:.2f>'`` from ``line_key``; when the exact column is missing, a
            column whose wavelength differs by less than 0.004 Å is accepted.
        suffix : str
            Method suffix of the column name: ``''`` for NP, ``'_pm'`` for PM, ``'_pek'`` for PEK.

        Returns
        -------
        numpy.ndarray of float, shape (n_fiber,)
            Column values with masked entries as NaN, or all NaN when the method has no such column.

        Raises
        ------
        ValueError
            Reported for ``f'Ambiguous {field} columns for {key}{suffix}'``.
        """
        name = f'{field}_{key}{suffix}'
        if name in tab.colnames:
            return np.ma.asarray(tab[name], dtype=float).filled(np.nan)
        prefix, number = key.rsplit('_', 1)
        pattern = re.compile(r'^' + re.escape(field+'_'+prefix+'_') +
                             r'(\d+(?:\.\d+)?)' + re.escape(suffix) + r'$')
        alternatives = [col for col in tab.colnames
                        if (m := pattern.match(col)) is not None
                        and abs(float(m.group(1)) - float(number)) < 0.004]
        if len(alternatives) > 1:
            raise ValueError(f'Ambiguous {field} columns for {key}{suffix}')
        if alternatives:
            return np.ma.asarray(tab[alternatives[0]], dtype=float).filled(np.nan)
        return np.full(nf, np.nan)

    keys = [line_key(line) for line in tab_el]
    key_set = set(keys)
    excluded = ({key: excluded_lines[:, j] for j, key in enumerate(keys)}
                if excluded_lines is not None else {})

    # Cache only the three Gaussian parameters used repeatedly by the quality
    # calculation. Existing X_sq columns are overwritten by the current
    # homogeneous diagnostics; no duplicate original-X_sq columns are retained.
    limits = method_limits or {}
    score_source = {}
    for method, tab, suffix in available:
        score_source[method] = {}
        for key in keys:
            score_source[method][key] = {
                field: fetch(tab, field, key, suffix)
                for field in ('flux', 'vel', 'disp')
            }

    # Preserve the existing fitting clusters. Any catalogue line that is not
    # represented in them remains a one-line group rather than being dropped.
    groups = []
    assigned = set()
    if el_clusters is not None:
        for cluster in el_clusters:
            group = [line_key(line) for line in cluster]
            group = [key for key in group if key in key_set and key not in assigned]
            if group:
                groups.append(group)
                assigned.update(group)
    groups.extend([[key] for key in keys if key not in assigned])

    best = Table()
    for col in ('id', 'id_fib'):
        original = next((tab[col] for _, tab, _ in available
                         if col in tab.colnames), None)
        if original is not None:
            best[col] = original.copy()
    if 'id_fib' not in best.colnames:
        best['id_fib'] = np.arange(nf, dtype=np.int64)

    copied_fields = ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp',
                     'EW', 'e_EW', 'sigma_kms')
    has_flux_flags = any(any(c.startswith('fbound_') for c in table.colnames)
                         for _, table, _ in available)
    for key in keys:
        if has_flux_flags:
            best[f'fbound_{key}_best'] = np.full(nf, -1, dtype=np.int8)
        for field in copied_fields + ('X_sq', 'RMS', 'fr'):
            best[f'{field}_{key}_best'] = np.full(nf, np.nan, dtype=float)
        best[f'best_method_{key}_best'] = np.full(nf, '', dtype='U3')

    c_kms = 299792.458
    base_valid = (~bad & np.isfinite(gas) & np.isfinite(errors) & (errors > 0))

    for group in groups:
        selected = np.full(nf, -1, dtype=int)
        selected_chi = np.full(nf, np.inf, dtype=float)
        selected_rms = np.full(nf, np.nan, dtype=float)
        selected_fr = np.full(nf, np.nan, dtype=float)

        # Cluster score used to choose one method for the complete group.
        method_cluster_chi = [np.full(nf, np.nan, dtype=float)
                              for _ in available]
        # True local score for each individual line. The complete cluster model
        # is evaluated inside that line's common local window.
        method_line_chi = [
            {key: np.full(nf, np.nan, dtype=float) for key in group}
            for _ in available
        ]

        method_valid = []
        for method, _, _ in available:
            valid = np.ones(nf, dtype=bool)
            for key in group:
                cols = score_source[method][key]
                valid &= ((np.isfinite(cols['flux']) & np.isfinite(cols['vel']) &
                           np.isfinite(cols['disp']) & (cols['disp'] > 0)) |
                          excluded.get(key, False) |
                          limits.get((method, key), False))
            method_valid.append(valid)

        for i in range(nf):
            active = [key for key in group if key not in excluded or not excluded[key][i]]
            if not active:
                continue
            # --------------------------------------------------------------
            # 1) Cluster metric: common union of +/-3 sigma for every member
            #    and every valid method. This is the ONLY metric used to pick
            #    the winning method for a multi-line cluster.
            # --------------------------------------------------------------
            lo_wave = np.inf
            hi_wave = -np.inf
            for k, (method, _, _) in enumerate(available):
                if not method_valid[k][i]:
                    continue
                for key in active:
                    limited = limits.get((method, key))
                    if limited is not None and limited[i]:
                        continue
                    rest = float(key.rsplit('_', 1)[-1])
                    cols = score_source[method][key]
                    center = rest * (1.0 + cols['vel'][i] / c_kms)
                    width = cols['disp'][i]
                    lo_wave = min(lo_wave, center - 3.0 * width)
                    hi_wave = max(hi_wave, center + 3.0 * width)

            if np.isfinite(lo_wave) and np.isfinite(hi_wave) and hi_wave > lo_wave:
                lo = np.searchsorted(wave, lo_wave, side='left')
                hi = np.searchsorted(wave, hi_wave, side='right')
                common = base_valid[i, lo:hi]
                n = int(np.count_nonzero(common))
                dof = n - 3 * len(active)
                if dof > 0:
                    x = wave[lo:hi]
                    y = gas[i, lo:hi]
                    e = errors[i, lo:hi]
                    for k, (method, _, _) in enumerate(available):
                        if not method_valid[k][i]:
                            continue
                        model = np.zeros(len(x), dtype=float)
                        for key in active:
                            limited = limits.get((method, key))
                            if limited is not None and limited[i]:
                                continue
                            rest = float(key.rsplit('_', 1)[-1])
                            cols = score_source[method][key]
                            model += eline(x, rest, cols['flux'][i], cols['disp'][i],
                                           cols['vel'][i], dap_fwhm=1.0)
                        residual = y[common] - model[common]
                        chi = np.sum((residual / e[common])**2) / dof
                        if not np.isfinite(chi):
                            continue
                        method_cluster_chi[k][i] = chi
                        if chi >= selected_chi[i]:
                            continue
                        selected_chi[i] = chi
                        selected[i] = k
                        selected_rms[i] = np.sqrt(np.mean(residual**2))
                        denominator = np.sum(np.abs(y[common]))
                        selected_fr[i] = (np.sum(np.abs(residual)) / denominator
                                          if np.isfinite(denominator) and denominator > 0
                                          else np.nan)

            # --------------------------------------------------------------
            # 2) Per-line diagnostics: line-specific common +/-3 sigma window.
            #    Use the complete cluster model in that window so blended
            #    neighbours are modelled rather than counted as residuals.
            # --------------------------------------------------------------
            for target_key in active:
                line_lo_wave = np.inf
                line_hi_wave = -np.inf
                for k, (method, _, _) in enumerate(available):
                    if not method_valid[k][i]:
                        continue
                    limited = limits.get((method, target_key))
                    if limited is not None and limited[i]:
                        continue
                    cols = score_source[method][target_key]
                    rest = float(target_key.rsplit('_', 1)[-1])
                    center = rest * (1.0 + cols['vel'][i] / c_kms)
                    width = cols['disp'][i]
                    line_lo_wave = min(line_lo_wave, center - 3.0 * width)
                    line_hi_wave = max(line_hi_wave, center + 3.0 * width)
                if not (np.isfinite(line_lo_wave) and np.isfinite(line_hi_wave)
                        and line_hi_wave > line_lo_wave):
                    continue
                line_lo = np.searchsorted(wave, line_lo_wave, side='left')
                line_hi = np.searchsorted(wave, line_hi_wave, side='right')
                line_common = base_valid[i, line_lo:line_hi]
                n_line = int(np.count_nonzero(line_common))
                dof_line = n_line - 3
                if dof_line <= 0:
                    continue
                x_line = wave[line_lo:line_hi]
                y_line = gas[i, line_lo:line_hi]
                e_line = errors[i, line_lo:line_hi]
                for k, (method, _, _) in enumerate(available):
                    if not method_valid[k][i]:
                        continue
                    model_line = np.zeros(len(x_line), dtype=float)
                    for key in active:
                        limited = limits.get((method, key))
                        if limited is not None and limited[i]:
                            continue
                        rest = float(key.rsplit('_', 1)[-1])
                        cols = score_source[method][key]
                        model_line += eline(
                            x_line, rest, cols['flux'][i], cols['disp'][i],
                            cols['vel'][i], dap_fwhm=1.0)
                    residual_line = y_line[line_common] - model_line[line_common]
                    chi_line = np.sum((residual_line / e_line[line_common])**2) / dof_line
                    if np.isfinite(chi_line):
                        method_line_chi[k][target_key][i] = chi_line

        # Store only the non-redundant per-line diagnostics.  The cluster
        # chi-square remains an in-memory selection metric and is deliberately
        # not written once per line/method to avoid redundant FITS columns.
        for key in group:
            for k, (_, tab, suffix) in enumerate(available):
                xsq_name = f'X_sq_{key}{suffix}'
                if xsq_name in tab.colnames:
                    tab[xsq_name] = method_line_chi[k][key]

        # Copy one winning method consistently to every member of the cluster.
        for key in group:
            for k, (method, tab, suffix) in enumerate(available):
                choose = (selected == k) & ~np.asarray(excluded.get(key, False))
                limited = limits.get((method, key))
                if limited is not None:
                    limit_col = f'limit_{key}_best'
                    if limit_col not in best.colnames:
                        best[limit_col] = np.zeros(nf, dtype=bool)
                    best[limit_col][choose & limited] = True
                    choose &= ~limited
                if not np.any(choose):
                    continue
                for field in copied_fields:
                    values = fetch(tab, field, key, suffix)
                    best[f'{field}_{key}_best'][choose] = values[choose]
                flag_column = f'fbound_{key}{suffix}'
                if has_flux_flags and flag_column in tab.colnames:
                    best[f'fbound_{key}_best'][choose] = tab[flag_column][choose]
                line_xsq = fetch(tab, 'X_sq', key, suffix)
                best[f'X_sq_{key}_best'][choose] = line_xsq[choose]
                best[f'best_method_{key}_best'][choose] = method
            good = (selected >= 0) & ~np.asarray(excluded.get(key, False))
            best[f'RMS_{key}_best'][good] = selected_rms[good]
            best[f'fr_{key}_best'][good] = selected_fr[good]

        if retain_partial:
            for i in np.flatnonzero(selected < 0):
                active = [key for key in group if not np.asarray(
                    excluded.get(key, np.zeros(nf, dtype=bool)))[i]]
                candidates = {}
                for method, tab, suffix in available:
                    model = np.zeros(len(wave), dtype=float)
                    profiles = {}
                    for key in active:
                        limited = limits.get((method, key))
                        if limited is not None and limited[i]:
                            continue
                        values = score_source[method][key]
                        f, v, d = (values[field][i] for field in ('flux', 'vel', 'disp'))
                        if not np.isfinite([f, v, d]).all() or d <= 0:
                            continue
                        rest = float(key.rsplit('_', 1)[-1])
                        model += eline(wave, rest, f, d, v, dap_fwhm=1.0)
                        center = rest * (1 + v / c_kms)
                        profiles[key] = (center - 3 * d, center + 3 * d)
                    candidates[method] = (tab, suffix, model, profiles)

                for key in active:
                    valid_methods = [method for method, values in candidates.items()
                                     if key in values[3]]
                    if not valid_methods:
                        continue
                    bounds = [candidates[method][3][key] for method in valid_methods]
                    pixels = (base_valid[i] & (wave >= min(lo for lo, _ in bounds))
                              & (wave <= max(hi for _, hi in bounds)))
                    dof = np.count_nonzero(pixels) - 3
                    if dof <= 0:
                        continue
                    score = np.inf
                    for method in valid_methods:
                        tab, suffix, model, _ = candidates[method]
                        residual = gas[i, pixels] - model[pixels]
                        q = np.sum((residual / errors[i, pixels])**2) / dof
                        if not np.isfinite(q) or q >= score:
                            continue
                        score = q
                        for field in copied_fields:
                            best[f'{field}_{key}_best'][i] = fetch(tab, field, key, suffix)[i]
                        flag_column = f'fbound_{key}{suffix}'
                        if has_flux_flags:
                            best[f'fbound_{key}_best'][i] = (tab[flag_column][i]
                                                             if flag_column in tab.colnames else -1)
                        best[f'X_sq_{key}_best'][i] = q
                        best[f'best_method_{key}_best'][i] = method
                        best[f'RMS_{key}_best'][i] = np.sqrt(np.mean(residual**2))
                        denominator = np.sum(np.abs(gas[i, pixels]))
                        best[f'fr_{key}_best'][i] = (np.sum(np.abs(residual)) / denominator
                                                    if denominator > 0 else np.nan)

    return best

def create_best_emission_model(wl, tab_best):
    """Reconstruct selected signed Gaussian lines without changing any fit.

    Same eline() profile as NP and PM (observed sigma in Angstrom;
    dap_fwhm=1). Build as float32 with only a per-fiber temporary double
    precision Gaussian, not a new double-precision RSS cube.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    tab_best : astropy.table.Table
        Selected BEST emission-line measurements.

    Returns
    -------
    numpy.ndarray, shape (n_spectrum, n_wave) or (n_wave,)
        Summed signed Gaussian flux density on the input grid. Missing or invalid line
        parameters do not contribute a profile.
    """
    wave = np.asarray(wl, dtype=float)
    model = np.zeros((len(tab_best), len(wave)), dtype=np.float32)
    keys = [c[len('flux_'):-len('_best')]
            for c in tab_best.colnames
            if c.startswith('flux_') and c.endswith('_best')]
    for key in keys:
        rest = float(key.rsplit('_', 1)[-1])
        flux = np.asarray(tab_best[f'flux_{key}_best'], float)
        vel = np.asarray(tab_best[f'vel_{key}_best'], float)
        disp = np.asarray(tab_best[f'disp_{key}_best'], float)
        valid = (np.isfinite(flux) & np.isfinite(vel) &
                 np.isfinite(disp) & (disp > 0))
        for i in np.flatnonzero(valid):
            model[i] += eline(wave, rest, flux[i], disp[i], vel[i],
                              dap_fwhm=1.0)
    return model


def add_best_global_quality(tab_best, wl, gas, model, errors, bad_pixels):
    """Global nominal reduced chi-square and RMS of the composite BEST model.

    Degrees of freedom match add_emission_fit_quality(): N_valid_pixels minus 3 times the number of
    selected lines with measured kinematics. Local X_sq_{line}_best stores the common-window
    selection score calculated by select_best_emission_lines().

    Parameters
    ----------
    tab_best : astropy.table.Table
        Selected BEST emission-line measurements.
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    model : numpy.ndarray, shape (n_fiber, n_wave) or (n_wave,)
        Composite BEST gas model (sum of the adopted line profiles) in the same flux units as
        ``gas``.
    errors : numpy.ndarray, same shape as ``gas``
        One-sigma flux errors in the same units as ``gas``; non-finite or non-positive errors
        exclude the pixel.
    bad_pixels : array-like of bool
        Mask on the flux grid, with True for excluded samples.

    Returns
    -------
    astropy.table.Table
        The BEST measurements with nominal reduced chi-square and RMS columns for the
        composite model.

    Raises
    ------
    ValueError
        Reported for ``BEST quality spectrum/model/error/mask dimensions disagree``.

    Notes
    -----
    May modify ``tab_best`` in place.
    """
    observed = np.asarray(gas, dtype=float)
    reconstructed = np.asarray(model)
    uncertainty = np.asarray(errors)
    mask = np.asarray(bad_pixels, bool)
    if observed.ndim == 1:
        observed = observed[None, :]
        reconstructed = reconstructed[None, :]
        uncertainty = uncertainty[None, :]
        mask = mask[None, :]
    if (observed.shape != reconstructed.shape or observed.shape != uncertainty.shape
            or observed.shape != mask.shape or len(tab_best) != observed.shape[0]):
        raise ValueError('BEST quality spectrum/model/error/mask dimensions disagree')
    names = [name for name in tab_best.colnames
             if name.startswith('best_method_') and name.endswith('_best')]
    n_measured = np.zeros(len(tab_best), dtype=int)
    for name in names:
        n_measured += (np.asarray(tab_best[name]) != '').astype(int)
    chi = np.full(len(tab_best), np.nan)
    rms = np.full(len(tab_best), np.nan)
    for i in range(len(tab_best)):
        valid = (~mask[i] & np.isfinite(observed[i]) &
                 np.isfinite(reconstructed[i]) & np.isfinite(uncertainty[i]) &
                 (uncertainty[i] > 0))
        n = int(valid.sum())
        if not n or not n_measured[i]:
            continue
        residual = observed[i, valid] - reconstructed[i, valid]
        rms[i] = np.sqrt(np.mean(residual**2))
        dof = n - 3*n_measured[i]
        if dof > 0:
            chi[i] = np.sum((residual/uncertainty[i,valid])**2) / dof
    tab_best['X_sq_BEST'] = chi
    tab_best['RMS_BEST'] = rms
    return tab_best


def adopt_best_model_planes(planes, model, *, secondary=None):
    """Build the total and residual from the adopted BEST gas components.

    MODEL order: 0=observed, 1=stellar, 2=joint, 3=gas input, 4=joint residual, 5=gas-subtracted,
    6=NP gas, 7=PEK/PM gas, 8=primary BEST gas. Preserve every other original plane unchanged.

    Parameters
    ----------
    planes : numpy.ndarray
        MODEL data with layout (n_plane, n_wave) or (n_plane, n_fiber, n_wave), in the
        working flux-density units.
    model : numpy.ndarray
        Selected primary gas model in the same flux-density units, aligned with the
        observed samples.
    secondary : numpy.ndarray or None
        Selected secondary model with the same layout and flux-density units as the primary
        model. Defaults to ``None``.

    Returns
    -------
    numpy.ndarray, shape (9, n_fiber, n_wave) or (9, n_wave)
        MODEL planes with plane 8 set to the BEST gas model and planes 2 (stellar + gas), 4
        (joint residual) and 5 (gas-subtracted observed) recomputed from it; secondary gas added
        when given.

    Raises
    ------
    ValueError
        Reported for ``f'Unexpected MODEL shape {data.shape}'``, ``f'BEST gas shape
        {gas_best.shape} != MODEL {data.shape[1:]}'``, ``f'Secondary gas shape
        {secondary_gas.shape} != MODEL {gas_best.shape}'``.
    """
    data = np.asarray(planes)
    if data.ndim not in (2, 3) or data.shape[0] not in (8, 9):
        raise ValueError(f'Unexpected MODEL shape {data.shape}')
    if data.ndim == 2:
        gas_best = np.asarray(model).reshape(-1)
    else:
        gas_best = np.asarray(model)
    if gas_best.shape != data.shape[1:]:
        raise ValueError(f'BEST gas shape {gas_best.shape} != MODEL {data.shape[1:]}')
    secondary_gas = None
    if secondary is not None:
        secondary_gas = np.asarray(secondary)
        if data.ndim == 2:
            secondary_gas = secondary_gas.reshape(-1)
        if secondary_gas.shape != gas_best.shape:
            raise ValueError(f'Secondary gas shape {secondary_gas.shape} != MODEL {gas_best.shape}')
    if data.shape[0] == 8:
        data = np.concatenate((data, np.empty_like(data[2:3])), axis=0)
    data[8] = gas_best
    data[2] = data[1] + data[8]
    data[5] = data[0] - data[8]
    data[4] = data[0] - data[2]
    if secondary_gas is not None:
        include_secondary_model(data, secondary_gas)
    return data


def include_secondary_model(data, secondary):
    """Update MODEL planes where secondary gas contributes, in current units.

    Called by ``adopt_best_model_planes`` and, at the end of ``dap.py``, on the RSS and average
    MODEL products when a secondary gas component was accepted. Only pixels where the secondary
    model is non-zero and the observed spectrum is not NaN are changed: plane 2 becomes stellar +
    primary + secondary, plane 4 the observed minus that total, and plane 5 the observed minus both
    gas components. ``data`` is modified in place.

    Parameters
    ----------
    data : numpy.ndarray
        MODEL planes containing the observed, stellar, joint, residual and gas-subtracted
        spectra in the same flux-density units.
    secondary : numpy.ndarray
        Secondary gas-model flux density aligned with the samples of each MODEL plane.

    Notes
    -----
    May modify ``data`` in place.
    """
    affected = (secondary != 0) & ~np.isnan(data[0])
    stellar = data[1][affected]
    primary = data[8][affected]
    second = secondary[affected]
    observed = data[0][affected]
    total = stellar + primary + second
    data[2][affected] = total
    data[4][affected] = observed - total
    data[5][affected] = observed - primary - second


def describe_model_gas_subtraction(header):
    """Document the gas-subtracted channel in full MODEL products.

    Called by ``dap.py`` when writing the integrated, average and full RSS MODEL files, so the
    header states that the ``no_gas_spec`` plane subtracts both the primary and any accepted
    secondary BEST gas. ``header`` is modified in place.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.
    """
    header.add_comment('no_gas_spec subtracts primary and any accepted secondary BEST gas.')


def append_primary_model(data, header):
    """Append the primary-only total to a full MODEL product.

    Called by ``dap.py`` for the integrated and average MODEL products: adds a plane with stellar +
    primary BEST gas only (without the secondary component) and names it ``mod_primary_best`` in the
    header (``NAME<n>``), so the primary-only model can be compared with the total.

    Parameters
    ----------
    data : numpy.ndarray, shape (n_plane, n_wave)
        MODEL planes in the standard order (1 = stellar, 8 = primary BEST gas).
    header : astropy.io.fits.Header
        FITS header to read or update as stated below.

    Returns
    -------
    numpy.ndarray, shape (n_plane + 1, n_wave)
        ``data`` with the stellar + primary BEST gas plane appended as the last plane.

    Notes
    -----
    May modify ``header`` in place.
    """
    header[f'NAME{data.shape[0]}'] = 'mod_primary_best'
    return np.concatenate((data, (data[1] + data[8])[None]), axis=0)


# Output-only diagnostics.  These routines never change fitted parameters,
# spectral models, original errors/masks, or which lines are measured.
FIT_QUALITY_W_BR = 4940.0  # 71 of 215 long-list lines in B
FIT_QUALITY_W_RI = 7350.0  # 71 in R, 73 in I


def add_emission_fit_quality(tab, wl, gas_spectrum, model_spectrum,
                             error_spectrum, bad_pixel_mask=None, suffix=''):
    """Add global and per-emission-line X_sq (reduced chi-square) and RMS.

    Each row is compared against that method's *complete gas-emission model* and the common
    continuum-subtracted gas spectrum. A pixel is included only if the original mask is clear,
    observed/model/error are finite, and its original error is positive. RMS is unweighted, in
    flux-density units.

    Global metrics use the full spectral wavelength range. Local metrics use +/- 3 measured Gaussian
    sigmas around each line's observed centroid; they compare against the FULL gas model, not an
    isolated line. This avoids treating adjacent/blended emission as residuals of the selected line.

    For consistency across parametric PM/PEK and moment-based NP, report a *nominal* reduced
    chi-square using three effective parameters (integrated flux, velocity, width) per measured
    line: nu_global=N-3*N_lines and nu_local=N_window-3. This is a diagnostic approximation, not the
    exact degrees of freedom of tied clusters or non-parametric measurements. Undefined chi-square
    (nu<=0) and unmeasurable lines remain NaN.

    Global columns are method-specific: NP uses X_sq/RMS, PM uses X_sq_pm/RMS_pm, and PEK uses
    X_sq_PEK/RMS_PEK. Per-line columns use ``X_sq_<id>_<wave>[_pm|_pek]``, ``RMS_...``, and
    ``fr_...``. fr is the sum of absolute full-model residuals / sum of absolute gas flux in the
    same unmasked local window; a zero denominator yields NaN. No numerical values of existing
    columns are modified.

    Parameters
    ----------
    tab : astropy.table.Table
        Measurement table of one method (NP, PM or PEK), one row per spectrum; ``X_sq<suffix>``
        and per-line ``X_sq_<line><suffix>`` and RMS columns are added in place.
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spectrum : array-like
        Stellar-subtracted flux density on the observed wavelength grid.
    model_spectrum : numpy.ndarray, shape (n_wave,) or (n_fiber, n_wave)
        Complete gas-emission model of this method (sum of all its line profiles), in the same
        flux units as ``gas_spectrum``.
    error_spectrum : array-like
        One-sigma flux-density error aligned with the gas spectrum.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    suffix : str
        Method suffix of the column names: ``''`` (NP), ``'_pm'`` (PM) or ``'_pek'`` (PEK).
        Defaults to ``''``.

    Returns
    -------
    astropy.table.Table
        The same ``tab`` with the quality columns added.

    Raises
    ------
    ValueError
        Reported for ``Gas data, emission model and errors must share a spectrum/RSS
        shape``, ``Wavelength grid must match the spectrum pixel dimension``, ``Fit-quality
        wavelength grid must be strictly increasing``, ``Table must contain one row per
        model spectrum``, ``Only NP, PM and PEK suffix conventions are supported``,
        ``Original bad-pixel mask must match the spectral data``.
    KeyError
        Reported for ``f'Missing fit-parameter columns for {key}{suffix}'``.

    Notes
    -----
    May modify ``tab`` in place.
    """
    wl = np.asarray(wl, dtype=float)
    observed = np.asarray(gas_spectrum, dtype=float)
    model = np.asarray(model_spectrum, dtype=float)
    errors = np.asarray(error_spectrum, dtype=float)
    single = observed.ndim == 1
    if single:
        observed = observed[None, :]
        model = model[None, :]
        errors = errors[None, :]
    if observed.ndim != 2 or model.shape != observed.shape or errors.shape != observed.shape:
        raise ValueError('Gas data, emission model and errors must share a spectrum/RSS shape')
    if wl.ndim != 1 or wl.size != observed.shape[1]:
        raise ValueError('Wavelength grid must match the spectrum pixel dimension')
    if not np.all(np.diff(wl) > 0):
        raise ValueError('Fit-quality wavelength grid must be strictly increasing')
    if len(tab) != observed.shape[0]:
        raise ValueError('Table must contain one row per model spectrum')
    if suffix not in ('', '_pm', '_pek'):
        raise ValueError('Only NP, PM and PEK suffix conventions are supported')
    if bad_pixel_mask is None:
        bad = np.zeros(observed.shape, dtype=bool)
    else:
        bad = np.asarray(bad_pixel_mask, dtype=bool)
        if single and bad.ndim == 1:
            bad = bad[None, :]
        if bad.shape != observed.shape:
            raise ValueError('Original bad-pixel mask must match the spectral data')

    valid = (~bad & np.isfinite(wl)[None, :] & np.isfinite(observed)
             & np.isfinite(model) & np.isfinite(errors) & (errors > 0))
    delta = observed - model
    line_keys = [c[len('flux_'):-len(suffix)] if suffix else c[len('flux_'):]
                 for c in tab.colnames if c.startswith('flux_')
                 and (c.endswith(suffix) if suffix else
                      not c.endswith(('_pm', '_pek')))]
    # Only complete kinematic line entries count toward effective degrees of
    # freedom. Missing or masked line results do not create fake measurements.
    measured_counts = np.zeros(len(tab), dtype=int)
    all_metrics = {}
    for key in line_keys:
        columns = [f'{field}_{key}{suffix}' for field in ('flux', 'vel', 'disp')]
        if not all(c in tab.colnames for c in columns):
            raise KeyError(f'Missing fit-parameter columns for {key}{suffix}')
        fluxes, velocities, widths = (np.asarray(tab[c], dtype=float) for c in columns)
        measurable = (np.isfinite(fluxes) & np.isfinite(velocities)
                      & np.isfinite(widths) & (widths > 0))
        measured_counts += measurable.astype(int)
        rest_wave = float(key.rsplit('_', 1)[-1])
        local_chi = np.full(len(tab), np.nan, dtype=float)
        local_rms = np.full(len(tab), np.nan, dtype=float)
        local_fr = np.full(len(tab), np.nan, dtype=float)
        for i in np.flatnonzero(measurable):
            center = rest_wave * (1.0 + velocities[i] / 299792.458)
            # Search only the local pixels; avoid scanning the entire RSS
            # wavelength grid for every one of the 215 catalogue lines.
            low = np.searchsorted(wl, center - 3.0 * widths[i], side='left')
            high = np.searchsorted(wl, center + 3.0 * widths[i], side='right')
            local_valid = valid[i, low:high]
            n = int(np.count_nonzero(local_valid))
            if n:
                r = delta[i, low:high][local_valid]
                local_rms[i] = np.sqrt(np.mean(r**2))
                observed_local = observed[i, low:high][local_valid]
                denominator = np.sum(np.abs(observed_local))
                if np.isfinite(denominator) and denominator > 0:
                    local_fr[i] = np.sum(np.abs(r)) / denominator
                if n > 3:
                    e = errors[i, low:high][local_valid]
                    local_chi[i] = np.sum((r / e)**2) / (n - 3)
        all_metrics[f'X_sq_{key}{suffix}'] = local_chi
        all_metrics[f'RMS_{key}{suffix}'] = local_rms
        all_metrics[f'fr_{key}{suffix}'] = local_fr

    global_chi = np.full(len(tab), np.nan, dtype=float)
    global_rms = np.full(len(tab), np.nan, dtype=float)
    for i in range(len(tab)):
        n = int(np.count_nonzero(valid[i]))
        if n and measured_counts[i]:
            residual = delta[i, valid[i]]
            global_rms[i] = np.sqrt(np.mean(residual**2))
            dof = n - 3 * measured_counts[i]
            if dof > 0:
                global_chi[i] = np.sum((residual/errors[i, valid[i]])**2)/dof
    # Preserve a predictable order: global fields, then paired per-line fields.
    # Global names distinguish the three measurement methods directly in
    # their source FITS tables; local line suffixes remain unchanged.
    global_suffix = {'': '', '_pm': '_pm', '_pek': '_PEK'}[suffix]
    tab[f'X_sq{global_suffix}'] = global_chi
    tab[f'RMS{global_suffix}'] = global_rms
    for key, values in all_metrics.items():
        tab[key] = values
    return tab



def add_gas_sigma_kms(tab, wl, lsf_spectrum, suffix=''):
    """Store the LSF-deconvolved intrinsic Gaussian velocity sigma per line.

    Called by ``dap.py`` for the NP, PM and PEK tables of the integrated and per-fiber fits. For
    every ``disp_<line><suffix>`` column (observed Gaussian sigma in Å) it subtracts the
    instrumental LSF sigma interpolated at the observed line centre (from ``vel_<line>``) in
    quadrature and converts to km/s, writing ``sigma_kms_<line><suffix>``; values are NaN when the
    observed sigma is smaller than the LSF sigma or an input is missing.

    Parameters
    ----------
    tab : astropy.table.Table
        Per-fiber NP (suffix=''), PM ('_pm'), or PEK ('_pek') line table.
        Its disp_* columns contain *observed* Gaussian sigma in Angstrom.
    wl : 1D array
        Wavelength sampling of the spectral LSF, in Angstrom.
    lsf_spectrum : 1D or 2D array
        Instrumental Gaussian sigma in Angstrom, on ``wl``. A single 1D
        array is shared by all fibers; 2D is (n_fibers, n_wavelengths).
    suffix : str
        FITS line-column suffix, unchanged from the measurement method.
        Defaults to ``''``.

    Returns
    -------
    astropy.table.Table
        The same ``tab`` with the intrinsic-sigma columns (km/s) added in place.

    Raises
    ------
    ValueError
        Reported for ``'Unknown line suffix: ' + str(suffix)``, ``wl must be a finite,
        strictly increasing 1D grid``, ``lsf_spectrum shape must be (n_wl,) or (n_fiber,
        n_wl)``.

    Notes
    -----
    The calculation is::

        sigma_intrinsic_kms = c * sqrt(sigma_observed_A**2 - LSF_A**2) / lambda_observed_A

    The LSF is interpolated at that line's measured observed wavelength.
    A line with sigma_observed_A < LSF_A is unresolved: NaN is stored;
    neither the LSF nor the measured width is modified. This corrects
    the legacy sqrt(abs(...)) and global LSF-rescaling prescriptions.
    This function only adds output columns; it does not alter fit results.
    """
    if suffix not in ('', '_pm', '_pek'):
        raise ValueError('Unknown line suffix: ' + str(suffix))
    wave = np.asarray(wl, dtype=float)
    if wave.ndim != 1 or not np.all(np.isfinite(wave)) or not np.all(np.diff(wave) > 0):
        raise ValueError('wl must be a finite, strictly increasing 1D grid')
    n_fib = len(tab)
    lsf = np.asarray(lsf_spectrum, dtype=float)
    if lsf.shape == (len(wave),):
        lsf = np.broadcast_to(lsf, (n_fib, len(wave)))
    if lsf.shape != (n_fib, len(wave)):
        raise ValueError('lsf_spectrum shape must be (n_wl,) or (n_fiber, n_wl)')
    c_kms = 299792.458
    disp_names = [name for name in tab.colnames
                  if name.startswith('disp_') and
                  (name.endswith(suffix) if suffix else
                   not name.endswith(('_pm', '_pek')))]
    for disp_name in disp_names:
        key = disp_name[len('disp_'):]
        # The spectral line identity ends in its rest wavelength and optional suffix.
        wavelength_key = key[:-len(suffix)] if suffix else key
        try:
            wave_rest = float(wavelength_key.rsplit('_', 1)[-1])
        except (ValueError, IndexError):
            continue
        vel_name = 'vel_' + key
        if vel_name not in tab.colnames:
            continue
        sigma_obs = np.asarray(tab[disp_name], dtype=float)
        velocity = np.asarray(tab[vel_name], dtype=float)
        centers = wave_rest * (1.0 + velocity / c_kms)
        result = np.full(n_fib, np.nan, dtype=np.float32)
        for i in range(n_fib):
            if not (np.isfinite(centers[i]) and centers[i] > 0 and
                    np.isfinite(sigma_obs[i]) and sigma_obs[i] > 0):
                continue
            lsf_here = np.interp(centers[i], wave, lsf[i], left=np.nan, right=np.nan)
            if not (np.isfinite(lsf_here) and lsf_here > 0):
                continue
            intrinsic_squared = sigma_obs[i]**2 - lsf_here**2
            if intrinsic_squared >= 0:
                result[i] = c_kms * np.sqrt(intrinsic_squared) / centers[i]
        tab['sigma_kms_' + key] = result
    return tab




def build_average_emission_quality_table(wl, gas_spectrum, error_spectrum,
                                         bad_pixel_mask, models, tab_el,
                                         reference_pm):
    """Return per-line diagnostics of the average RSS gas spectrum as a table.

    For each method independently, mean the gas and full emission models over the same
    unmasked/finite fibers at each pixel. Propagate independent original pixel errors for the mean
    in quadrature. Measure each full-model residual within +/-3 integrated PM Gaussian sigmas,
    without new S/N or positivity selections. These statistics are not spatially resolved fits:
    velocity mixing can broaden the averaged emission lines.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spectrum : array-like
        Stellar-subtracted flux density on the observed wavelength grid.
    error_spectrum : array-like
        One-sigma flux-density error aligned with the gas spectrum.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
    models : dict of str to numpy.ndarray
        Complete gas-emission model of each method, keyed by its column suffix (``''``,
        ``'_pm'``, ``'_pek'``), each with shape (n_fiber, n_wave) in the units of
        ``gas_spectrum``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    reference_pm : astropy.table.Table
        Integrated-spectrum PM table (one row); its line velocities place the ±3 sigma windows
        in which the per-line X_sq and RMS of the average spectrum are computed.

    Returns
    -------
    astropy.table.Table
        One row per method and line with the reduced chi-square, RMS and pixel count of the
        average gas spectrum (written as the AVG emission-quality extension).

    Raises
    ------
    ValueError
        Reported for ``Average-quality spectrum, error and mask shapes must match``,
        ``Average-quality wavelength grid size mismatch``, ``f'Average-quality {suffix}
        model shape mismatch'``.
    """
    from astropy.table import Table
    wave = np.asarray(wl, float)
    gas = np.asarray(gas_spectrum, float)
    err = np.asarray(error_spectrum, float)
    bad = np.asarray(bad_pixel_mask, bool)
    if gas.ndim != 2 or err.shape != gas.shape or bad.shape != gas.shape:
        raise ValueError('Average-quality spectrum, error and mask shapes must match')
    if wave.shape != (gas.shape[1],):
        raise ValueError('Average-quality wavelength grid size mismatch')
    rows = []
    results = {}
    for suffix, mod in models.items():
        model = np.asarray(mod, float)
        if model.shape != gas.shape:
            raise ValueError(f'Average-quality {suffix} model shape mismatch')
        ok = (~bad & np.isfinite(gas) & np.isfinite(model)
              & np.isfinite(err) & (err > 0))
        n = np.sum(ok, axis=0)
        good = n > 0
        data_sum = np.sum(np.where(ok, gas, 0.0), axis=0)
        model_sum = np.sum(np.where(ok, model, 0.0), axis=0)
        err_sq_sum = np.sum(np.where(ok, err**2, 0.0), axis=0)
        gmean = np.full(wave.shape, np.nan)
        mmean = np.full(wave.shape, np.nan)
        emean = np.full(wave.shape, np.nan)
        gmean[good] = data_sum[good] / n[good]
        mmean[good] = model_sum[good] / n[good]
        emean[good] = np.sqrt(err_sq_sum[good]) / n[good]
        results[suffix] = (gmean, mmean, emean)
    for line in tab_el:
        key = f"{str(line['id']).strip()}_{float(line['wl']):.2f}"
        vel_key = f'vel_{key}_pm'
        disp_key = f'disp_{key}_pm'
        if (vel_key in reference_pm.colnames and disp_key in reference_pm.colnames
                and len(reference_pm) == 1):
            v = float(reference_pm[vel_key][0])
            sigma = float(reference_pm[disp_key][0])
        else:
            v = np.nan
            sigma = np.nan
        if np.isfinite(v) and np.isfinite(sigma) and sigma > 0:
            center = float(line['wl']) * (1.0 + v / 299792.458)
            lo = np.searchsorted(wave, center - 3.0*sigma, side='left')
            hi = np.searchsorted(wave, center + 3.0*sigma, side='right')
        else:
            lo = hi = 0
        row = {'line': key, 'wl': float(line['wl'])}
        for suffix in ('np', 'pm', 'pek', 'best'):
            chi = rms = fr = np.nan
            if suffix in results and hi > lo:
                g, m, e = results[suffix]
                valid = (np.isfinite(g[lo:hi]) & np.isfinite(m[lo:hi])
                         & np.isfinite(e[lo:hi]) & (e[lo:hi] > 0))
                nn = int(np.count_nonzero(valid))
                if nn:
                    resid = (g[lo:hi]-m[lo:hi])[valid]
                    rms = float(np.sqrt(np.mean(resid**2)))
                    norm = np.sum(np.abs(g[lo:hi][valid]))
                    if norm > 0 and np.isfinite(norm):
                        fr = float(np.sum(np.abs(resid)) / norm)
                    if nn > 3:
                        chi = float(np.sum((resid/e[lo:hi][valid])**2) / (nn-3))
            row[f'X_sq_avg_{suffix}'] = chi
            row[f'RMS_avg_{suffix}'] = rms
            row[f'fr_avg_{suffix}'] = fr
        rows.append(row)
    # Store these measurements in the DAP FITS product, not a separate ECSV.
    return Table(rows=rows)



def build_average_measurement_statistics_table(tab_pt, measurement_tables, expnum):
    """Summarize fiber measurements with paired error columns and field metadata.

    Only scalar numeric measurement columns having an ``e_<name>`` partner are included. The sample
    count ``N_fibers`` refers to finite measurements, *independently of whether their reported
    errors are usable*. ``N_error`` counts those measurements with finite positive errors. Signed
    measurements are accepted; no S/N cuts or positivity constraints are added to values.

    Mean and sample standard deviation use all finite measurement values. For N>=2, the error of the
    mean combines sample scatter and available reported uncertainties:

      sqrt(std**2 / N + sum(e_i**2 for valid errors) / N**2).

    This retains the previous conservative convention; intrinsic spatial scatter and measurement
    noise may overlap. If N_error < N_fibers, the reported-error contribution is incomplete
    (possibly an underestimate), indicated explicitly by N_error. If no errors are reported,
    ``error`` is the scatter-only standard error when N>=2; when N=1 it is NaN. ``std`` is NaN for
    N=1. No missing errors are imputed as exact zeros.

    COEFFS are grouped by their rsp template identifier, which is encoded in the parameter name
    (e.g. 'weight[rsp=3]'). EXPNUM, RA_MEAN and DEC_MEAN are metadata parameter rows; their error
    columns and uncertainty fields are empty/NaN. RA is a circular mean, DEC an arithmetic mean,
    both using PT fibers with finite RA and Dec.

    Parameters
    ----------
    tab_pt : astropy.table.Table
        Pointing table aligned with the input data rows.
    measurement_tables : dict of str to astropy.table.Table or None
        Per-fiber tables to summarize, keyed by the source label written in the ``source``
        column (e.g. ``'RSP'``, ``'NP'``, ``'PM'``, ``'PEK'``, ``'BEST'``); ``None`` entries are
        skipped.
    expnum : int
        Exposure number used in product identifiers or cache keys.

    Returns
    -------
    result : astropy.table.Table
        Columns ``source``, ``parameter``, ``N_fibers``, ``N_error``, ``mean``, ``std``,
        ``error``: three META rows (EXPNUM, RA_MEAN, DEC_MEAN) followed by one row per measured
        parameter (written as AVG_PARAM_STATS).

    Raises
    ------
    ValueError
        Reported for ``PT ra and dec must be aligned one-dimensional columns``.
    """
    names = ('source', 'parameter', 'N_fibers', 'N_error',
             'mean', 'std', 'error')
    dtypes = ('U16', 'U160', 'i8', 'i8', 'f8', 'f8', 'f8')
    result = Table(names=names, dtype=dtypes)

    ra = np.ma.asarray(tab_pt['ra'], dtype=float).filled(np.nan)
    dec = np.ma.asarray(tab_pt['dec'], dtype=float).filled(np.nan)
    if ra.ndim != 1 or dec.ndim != 1 or ra.shape != dec.shape:
        raise ValueError('PT ra and dec must be aligned one-dimensional columns')
    valid_coords = np.isfinite(ra) & np.isfinite(dec)
    n_coords = int(np.count_nonzero(valid_coords))
    ra_mean = dec_mean = np.nan
    if n_coords:
        theta = np.deg2rad(np.mod(ra[valid_coords], 360.0))
        sine = np.mean(np.sin(theta))
        cosine = np.mean(np.cos(theta))
        if np.hypot(sine, cosine) > 1.e-12:
            ra_mean = float(np.rad2deg(np.arctan2(sine, cosine)) % 360.0)
        dec_mean = float(np.mean(dec[valid_coords]))

    exp_mean = float(expnum) if expnum is not None and int(expnum) >= 0 else np.nan
    for param, mean, n in (('EXPNUM', exp_mean, len(tab_pt)),
                           ('RA_MEAN', ra_mean, n_coords),
                           ('DEC_MEAN', dec_mean, n_coords)):
        result.add_row(('META', param, n, 0, mean, np.nan, np.nan))

    for source, table in measurement_tables.items():
        if table is None:
            continue
        if source == 'COEFFS' and 'rsp' in table.colnames:
            rsp_ids = np.asarray(table['rsp'], dtype=int)
            subgroups = [(int(k), rsp_ids == k) for k in np.unique(rsp_ids)]
        else:
            subgroups = [(None, np.ones(len(table), dtype=bool))]

        for column in table.colnames:
            if column.startswith('e_') or 'e_' + column not in table.colnames:
                continue
            error_column = 'e_' + column
            try:
                values = np.ma.asarray(table[column], dtype=float).filled(np.nan)
                errors = np.ma.asarray(table[error_column], dtype=float).filled(np.nan)
            except (TypeError, ValueError):
                continue
            if values.ndim != 1 or errors.shape != values.shape:
                continue

            for rsp, subgroup in subgroups:
                has_measurement = subgroup & np.isfinite(values)
                n = int(np.count_nonzero(has_measurement))
                if n == 0:
                    continue
                has_error = has_measurement & np.isfinite(errors) & (errors > 0)
                ne = int(np.count_nonzero(has_error))
                x = values[has_measurement]
                mean = float(np.mean(x))
                std = float(np.std(x, ddof=1)) if n > 1 else np.nan
                scatter_term = std**2 / n if n > 1 else 0.0
                measurement_term = float(np.sum(errors[has_error]**2)) / n**2
                error = (float(np.sqrt(scatter_term + measurement_term))
                         if n > 1 or ne > 0 else np.nan)
                parameter = column if rsp is None else f'{column}[rsp={rsp}]'
                result.add_row((str(source), parameter, n, ne,
                                mean, std, error))
    return result


def add_average_xsq_statistics(tab_avg_stats, measurement_tables):
    """Append every finite global and per-line X_sq measurement to the summary.

    These are fit-quality statistics, not measurements with an ``e_`` column. Their means and sample
    standard deviations are computed across fibers; ``error`` is the scatter standard error
    (std/sqrt(N)) when N>1. ``N_error`` is zero because no independent formal X_sq uncertainties
    exist. The original NP/PM/PEK quality columns are never modified.

    Parameters
    ----------
    tab_avg_stats : astropy.table.Table
        Summary table from ``build_average_measurement_statistics_table``; rows are appended in
        place.
    measurement_tables : dict of str to astropy.table.Table or None
        The same per-fiber tables, keyed by source label; their ``X_sq`` and ``X_sq_*`` columns
        are summarized.

    Returns
    -------
    astropy.table.Table
        ``tab_avg_stats`` with one row per X_sq column (mean, sample std and std/sqrt(N) across
        fibers with finite values).
    """
    for source, table in measurement_tables.items():
        if table is None:
            continue
        for name in table.colnames:
            if not (name == 'X_sq' or name.startswith('X_sq_')):
                continue
            try:
                data = np.ma.asarray(table[name], dtype=float).filled(np.nan)
            except (TypeError, ValueError):
                continue
            if data.ndim != 1:
                continue
            values = data[np.isfinite(data)]
            n = len(values)
            if n == 0:
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if n > 1 else np.nan
            error = float(std / np.sqrt(n)) if n > 1 else np.nan
            tab_avg_stats.add_row((str(source), str(name), n, 0, mean, std, error))
    return tab_avg_stats



def average_model_channels(model_cube, include=None):
    """Masked mean of every MODEL plane, with no full-cube temporary arrays.

    Input: (n_plane, n_fiber, n_wave). Nonfinite entries do not contribute.
    Each channel is averaged independently over valid fibers for each pixel.
    Output: (n_plane, n_wave), float32, with NaN at wholly masked pixels.

    Parameters
    ----------
    model_cube : numpy.ndarray, shape (n_plane, n_fiber, n_wave)
        Model spectra in their existing flux-density units.
    include : array-like of bool or None
        Selection of input fibers or valid wavelength samples for the average. Defaults to
        ``None``.

    Returns
    -------
    numpy.ndarray, shape (n_plane, n_wave)
        Mean over included fibers. Per-plane and per-wavelength means omit nonfinite
        samples.

    Raises
    ------
    ValueError
        Reported for ``MODEL must have (n_plane, n_fiber, n_wavelength) axes``.
    """
    planes = np.asarray(model_cube)
    if planes.ndim != 3:
        raise ValueError('MODEL must have (n_plane, n_fiber, n_wavelength) axes')
    n_plane, n_fiber, n_wave = planes.shape
    sums = np.zeros((n_plane, n_wave), dtype=np.float64)
    counts = np.zeros((n_plane, n_wave), dtype=np.int32)
    for i in range(n_fiber):
        if include is not None and not include[i]:
            continue
        spec = planes[:, i, :]
        valid = np.isfinite(spec)
        sums += np.where(valid, spec, 0.0)
        counts += valid
    average = np.full((n_plane, n_wave), np.nan, dtype=np.float32)
    ok = counts > 0
    average[ok] = sums[ok] / counts[ok]
    return average

def get_input_expnum(hdr_primary, hdr_flux, tab_pt):
    """Find EXPNUM in an input FITS header, then in PT if unambiguous.

    Called by ``dap.py`` when building the AVG_PARAM_STATS table, whose first META row records the
    exposure number. Looks for ``EXPNUM`` in the primary and FLUX headers, then for a single common
    value in the PT columns ``EXPNUM``, ``exposure`` or ``expnum``; returns -1 with a warning when
    none is found.

    Parameters
    ----------
    hdr_primary : astropy.io.fits.Header
        Primary input header searched for the exposure identifier.
    hdr_flux : astropy.io.fits.Header
        Flux header checked after the primary header.
    tab_pt : astropy.table.Table
        Pointing table aligned with the input data rows.

    Returns
    -------
    int
        Exposure number from a recognized header key or an unambiguous pointing table
        value. Returns −1 when none can be resolved.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    for header in (hdr_primary, hdr_flux):
        if header is None:
            continue
        value = header.get('EXPNUM')
        if value is not None:
            try:
                number = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            return number
    for name in ('EXPNUM', 'exposure', 'expnum'):
        if name not in tab_pt.colnames:
            continue
        try:
            data = np.ma.asarray(tab_pt[name], dtype=float).filled(np.nan)
            unique = np.unique(data[np.isfinite(data)])
        except (TypeError, ValueError):
            continue
        if len(unique) == 1 and unique[0].is_integer():
            return int(unique[0])
    print('# WARNING: EXPNUM unavailable in input headers/PT; using -1 in AVG_PARAM_STATS')
    return -1


def plot_first_last_rss_diagnostics(wl, rss_flux, rss_eflux, bad_pixel_mask,
                                    output_model, pek_model, output_path, label,
                                    fig_type='png', best_model=None):
    """Save first/last RSS spectra and three zooms per fiber, without plt.show.

    Use existing output-model planes: 1=stellar, 6=NP gas, 7=PM gas. Plot PEK directly from its
    separate model array when available. Does not change a single fit, mask, error or model plane.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    rss_flux : array-like
        Flux density on the observed wavelength grid, shape (n_fiber, n_wave), in the fit's
        working flux-density units.
    rss_eflux : array-like
        One-sigma flux-density error, shape (n_fiber, n_wave), in the same units as the RSS
        flux.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
    output_model : numpy.ndarray, shape (n_plane, n_fiber, n_wave)
        RSS MODEL planes in the standard order; plane 1 (stellar), 6 (NP gas) and 7 (PM gas) are
        plotted. Only the first and last fiber are read.
    pek_model : numpy.ndarray, shape (n_fiber, n_wave) or None
        PEK gas model, plotted when given; ``None`` omits the PEK curve.
    output_path : str or pathlib.Path
        Directory in which the figures are written.
    label : str
        Run label inserted in the figure file names
        (``output_<first|last>[_<zoom>].<label>.<fig_type>``).
    fig_type : str
        Image format and file extension passed to ``savefig`` (e.g. ``'png'``, ``'pdf'``).
        Defaults to ``'png'``.
    best_model : numpy.ndarray, shape (n_fiber, n_wave) or None
        BEST gas model, plotted when given. Defaults to ``None``.

    Returns
    -------
    saved : list of str
        Paths of the eight figures written (first and last fiber; full range and the 4800-5030,
        6500-6600 and 6700-6750 Å zooms).

    Raises
    ------
    ValueError
        Reported for ``Unexpected RSS/model shape for diagnostic figures``, ``Unexpected
        PEK model shape for diagnostic figures``, ``Unexpected BEST model shape for
        diagnostic figures``.

    Notes
    -----
    Writes the figures into ``output_path`` as ``output_first.<label>.<fig_type>``,
    ``output_first_5000.<label>.<fig_type>``, ``output_first_6500…``, ``output_first_6700…`` and the
    same four for ``last``; figures are closed after saving.
    """
    import matplotlib.pyplot as plt
    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(rss_flux, dtype=float)
    err = np.asarray(rss_eflux, dtype=float)
    bad = np.asarray(bad_pixel_mask, dtype=bool)
    # Plot only two fibers: do not double the entire float32 MODEL cube.
    planes = np.asarray(output_model)
    if (flux.ndim != 2 or err.shape != flux.shape or bad.shape != flux.shape
            or planes.ndim != 3 or planes.shape[1:] != flux.shape
            or planes.shape[0] < 8 or wl.shape != (flux.shape[1],)):
        raise ValueError('Unexpected RSS/model shape for diagnostic figures')
    pek = None if pek_model is None else np.asarray(pek_model, dtype=float)
    best = None if best_model is None else np.asarray(best_model)
    if pek is not None and pek.shape != flux.shape:
        raise ValueError('Unexpected PEK model shape for diagnostic figures')
    if best is not None and best.shape != flux.shape:
        raise ValueError('Unexpected BEST model shape for diagnostic figures')
    views = [('full', None), ('5000', (4800, 5030)),
             ('6500', (6500, 6600)), ('6700', (6700, 6750))]
    saved = []
    with plt.rc_context({'text.usetex': False}):
        for name, idx in (('first', 0), ('last', len(flux)-1)):
            usable = ~bad[idx] & np.isfinite(wl)
            observed = np.where(usable, flux[idx], np.nan)
            errors = np.where(usable, err[idx], np.nan)
            stellar = np.where(usable, planes[1, idx], np.nan)
            pm = np.where(usable, planes[7, idx], np.nan)
            np_model = np.where(usable, planes[6, idx], np.nan)
            pek_now = None if pek is None else np.where(usable, pek[idx], np.nan)
            best_now = None if best is None else np.where(usable, best[idx], np.nan)
            for part, limits in views:
                keep = np.ones(wl.shape, dtype=bool) if limits is None else (
                    (wl >= limits[0]) & (wl <= limits[1]))
                if not np.any(keep):
                    continue
                fig, ax = plt.subplots(figsize=(12, 4.5))
                x = wl[keep]
                ax.plot(x, observed[keep], color='black', lw=1, label='Observed')
                ax.plot(x, stellar[keep], color='tab:orange', lw=1, label='Stellar model')
                ax.plot(x, (stellar+np_model)[keep], color='tab:blue', lw=1,
                        label='Stellar + NP')
                ax.plot(x, (stellar+pm)[keep], color='tab:green', lw=1,
                        label='Stellar + PM')
                if pek_now is not None:
                    ax.plot(x, (stellar+pek_now)[keep], color='tab:red', lw=1,
                            label='Stellar + PEK')
                if best_now is not None:
                    ax.plot(x, (stellar+best_now)[keep], color='tab:purple', lw=1.2,
                            label='Stellar + BEST')
                ax.plot(x, errors[keep], color='gray', lw=0.8,
                        alpha=0.6, label='Pixel error')
                ax.set(xlabel='Wavelength [Angstrom]', ylabel='Flux density',
                       title=f'{label}: {name} fiber #{idx} ({part})')
                ax.legend(fontsize=8, ncol=3)
                fig.tight_layout()
                filename = os.path.join(output_path,
                                        f'output_{name}{"" if part == "full" else "_"+part}.{label}.{fig_type}')
                fig.savefig(filename)
                plt.close(fig)
                saved.append(filename)
    return saved

def _no_traceback(type, value, traceback):
  """Print an exception without its traceback.

  Installed as ``sys.excepthook`` by some command-line scripts (e.g. ``sim_spec_rsp``,
  ``preprocess_manga``, ``gen_output_model``) when not in debug mode, so that an error prints only
  its message. Not called within ``dap_core`` itself.

  Parameters
  ----------
  type : type
      Exception class (unused).
  value : BaseException
      Exception instance; its message is printed.
  traceback : types.TracebackType
      Traceback object (unused).

  Notes
  -----
  May print progress, diagnostics, or the result to the terminal.
  """
  print(value)



def empirical_eline_errors(
    flux, disp, wl_obs, noise, dw,
    c_flux=0.67, c_vel=1.46, c_disp=0.70
):
    """Empirical Gaussian-line uncertainties (Lenz & Ayres type).

    Not called within lvmdap. Computes approximate 1-sigma errors of a single Gaussian line from its
    quality factor Q = (amplitude / noise) * sqrt(FWHM / pixel size), following the Lenz & Ayres
    (1992) scaling; returns NaN for non-finite or non-positive inputs.

    Parameters
    ----------
    flux : float
        Integrated emission-line flux.
    disp : float
        Observed Gaussian sigma in Angstrom.
    wl_obs : float
        Observed central wavelength in Angstrom.
    noise : float
        Local error-spectrum or residual RMS (flux density).
    dw : float
        Wavelength sampling in Angstrom/pixel.

    c_flux : float
        Coefficient for the flux error: e_flux = abs(flux) / (c_flux * Q), in the units of
        ``flux``. Defaults to ``0.67``.
    c_vel : float
        Lenz & Ayres coefficient for the centroid error: e_vel = (c / wl_obs) * FWHM / (c_vel *
        Q), in km/s. Defaults to ``1.46``.
    c_disp : float
        Coefficient for the dispersion error: e_disp = (c / wl_obs) * sigma / (c_disp * Q), in
        km/s. Defaults to ``0.7``.

    Returns
    -------
    e_flux : float
        Integrated-flux uncertainty.
    e_vel : float
        Centroid velocity uncertainty, km/s.
    e_disp : float
        Gaussian velocity-dispersion uncertainty, km/s.
    """
    c = 299792.458

    if not all(np.isfinite(x) for x in
               (flux, disp, wl_obs, noise, dw)):
        return np.nan, np.nan, np.nan

    if disp <= 0 or wl_obs <= 0 or noise <= 0 or dw <= 0:
        return np.nan, np.nan, np.nan

    fwhm = 2.354820045 * disp
    amplitude = abs(flux) / (np.sqrt(2*np.pi) * disp)

    Q = (amplitude / noise) * np.sqrt(fwhm / dw)

    if Q <= 0:
        return np.nan, np.nan, np.nan

    e_flux = abs(flux) / (c_flux * Q)
    e_vel = (c / wl_obs) * fwhm / (c_vel * Q)
    e_disp = (c / wl_obs) * disp / (c_disp * Q)

    return e_flux, e_vel, e_disp


def pm_cluster_weighted_errors(wl, eflux, rest_waves, fluxes, vel, sigma,
                               bad_pixel_mask=None, fit_padding=30.0,
                               fit_background=True):
    """Return (e_flux per component, e_vel km/s, e_sigma Angstrom).

    Args: wl, eflux: observed Angstrom grid and its per-pixel 1-sigma flux-density errors.
    rest_waves: reference vacuum/air wavelengths for the cluster, as used by fit. fluxes: fitted
    integrated flux for each line (same units as flux density * Angstrom). vel: fitted common v0 in
    km/s; sigma: fitted common Gaussian wavelength sigma in Angstrom. bad_pixel_mask: optional FITS
    integer/boolean mask; all nonzero entries excluded. fit_padding: same window as
    fit_emission_line_system. fit_background: if True, marginalize over locally fitted constant
    background.

    Assumptions: independent spectral errors, a common Gaussian sigma and common velocity for the
    fitted cluster, no prior constraints or parameter bounds. The returned uncertainty of sigma is
    in Angstrom, matching PM 'disp'.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    rest_waves : array-like
        Rest-frame line wavelengths in Å, one per line.
    fluxes : numpy.ndarray, shape (n_line,)
        Integrated fluxes of the cluster members from the PM fit, in the flux units of ``eflux``
        times Å.
    vel : float or array-like
        Velocity in km/s.
    sigma : float
        Common Gaussian sigma of the cluster in Å (observed frame); must be finite and positive.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    fit_padding : float
        Padding in Å around the fitted line wavelengths. Defaults to ``30.0``.
    fit_background : bool
        If True, a constant local background is included as a free parameter of the Fisher
        matrix (marginalized), which increases the errors. Defaults to ``True``.

    Returns
    -------
    e_flux : numpy.ndarray, shape (n_line,)
        1-sigma flux error of each member.
    e_vel : float
        1-sigma error of the common velocity in km/s.
    e_sigma : float
        1-sigma error of the common sigma in Å.

    Raises
    ------
    ValueError
        Reported for ``wl, eflux, and mask must have the same one-dimensional shape``,
        ``rest_waves and fluxes must have identical non-empty shapes``.
    """
    wl = np.asarray(wl, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    rest_waves = np.atleast_1d(np.asarray(rest_waves, dtype=float))
    fluxes = np.atleast_1d(np.asarray(fluxes, dtype=float))
    if bad_pixel_mask is None:
        bad = np.zeros(wl.shape, dtype=bool)
    else:
        bad = np.asarray(bad_pixel_mask) != 0
    if wl.ndim != 1 or wl.shape != eflux.shape or wl.shape != bad.shape:
        raise ValueError('wl, eflux, and mask must have the same one-dimensional shape')
    if rest_waves.shape != fluxes.shape or rest_waves.size == 0:
        raise ValueError('rest_waves and fluxes must have identical non-empty shapes')

    n = len(fluxes)
    fallback = (np.full(n, np.nan), np.nan, np.nan)
    c = 299792.458
    if (not np.all(np.isfinite(rest_waves)) or
        not np.all(np.isfinite(fluxes)) or
        not np.isfinite(vel) or not np.isfinite(sigma) or sigma <= 0):
        return fallback

    centers = rest_waves * (1.0 + vel / c)
    # LVM's wavelength array is monotonically increasing.  Select the
    # cluster interval with binary search, rather than scanning the full RSS.
    lo = np.searchsorted(wl, np.min(centers) - fit_padding, side='left')
    hi = np.searchsorted(wl, np.max(centers) + fit_padding, side='right')
    window_wl = wl[lo:hi]
    window_e = eflux[lo:hi]
    valid = (~bad[lo:hi] & np.isfinite(window_wl) &
             np.isfinite(window_e) & (window_e > 0))
    npar = n + 2 + int(fit_background)
    if np.count_nonzero(valid) <= npar + 2:
        return fallback

    x = window_wl[valid]
    e = window_e[valid]
    delta = (x[:, None] - centers[None, :]) / sigma
    profiles = np.exp(-0.5 * delta**2) / (np.sqrt(2*np.pi) * sigma)
    # model = sum_i F_i * profiles[:,i] + B
    d_flux = profiles
    d_velocity = np.sum(fluxes[None, :] * profiles * (delta / sigma) *
                        (rest_waves[None, :] / c), axis=1)
    d_sigma = np.sum(fluxes[None, :] * profiles *
                     (delta**2 - 1.0) / sigma, axis=1)
    columns = [d_flux, d_velocity[:, None], d_sigma[:, None]]
    if fit_background:
        columns.append(np.ones((len(x), 1)))
    jac = np.column_stack(columns)
    whitened = jac / e[:, None]
    try:
        _, s, vt = np.linalg.svd(whitened, full_matrices=False)
        if s.size != npar or s[-1] <= s[0] * 1e-10:
            return fallback  # Unconstrained or degenerate, do not invent precise errors.
        # (J^T W J)^-1 = V diag(1/s^2) V^T; U is not needed.
        cov = (vt.T * (1.0 / s**2)) @ vt
        errors = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        return fallback
    return errors[:n], float(errors[n]), float(errors[n+1])


##############################################################################
# END: LVM-DAP main functions
##############################################################################


def load_input_data(args, ny_range=None, nx_range=None,
                    sky_hack=False, mask_to_val=True, flux_scale=1e16):
    """Load spectral data, associated errors, LSF, and pointing table.

    Supported input formats: - LVM RSS / LVMCFrame (default) - Generic RSS (args.in_rss) - LVM
    Simulator (args.lvmsim) - 3DCubeGen spatial cube (args.in_cube; WCS-derived PT)

    Parameters
    ----------
    args : argparse.Namespace
        Command-line and YAML configuration parameters.
    ny_range, nx_range : optional
        Spectral selection ranges passed to the loading functions.
        Defaults are ``ny_range`` = ``None``, ``nx_range`` = ``None``.
    sky_hack : bool
        Apply the sky_hack option when loading LVM data.
        Defaults to ``False``.
    mask_to_val : bool
        Replace non-finite flux and error values with interpolated values.
        Defaults to ``True``.

    flux_scale : float
        Factor by which the input flux and its 1-sigma errors are both multiplied on loading
        (the DAP works in units of 1e-16 erg/s/cm^2/Å for LVM frames). Passed to every loader.
        Defaults to ``1e16``.

    Returns
    -------
    wl__w : ndarray
        Wavelength array.
    rss_flux_org : ndarray
        Original RSS flux spectra, after optional cleaning.
    rss_eflux_org : ndarray
        Original RSS error spectra, after optional cleaning.
    hdr_flux_org : fits.Header
        Flux FITS header.
    hdr_0 : fits.Header
        Primary FITS header.
    LSF_rss_org : ndarray
        LSF array for each spectrum.
    tab_PT_org : astropy.table.Table
        Pointing table.
    LSF_mean : ndarray
        Mean instrumental LSF (Gaussian sigma).
    input_mask : ndarray
        Original DRP MASK flags, aligned with the returned RSS.
    bad_pixels : bool ndarray
        True for any DRP-flagged or invalid flux/error pixel.

    Raises
    ------
    ValueError
        Reported for ``--in_cube cannot be combined with --lvmsim or --in_rss``, ``f'MASK
        shape {input_mask.shape} != FLUX shape {rss_flux_org.shape}'``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    # ---------------------------------------------------------
    # 1. Load spectra according to the input format
    # ---------------------------------------------------------

    if getattr(args, 'in_cube', False):
        if args.lvmsim or args.in_rss:
            raise ValueError('--in_cube cannot be combined with --lvmsim or --in_rss')
        print('# Reading reconstructed cube...')
        (wl__w, rss_flux_org, rss_eflux_org, hdr_flux_org, hdr_0,
         LSF_rss_org, tab_PT_org, input_mask) = load_3dcubegen_cube(
            args.lvm_file,
            flux_scaling=flux_scale,
            cube_input_scale=getattr(args, 'cube_input_scale', None),
            cube_lsf_sigma=getattr(args, 'cube_lsf_sigma', None),
            cube_x_range=getattr(args, 'cube_x_range', None),
            cube_y_range=getattr(args, 'cube_y_range', None),
            create_cube_mask=str_to_bool(getattr(args, 'create_cube_mask', True)),
        )
    elif not args.lvmsim:

        if not args.in_rss:

            print('# Reading data in the LVMCFrame format...')

            (wl__w, rss_flux_org, rss_eflux_org,
             hdr_flux_org, hdr_0, LSF_rss_org, input_mask) = load_LVM_rss(
                args.lvm_file,
                ny_range=ny_range,
                nx_range=nx_range,
                sky_hack=sky_hack,
                m2a=1,
                get_lsf=True,
                get_mask=True,  flux_scale=flux_scale
            )

            # Convert wavelengths when expressed in meters
            if np.median(wl__w) < 1:
                wl__w = wl__w * 10e9

            tab_PT_org = read_PT(
                args.lvm_file, 'none', ny_range=ny_range
            )

            print(f'# Mean wavelength {np.median(wl__w)}')

        else:

            print('# Reading data in a RSS format...')

            (wl__w, rss_flux_org, rss_eflux_org,
             hdr_flux_org, hdr_0, LSF_rss_org, input_mask) = load_in_rss(
                args.lvm_file,
                ny_range=ny_range,
                nx_range=nx_range, flux_scale=flux_scale,
                get_lsf=True, get_mask=True
            )

            try:
                tab_PT_org = read_MaStar_PT(
                    args.lvm_file, 'none', ny_range=ny_range
                )

            except Exception:
                try:
                    tab_PT_org = read_RSS_PT(
                        args.lvm_file, ny_range=ny_range
                    )

                except Exception:
                    NL = rss_flux_org.shape[0]

                    tab_PT_org = Table()
                    tab_PT_org['id'] = np.arange(NL)
                    tab_PT_org['ID'] = np.arange(NL)
                    tab_PT_org['ra'] = 1.0 * tab_PT_org['id']
                    tab_PT_org['dec'] = 1.0 * tab_PT_org['id']
                    tab_PT_org['mask'] = np.full(NL, True)
                    tab_PT_org['fiberid'] = tab_PT_org['id']
                    tab_PT_org['exposure'] = np.ones(NL, dtype=int)

    else:

        print('# Reading data in the LVM Simulator format...')

        (wl__w, rss_flux_org, rss_eflux_org,
         hdr_flux_org, hdr_0) = load_LVMSIM_rss(
            args.lvm_file,
            ny_range=ny_range,
            nx_range=nx_range,
            flux_scale=flux_scale
        )

        LSF_rss_org = np.zeros_like(rss_flux_org)
        input_mask = np.zeros(rss_flux_org.shape, dtype=np.uint8)

        tab_PT_org = read_LVMSIM_PT(
            args.lvm_file, 'none', ny_range=ny_range
        )

    # ---------------------------------------------------------
    # 2. Determine the mean instrumental LSF
    # ---------------------------------------------------------

    if getattr(args, 'in_cube', False):
        # An explicit cube_lsf_sigma is a Gaussian sigma. Named cube LSFs
        # have already been converted from FWHM by the reader.
        cube_sigma = getattr(args, 'cube_lsf_sigma', None)
        LSF_mean = np.full(rss_flux_org.shape[1],
                           float(args.sigma_gas if cube_sigma is None else cube_sigma))
        if hdr_0.get('LVMCUBE', False) and cube_sigma is None:
            valid_lsf = (input_mask == 0) & np.isfinite(LSF_rss_org) & (LSF_rss_org > 0)
            counts = np.count_nonzero(valid_lsf, axis=0)
            np.divide(np.sum(LSF_rss_org, axis=0, where=valid_lsf), counts,
                      out=LSF_mean, where=counts > 0)
    elif args.in_rss and not args.lvmsim:
        if LSF_rss_org is None:
            LSF_rss_org = np.zeros_like(rss_flux_org)
            LSF_mean = np.full(rss_flux_org.shape[1], args.sigma_gas, dtype=float)
        else:
            LSF_mean = np.nanmedian(LSF_rss_org, axis=0)
    else:
        try:
            with fits.open(args.lvm_file) as hdu_LSF:
                LSF_mean = np.nanmedian(
                    hdu_LSF['LSF'].data, axis=0
                ) / 2.354

        except Exception:
            LSF_mean = args.sigma_gas * np.ones(
                rss_flux_org.shape[1]
            )

    # ---------------------------------------------------------
    # 3. Preserve DRP bitmask, plus unusable flux/error pixels.
    # ---------------------------------------------------------
    input_mask = np.asarray(input_mask)
    if input_mask.shape != rss_flux_org.shape:
        raise ValueError(
            f'MASK shape {input_mask.shape} != FLUX shape {rss_flux_org.shape}'
        )

    # An optional, conservative additional mask for sub-LSF spikes only.
    # The original DRP bitmask stays unchanged, and no input flux is replaced
    # until the original mask repair/propagation code runs below.
    extra_mask = np.zeros(rss_flux_org.shape, dtype=bool)
    if str_to_bool(getattr(args, 'remask', False)):
        extra_mask = detect_lvm_artifacts(
            flux=rss_flux_org,
            error=rss_eflux_org,
            wavelength=wl__w,
            lsf=LSF_rss_org,
            drp_mask=input_mask,
        )
        print(f'# Supplemental remask (sub-LSF spikes): '
              f'{int(extra_mask.sum())} new pixels '
              f'({100.0 * extra_mask.mean():.4f}% of RSS)')

    bad_pixels = (
        (input_mask != 0) |
        extra_mask |
        ~np.isfinite(rss_flux_org) |
        ~np.isfinite(rss_eflux_org) |
        (rss_eflux_org <= 0)
    )
    mask_label = ('DRP MASK / invalid data + remask'
                  if str_to_bool(getattr(args, 'remask', False))
                  else 'DRP MASK / invalid data')
    print(f'# {mask_label}: {bad_pixels.sum()} / '
          f'{bad_pixels.size} pixels ({100*bad_pixels.mean():.3f}%)')

    if mask_to_val:
        # Values are synthetic; eflux at bad positions is inflated so that
        # such pixels have effectively zero weight in subsequent fitting.
        rss_flux_org, rss_eflux_org = repair_masked_rss_spectra(
            rss_flux_org, rss_eflux_org, bad_pixels, error_inflation=1e6
        )
    else:
        # Explicitly hide flagged samples from fitting if interpolation disabled.
        rss_flux_org = np.asarray(rss_flux_org, dtype=float).copy()
        rss_eflux_org = np.asarray(rss_eflux_org, dtype=float).copy()
        rss_flux_org[bad_pixels] = np.nan
        rss_eflux_org[bad_pixels] = np.nan

    print('# Reading input fits file finished...')

    # ---------------------------------------------------------
    # 4. Return loaded data
    # ---------------------------------------------------------

    return (
        wl__w,
        rss_flux_org,
        rss_eflux_org,
        hdr_flux_org,
        hdr_0,
        LSF_rss_org,
        tab_PT_org,
        LSF_mean,
        input_mask,
        bad_pixels
    )
#---------------------------------------------------------------
def str_to_bool(value):
    """Parse a DAP boolean setting.

    Accept booleans and the recognized textual boolean spellings, and reject other values.

    Parameters
    ----------
    value : bool or str
        Boolean or one of the case-insensitive strings true, yes, 1, on, false, no, 0, and
        off.

    Returns
    -------
    bool
        Parsed Boolean value.

    Raises
    ------
    argparse.ArgumentTypeError
        Reported for ``f'Invalid Boolean value: {value}'``.
    """
    if isinstance(value, bool):
        return value

    if str(value).lower() in ('true', 'yes', '1', 'on'):
        return True

    if str(value).lower() in ('false', 'no', '0', 'off'):
        return False

    raise argparse.ArgumentTypeError(
        f"Invalid Boolean value: {value}"
    )

def resolve_pilot_fit(value):
    """Validate the configured sequential secondary pilot setting.

    Called while parsing the arguments (``parse_dap_arguments``) and by ``two_component``: converts
    the YAML/CLI ``do_pilot_fit`` value to a boolean. An unset value (None, 'none', 'null', '~') is
    rejected because automatic selection is not implemented.

    Parameters
    ----------
    value : bool or str
        Explicit true or false setting for the sequential secondary pilot.

    Returns
    -------
    bool
        The validated Boolean switch for the sequential pilot fit.

    Raises
    ------
    ValueError
        Reported for ``do_pilot_fit: automatic selection is not implemented; use true or
        false``, ``do_pilot_fit must be true or false``.
    """
    if value is None or str(value).strip().lower() in ('none', 'null', '~'):
        raise ValueError('do_pilot_fit: automatic selection is not implemented; use true or false')
    try:
        return str_to_bool(value)
    except argparse.ArgumentTypeError as exc:
        raise ValueError('do_pilot_fit must be true or false') from exc


def parse_dap_arguments(cmd_args=None):
    """Parse command-line arguments and load the YAML configuration.

    Called once at the start of ``lvm-dap-conf`` (``_cmdline/dap.py``). Defines the command-line
    options, reads the YAML configuration, lets command-line options override YAML keys, validates
    and normalizes values (redshift and kinematic ranges, file paths relative to ``lvmdap_dir``,
    booleans) and returns the namespace used by the whole run.

    Parameters
    ----------
    cmd_args : list, optional
        Command-line arguments. If None, use sys.argv[1:].
        Defaults to ``None``.

    Returns
    -------
    args : argparse.Namespace
        Complete set of command-line and YAML parameters.

    Raises
    ------
    ValueError
        Reported for ``DAP YAML configuration must contain a dictionary``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    if cmd_args is None:
        cmd_args = sys.argv[1:]

    # ---------------------------------------------------------
    # 1. Define the command-line arguments
    # ---------------------------------------------------------

    parser = argparse.ArgumentParser(
        description="lvm-dap-yaml LVM_FILE OUTPUT_LABEL CONFIG.YAML"
    )

    parser.add_argument(
        "lvm_file",
        help="Input LVM spectrum to fit"
    )

    parser.add_argument(
        "label",
        help="String identifying the current run"
    )

    parser.add_argument(
        "config_yaml",
        help="YAML file with fitting parameters"
    )

    parser.add_argument(
        "-d", "--debug",
        action="store_true",
        help="Enable debugging mode"
    )

    parser.add_argument(
        "--lvmsim",
        action="store_true",
        help="Input spectra are in LVM Simulator format"
    )

    parser.add_argument(
        "--in_rss",
        action="store_true",
        help="Input spectra are in generic RSS format"
    )

    parser.add_argument(
        "--in_cube", "--in-cube",
        action="store_true",
        help="Input is a 3DCubeGen (wavelength,y,x) FITS cube; output spatial parameter cubes"
    )

    parser.add_argument(
        "--create_cube_mask", "--create-cube-mask",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Cube only: mask invalid flux/error samples and all immediate x/y neighbors (3x3) (default: True)",
    )

    parser.add_argument(
        "--gzip",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="Compress output FITS products with gzip (default: False)",
    )

    parser.add_argument(
        "--plot",
        type=np.int64,
        default=0,
        help="Plot mode: 0=no plot, 1=interactive, 2=save to file"
    )

    parser.add_argument(
        "--verbose",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="Enable verbose output (True/False)"
    )

    parser.add_argument(
        "--remask",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="Add conservative LSF-aware supplemental masking (True/False)",
    )

    parser.add_argument(
        "--full_verbose",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="Enable full verbose output (True/False)"
    )

    parser.add_argument(
        '--output-profile', '--output_profile', choices=('full', 'compact'),
        help='FITS output profile (default: full with debug, otherwise compact)',
    )

    parser.add_argument(
        '--do-pilot-fit', '--do_pilot_fit', default=False,
        help='Fit a secondary pilot before the primary in paired sequential fits (true/false)',
    )

    parser.add_argument('--fiber-workers', '--fiber_workers', type=int,
                        help='RSS fit workers (default: SLURM_CPUS_PER_TASK or 1)')

    # ---------------------------------------------------------
    # 2. First pass: obtain the YAML filename
    # ---------------------------------------------------------

    args_initial, _ = parser.parse_known_args(cmd_args)

    print(f'# Reading configuration: {args_initial.config_yaml}')

    with open(args_initial.config_yaml, 'r') as yaml_file:
        dap_config_args = yaml.safe_load(yaml_file)

    if not isinstance(dap_config_args, dict):
        raise ValueError(
            "DAP YAML configuration must contain a dictionary"
        )

    # ---------------------------------------------------------
    # 3. Add YAML configuration parameters
    # ---------------------------------------------------------

    lvmdap_dir = dap_config_args.get('lvmdap_dir', '')

    dap_config_args.pop('stellar_ccf', None)
    dap_config_args.pop('stellar-ccf', None)
    for key in ('gaia_foreground', 'gaia_refresh', 'gaia_offline'):
        parser.add_argument('--' + key, '--' + key.replace('_', '-'),
                            type=str_to_bool, nargs='?', const=True,
                            default=argparse.SUPPRESS)
    for key, kind in (('gaia_star_gmax', float), ('gaia_star_nmax', int),
                      ('gaia_star_seeing_arcsec', float), ('gaia_frac_dominated', float),
                      ('gaia_tap_url', str), ('gaia_cache_dir', str), ('gaia_footprint', str),
                      ('gaia_radius', float), ('gaia_timeout', float)):
        parser.add_argument('--' + key, '--' + key.replace('_', '-'),
                            type=kind, default=argparse.SUPPRESS)

    # Use subtraction when the gaia_star_cleaning_method YAML key is omitted.
    parser.add_argument('--gaia-star-cleaning-method', '--gaia_star_cleaning_method',
                        choices=('interpolate', 'subtract'), default='subtract',
                        help='Method when gaia_star_cleaning is enabled (default: subtract)')

    existing_options = set(parser._option_string_actions)

    for key, value in dap_config_args.items():

        if isinstance(value, str):
            value = value.replace("..", lvmdap_dir)

        option = '--' + key

        if option in existing_options:
            parser.set_defaults(**{key: value})
        else:
            parser.add_argument(option, default=value)

    # ---------------------------------------------------------
    # 4. Additional command-line parameters
    # ---------------------------------------------------------

    parser.add_argument(
        "--flux-scale",
        metavar=("min", "max"),
        type=np.float64,
        nargs=2,
        default=[-1, 1],
        help="Flux scale of the input spectrum"
    )

    # ---------------------------------------------------------
    # 5. Final parsing
    # ---------------------------------------------------------

    args = parser.parse_args(cmd_args)
    args.do_pilot_fit = resolve_pilot_fit(args.do_pilot_fit)
    from lvmdap.fiber_parallel import worker_count
    args.fiber_workers = worker_count(args.fiber_workers)

    print(cmd_args)
    print(args)

    if not args.debug:
        sys.excepthook = _no_traceback
    else:
        pprint("COMMAND LINE ARGUMENTS")
        pprint(f"{args}\n")

    # ---------------------------------------------------------
    # 6. Configure interactive plotting
    # ---------------------------------------------------------

    if args.plot == 1:
        print("# Visualize fitting...")

        from matplotlib import use as mpl_use
        mpl_use('TkAgg')

    return args

#---------------------------------------------------------


def initialize_dap_parameters(args):
    """Initialize optional DAP parameters using default values
    when they are not provided in the YAML configuration.

    The input Namespace is modified and returned.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line and YAML configuration parameters.

    Returns
    -------
    args : argparse.Namespace
        Initialized configuration parameters.

    Notes
    -----
    May modify ``args`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """

    # ---------------------------------------------------------
    # 1. Default values
    # ---------------------------------------------------------

    defaults = {
        'ny_range': None,
        'nx_range': None,
        # Spatial crop in original cube pixels: zero-based [first,stop).
        'cube_x_range': None,
        'cube_y_range': None,
        # Spatially mask +/-1 x/y pixels around invalid samples at each
        # wavelength. Only affects --in_cube; standard RSS is unchanged.
        'create_cube_mask': True,
        # No instrumental LSF is preserved in a reconstructed cube.
        'cube_lsf_sigma': None,
        # Override automatic scaling from the original cube BUNIT.
        'cube_input_scale': None,
        'out_plot_format': 'png',
        'only_integrated': False,
        'sky_hack': False,
        'mask_to_val': True,
        'remask': False,
        'auto_redshift': False,
        'auto_z_min': -0.003,
        'auto_z_max': 0.005,
        'auto_z_d': 0.00001,
        'dump_model': False,
        'SN_CUT': 3,
        'SN_CUT_INT': 3,
        'auto_z_bg': True,
        'auto_z_sc': True,
        'kin_fixed': 2,
        'N_MC': 20,
        'n_loops': 5,
        'w_range_FE': 30,
        'smooth_size': 21,
        'n_leg': 11,
        # Default to the validated FIT3D-only PM fit; SciPy and both stay opt-in.
        'pm_fit_engine': 'fit3d',
        # New gas-map prepass; disable to reproduce the original DAP exactly.
        'gas_map_enabled': True,
        'gas_map_fixed_velocity': False,
        'gas_map_sn_cut': 5.0,
        'gas_map_min_matches': 2,
        'gas_map_peak_threshold': 2.0,
        'gas_map_wave_min': 6548.05,
        'gas_map_wave_max': 6730.82,
        'gas_map_padding': 60.0,
        'gas_map_velocity_half_range_kms': 300.0,
        'gas_map_compare_halpha': True,
        'gas_map_spatial_peak_seed': False,
        'gas_map_halpha_weighted_seed': False,
        'gas_map_spatial_halpha_identity_guard': False,
        'gas_map_spatial_peak_sn_cut': None,
        'gas_map_spatial_difference_kms': None,
        'gas_map_spatial_neighbors': 6,
        'gas_map_spatial_n_sigma': None,
        'gas_map_spatial_velocity_n_sigma': None,
        'gas_map_spatial_flux_n_sigma': None,
        'gas_map_spatial_iterations': 1,
        'gas_map_spatial_fit_fraction': 0.25,
        # Optional second independent FIT3D pass for each PM strong cluster.
        # No quality threshold: compare both candidate models on the same pixels.
        'pm_fit3d_recovery': False,
        # Optional second-stage constrained Gaussian emission-line fit.
        'fit_PEK': True,
        'pek_halpha_restart': False,
        'pek_velocity_start': 'np_weighted',
        'pek_np_weighted_halfwidth': 20.0,  # km/s
        'pek_fit_padding': 20.0,            # Angstrom outside each cluster
        'pek_max_cluster_span': 75.0,       # Angstrom
        'pek_max_adjacent_distance': 25.0,  # Angstrom
        "verbose": False,
    }

    # ---------------------------------------------------------
    # 2. Assign missing parameters
    # ---------------------------------------------------------

    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)

    # ---------------------------------------------------------
    # 3. Initialize flux scale
    # ---------------------------------------------------------

    if (args.flux_scale[0] == -1 and
            args.flux_scale[1] == 1):

        args.flux_scale = list(args.flux_scale_org)

    print('# Input parameters initialized ...')

    return args
#------------------------------------------------------------------

def _info_yaml_value(value):
    """Convert a configuration value to a replayable YAML value.

    The INFO serializer normalizes scalar inputs before writing typed YAML.

    Parameters
    ----------
    value : any
        Configuration value: a NumPy scalar or array, list, tuple, dict or plain Python value.

    Returns
    -------
    any
        The value with NumPy scalars and arrays converted to Python scalars and lists,
        recursively, so ``yaml.safe_dump`` can write it.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _info_yaml_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_info_yaml_value(item) for item in value]
    if isinstance(value, dict):
        return {_info_yaml_value(key): _info_yaml_value(item) for key, item in value.items()}
    return value


def dap_info_table(values):
    """Build the DAP INFO configuration table.

    Each row stores the parameter name, its display string and a typed YAML serialization.

    Parameters
    ----------
    values : dict
        Parameter names and values (the run namespace plus extra metadata).

    Returns
    -------
    astropy.table.Table
        One row per configured value, in input order, with the parameter name, display
        value and typed YAML value.
    """
    return Table({
        'param': np.asarray(list(values), dtype=str),
        'value': np.asarray([str(value) for value in values.values()], dtype=str),
        'value_yaml': np.asarray([
            yaml.safe_dump(_info_yaml_value(value), sort_keys=False)
            for value in values.values()
        ], dtype=str),
    })


def create_dap_info_hdu(args, *, extra=None):
    """Create a FITS binary table containing the DAP configuration.

    Called once by ``dap.py`` to build the INFO extension written into the DAP product, so that
    every run records the full configuration (command line plus YAML, and extra metadata such as the
    smoothing settings) and can be replayed.

    Parameters
    ----------
    args : argparse.Namespace
        Final DAP configuration parameters.

    extra : dict or None
        Additional name/value pairs added to the configuration rows (they override namespace
        entries with the same name). Defaults to ``None``.

    Returns
    -------
    hdu_info : fits.BinTableHDU
        FITS extension named INFO with columns 'param', 'value' and 'value_yaml'.
    """

    return fits.BinTableHDU(dap_info_table({**vars(args), **(extra or {})}), name='INFO')

# -----------------------------------------------------------------------


def load_general_wavelength_mask(wl, mask_file=None, sky_lines_file=None,
                                 sky_half_width=None, sky_lsf=None,
                                 sky_lsf_factor=1.0):
    """Return observed-frame exclusions defined by the DAP configuration.

    FIT3D mask-file: two Angstrom boundaries per non-comment line. Sky-line list: first column is
    the observed wavelength (Angstrom). Sky line widths are NOT supplied by the list; by default
    exclude only wavelength samples whose pixel bin contains a listed line center. A positive
    sky_mask_half_width explicitly sets a half-width. Otherwise, when sky_lsf is supplied, exclude
    +/- sky_lsf_factor times the instrumental Gaussian sigma (Angstrom) around each sky line.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    mask_file : str or pathlib.Path or None
        FIT3D band mask file (two wavelength bounds in Å per line, observed frame). ``None``,
        ``''`` or ``'none'`` disables it. Defaults to ``None``.
    sky_lines_file : str or pathlib.Path or None
        Sky-line list whose first column is the observed wavelength in Å. ``None``, ``''`` or
        ``'none'`` disables it. Defaults to ``None``.
    sky_half_width : float or None
        Half-width in Å of the window excluded around each sky line; when given and positive it
        overrides the LSF-based width. Defaults to ``None``.
    sky_lsf : numpy.ndarray, shape (n_wave,) or None
        Instrumental Gaussian sigma in Å on the ``wl`` grid; used for windows of
        ±``sky_lsf_factor`` sigma around each sky line when ``sky_half_width`` is not set.
        Defaults to ``None`` (only the pixel containing each line centre is excluded).
    sky_lsf_factor : float
        Number of LSF sigmas on each side of a sky line that are excluded when ``sky_lsf`` is
        used; must be finite and positive. Defaults to ``1.0``.

    Returns
    -------
    numpy.ndarray of bool, shape (n_wave,)
        True for samples excluded by the configured wavelength bands or sky-line windows.

    Raises
    ------
    ValueError
        Reported for ``f'{mask_file}:{line_number}: expected two wavelength bounds'``,
        ``f'{mask_file}:{line_number}: invalid wavelength bounds'``, ``sky_lsf must match
        wavelength shape``, ``sky_lsf_factor must be positive and finite``, ``Sky-line
        masking requires increasing wavelengths``, ``sky_mask_half_width must be positive
        Angstrom``, ``f'{sky_lines_file}:{line_number}: invalid sky wavelength'``.
    """
    wave = np.asarray(wl, dtype=float)
    excluded = np.zeros(wave.shape, dtype=bool)

    def active(path):
        """Check whether a configuration path specifies a mask file.

        An unset value or a recognized disabled setting skips that source of exclusions.

        Parameters
        ----------
        path : str or pathlib.Path or None
            Configured file path.

        Returns
        -------
        bool
            True when the path is set, i.e. not None, empty or ``'none'`` (case-insensitive).
        """
        return path is not None and str(path).strip().lower() not in ('', 'none')

    if active(mask_file):
        with open(mask_file, encoding='utf-8') as stream:
            for line_number, raw in enumerate(stream, 1):
                values = raw.split('#', 1)[0].split()
                if not values:
                    continue
                if len(values) != 2:
                    raise ValueError(f'{mask_file}:{line_number}: expected two wavelength bounds')
                low, high = map(float, values)
                if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                    raise ValueError(f'{mask_file}:{line_number}: invalid wavelength bounds')
                excluded |= (wave >= low) & (wave <= high)

    if sky_lsf is not None:
        sky_lsf = np.asarray(sky_lsf, dtype=float)
        if sky_lsf.shape != wave.shape:
            raise ValueError('sky_lsf must match wavelength shape')
        if not np.isfinite(sky_lsf_factor) or sky_lsf_factor <= 0:
            raise ValueError('sky_lsf_factor must be positive and finite')

    if active(sky_lines_file):
        if sky_half_width is None:
            # Sampling-based minimum: mask the wavelength bin containing
            # each sky line. This is NOT an assumed physical line width.
            half = None
            if wave.size < 2 or not np.all(np.diff(wave) > 0):
                raise ValueError('Sky-line masking requires increasing wavelengths')
            edges = np.r_[wave[0] - (wave[1] - wave[0]) / 2,
                          (wave[1:] + wave[:-1]) / 2,
                          wave[-1] + (wave[-1] - wave[-2]) / 2]
        else:
            half = float(sky_half_width)
            if not np.isfinite(half) or half <= 0:
                raise ValueError('sky_mask_half_width must be positive Angstrom')
        with open(sky_lines_file, encoding='utf-8') as stream:
            for line_number, raw in enumerate(stream, 1):
                values = raw.split('#', 1)[0].split()
                if not values:
                    continue
                try:
                    center = float(values[0])
                except ValueError as exc:
                    raise ValueError(f'{sky_lines_file}:{line_number}: invalid sky wavelength') from exc
                if not np.isfinite(center):
                    raise ValueError(f'{sky_lines_file}:{line_number}: invalid sky wavelength')
                if half is None and sky_lsf is not None:
                    excluded |= (np.isfinite(sky_lsf) & (sky_lsf > 0) &
                                 (np.abs(wave - center) <= sky_lsf_factor * sky_lsf))
                elif half is None:
                    idx = int(np.searchsorted(edges, center, side='right') - 1)
                    if 0 <= idx < wave.size:
                        excluded[idx] = True
                else:
                    excluded |= np.abs(wave - center) <= half
    return excluded


def _mean_valid_spectra(flux, error, valid, weights=None):
    """Mean and independent-pixel error with identical contributors.

    Used by ``create_integrated_spectra`` for the continuum-weighted and the plain mean integrated
    spectra. Each output pixel averages only the fibers valid at that pixel, and the error is
    propagated from the same contributors and weights assuming independent pixels.

    Parameters
    ----------
    flux : array-like
        Flux density in the working units of the fit.
    error : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    valid : array-like
        Boolean array selecting usable spectral samples.
    weights : numpy.ndarray, same shape as ``flux``, or None
        Non-negative per-fiber (or per-pixel) weights; ``None`` gives an unweighted mean.
        Defaults to ``None``.

    Returns
    -------
    mean : numpy.ndarray, shape (n_wave,)
        Weighted mean flux per pixel; NaN where no fiber is valid.
    uncertainty : numpy.ndarray, shape (n_wave,)
        1-sigma error of the mean, sqrt(sum((w*err)^2)) / sum(w); NaN where no fiber is valid.
    count : numpy.ndarray of int, shape (n_wave,)
        Number of valid fibers at each pixel.
    """
    count = np.count_nonzero(valid, axis=0)
    if weights is None:
        denominator = count
        summed = np.sum(flux, axis=0, where=valid)
        variance = np.sum(np.where(valid, error, 0.)**2, axis=0)
    else:
        denominator = np.sum(weights, axis=0, where=valid)
        summed = np.sum(weights * np.where(valid, flux, 0.), axis=0)
        variance = np.sum((weights * np.where(valid, error, 0.))**2, axis=0)
    mean = np.full(flux.shape[1], np.nan)
    uncertainty = np.full_like(mean, np.nan)
    np.divide(summed, denominator, out=mean, where=denominator > 0)
    np.divide(np.sqrt(variance), denominator, out=uncertainty, where=denominator > 0)
    return mean, uncertainty, count


def create_integrated_spectra(
    wl,
    rss_flux,
    rss_eflux,
    LSF_rss,
    auto_z_min=-0.003,
    auto_z_max=0.005,
    SN_threshold=3,
    we_range=(6500, 6600),
    cw_range=(6400, 6500),
    bad_pixels=None,
    z_guess=0.0,
    ha_width=100.0,
):
    """Generate integrated spectra using several weighting schemes.

    Called once by ``dap.py`` before the integrated fit. It builds (1) the inverse-variance weighted
    mean of the fibers whose peak per-pixel S/N in the Halpha window
    6530(1+auto_z_min)-6650(1+auto_z_max) Å exceeds ``SN_threshold`` (all fibers when fewer than
    three pass), (2) an Halpha-weighted mean, with weights = mean flux in a ``ha_width`` band around
    redshifted Halpha minus the adjacent continuum, clipped at zero, (3) a continuum-weighted mean
    and its LSF, and (4) the plain mean, ratio and difference spectra, all excluding bad pixels and
    propagating the 1-sigma errors with the same weights.

    Parameters
    ----------
    wl : ndarray
        Wavelength array in Angstrom.
    rss_flux, rss_eflux : ndarray
        RSS flux and error arrays (n_fibers, n_wave).
        These should already have the desired fiber masks applied.
    LSF_rss : ndarray
        Instrumental LSF for each fiber and wavelength.
    auto_z_min, auto_z_max : float
        Redshift limits for S/N selection.
        Defaults are ``auto_z_min`` = ``-0.003``, ``auto_z_max`` = ``0.005``.
    SN_threshold : float
        Minimum peak S/N for selecting fibers.
        Defaults to ``3``.
    we_range : tuple
        Emission-line weighting wavelength interval.
        Defaults to ``(6500, 6600)``.
    cw_range : tuple
        Continuum weighting wavelength interval.
        Defaults to ``(6400, 6500)``.

    bad_pixels : array-like of bool
        Mask on the flux grid, with True for excluded samples. Defaults to ``None``.
    z_guess : float
        Starting dimensionless redshift. Defaults to ``0.0``.
    ha_width : float
        Full width in Å of the band centred on Halpha (6562.85 Å redshifted by ``z_guess``) used
        for the emission-line weights; continuum bands of half this width are taken on each
        side. Defaults to ``100.0``.

    Returns
    -------
    dict
        Integrated spectra, error estimate, weighted LSF,
        ratio, difference, and S/N selection information.

    Raises
    ------
    ValueError
        Reported for ``bad_pixels shape must match rss_flux``, ``Halpha or adjacent
        continuum band is outside the spectrum``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    if bad_pixels is None:
        bad_pixels = np.zeros(rss_flux.shape, dtype=bool)
    bad_pixels = np.asarray(bad_pixels, dtype=bool)
    if bad_pixels.shape != rss_flux.shape:
        raise ValueError('bad_pixels shape must match rss_flux')
    valid = (~bad_pixels) & np.isfinite(rss_flux) & np.isfinite(rss_eflux) & (rss_eflux > 0)
    masked_flux = np.where(valid, rss_flux, np.nan)

    # ---------------------------------------------------------
    # 1. Integrated spectrum selected by emission-line S/N
    # ---------------------------------------------------------

    w0 = 6530 * (1 + auto_z_min)
    w1 = 6650 * (1 + auto_z_max)

    mask_line = (wl > w0) & (wl < w1)

    sn = np.full_like(rss_flux, -np.inf, dtype=float)
    np.divide(rss_flux, rss_eflux, out=sn, where=valid)
    SN_map = np.max(sn[:, mask_line], axis=1)

    high_SN_mask = SN_map > SN_threshold
    n_high_SN = np.count_nonzero(high_SN_mask)

    print(
        f'# Fibers with peak S/N > {SN_threshold}: '
        f'{n_high_SN}'
    )

    if n_high_SN < 3:
        print('# Fewer than 3 fibers; using all fibers')
        selected_flux = rss_flux
        selected_eflux = rss_eflux
        selected_bad = bad_pixels
    else:
        selected_flux = rss_flux[high_SN_mask]
        selected_eflux = rss_eflux[high_SN_mask]
        selected_bad = bad_pixels[high_SN_mask]



    # ---------------------------------------------------------
    # Inverse-variance weighted mean and its propagated error
    # ---------------------------------------------------------

    valid = (
        ~selected_bad &
        np.isfinite(selected_flux) &
        np.isfinite(selected_eflux) &
        (selected_eflux > 0)
    )

    # Inverse-variance weights; invalid pixels receive zero weight
    weights = np.zeros_like(selected_eflux, dtype=float)

    np.divide(
        1.0,
        selected_eflux**2,
        out=weights,
        where=valid
    )

    sum_weights = np.sum(weights, axis=0)

    # Weighted mean flux
    weighted_flux = np.sum(
        weights * np.where(valid, selected_flux, 0.0),
        axis=0
    )

    int_flux = np.full(wl.shape, np.nan, dtype=float)

    np.divide(
        weighted_flux,
        sum_weights,
        out=int_flux,
        where=sum_weights > 0
    )

    # Properly propagated uncertainty
    int_eflux = np.full(wl.shape, np.nan, dtype=float)

    np.sqrt(
        np.divide(
            1.0,
            sum_weights,
            out=int_eflux,
            where=sum_weights > 0
        ),
        out=int_eflux
    )



    # ---------------------------------------------------------
    # 2. Emission-line-weighted integrated spectrum
    # ---------------------------------------------------------

    # Halpha band (100 A) and its immediately adjacent 50-A continuum bands.
    # Preserve the old we_range argument for API compatibility.
    ha_center = 6562.85 * (1.0 + float(z_guess))
    ha_half_width = ha_width / 2.0
    continuum_width = ha_half_width
    mask_we = ((wl >= ha_center - ha_half_width) &
               (wl <= ha_center + ha_half_width))
    mask_blue = ((wl >= ha_center - ha_half_width - continuum_width) &
                 (wl < ha_center - ha_half_width))
    mask_red = ((wl > ha_center + ha_half_width) &
                (wl <= ha_center + ha_half_width + continuum_width))
    if not (np.any(mask_we) and np.any(mask_blue) and np.any(mask_red)):
        raise ValueError('Halpha or adjacent continuum band is outside the spectrum')

    with np.errstate(invalid='ignore'):
        ha_flux = np.nanmean(masked_flux[:, mask_we], axis=1)
        blue_cont = np.nanmedian(masked_flux[:, mask_blue], axis=1)
        red_cont = np.nanmedian(masked_flux[:, mask_red], axis=1)
        we = ha_flux - 0.5 * (blue_cont + red_cont)
    # A flux-weighted average requires non-negative weights. Do not clip
    # the science spectra themselves or introduce a new fiber-selection cut.
    we = np.where(np.isfinite(we), np.maximum(we, 0.0), 0.0)
    if not np.any(we > 0):
        we = np.ones_like(we)
    we_spec = np.broadcast_to(we[:, None], rss_flux.shape)
    int_flux_we = nanaverage(masked_flux, we_spec, axis=0)
    # Propagate the original independent 1-sigma errors under the SAME weights.
    valid_we = (~bad_pixels) & np.isfinite(rss_flux) & np.isfinite(rss_eflux) & (rss_eflux > 0)
    effective_we = np.where(valid_we, we_spec, 0.0)
    sum_we = effective_we.sum(axis=0)
    int_eflux_we = np.full(wl.shape, np.nan)
    np.divide(np.sqrt(np.sum((effective_we * np.where(valid_we, rss_eflux, 0.0))**2,
                              axis=0)), sum_we, out=int_eflux_we,
              where=sum_we > 0)

    # ---------------------------------------------------------
    # 3. Continuum-weighted integrated spectrum
    # ---------------------------------------------------------

    wc_min, wc_max = cw_range
    mask_cw = (wl > wc_min) & (wl < wc_max)

    with np.errstate(invalid='ignore'):
        cw = np.nanmean(masked_flux[:, mask_cw], axis=1)
    # Negative measured flux is valid; negative weights are not.
    cw = np.where(np.isfinite(cw), np.maximum(cw, 0.), 0.)
    cw_fallback = not np.any(cw > 0)
    if cw_fallback:
        cw = np.ones_like(cw)
    cw_spec = np.broadcast_to(cw[:, None], rss_flux.shape)
    int_flux_cw, int_eflux_cw, _ = _mean_valid_spectra(
        rss_flux, rss_eflux, valid_we, cw_spec)
    int_flux_mean, int_eflux_mean, int_nvalid = _mean_valid_spectra(
        rss_flux, rss_eflux, valid_we)

    # ---------------------------------------------------------
    # 4. Continuum-weighted instrumental LSF
    # ---------------------------------------------------------

    valid_lsf = valid_we & np.isfinite(LSF_rss) & (LSF_rss > 0)
    sum_lsf_weights = np.sum(cw_spec, axis=0, where=valid_lsf)
    numerator_lsf = np.sum(cw_spec * np.where(valid_lsf, LSF_rss, 0.), axis=0)
    int_lsf = np.full(wl.shape, np.nan)
    np.divide(numerator_lsf, sum_lsf_weights, out=int_lsf, where=sum_lsf_weights > 0)

    # ---------------------------------------------------------
    # 5. Ratio and difference spectra
    # ---------------------------------------------------------

    with np.errstate(divide='ignore', invalid='ignore'):
        rat_flux_cw = int_flux_we / int_flux_cw

    int_flux_w_ce = int_flux_cw - int_flux_we

    # ---------------------------------------------------------
    # 6. Return products
    # ---------------------------------------------------------

    return {
        'int_flux': int_flux,
        'int_eflux': int_eflux,
        'int_flux_we': int_flux_we,
        'int_eflux_we': int_eflux_we,
        'int_flux_cw': int_flux_cw,
        'int_eflux_cw': int_eflux_cw,
        'int_cw_fallback': cw_fallback,
        'int_flux_mean': int_flux_mean,
        'int_eflux_mean': int_eflux_mean,
        'int_nvalid': int_nvalid,
        'int_flux_w_ce': int_flux_w_ce,
        'rat_flux_cw': rat_flux_cw,
        'int_lsf': int_lsf,
        'SN_map': SN_map,
        'high_SN_mask': high_SN_mask,
        'we': we,
        'cw': cw
    }


def prepare_integrated_spectrum(m_flux, e_flux, smooth_box=51):
    """Prepare the integrated spectrum for RSP fitting.

    Called by ``dap.py`` on the mean integrated spectrum before the integrated RSP fit. Replaces
    non-finite flux and error values with their medians, replaces negative fluxes with error/1e6,
    reports the continuum S/N measured between 25 and 35 percent of the spectral range, and builds a
    median-filtered version and a one-row RSS copy.

    Parameters
    ----------
    m_flux : ndarray
        Integrated flux spectrum.
    e_flux : ndarray
        Integrated error spectrum.
    smooth_box : int
        Size of the median filter (default=51).

    Returns
    -------
    m_flux : numpy.ndarray, shape (n_wave,)
        Cleaned integrated flux.
    e_flux : numpy.ndarray, shape (n_wave,)
        Cleaned 1-sigma error.
    s_flux : numpy.ndarray, shape (n_wave,)
        Median-filtered flux (window ``smooth_box`` pixels).
    m_flux_SN : float
        Median flux / median error in the 25-35 percent pixel range.
    m_flux_rss : numpy.ndarray, shape (1, n_wave)
        ``m_flux`` as a one-row RSS.

    Notes
    -----
    May modify ``e_flux``, ``m_flux`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """

    m_flux = np.array(m_flux, copy=True)
    e_flux = np.array(e_flux, copy=True)

    # Replace non-finite values
    m_flux[~np.isfinite(m_flux)] = np.nanmedian(m_flux)
    e_flux[~np.isfinite(e_flux)] = np.nanmedian(e_flux)

    # Replace negative fluxes with small positive values
    mask_negative = m_flux < 0
    m_flux[mask_negative] = e_flux[mask_negative] / 1e6

    # Calculate continuum S/N
    i0 = int(0.25 * m_flux.shape[0])
    i1 = int(0.35 * m_flux.shape[0])

    m_flux_median = np.nanmedian(m_flux[i0:i1])
    m_eflux_median = np.nanmedian(e_flux[i0:i1])

    m_flux_SN = m_flux_median / m_eflux_median

    print(
        f'# m_flux: {m_flux_median}, '
        f'm_eflux: {m_eflux_median} => {m_flux_SN}'
    )

    # Median-filtered spectrum
    s_flux = median_filter(m_flux, size=smooth_box)

    # Convert to RSS format (one integrated spectrum)
    m_flux_rss = m_flux[np.newaxis, :].copy()

    print(f'# Number of spectral pixels : {m_flux.shape[0]}')

    return m_flux, e_flux, s_flux, m_flux_SN, m_flux_rss


#-------------------------------------------------------------------------
# Detection of redshift
#-------------------------------------------------------------------------


REFERENCE_LINES = {
    "[OII]3726": 3726.03,
    "[OII]3729": 3728.82,
    "Hepsilon": 3970.07,
    "Hdelta": 4101.77,
    "Hgamma": 4340.49,
    "HeII4686": 4685.68,
    "Hbeta": 4861.36,
    "[OIII]4959": 4958.91,
    "[OIII]5007": 5006.84,
    "[NII]6548": 6548.05,
    "Halpha": 6562.85,
    "[NII]6583": 6583.45,
    "HeI6678": 6678.15,
    "[SII]6716": 6716.44,
    "[SII]6731": 6730.82,
    "[ArV]7006": 7005.67,
    "[SIII]9069": 9068.62,
    "[SIII]9531": 9530.62,
}

LINE_WEIGHTS = {
    "[OII]3726": 1.5,
    "[OII]3729": 1.5,
    "Hepsilon": 0.8,
    "Hdelta": 1.0,
    "Hgamma": 1.2,
    "HeII4686": 1.0,
    "Hbeta": 2.5,
    "[OIII]4959": 2.0,
    "[OIII]5007": 3.0,
    "[NII]6548": 1.5,
    "Halpha": 3.0,
    "[NII]6583": 2.5,
    "HeI6678": 0.8,
    "[SII]6716": 1.8,
    "[SII]6731": 1.8,
    "[ArV]7006": 0.6,
    "[SIII]9069": 1.8,
    "[SIII]9531": 2.3,
}

LINE_GROUPS = [
    (
        "OII_doublet",
        ["[OII]3726", "[OII]3729"],
        2.0,
    ),
    (
        "OIII_doublet",
        ["[OIII]4959", "[OIII]5007"],
        3.0,
    ),
    (
        "Halpha_NII_complex",
        ["[NII]6548", "Halpha", "[NII]6583"],
        4.0,
    ),
    (
        "SII_doublet",
        ["[SII]6716", "[SII]6731"],
        2.5,
    ),
    (
        "SIII_doublet",
        ["[SIII]9069", "[SIII]9531"],
        2.5,
    ),
]


def estimate_integrated_redshift(
    wl__w,
    int_flux_cw,
    e_flux,
    args,
    m_flux_SN=None,
    gas_region_only=False,
    wavelength_mask=None,
):
    """Estimate redshift from the supplied integrated spectrum.

    Uses spectral decomposition, emission-line peak detection, and weighted emission-line matching
    with group bonuses.

    Parameters
    ----------
    wl__w : ndarray
        Observed wavelength array in Angstrom.
    int_flux_cw : ndarray
        Continuum-weighted integrated spectrum.
    e_flux : ndarray
        Error spectrum associated with the integrated spectrum.
    args : argparse.Namespace
        DAP configuration parameters.
    m_flux_SN : float, optional
        Integrated spectrum S/N diagnostic.
        Defaults to ``None``.

    gas_region_only : bool
        If True, only peaks between [N II] 6548.05 Å × (1+z_min) and [S II] 6730.82 Å ×
        (1+z_max) are used to find the gas redshift (``dap.py`` sets this for the integrated gas
        redshift). Defaults to ``False``.
    wavelength_mask : array-like of bool or None
        Observed-grid exclusions, with True for pixels to ignore. Defaults to ``None``.

    Returns
    -------
    args : argparse.Namespace
        Updated DAP configuration.
    out_decompose_flux_rss : dict
        Results of spectral decomposition.
    find_z_out_w : sequence
        Ranked weighted-redshift solutions.
    z_guess : float
        Best estimated redshift, or configured fallback.

    Raises
    ------
    ValueError
        Reported for ``wl__w and int_flux_cw must be matching 1D arrays``, ``Peak detection
        requires finite increasing wavelengths``, ``wavelength_mask must match the
        wavelength grid``, ``Too few valid samples to estimate integrated redshift``,
        ``Decomposed emission-line spectrum is not finite``.

    Notes
    -----
    May modify ``args`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """

    print('# Searching for the guess redshift using the integrated spectrum...')

    # ---------------------------------------------------------
    # 1. Initialize configuration
    # ---------------------------------------------------------

    n_narrow = int(getattr(args, "n_narrow", 3))
    n_medium = int(getattr(args, "n_medium", 5))
    n_broad = int(getattr(args, "n_broad", 21))
    n_iter = int(getattr(args, "n_iter", 5))

    peak_threshold = float(getattr(args, "peak_threshold", 1))
    n_cut_peaks = float(getattr(args, "n_cut_peaks", 2))

    velocity_tolerance = float(
        getattr(args, "velocity_tolerance", 15.0)
    )
    min_matches = int(getattr(args, "min_matches", 3))

    auto_redshift = getattr(args, "auto_redshift", False)

    z_min = args.auto_z_min
    z_max = args.auto_z_max

    print(
        f'# Using n_narrow={n_narrow}, '
        f'n_medium={n_medium}, '
        f'n_broad={n_broad}, '
        f'n_iter={n_iter}'
    )

    # ---------------------------------------------------------
    # 2. Decompose integrated spectrum
    # ---------------------------------------------------------

    print(
        '# Decomposing the integrated spectrum '
        'background and emission lines...'
    )

    # The DRP pixel mask can leave entire wavelength columns with no valid
    # fibers. Their integrated weighted mean is NaN. Interpolate those gaps
    # BEFORE decompose_spectrum, because peak_finder uses the standard
    # deviation of the resulting emission-line spectrum (which must be finite).
    # This is a DETECTION-ONLY copy: never change the input or its DRP mask.
    wave_z = np.asarray(wl__w, dtype=float)
    flux_z = np.asarray(int_flux_cw, dtype=float).copy()
    if wave_z.ndim != 1 or flux_z.shape != wave_z.shape:
        raise ValueError('wl__w and int_flux_cw must be matching 1D arrays')
    if not np.all(np.isfinite(wave_z)) or not np.all(np.diff(wave_z) > 0):
        raise ValueError('Peak detection requires finite increasing wavelengths')
    excluded_z = (np.zeros(wave_z.shape, dtype=bool) if wavelength_mask is None
                  else np.asarray(wavelength_mask, dtype=bool))
    if excluded_z.shape != wave_z.shape:
        raise ValueError('wavelength_mask must match the wavelength grid')
    # Excluded pixels are interpolated only to stabilize decomposition.
    # They cannot become candidate emission-line centers.
    flux_z[excluded_z] = np.nan
    valid_input_z = np.isfinite(flux_z)
    if np.count_nonzero(valid_input_z) < 3:
        raise ValueError('Too few valid samples to estimate integrated redshift')
    n_invalid_input_z = np.count_nonzero(~valid_input_z)
    if n_invalid_input_z:
        flux_z[~valid_input_z] = np.interp(
            wave_z[~valid_input_z], wave_z[valid_input_z],
            flux_z[valid_input_z]
        )
        print(f'# Redshift detection: interpolated {n_invalid_input_z} '
              'invalid integrated-spectrum pixels (detection only)')

    out_decompose_flux_rss = decompose_spectrum(
        wl__w,
        flux_z,
        n_narrow=n_narrow,
        n_medium=n_medium,
        n_broad=n_broad,
        n_iter=n_iter
    )

    # ---------------------------------------------------------
    # 3. Find emission-line peaks
    # ---------------------------------------------------------

    print(
        '# Decomposition finished. Searching for peaks '
        'in the emission-line spectrum...'
    )

    eline_z = np.asarray(
        out_decompose_flux_rss['eline_only'], dtype=float
    ).copy()
    valid_eline_z = np.isfinite(eline_z)
    if np.count_nonzero(valid_eline_z) < 3:
        raise ValueError('Decomposed emission-line spectrum is not finite')
    if not np.all(valid_eline_z):
        eline_z[~valid_eline_z] = np.interp(
            wave_z[~valid_eline_z], wave_z[valid_eline_z],
            eline_z[valid_eline_z]
        )
        print(f'# Redshift detection: interpolated '
              f'{np.count_nonzero(~valid_eline_z)} non-finite residual pixels')
    # Do not use any repaired center as a measured line detection.
    valid_centers_z = valid_input_z & valid_eline_z
    print(f'# Redshift detection: finite emission spectrum='
          f'{np.isfinite(eline_z).sum()}/{eline_z.size}, '
          f'std={np.std(eline_z):.5g}, '
          f'max={np.max(eline_z):.5g}')

    i_peak, peaks, w_peaks, f_peaks = peak_finder(
        wl__w,
        eline_z,
        2,
        peak_threshold=peak_threshold,
        dmin=0.3,
        plot=args.plot,
        verbose=args.verbose
    )

    w_peaks = np.atleast_1d(np.asarray(w_peaks, dtype=float))
    f_peaks = np.atleast_1d(np.asarray(f_peaks, dtype=float))

    # Backup for cases where pyFIT3D's median-filter peak finder suppresses
    # narrow emission lines (or returns fewer than the required matches).
    # Only activate on failure; the standard peak detector remains primary.
    if len(w_peaks) < min_matches:
        from scipy.signal import find_peaks as scipy_find_peaks
        from scipy.ndimage import median_filter as scipy_median_filter

        smooth_z = scipy_median_filter(eline_z, size=3, mode='nearest')
        background_z = np.median(smooth_z)
        scatter_z = 1.4826 * np.median(np.abs(smooth_z - background_z))
        good_noise_z = (np.isfinite(e_flux) & (np.asarray(e_flux) > 0))
        noise_z = (float(np.median(np.asarray(e_flux)[good_noise_z]))
                   if np.any(good_noise_z) else 0.0)
        threshold_z = max(peak_threshold * scatter_z,
                          n_cut_peaks * noise_z, 0.0)
        candidate_idx_z, _ = scipy_find_peaks(
            smooth_z,
            height=background_z + threshold_z,
            prominence=max(scatter_z, 0.25 * noise_z, 1e-12),
            distance=2
        )

        # The redshift interval is known; retain candidates compatible
        # with at least one catalog line, allowing pixel and velocity margins.
        if candidate_idx_z.size:
            rest_z = np.asarray(list(REFERENCE_LINES.values()), dtype=float)
            min_wave_z = rest_z * (1.0 + z_min)
            max_wave_z = rest_z * (1.0 + z_max)
            margin_z = (2 * np.median(np.diff(wave_z)) +
                        max_wave_z * velocity_tolerance / 299792.458)
            candidate_wave_z = wave_z[candidate_idx_z]
            plausible_z = np.any(
                (candidate_wave_z[:, None] >=
                 min_wave_z[None, :] - margin_z[None, :]) &
                (candidate_wave_z[:, None] <=
                 max_wave_z[None, :] + margin_z[None, :]), axis=1
            )
            candidate_idx_z = candidate_idx_z[
                plausible_z & valid_centers_z[candidate_idx_z]
            ]

        if candidate_idx_z.size:
            # Combine detector results and backup, without duplicate pixels.
            old_idx_z = np.searchsorted(wave_z, w_peaks)
            old_idx_z = np.clip(old_idx_z, 0, len(wave_z) - 1)
            all_idx_z = np.unique(np.r_[old_idx_z, candidate_idx_z])
            w_peaks = wave_z[all_idx_z]
            f_peaks = eline_z[all_idx_z]
        print(f'# Backup peak detection: {len(candidate_idx_z)} '
              'additional candidate wavelengths')

    # ---------------------------------------------------------
    # 4. Select significant emission-line peaks
    # ---------------------------------------------------------

    peak_indices = np.array([
        np.argmin(np.abs(wl__w - w))
        for w in w_peaks
    ], dtype=int)

    mask_good_peaks = (
        np.isfinite(w_peaks) &
        np.isfinite(f_peaks) &
        (f_peaks > 0) &
        valid_centers_z[peak_indices] &
        np.isfinite(e_flux[peak_indices]) &
        (e_flux[peak_indices] > 0) &
        (f_peaks > e_flux[peak_indices] * n_cut_peaks)
    )

    n_good_peaks = np.count_nonzero(mask_good_peaks)

    print(
        f'# Found {len(w_peaks)} peaks, '
        f'{n_good_peaks} are above the threshold '
        f'of {n_cut_peaks} times the error spectrum'
    )

    obs_waves = w_peaks[mask_good_peaks]
    if gas_region_only:
        # Search only the redshift-expanded [N II] 6548 -- [S II] 6731 region.
        # Both ends account for the full configured redshift interval.
        line_low = 6548.05 * (1.0 + z_min)
        line_high = 6730.82 * (1.0 + z_max)
        obs_waves = obs_waves[(obs_waves >= line_low) &
                              (obs_waves <= line_high)]
        print(f'# Gas search window: {line_low:.2f} -- {line_high:.2f} Angstrom; '
              f'{len(obs_waves)} detected peaks')

    # ---------------------------------------------------------
    # 5. Prepare reference emission lines
    # ---------------------------------------------------------

    rest_names = list(REFERENCE_LINES.keys())

    rest_waves = np.array(
        list(REFERENCE_LINES.values()),
        dtype=float
    )

    # ---------------------------------------------------------
    # 6. Weighted redshift search
    # ---------------------------------------------------------

    print('# Searching for weighted redshift solutions...')
    print(f'# Redshift interval: {z_min}, {z_max}')
    print(f'# Velocity tolerance: {velocity_tolerance} km/s')
    print(f'# Minimum line matches: {min_matches}')

#    print(f'# Reference line wavelengths: {rest_waves}')
#    print(f'# Observed peak wavelengths: {obs_waves}')


    if len(obs_waves) >= min_matches:

        find_z_out_w = find_redshift_weights(
            rest_waves=rest_waves,
            obs_waves=obs_waves,
            rest_names=rest_names,
            line_weights=LINE_WEIGHTS,
            line_groups=LINE_GROUPS,
            zmin=z_min,
            zmax=z_max,
            velocity_tolerance=velocity_tolerance,
            min_matches=min_matches
        )

    else:

        print(
            '# Insufficient significant peaks for '
            'weighted redshift determination'
        )

        find_z_out_w = []

    # ---------------------------------------------------------
    # 7. Report the best solutions
    # ---------------------------------------------------------

    if bool(getattr(args, 'verbose', False)):
        print(f'# Number of redshift solutions: {len(find_z_out_w)}')

        for rank, solution in enumerate(find_z_out_w[:5], start=1):
            print_solution(solution, rank)

    # ---------------------------------------------------------
    # 8. Select best redshift
    # ---------------------------------------------------------

    if len(find_z_out_w) > 0:

        best_solution = find_z_out_w[0]
        z_guess = best_solution.z

        print(f'# Best weighted solution:')
        print(f'# Redshift = {best_solution.z}')
        print(f'# Velocity = {best_solution.velocity_kms} km/s')
        print(f'# RMS = {best_solution.rms_velocity_kms} km/s')

    else:

        z_guess = args.redshift[0]

        print(
            '# No weighted redshift solution found. '
            f'Using input redshift: {z_guess}'
        )

    print(f'# Guess redshift = {z_guess}')

    # Plot the gas-weighted integrated-spectrum diagnostics without modifying
    # the arrays or selections used by the redshift estimator.
    if gas_region_only and bool(getattr(args, 'plot', False)):
        import matplotlib.pyplot as plt

        line_low = 6548.05 * (1.0 + z_min)
        line_high = 6730.82 * (1.0 + z_max)
        region = (wave_z >= line_low) & (wave_z <= line_high)
        stellar_component = np.asarray(
            out_decompose_flux_rss['st_flux_cw'], dtype=float
        )
        fig, (ax_full, ax_gas) = plt.subplots(2, 1, figsize=(13, 8))
        try:
            ax_full.plot(wave_z, flux_z, color='black', lw=0.7,
                         label='Gas-weighted integrated spectrum')
            ax_full.plot(wave_z, stellar_component, color='tab:orange',
                         lw=0.8, label='Continuum / line-free component')
            ax_full.axvspan(line_low, line_high, color='tab:green',
                            alpha=0.12, label='[N II] to [S II] search window')
            ax_full.set_ylabel('Flux density')
            ax_full.legend(loc='best')

            ax_gas.plot(wave_z[region], eline_z[region], color='tab:blue',
                        lw=1.0, label='Decomposed emission-line residual')
            ax_gas.axhline(0, color='gray', lw=0.6)
            # Display all detected peaks separately from peaks passing the
            # existing significance criteria; neither selection is changed.
            detected = (w_peaks >= line_low) & (w_peaks <= line_high)
            if np.any(detected):
                ax_gas.scatter(w_peaks[detected], f_peaks[detected],
                               marker='x', color='tab:orange', s=35,
                               label='Detected peaks', zorder=3)
            if obs_waves.size:
                selected_flux = np.interp(obs_waves, wave_z, eline_z)
                ax_gas.scatter(obs_waves, selected_flux, marker='o',
                               facecolors='none', edgecolors='tab:red',
                               s=75, label='Selected gas peaks', zorder=4)
            ax_gas.set_xlim(line_low, line_high)
            ax_gas.set_xlabel('Observed wavelength (Angstrom)')
            ax_gas.set_ylabel('Emission-line residual')
            ax_gas.legend(loc='best')
            fig.suptitle(f'Gas redshift diagnostic: z_gas = {z_guess:.8f}')
            fig.tight_layout()
            plt.show(block=True)
        finally:
            plt.close(fig)


    # ---------------------------------------------------------
    # 9. Update DAP parameters if requested
    # ---------------------------------------------------------

    if auto_redshift:

        auto_z = z_guess

        args.redshift[0] = auto_z
        delta_redshift = args.redshift[3] - args.redshift[2]
        args.redshift[2] = auto_z - delta_redshift / 2
        args.redshift[3] = auto_z + delta_redshift / 2

#        args.w_range_nl[0] *= (1 + auto_z)
#        args.w_range_nl[1] *= (1 + auto_z)

        print(f'# Adopted automatic redshift: {auto_z}')
        print(f'# Updated redshift limits: {args.redshift[2:4]}')
        print(f'# Updated NL wavelength range: {args.w_range_nl}')

    else:

        print(
            '# Automatic redshift disabled. '
            f'Keeping input redshift: {args.redshift[0]}'
        )

    return args, out_decompose_flux_rss, find_z_out_w, z_guess
#----------------------------------------------------------------
def create_rsp_table(id_fib, SPS, ccf=None):
    """Create an Astropy table with the RSP fitting results.

    Called after every stellar fit by ``fit_individual_rss_spectrum`` and
    ``fit_individual_rss_spectrum_or_adopt_result`` to turn the results of a ``StellarSynthesis``
    object into one table row; the rows are accumulated into the RSP extension of the DAP product.

    Parameters
    ----------
    id_fib : int
        Fiber identifier.
    SPS : StellarSynthesis
        Stellar population synthesis fitting object.

    Returns
    -------
    tab_rsp : astropy.table.Table
        Single-row table containing the fiber ID and
        the RSP fitting parameters.
    """

    # Extract RSP fitting results
    rsp_cols, a_rsp = SPS.output_return()

    # Define column names
    a_rsp_cols = ['id_fib'] + rsp_cols.split(',')

    # Combine fiber ID and fitting results
    a_rsp = np.concatenate(([id_fib], a_rsp.flatten()))

    # Create a single-row Astropy table
    tab_rsp = Table(
        rows=[a_rsp],
        names=a_rsp_cols,
        dtype=['int64'] + ['float64'] * (len(a_rsp_cols) - 1)
    )

    for column in CCF_COLUMNS:
        tab_rsp[column] = [np.nan if ccf is None else ccf[column]]
    return tab_rsp

def create_coeffs_table(id_fib, SPS):
    """Create an Astropy table with the RSP Monte Carlo coefficients.

    Called after every stellar fit by ``fit_individual_rss_spectrum`` and
    ``fit_individual_rss_spectrum_or_adopt_result``. Turns the Monte Carlo template weights of a
    ``StellarSynthesis`` object into rows (one per template, column ``rsp`` = template index) tagged
    with ``id_fib``; the rows are accumulated into the COEFFS extension.

    Parameters
    ----------
    id_fib : int
        Fiber identifier.
    SPS : StellarSynthesis
        Stellar population synthesis fitting object.

    Returns
    -------
    tab_coeffs_MC : astropy.table.Table
        Table containing the RSP coefficients and their
        associated fiber identifier.
    """

    # Extract Monte Carlo coefficients
    coeffs_cols, a_coeffs_MC = SPS.output_coeffs_MC_return()
    # Define column names
    a_coeffs_cols = coeffs_cols.split(',')
    a_coeffs_cols[0] = 'rsp'

    # Create coefficients table
    tab_coeffs_MC = Table(
        a_coeffs_MC,
        names=a_coeffs_cols
    )

    # Ensure RSP index is an integer
    tab_coeffs_MC['rsp'] = tab_coeffs_MC['rsp'].astype('int64')

    # Add fiber identifier as the first column
    tab_coeffs_MC.add_column(
        np.full(len(tab_coeffs_MC), id_fib, dtype='int64'),
        name='id_fib',
        index=0
    )

    return tab_coeffs_MC


def create_elines_table(id_fib, SPS):
    """Create an Astropy table containing the emission-line fitting results from the SPS configuration.

    Called after every stellar fit by ``fit_individual_rss_spectrum`` and
    ``fit_individual_rss_spectrum_or_adopt_result``. Collects the parameters of the emission-line
    systems fitted by FIT3D together with the stellar continuum (one row per Gaussian or polynomial
    component, with its errors); these rows form the ELINES extension, which is separate from the
    NP, PM and PEK line measurements.

    Parameters
    ----------
    id_fib : int
        Fiber identifier.
    SPS : StellarSynthesis
        Stellar population synthesis fitting object.

    Returns
    -------
    tab_elines : astropy.table.Table
        Table containing emission-line and polynomial model
        parameters with columns:

        id_fib, model, wl, flux, e_flux,
        disp, e_disp, vel, e_vel
    """

    rows = []

    # ---------------------------------------------------------
    # Extract all emission-line fitting systems
    # ---------------------------------------------------------

    for system, elcf in zip(
        SPS.config.systems,
        SPS.config.systems_config
    ):

        EL = system['EL']

        model_types = EL.config.model_types
        fit_params = EL.final_fit_params_mean
        fit_errors = EL.final_fit_params_std

        # -----------------------------------------------------
        # Extract individual models within each system
        # -----------------------------------------------------

        for model_type, params, errors in zip(
            model_types,
            fit_params,
            fit_errors
        ):

            params = np.asarray(params)
            errors = np.asarray(errors)

            if model_type == 'eline':

                wl = float(params[0])
                flux = float(params[1])
                e_flux = float(errors[1])
                disp = float(params[2])
                e_disp = float(errors[2])
                vel = float(params[3])
                e_vel = float(errors[3])

            elif model_type == 'poly1d':

                wl = float(params[0])

                flux = 0.0
                e_flux = 0.0
                disp = 0.0
                e_disp = 0.0
                vel = 0.0
                e_vel = 0.0

            else:

                # Preserve other model types if present
                wl = float(params[0])

                flux = 0.0
                e_flux = 0.0
                disp = 0.0
                e_disp = 0.0
                vel = 0.0
                e_vel = 0.0

            rows.append((
                int(id_fib),
                str(model_type),
                wl,
                flux,
                e_flux,
                disp,
                e_disp,
                vel,
                e_vel
            ))

    # ---------------------------------------------------------
    # Create Astropy table
    # ---------------------------------------------------------

    tab_elines = Table(
        rows=rows,
        names=[
            'id_fib',
            'model',
            'wl',
            'flux',
            'e_flux',
            'disp',
            'e_disp',
            'vel',
            'e_vel'
        ],
        dtype=[
            'int64',
            'U9',
            'float64',
            'float64',
            'float64',
            'float64',
            'float64',
            'float64',
            'float64'
        ]
    )

    return tab_elines


def create_elines_table_EL(id_fib, EL):
    """Create an Astropy table containing the emission-line fitting results from the SPS configuration.

    Variant of ``create_elines_table`` that reads one FIT3D ``EmissionLines`` fit object directly
    instead of looping over the systems of a ``StellarSynthesis`` object. Not called within lvmdap.

    Parameters
    ----------
    id_fib : int
        Fiber identifier.
    SPS : StellarSynthesis
        Stellar population synthesis fitting object.

    EL : EmissionLines
        FIT3D emission-line fit object; its ``config.model_types``, ``final_fit_params_mean``
        and ``final_fit_params_std`` are read.

    Returns
    -------
    tab_elines : astropy.table.Table
        Table containing emission-line and polynomial model
        parameters with columns:

        id_fib, model, wl, flux, e_flux,
        disp, e_disp, vel, e_vel
    """

    rows = []

    # ---------------------------------------------------------
    # Extract all emission-line fitting systems
    # ---------------------------------------------------------



    model_types = EL.config.model_types
    fit_params = EL.final_fit_params_mean
    fit_errors = EL.final_fit_params_std

    # -----------------------------------------------------
    # Extract individual models within each system
    # -----------------------------------------------------

    for model_type, params, errors in zip(
        model_types,
        fit_params,
        fit_errors
    ):

        params = np.asarray(params)
        errors = np.asarray(errors)

        wl = float(params[0])
        flux = float(params[1])
        e_flux = float(errors[1])
        disp = float(params[2])
        e_disp = float(errors[2])
        vel = float(params[3])
        e_vel = float(errors[3])


        rows.append((
            int(id_fib),
            str(model_type),
            wl,
            flux,
            e_flux,
            disp,
            e_disp,
            vel,
            e_vel
        ))

    # ---------------------------------------------------------
    # Create Astropy table
    # ---------------------------------------------------------

    tab_elines = Table(
        rows=rows,
        names=[
            'id_fib',
            'model',
            'wl',
            'flux',
            'e_flux',
            'disp',
            'e_disp',
            'vel',
            'e_vel'
        ],
        dtype=[
            'int64',
            'U9',
            'float64',
            'float64',
            'float64',
            'float64',
            'float64',
            'float64',
            'float64'
        ]
    )

    return tab_elines


def create_elines_wide_table_EL(id_fib, EL):
    """Create a wide-format emission-line table directly from an EL object.

    Each fiber occupies one row, with six columns per
    emission line: flux, e_flux, disp, e_disp, vel, e_vel.

    Parameters
    ----------
    id_fib : int
        Fiber identifier.
    EL : ConfigEmissionModel
        Fitted emission-line model object.

    Returns
    -------
    tab_PE_ord : astropy.table.Table
        Single-row table with dynamically generated columns:

        id, flux_WL, e_flux_WL, disp_WL, e_disp_WL,
        vel_WL, e_vel_WL

        where WL is the rest wavelength of each emission line.
    """

    # ---------------------------------------------------------
    # 1. Extract emission-line parameters
    # ---------------------------------------------------------

    elines = {}

    model_types = EL.config.model_types
    fit_params = EL.final_fit_params_mean
    fit_errors = EL.final_fit_params_std

    for model_type, params, errors in zip(
        model_types, fit_params, fit_errors
    ):

        # Only emission-line models
        if model_type != 'eline':
            continue

        params = np.asarray(params)
        errors = np.asarray(errors)

        wl = float(params[0])

        elines[wl] = {
            'flux': float(params[1]),
            'e_flux': float(errors[1]),
            'disp': float(params[2]),
            'e_disp': float(errors[2]),
            'vel': float(params[3]),
            'e_vel': float(errors[3])
        }

    # ---------------------------------------------------------
    # 2. Generate columns dynamically
    # ---------------------------------------------------------

    columns = {'id': [int(id_fib)]}

    for wl in sorted(elines):

        for param in (
            'flux', 'e_flux',
            'disp', 'e_disp',
            'vel', 'e_vel'
        ):

            columns[f'{param}_{wl}'] = [
                elines[wl][param]
            ]

    # ---------------------------------------------------------
    # 3. Create and return Astropy table
    # ---------------------------------------------------------

    tab_PE_ord = Table(columns)

    return tab_PE_ord


def create_elines_wide_table(id_fib, SPS):
    """Create a wide-format emission-line table directly from SPS.

    Emission lines and their wavelengths are obtained dynamically
    from SPS.config.systems.

    Parameters
    ----------
    id_fib : int
        Original fiber identifier.
    SPS : StellarSynthesis
        Stellar population synthesis fitting object.

    Returns
    -------
    tab_PE_ord : astropy.table.Table
        Single-row table containing six parameters per
        emission line, with dynamically generated column names.
    """

    # ---------------------------------------------------------
    # 1. Extract emission-line parameters
    # ---------------------------------------------------------

    elines = {}

    for system in SPS.config.systems:

        EL = system['EL']

        model_types = EL.config.model_types
        fit_params = EL.final_fit_params_mean
        fit_errors = EL.final_fit_params_std

        for model_type, params, errors in zip(
            model_types, fit_params, fit_errors
        ):

            if model_type != 'eline':
                continue

            params = np.asarray(params)
            errors = np.asarray(errors)

            wl = float(params[0])

            elines[wl] = {
                'flux': float(params[1]),
                'e_flux': float(errors[1]),
                'disp': float(params[2]),
                'e_disp': float(errors[2]),
                'vel': float(params[3]),
                'e_vel': float(errors[3])
            }

    # ---------------------------------------------------------
    # 2. Construct columns dynamically
    # ---------------------------------------------------------

    columns = {'id': [int(id_fib)]}

    for wl in sorted(elines):

        for param in (
            'flux', 'e_flux',
            'disp', 'e_disp',
            'vel', 'e_vel'
        ):

            columns[f'{param}_{wl}'] = [
                elines[wl][param]
            ]

    # ---------------------------------------------------------
    # 3. Create Astropy table
    # ---------------------------------------------------------

    tab_PE_ord = Table(columns)

    return tab_PE_ord



def combine_elines_wide_tables(tables):
    """Combine single-fiber wide emission-line tables.

    Different sets of emission-line columns are supported.
    Missing measurements are filled with NaN.

    Parameters
    ----------
    tables : list of astropy.table.Table
        Single-row emission-line tables.

    Returns
    -------
    tab_PE_ord : astropy.table.Table
        Combined table, one row per fiber.
    """

    if not tables:
        return Table()

    tab_PE_ord = tab_vstack(
        tables,
        join_type='outer',
        metadata_conflicts='silent'
    )

    # Convert missing entries to NaN
    for col in tab_PE_ord.colnames:

        if col == 'id':
            continue

        if np.ma.isMaskedArray(tab_PE_ord[col]):
            tab_PE_ord[col] = tab_PE_ord[col].filled(np.nan)

    return tab_PE_ord



def _pm_fit3d_background(wl, params, n_lines):
    """Local background of a FIT3D PM fit (its poly1d model, after the lines), or None."""
    params = np.asarray(params, dtype=float)
    if params.ndim != 2 or params.shape[0] <= n_lines:
        return None
    coeffs = np.nan_to_num(params[n_lines])
    return np.polynomial.polynomial.polyval(np.asarray(wl, dtype=float), coeffs)


def create_elines_model_pm(wl, tab_pm, dap_fwhm=1.0, verbose=False):
    """Generate emission-line spectra from the parameters stored in tab_pm.

    Called by ``fit_individual_rss_spectrum`` and the per-fiber RSS path to rebuild the PM gas model
    from the PM table, e.g. for the MODEL plane 7 and the PM fit-quality statistics. Each line with
    finite positive dispersion and finite flux and velocity adds a Gaussian through
    ``dap_tools.eline``; missing measurements add nothing.

    Parameters
    ----------
    wl : ndarray
        Wavelength array in Angstrom.
    tab_pm : astropy.table.Table
        Table containing fitted emission-line parameters with columns:
        flux_{id}_{wl}_pm
        disp_{id}_{wl}_pm
        vel_{id}_{wl}_pm

        Each row corresponds to one spectrum.
    dap_fwhm : float
        Divisor that converts the stored ``disp`` value into the Gaussian sigma used by
        ``eline`` (sigma = disp / dap_fwhm). ``1.0`` means ``disp`` is already a Gaussian sigma
        in Å, as in the PM tables. Defaults to ``1.0``.
    lvmdap_masked_iterative_decomposition.patch    Parameter passed to eline().
        Defaults to ``1.0``.
    verbose : bool
        Print diagnostic information.
        Defaults to ``False``.

    Returns
    -------
    spec2D_elines_pm : ndarray
        Emission-line model with shape (n_spectra, n_wave).

    Raises
    ------
    KeyError
        Reported for ``f'Missing column: {col}'``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    wl = np.asarray(wl, dtype=float)

    # ---------------------------------------------------------
    # 1. Identify emission lines dynamically from tab_pm
    # ---------------------------------------------------------

    line_names = [
        col[5:-3]
        for col in tab_pm.colnames
        if col.startswith('flux_') and col.endswith('_pm')
    ]


    # ---------------------------------------------------------
    # 2. Initialize emission-line model
    # ---------------------------------------------------------

    spec2D_elines_pm = np.zeros(
        (len(tab_pm), len(wl)), dtype=float
    )

    if verbose:
        print('##############################################')
        print('# Creating emission-line models from tab_pm')
        print(f'# Number of spectra: {len(tab_pm)}')
        print(f'# Number of lines: {len(line_names)}')

    # ---------------------------------------------------------
    # 3. Generate models
    # ---------------------------------------------------------

    for line_name in line_names:

        # Extract rest wavelength from the column name
        w_now = float(line_name.rsplit('_', 1)[-1])

        col_flux = f'flux_{line_name}_pm'
        col_disp = f'disp_{line_name}_pm'
        col_vel = f'vel_{line_name}_pm'

        for col in (col_disp, col_vel):
            if col not in tab_pm.colnames:
                raise KeyError(f'Missing column: {col}')

        for i in range(len(tab_pm)):

            F = float(tab_pm[col_flux][i])
            D = float(tab_pm[col_disp][i])
            V = float(tab_pm[col_vel][i])

            if not (
                np.isfinite(F) and
                np.isfinite(D) and
                np.isfinite(V) and
                D > 0
            ):
                continue

            spec2D_elines_pm[i] += eline(
                wl,
                w_now,
                F,
                D,
                V,
                dap_fwhm=dap_fwhm
            )

    if verbose:
        print('# Emission-line models completed')

    return spec2D_elines_pm

def create_elines_model_el(wl, tab_pm, dap_fwhm=1.0, verbose=False):
    """Generate emission-line spectra from the parameters stored in an NP table.

    Same as ``create_elines_model_pm`` but for NP tables, whose columns carry no suffix
    (``flux_<line>``, ``disp_<line>``, ``vel_<line>``). Called by the per-fiber fits to build the NP
    gas model (MODEL plane 6) and by ``strong_priority`` for its first-step model.

    Parameters
    ----------
    wl : ndarray
        Wavelength array in Angstrom.
    tab_pm : astropy.table.Table
        Table containing fitted emission-line parameters with columns:
        flux_{id}_{wl}_pm
        disp_{id}_{wl}_pm
        vel_{id}_{wl}_pm

        Each row corresponds to one spectrum.
    dap_fwhm : float
        Parameter passed to eline().
        Defaults to ``1.0``.
    verbose : bool
        Print diagnostic information.
        Defaults to ``False``.

    Returns
    -------
    spec2D_elines_pm : ndarray
        Emission-line model with shape (n_spectra, n_wave).

    Raises
    ------
    KeyError
        Reported for ``f'Missing column: {col}'``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    wl = np.asarray(wl, dtype=float)

    # ---------------------------------------------------------
    # 1. Identify emission lines dynamically from tab_pm
    # ---------------------------------------------------------

    line_names = [
        col[5:]
        for col in tab_pm.colnames
        if col.startswith('flux_')
    ]


    # ---------------------------------------------------------
    # 2. Initialize emission-line model
    # ---------------------------------------------------------

    spec2D_elines_pm = np.zeros(
        (len(tab_pm), len(wl)), dtype=float
    )

    if verbose:
        print('##############################################')
        print('# Creating emission-line models from tab_pm')
        print(f'# Number of spectra: {len(tab_pm)}')
        print(f'# Number of lines: {len(line_names)}')

    # ---------------------------------------------------------
    # 3. Generate models
    # ---------------------------------------------------------

    for line_name in line_names:

        # Extract rest wavelength from the column name
        w_now = float(line_name.rsplit('_', 1)[-1])

        col_flux = f'flux_{line_name}'
        col_disp = f'disp_{line_name}'
        col_vel = f'vel_{line_name}'

        for col in (col_disp, col_vel):
            if col not in tab_pm.colnames:
                raise KeyError(f'Missing column: {col}')

        for i in range(len(tab_pm)):

            F = float(tab_pm[col_flux][i])
            D = float(tab_pm[col_disp][i])
            V = float(tab_pm[col_vel][i])

            if not (
                np.isfinite(F) and
                np.isfinite(D) and
                np.isfinite(V) and
                D > 0
            ):
                continue

            spec2D_elines_pm[i] += eline(
                wl,
                w_now,
                F,
                D,
                V,
                dap_fwhm=dap_fwhm
            )

    if verbose:
        print('# Emission-line models completed')

    return spec2D_elines_pm




def fit_individual_rss_spectrum(
    wl,
    flux,
    eflux,
    lsf,
    tab_PT,
    i_fib,
    tab_el,
    el_clusters,
    hdr_flux,
    args_copy,
    eline_spec=None,
    z_guess=None,
    dap_fwhm=1.0,
    plot=False,
    SPS_master=None,
    list_abs_lines=[3968.469, 3933.663],
    adopt_st_z = True,
    SN_cut_st_z = 10,
    verbose = False,
    bad_pixel_mask=None,
):
    """Fit one RSS spectrum and return its DAP products.

    The table keeps the original fiber identifier in ``id`` and uses ``id_fib`` for the zero-based
    row of the masked RSS. The caller supplies the line-matching redshift.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    flux : array-like, shape (n_wave,)
        Observed flux density in the scaled units passed to the fit.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like, shape (n_wave,)
        Instrumental Gaussian sigma in Å at each observed wavelength.
    tab_PT : astropy.table.Table
        Pointing table aligned with the input data rows.
    i_fib : int
        Zero-based row within the masked RSS and pointing table.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    el_clusters : sequence of astropy.table.Table
        Line clusters with ``wl`` (rest wavelength in Å) and ``id`` columns.
    hdr_flux : astropy.io.fits.Header
        Input wavelength-sampling header, copied for the output spectrum.
    args_copy : argparse.Namespace
        Fit settings for the current spectrum.
    eline_spec : array-like, shape (n_wave,), or None
        Precomputed emission-line flux density. If None, decompose this spectrum. Defaults
        to ``None``.
    z_guess : float
        Starting dimensionless redshift. Defaults to ``None``.
    dap_fwhm : float
        Divisor converting PM ``disp`` values into Gaussian sigma when rebuilding the PM model
        (see ``create_elines_model_pm``). Defaults to ``1.0``.
    plot : bool
        If True, FIT3D draws its diagnostic plots during the stellar and line fits. Defaults to
        ``False``.
    SPS_master : StellarSynthesis or None
        Stellar-synthesis object from an earlier fit (in the RSS path, the integrated fit); when
        given, its configuration and loaded templates are reused instead of building a new
        object. Defaults to ``None``.
    list_abs_lines : list of float
        Rest wavelengths in Å of the absorption lines (default Ca II H and K) fitted to estimate
        the stellar velocity, and whose surroundings (±20 Å) define the S/N used to decide
        whether that velocity is adopted. Defaults to ``[3968.469, 3933.663]``.
    adopt_st_z : bool
        If True, the absorption-line redshift is adopted for the stellar fit when its S/N
        exceeds ``SN_cut_st_z``, with the redshift search then limited to ±15 km/s around it.
        Defaults to ``True``.
    SN_cut_st_z : float
        Minimum median S/N of the stellar spectrum around ``list_abs_lines`` required to adopt
        the absorption-line redshift. Defaults to ``10``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.

    Returns
    -------
    tab_rsp : astropy.table.Table
        One-row RSP table (``create_rsp_table``).
    tab_coeffs : astropy.table.Table
        Template coefficients (``create_coeffs_table``).
    tab_elines : astropy.table.Table
        FIT3D emission-line components (``create_elines_table``).
    tab_PM : astropy.table.Table
        PM line measurements of the spectrum.
    tab_fe : astropy.table.Table
        NP line measurements of the spectrum.
    hdu_sps : astropy.io.fits.HDUList
        MODEL planes of the spectrum.
    SPS : StellarSynthesis
        The fitted synthesis object.

    Raises
    ------
    ValueError
        Reported for ``wl, flux, eflux, and lsf must be 1D arrays of equal length``,
        ``eline_spec and wl must have equal shapes``, ``f'Expected one flux/EW row, got
        {len(tab_fe)}'``.
    IndexError
        Reported for ``f'i_fib={i_fib} is outside tab_PT (n={len(tab_PT)})'``.
    KeyError
        Reported for ``tab_PT must contain an 'id' column``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    lsf = np.asarray(lsf, dtype=float)
    i_fib = int(i_fib)
    args = copy(args_copy)

    if wl.ndim != 1 or any(
        a.ndim != 1 or a.shape != wl.shape for a in (flux, eflux, lsf)
    ):
        raise ValueError("wl, flux, eflux, and lsf must be 1D arrays of equal length")
    if not (0 <= i_fib < len(tab_PT)):
        raise IndexError(f"i_fib={i_fib} is outside tab_PT (n={len(tab_PT)})")
    if 'id' not in tab_PT.colnames:
        raise KeyError("tab_PT must contain an 'id' column")

    pt_id = tab_PT['id'][i_fib]
    z = float(args.redshift[0] if z_guess is None else z_guess)
    # Fitting bounds are absolute redshifts: recenter their old offsets
    # around the adopted redshift without double-counting the old center.
    z_fit_min = z + (float(args.redshift[2]) - float(args.redshift[0]))
    z_fit_max = z + (float(args.redshift[3]) - float(args.redshift[0]))
    verbose = bool(getattr(args, 'verbose', False))

    if verbose:
        print(f"# START single-spectrum fit: i_fib={i_fib}, id={pt_id}, z={z}")

    # ------------------------------------------------------------
    # 1. Decompose this fiber (or reuse a supplied decomposition).
    # ------------------------------------------------------------
    if eline_spec is None:
        decomp = decompose_spectrum(
            wl,
            flux,
            n_narrow=int(getattr(args, 'n_narrow', 3)),
            n_medium=int(getattr(args, 'n_medium', 5)),
            n_broad=int(getattr(args, 'n_broad', 21)),
            n_iter=int(getattr(args, 'n_iter', 5)),
        )
        eline_spec = decomp['eline_only']
    else:
        eline_spec = np.asarray(eline_spec, dtype=float)
        if eline_spec.shape != wl.shape:
            raise ValueError("eline_spec and wl must have equal shapes")

    # ------------------------------------------------------------
    # 2. Subtract preliminary emission-line estimates.
    # ------------------------------------------------------------
    initial = process_elines_spec(
        wl=wl,
        flux=flux,
        eflux=eflux,
        eline_spec=eline_spec,
        lsf=lsf,
        tab_el=tab_el,
        z_guess=z,
        peak_threshold=float(getattr(args, 'peak_threshold', 1.0)),
        n_cut_peaks=float(getattr(args, 'n_cut_peaks', 2.0)),
        smooth_size=int(getattr(args, 'n_medium', 5)),
        velocity_tolerance=float(getattr(args, 'velocity_tolerance', 100.0)),
        verbose=verbose,
    )
    spec_stellar = np.asarray(initial['stellar_spectrum'], dtype=float)
    stellar_emission_mask = initial['stellar_line_mask']

    # ------------------------------------------------------------
    # 2.1  Fit the stellar absorptions to derive the velocity
    # ------------------------------------------------------------


    try:
        out_fit_abs_lines = fit_emission_line_system(
            bad_pixel_mask=bad_pixel_mask,
            wl=wl,
            flux=spec_stellar,
            eflux=eflux,
            line_wavelengths=list_abs_lines,
            redshift=z,
            fit_padding = 30,
            velocity_range=1.5*float(getattr(args, 'velocity_tolerance', 50.0)),
            sigma_guess=1.2,
            sigma_bounds=(0.5, 2.5),
            error_scale=1,
            tie_kinematics=True,
            add_background=True,
            plot=args.plot,
            bg_order=1,
            run_mode = 'BOTH',
            verbose=verbose)
    except InsufficientEmissionLineDataError as exc:
        print(f"# No measurable stellar absorption-line fit: {exc}")
        out_fit_abs_lines = None

    if out_fit_abs_lines is not None:
        args.redshift[0] = z
        abs_out = out_fit_abs_lines["fit"]
        _close_fit_diagnostic_figure(out_fit_abs_lines)
        cf_Ca_HK = out_fit_abs_lines["config"]
        sel_wl_Ca_HK = out_fit_abs_lines["mask"]
        vel_mask_st = True
        vel_map_st = abs_out.final_fit_params_mean[0][3]
        vel_e_map_st = abs_out.final_fit_params_std[0][3]
        z_st = vel_map_st/__c__
        print(f'# Velocity derived from abs. lines: {vel_map_st}')
        print(f'# Redshift derived from abs. lines: {z_st}')
        w_min_st_SN = np.min(list_abs_lines)*(1+z_st)-20
        w_max_st_SN = np.max(list_abs_lines)*(1+z_st)+20
        SN_obs = np.median(spec_stellar[(wl>w_min_st_SN)&(wl<w_max_st_SN)]/eflux[(wl>w_min_st_SN)&(wl<w_max_st_SN)])
        print(f'# S/N in the region of the absorption lines: {SN_obs}')
        if (SN_obs>SN_cut_st_z) & (adopt_st_z):
            print(f'# Adopting the redshift derived from the absorption lines: {z_st}')
            z = z_st
            args.redshift[0] = z_st
            z_fit_min = z - 15/__c__ #(float(args.redshift[2]) - float(args.redshift[0]))
            z_fit_max = z + 15/__c__ #(float(args.redshift[3]) - float(args.redshift[0]))
            args.redshift[1] = 1/__c__
    # ------------------------------------------------------------
    # 3. Fit the stellar population model on line-subtracted flux.
    # ------------------------------------------------------------
    _, SPS = auto_rsp_elines_rnd(
        wl, spec_stellar, eflux,
        ssp_file=args.rsp_file,
        ssp_nl_fit_file=args.rsp_nl_file,
        config_file=args.config_file,
        lvmdap_dir=getattr(args, 'lvmdap_dir', None),
        w_min=args.w_range[0],
        w_max=args.w_range[1],
        nl_w_min=args.w_range_nl[0],
        nl_w_max=args.w_range_nl[1],
        mask_list=args.mask_file,
        min=args.flux_scale[0],
        max=args.flux_scale[1],
        elines_mask_file=args.emission_lines_file,
        fit_gas=not args.ignore_gas,
        refine_gas=not args.single_gas_fit,
        sigma_gas=args.sigma_gas,
        input_redshift=z,
        delta_redshift=args.redshift[1],
        min_redshift=z_fit_min,
        max_redshift=z_fit_max,
        input_sigma=_stellar_sigma_settings(args)[0],
        delta_sigma=_stellar_sigma_settings(args)[1],
        min_sigma=_stellar_sigma_settings(args)[2],
        max_sigma=_stellar_sigma_settings(args)[3],
        input_AV=args.AV[0],
        delta_AV=args.AV[1],
        min_AV=args.AV[2],
        max_AV=args.AV[3],
        sigma_inst=args.sigma_inst,
        spaxel_id=f'{args.label}_{i_fib}',
        out_path=args.output_path,
        plot=int(bool(plot)),
        SN_CUT=getattr(args, 'SN_CUT', 3),
        verbose=verbose,
        full_verbose=bool(getattr(args, 'full_verbose', False)),
        SPS_master=SPS_master
    )


    # ------------------------------------------------------------
    # 4. Correct low-frequency stellar continuum residuals.
    # ------------------------------------------------------------
    model_uncorr = np.asarray(SPS.spectra['model_ssp_min_uncorr'], dtype=float)
    spline_mask = _weighted_continuum_mask(
        args, wl, flux, stellar_emission_mask, bad_pixel_mask,
        SPS.spectra.get('sel_wl'))
    res_smooth, smooth_scale, smooth_nclip = _residual_continuum(
        args, wl, spec_stellar - model_uncorr, stellar_emission_mask, eflux, 11,
        bad_pixels=spline_mask, legacy_direct=True, method='legendre', degree=11, spline_k=3,
        spline_s=0.0, min_points_bin=3,
    )



    SPS.spectra['orig_flux'] = flux.copy()
    SPS.spectra['orig_flux_ratio'] = flux.copy()
    SPS.spectra['model_ssp_min'] = model_uncorr + res_smooth
    SPS.spectra['res_ssp'] = flux - SPS.spectra['model_ssp_min']
    SPS.spectra['res_ssp_no_corr'] = flux - model_uncorr
    # ------------------------------------------------------------
    # 5. Fit parametric emission-line complexes; build tab_PM.
    # ------------------------------------------------------------
    tab_PM = Table({'id_fib': np.array([i_fib], dtype=np.int64)})
    tab_PM['id'] = [pt_id]

    gas_spec = np.asarray(SPS.spectra['res_ssp'], dtype=float)
    stellar_model = np.asarray(SPS.spectra['model_ssp_min'], dtype=float)

    for i_cl, cluster in enumerate(el_clusters):
        if len(cluster) == 0:
            continue

        rest_waves = np.asarray(cluster['wl'], dtype=float)
        # Do not reuse a mean LSF from the integrated spectrum.
        local_lsf = np.interp(rest_waves * (1.0 + z), wl, lsf)
        good_lsf = local_lsf[np.isfinite(local_lsf) & (local_lsf > 0)]
        data_issue = emission_line_data_issue(
            wl, gas_spec, eflux, rest_waves, z,
            fit_padding=30, error_scale=1)
        if data_issue is not None or not len(good_lsf):
            if verbose:
                print(f'# Fiber {i_fib}, cluster {i_cl}: '
                      f'{data_issue or "no positive finite fiber LSF"}; '
                      'retaining undefined PM measurements')
            for line in cluster:
                line_name = f"{line['id']}_{float(line['wl']):.2f}"
                for field in ('flux', 'e_flux', 'vel', 'e_vel',
                              'disp', 'e_disp', 'EW', 'e_EW'):
                    tab_PM[f'{field}_{line_name}_pm'] = np.nan
            continue

        sigma_guess = float(np.mean(good_lsf))
        sigma_scatter = float(np.std(good_lsf))
        sigma_min = max(1e-3, 0.8 * sigma_guess - sigma_scatter)
        # Upper gas width: max(sigma[3] with the LSF, sigma-gas) at the cluster lines.
        sigma_max = max(sigma_min * 1.01, float(np.nanmax(gas_sigma_max_observed(
            rest_waves * (1.0 + z), local_lsf, float(args.sigma[3]),
            float(getattr(args, 'sigma_gas', np.nan))))))

        if verbose:
            print(f'# Fiber {i_fib}, cluster {i_cl}: '
                  f'{len(cluster)} lines; sigma={sigma_guess:.3f} A')

        try:
            fit_result = fit_emission_line_system(
                bad_pixel_mask=bad_pixel_mask,
                wl=wl,
                flux=gas_spec,
                eflux=eflux,
                line_wavelengths=rest_waves,
                redshift=z,
                fit_padding=30,
                velocity_range=1,
                sigma_guess=sigma_guess,
                sigma_bounds=(sigma_min, sigma_max),
                error_scale=1,
                n_mc=30,
                n_loops=5,
                tie_kinematics=True,
                add_background=True,
                plot=int(bool(plot)),
                bg_order=1,
                verbose=verbose,
            )
            EL = fit_result['fit']
            _close_fit_diagnostic_figure(fit_result)

        except InsufficientEmissionLineDataError as exc:
            if verbose:
                print(f"# Fiber {i_fib}, cluster {i_cl}: {exc}")
            for line in cluster:
                line_name = f"{line['id']}_{float(line['wl']):.2f}"
                for field in ('flux', 'e_flux', 'vel', 'e_vel',
                              'disp', 'e_disp', 'EW', 'e_EW'):
                    tab_PM[f'{field}_{line_name}_pm'] = np.nan
            continue

        for i_line, line in enumerate(cluster):
            pars = np.asarray(EL.final_fit_params_mean[i_line], dtype=float)
            errs = np.asarray(EL.final_fit_params_std[i_line], dtype=float)
            line_name = f"{line['id']}_{float(line['wl']):.2f}"

            tab_PM[f'flux_{line_name}_pm'] = float(pars[1])
            tab_PM[f'e_flux_{line_name}_pm'] = float(errs[1])
            tab_PM[f'vel_{line_name}_pm'] = float(pars[3])
            tab_PM[f'e_vel_{line_name}_pm'] = float(errs[3])
            tab_PM[f'disp_{line_name}_pm'] = float(pars[2])
            tab_PM[f'e_disp_{line_name}_pm'] = float(errs[2])



            center = float(line['wl']) * (1 + z)
            window = (wl > center - 20) & (wl < center + 20)
            cont = stellar_model[window]
            cont = cont[np.isfinite(cont)]
            if len(cont) == 0:
                cont_flux = np.nan
                e_cont_flux = np.nan
            else:
                cont_flux = float(np.median(cont))
                e_cont_flux = float(np.std(cont))

            if not np.isfinite(cont_flux) or abs(cont_flux) < 1e-20:
                ew, e_ew = np.nan, np.nan
            else:
                F, e_F = float(pars[1]), float(errs[1])
                ew = -F / cont_flux
                e_ew = np.sqrt(
                    (e_F / cont_flux) ** 2 +
                    (e_cont_flux * F / cont_flux ** 2) ** 2
                )

            tab_PM[f'EW_{line_name}_pm'] = ew
            tab_PM[f'e_EW_{line_name}_pm'] = e_ew
        # Each PM line is judged on its own (non-finite, e_flux > |flux|, or at the width
        # maximum with more flux than its aperture): an invalid line is left undefined, is not subtracted,
        # and BEST uses NP for it. The other lines of the cluster are kept.
        cluster_names = [f"{line['id']}_{float(line['wl']):.2f}" for line in cluster]
        pm_value = lambda field: np.array([float(tab_PM[f'{field}_{name}_pm'][0])
                                           for name in cluster_names])
        reasons = invalid_line_fit(
            wl, gas_spec, eflux,
            np.zeros(len(wl), bool) if bad_pixel_mask is None else bad_pixel_mask,
            rest_waves * (1.0 + pm_value('vel') / __c__), pm_value('disp'),
            pm_value('flux'), pm_value('e_flux'), sigma_max,
            n_width=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
            n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)),
            background=_pm_fit3d_background(wl, EL.final_fit_params_mean, len(cluster)))
        for name, reason in zip(cluster_names, reasons):
            if not reason:
                continue
            print(f'# Fiber {i_fib}, PM line {name}: '
                  f'invalid fit ({reason}); PM left undefined, BEST uses NP')
            for field in ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW'):
                tab_PM[f'{field}_{name}_pm'] = np.nan

    # ------------------------------------------------------------
    # 6. Build final fitted emission model and joint residual.
    # ------------------------------------------------------------

    SPS.spectra['orig_flux'] = flux.copy()
    SPS.spectra['orig_flux_ratio'] = flux.copy()
    SPS.spectra['raw_model_elines'] = create_elines_model_pm(
        wl, tab_PM, dap_fwhm=dap_fwhm, verbose=verbose
    )[0]
    SPS.spectra['model_joint'] = (
        SPS.spectra['model_ssp_min'] + SPS.spectra['raw_model_elines']
    )
    SPS.spectra['res_joint'] = SPS.spectra['orig_flux'] - SPS.spectra['model_joint']
    SPS.spectra['res_joint_no_corr'] = SPS.spectra['orig_flux'] - (SPS.spectra['model_ssp_min_uncorr'] + SPS.spectra['raw_model_elines'])


    # ------------------------------------------------------------
    # 7. Generate RSP, coefficients, RSP emission-line outputs, HDU.
    # ------------------------------------------------------------
    tab_rsp = create_rsp_table(i_fib, SPS)
    tab_coeffs = create_coeffs_table(i_fib, SPS)
    tab_rsp['res_smooth_scale'] = [smooth_scale] * len(tab_rsp)
    tab_rsp['res_smooth_scale'].unit = 'Angstrom'
    tab_rsp['res_smooth_nclip'] = np.full(len(tab_rsp), smooth_nclip, dtype=np.int32)
    tab_elines = create_elines_table(i_fib, SPS)


    # ------------------------------------------------------------
    # 8. Nonparametric flux / equivalent-width measurements.
    #    flux_elines_RSS_EW_cl expects arrays of shape (n_fib,n_wave).
    # ------------------------------------------------------------
    hdr_single = hdr_flux.copy()
    hdr_single['NAXIS2'] = 1

    vel_yx = np.array([z * 299792.458], dtype=float)
    fe_data, fe_hdr = flux_elines_RSS_EW_cl(
        gas_spec[np.newaxis, :],
        hdr_single,
        5,
        tab_el,
        vel_yx,
        0.8,
        eflux__wyx=eflux[np.newaxis, :],
        flux_ssp__wyx=stellar_model[np.newaxis, :],
        w_range=getattr(args, 'w_range_FE', 30),
        plot=int(bool(plot)),
        sigma_we=1.0,
        verbose=verbose,
    )

    fe_colnames = [
        (str(fe_hdr[f'NAME{k}']) + '_' + str(fe_hdr[f'WAVE{k}']))
        .replace(' ', '_')
        for k in range(fe_data.shape[0])
    ]
    tab_fe = Table(np.asarray(fe_data).T, names=fe_colnames)
    if len(tab_fe) != 1:
        raise ValueError(f'Expected one flux/EW row, got {len(tab_fe)}')
    tab_fe.add_column(np.array([i_fib], dtype=np.int64), name='id_fib', index=0)
    SPS.spectra['gas_model_NP'] = create_elines_model_el(
        wl, tab_fe, dap_fwhm=dap_fwhm, verbose=verbose
    )[0]
    hdu_sps = SPS.output_fits_hdu(gas_models=True)


    # Add original PT ID to other tables without changing integer id_fib.
    for tab in (tab_rsp, tab_coeffs, tab_elines, tab_fe):
        if 'id' not in tab.colnames:
            tab.add_column([pt_id] * len(tab), name='id', index=0)

    # ------------------------------------------------------------
    # 9. Optional diagnostic plot; no file output requested.
    # SPS.spectra['model_ssp_min_uncorr']
    # ------------------------------------------------------------
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(wl, spec_stellar, color='grey', lw=3.5, label='Decomposed st. spec.')
        ax.plot(wl, flux, color='black', lw=1.5, label='Obs. spec.')
        ax.plot(wl, SPS.spectra['model_joint'], lw=1.5, alpha=0.7, color='yellow', label='Joint model')
        ax.plot(wl, stellar_model, lw=2.0, alpha=0.8, color='tab:red',label='Stellar model')
        ax.fill_between(wl, (-1)*eflux, eflux, color='grey', alpha=0.6)
        ax.plot(wl, SPS.spectra['res_joint'], lw=2.0, color='tab:orange', label='Residual')
        ax.set(xlabel='Wavelength (Angstrom)', ylabel='Flux',
               title=f'RSS fiber {i_fib}, PT id={pt_id}')
        ax.legend()
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    if verbose:
        print(f'# END single-spectrum fit: i_fib={i_fib}, id={pt_id}')

    return tab_rsp, tab_coeffs, tab_elines, tab_PM, tab_fe, hdu_sps, SPS



def gas_velocity_reference_lines(catalog):
    """Exclude known aliases and sky residuals from peak velocity identities.

    Used by ``estimate_gas_redshift`` and the gas-velocity map pre-pass to choose which catalogue
    lines may identify an emission peak. It removes He II 6560.10 Å, which is a near-alias of
    Halpha, and [O I] 6300.30 Å, which coincides with a strong sky line, so neither can produce a
    false velocity solution.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalogue whose row and column conventions are used by this routine.

    Returns
    -------
    astropy.table.Table
        Rows of ``catalog`` with a finite ``wl`` that are not within 0.05 Å of 6560.10 or
        6300.30 Å.
    """
    wave = np.asarray(catalog['wl'], dtype=float)
    keep = (np.isfinite(wave) & (np.abs(wave - 6560.10) > 0.05)
            & (np.abs(wave - 6300.30) > 0.05))
    return catalog[keep]


def estimate_gas_redshift(
    wl, flux, eflux,
    z=0.0,
    z_min=-0.003,
    z_max=0.005,
    peak_threshold=1.0,
    n_cut_peaks=2.0,
    velocity_tolerance=15.0,
    min_matches=3,
    plot=False,
    verbose=False,
    bad_pixel_mask=None,
    reference_wavelength_range=None,
    return_details=False,
    sn_weighted=False,
    return_all_solutions=False,
    reference_catalog=None,
):
    """Detect redshift from a gas-only spectrum, respecting the DRP pixel mask.

    No stellar decomposition or args required. Return just the best z, or the input z if no
    sufficiently supported matching solution is found.

    bad_pixel_mask: True = bad (shape of wl). Optional. The input arrays are NEVER modified.
    Interpolation is for peak detection only, and interpolated pixels may not be accepted as
    observed peak centers.

    Requires the existing globals peak_finder(), find_redshift_weights(), REFERENCE_LINES,
    LINE_WEIGHTS, and LINE_GROUPS in dap.py.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    flux : array-like
        Flux density in the working units of the fit.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    z : float
        Dimensionless redshift. Defaults to ``0.0``.
    z_min : float
        Lower dimensionless redshift bound. Defaults to ``-0.003``.
    z_max : float
        Upper dimensionless redshift bound. Defaults to ``0.005``.
    peak_threshold : float
        Peak detection threshold in units of the robust scatter (1.4826 × MAD) of the gas
        spectrum; used by ``peak_finder`` and by the fallback ``scipy.signal.find_peaks``
        search. Defaults to ``1.0``.
    n_cut_peaks : float
        Minimum peak height in units of the 1-sigma error (``signal > n_cut_peaks × eflux``) for
        a peak to be kept. Defaults to ``2.0``.
    velocity_tolerance : float
        Maximum allowed velocity difference in km/s. Defaults to ``15.0``.
    min_matches : int
        Minimum number of detected peaks that must match catalogue lines at a common redshift
        for a solution to be accepted; must be at least 1. Defaults to ``3``.
    plot : bool
        If True, ``peak_finder`` shows its diagnostic plot. Defaults to ``False``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    reference_wavelength_range : pair of float or None
        Rest-frame wavelength interval in Å; only reference lines inside it are used for
        matching (e.g. the [N II]-[S II] interval in the velocity-map pre-pass). Defaults to
        ``None`` (all lines).
    return_details : bool
        If True, return a dictionary with ``z``, ``n_matches``, ``score`` and ``matches``
        instead of the redshift alone. Defaults to ``False``.
    sn_weighted : bool
        If True, the peak S/N (signal/error, clipped at zero) weights the matching score.
        Defaults to ``False``.
    return_all_solutions : bool
        With ``return_details``, also include all admissible solutions under ``'solutions'``.
        Defaults to ``False``.
    reference_catalog : astropy.table.Table or None
        Line catalogue (``id``, ``wl`` in Å) used as reference lines after
        ``gas_velocity_reference_lines`` filtering; ``None`` uses the built-in
        ``REFERENCE_LINES``. Defaults to ``None``.

    Returns
    -------
    float or dict
        Best redshift (the input ``z`` when no supported solution is found), or with
        ``return_details`` a dictionary with ``z``, ``n_matches``, ``score``, ``matches`` and
        optionally ``solutions``.

    Raises
    ------
    ValueError
        Reported for ``wl, flux, eflux must be matching 1D arrays``, ``wl must have at
        least five finite increasing pixels``, ``Invalid redshift range or min_matches``,
        ``bad_pixel_mask must have the same shape as wl``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    import numpy as np
    from scipy.signal import find_peaks
    from scipy.ndimage import median_filter

    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    if wl.ndim != 1 or flux.shape != wl.shape or eflux.shape != wl.shape:
        raise ValueError('wl, flux, eflux must be matching 1D arrays')
    if len(wl) < 5 or not np.all(np.isfinite(wl)) or not np.all(np.diff(wl) > 0):
        raise ValueError('wl must have at least five finite increasing pixels')
    if z_min > z_max or min_matches < 1:
        raise ValueError('Invalid redshift range or min_matches')

    if bad_pixel_mask is None:
        bad = np.zeros(wl.shape, dtype=bool)
    else:
        bad = np.asarray(bad_pixel_mask, dtype=bool)
        if bad.shape != wl.shape:
            raise ValueError('bad_pixel_mask must have the same shape as wl')

    def output(z_out, solution=None, solutions=()):
        """Format the result for the requested redshift output mode.

        The caller can request a scalar redshift or additional solution diagnostics.

        Parameters
        ----------
        z_out : float
            Redshift to report.
        solution : RedshiftSolution or None
            Selected match solution with ``n_matches``, ``score`` and ``matches``; ``None`` when no
            solution was accepted. Defaults to ``None``.
        solutions : sequence
            All admissible match solutions, reported only with ``return_all_solutions``. Defaults to
            ``()``.

        Returns
        -------
        float or dict
            ``z_out`` alone, or the details dictionary when ``return_details`` is set.
        """
        if not return_details:
            return float(z_out)
        result = {'z': float(z_out),
                  'n_matches': 0 if solution is None else int(solution.n_matches),
                  'score': np.nan if solution is None else float(solution.score),
                  'matches': [] if solution is None else list(solution.matches)}
        if return_all_solutions:
            result['solutions'] = [
                {'z': float(s.z), 'n_matches': int(s.n_matches),
                 'score': float(s.score), 'matches': list(s.matches)}
                for s in solutions
            ]
        return result

    # A DRP-flagged pixel with finite flux is STILL invalid data.
    measured = (~bad & np.isfinite(flux) &
                np.isfinite(eflux) & (eflux > 0))
    if measured.sum() < max(5, min_matches):
        if verbose:
            print('# Gas redshift: too few unmasked measurements; using input z')
        return output(z)

    detection_flux = flux.copy()
    if (~measured).any():
        detection_flux[~measured] = np.interp(
            wl[~measured], wl[measured], flux[measured]
        )

    # Subtract a broad local baseline: gas-only residuals can still have
    # imperfect stellar-continuum subtraction or low-frequency structure.
    # A small smoothing is used ONLY by the secondary peak finder.
    continuum = median_filter(detection_flux, size=51, mode='nearest')
    signal = detection_flux - continuum
    good_signal = signal[measured]
    median_signal = np.median(good_signal)
    scatter = 1.4826 * np.median(np.abs(good_signal - median_signal))
    pixel_noise = float(np.median(eflux[measured]))
    dw = float(np.median(np.diff(wl)))

    if reference_catalog is None:
        rest_names = list(REFERENCE_LINES)
        rest_waves = np.asarray(list(REFERENCE_LINES.values()), dtype=float)
    else:
        references = gas_velocity_reference_lines(reference_catalog)
        rest_waves = np.asarray(references['wl'], dtype=float)
        rest_names = [f'{line["id"]}_{wave:.2f}' for line, wave in zip(references, rest_waves)]
        if not len(rest_waves):
            return output(z)
    if reference_wavelength_range is not None:
        lo, hi = map(float, reference_wavelength_range)
        keep = (rest_waves >= lo) & (rest_waves <= hi)
        rest_waves = rest_waves[keep]
        rest_names = [name for name, ok in zip(rest_names, keep) if ok]
        if not len(rest_waves):
            return output(z)

    # Restrict candidates to catalog lines in the supplied redshift interval.
    # This substantially reduces false detections from sky-line residuals.
    margin = np.maximum(
        1.5 * dw,
        rest_waves * (1.0 + z_max) * velocity_tolerance / 299792.458,
    )
    allowed = np.any(
        (wl[:, None] >= rest_waves[None, :] * (1 + z_min) - margin) &
        (wl[:, None] <= rest_waves[None, :] * (1 + z_max) + margin),
        axis=1,
    )

    def clean_candidates(indices):
        """Measured, catalog-plausible positive line peaks above local noise.

        Called within ``estimate_gas_redshift``.

        Parameters
        ----------
        indices : numpy.ndarray of int
            Pixel indices of candidate peaks from ``peak_finder`` or ``scipy.signal.find_peaks``.

        Returns
        -------
        numpy.ndarray of int
            Sorted unique indices inside the grid that are measured (not masked), lie where a
            reference line can fall for ``z_min``-``z_max``, are positive and exceed ``n_cut_peaks``
            times the error.
        """
        indices = np.asarray(indices, dtype=int).ravel()
        indices = indices[(indices >= 0) & (indices < wl.size)]
        indices = np.unique(indices)
        if indices.size == 0:
            return indices
        good = (
            measured[indices] & allowed[indices] &
            (signal[indices] > 0) &
            (signal[indices] > n_cut_peaks * eflux[indices])
        )
        return indices[good]

    # Primary: preserve the original pyFIT3D peak_finder algorithm.
    try:
        _, _, w_peaks, _ = peak_finder(
            wl, detection_flux, 2,
            peak_threshold=peak_threshold, dmin=0.3,
            plot=int(bool(plot)), verbose=verbose,
        )
        w_peaks = np.atleast_1d(np.asarray(w_peaks, dtype=float))
        w_peaks = w_peaks[np.isfinite(w_peaks)]
        # Nearest grid pixel to each reported peak wavelength.
        j = np.searchsorted(wl, w_peaks)
        j = np.clip(j, 0, len(wl) - 1)
        j_left = np.maximum(j - 1, 0)
        j = np.where(abs(wl[j_left] - w_peaks) < abs(wl[j] - w_peaks),
                     j_left, j)
        primary = clean_candidates(j)
    except (ValueError, FloatingPointError, TypeError, IndexError) as exc:
        if verbose:
            print(f'# Gas redshift: peak_finder failed ({exc}); using fallback')
        primary = np.empty(0, dtype=int)

    def refined_centers(indices):
        # Parabolic subpixel centroid around each measured peak.
        # This avoids grid-quantization biases in the redshift solution.
        """Refine candidate peak wavelengths.

        The redshift search uses positions refined from surrounding measured samples.

        Parameters
        ----------
        indices : numpy.ndarray of int
            Pixel indices of the accepted peaks.

        Returns
        -------
        centers : numpy.ndarray of float
            Observed wavelength in Å of each peak, shifted by a parabolic sub-pixel centroid (at
            most 0.75 pixel) when the peak and both neighbours are measured; otherwise the pixel
            wavelength.
        """
        centers = wl[indices].astype(float).copy()
        for k, i in enumerate(indices):
            if (i < 1 or i + 1 >= len(wl) or
                    not (measured[i - 1] and measured[i] and measured[i + 1])):
                continue
            yl, ym, yr = signal[i - 1:i + 2]
            curvature = yl - 2.0 * ym + yr
            if curvature < -1e-12:
                dx = 0.5 * (yl - yr) / curvature
                if np.isfinite(dx) and abs(dx) <= 0.75:
                    centers[k] += dx * 0.5 * (wl[i + 1] - wl[i - 1])
        return centers

    def match(indices):
        """Match candidate peak wavelengths to reference lines.

        The matching step ranks the available redshift solutions for the supplied peak indices.

        Parameters
        ----------
        indices : numpy.ndarray of int
            Pixel indices of the accepted peaks.

        Returns
        -------
        list
            Redshift solutions from ``find_redshift_weights`` (each with ``z``, ``n_matches``,
            ``score``, ``matches``), best first; empty when fewer than ``min_matches`` peaks are
            available.
        """
        if indices.size < min_matches:
            return []
        return find_redshift_weights(
            rest_waves=rest_waves,
            obs_waves=refined_centers(indices),
            rest_names=rest_names,
            line_weights=LINE_WEIGHTS,
            line_groups=LINE_GROUPS,
            zmin=z_min, zmax=z_max,
            velocity_tolerance=velocity_tolerance,
            min_matches=min_matches,
            obs_sn=(np.maximum(signal[indices] / eflux[indices], 0.0)
                    if sn_weighted else None),
        )

    solutions = match(primary)
    candidate_count = len(primary)

    # Secondary: if no valid weighted match emerged, use scipy peaks on a
    # lightly smoothed gas-only spectrum. This catches cases in which
    # peak_finder misses narrow/strong lines, even when it returns other peaks.
    if not solutions:
        smooth_signal = median_filter(signal, size=3, mode='nearest')
        candidate_idx, _ = find_peaks(
            smooth_signal,
            height=max(peak_threshold * scatter,
                       n_cut_peaks * pixel_noise, 0.0),
            prominence=max(0.5 * scatter, 0.5 * pixel_noise, 1e-12),
            distance=2,
        )
        secondary = clean_candidates(candidate_idx)
        all_candidates = np.union1d(primary, secondary)
        candidate_count = len(all_candidates)
        solutions = match(all_candidates)
        if verbose:
            print(f'# Gas redshift: {len(primary)} primary peaks, '
                  f'{len(secondary)} secondary peaks, '
                  f'{candidate_count} unique significant peaks')

    if not solutions:
        if verbose:
            print(f'# Gas redshift: no weighted match; using input z={z:.8f}')
        return output(z)

    z_best = float(solutions[0].z)
    if verbose:
        print(f'# Gas redshift: z={z_best:.8f}; '
              f'{candidate_count} significant catalog-compatible peaks')
    return output(z_best, solutions[0], solutions)




def compare_halpha_fixed_refined(wl, gas, eflux, lsf, velocity_fixed,
                                 velocity_range=30.0, sigma_observed=None,
                                 bad_pixel_mask=None):
    """Lightweight, in-memory Halpha+[NII] comparison at fixed width.

    Fit signed Gaussian amplitudes and one constant by weighted linear least squares at the gas-map
    velocity and at an optimized nearby velocity. Both hypotheses use the SAME valid pixels, errors,
    LSF-based/PM width, and continuum-subtracted spectrum. Does not alter PM, NP, PEK or SPS. This
    is a diagnostic, NOT an additional full PM/FIT3D solution.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas : array-like
        Gas flux density on the observed wavelength grid.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    velocity_fixed : float
        Gas-map velocity of the fiber in km/s (``z_gas_interpolated × c``) at which the fixed
        hypothesis is fitted.
    velocity_range : float
        Half-width in km/s of the velocity interval around ``velocity_fixed`` searched for the
        refined hypothesis (21-point grid, then a bounded local minimization). Defaults to
        ``30.0``.
    sigma_observed : float or None
        Observed Gaussian sigma of Halpha in Å (from the PM table); when missing or not finite
        the LSF at Halpha is used. Defaults to ``None``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.

    Returns
    -------
    dict
        ``chi2_fixed``, ``chi2_refined`` (chi-square of the two fits), ``velocity_refined``
        (km/s) and ``flux_ha_fixed``, ``flux_ha_refined`` (Halpha integrated flux of each fit);
        all NaN when the inputs are invalid. Used only for the summary printed by ``dap.py``; it
        does not change any measurement.
    """
    from scipy.optimize import minimize_scalar

    wave = np.asarray(wl, float)
    data = np.asarray(gas, float)
    err = np.asarray(eflux, float)
    inst = np.asarray(lsf, float)
    bad = (np.zeros(wave.shape, bool) if bad_pixel_mask is None
           else np.asarray(bad_pixel_mask, bool))
    fallback = {'chi2_fixed': np.nan, 'chi2_refined': np.nan,
                'velocity_refined': np.nan, 'flux_ha_fixed': np.nan,
                'flux_ha_refined': np.nan}
    if (data.shape != wave.shape or err.shape != wave.shape or
            inst.shape != wave.shape or bad.shape != wave.shape or
            not np.isfinite(velocity_fixed) or not np.isfinite(velocity_range)
            or velocity_range <= 0):
        return fallback
    rest = np.array([6548.05, 6562.85, 6583.45], float)
    c_kms = 299792.458
    v0 = float(velocity_fixed)
    pad = 15.0 + np.max(rest)*velocity_range/c_kms
    low = rest[0]*(1.0+v0/c_kms)-pad
    high = rest[-1]*(1.0+v0/c_kms)+pad
    keep = ((wave >= low) & (wave <= high) & ~bad &
            np.isfinite(data) & np.isfinite(err) & (err > 0))
    if np.count_nonzero(keep) <= 4:
        return fallback
    x, y, ey = wave[keep], data[keep], err[keep]
    sigma = float(sigma_observed) if sigma_observed is not None else np.nan
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.interp(rest[1]*(1+v0/c_kms), wave, inst))
    if not np.isfinite(sigma) or sigma <= 0:
        return fallback

    def fit_at(v):
        """Fit the local line amplitudes at a trial velocity.

        The Hα comparison evaluates this solution on a common sample and error selection.

        Parameters
        ----------
        v : float
            Trial velocity in km/s applied to the Halpha and [N II] rest wavelengths.

        Returns
        -------
        chi2 : float
            Weighted chi-square of the linear fit (signed Gaussian amplitudes plus a constant);
            ``inf`` if the solve fails.
        flux_ha : float
            Fitted Halpha integrated flux; NaN if the solve fails.
        """
        centers = rest*(1.0+v/c_kms)
        profiles = np.exp(-0.5*((x[:,None]-centers[None,:])/sigma)**2)
        profiles /= np.sqrt(2.0*np.pi)*sigma
        design = np.column_stack((profiles, np.ones(len(x))))
        try:
            pars = np.linalg.lstsq(design/ey[:,None], y/ey, rcond=None)[0]
        except np.linalg.LinAlgError:
            return np.inf, np.nan
        chi2 = float(np.sum(((y-design@pars)/ey)**2))
        return chi2, float(pars[1])  # Halpha integrated flux

    chi_fixed, flux_fixed = fit_at(v0)
    trial = np.linspace(v0-velocity_range, v0+velocity_range, 21)
    costs = np.array([fit_at(v)[0] for v in trial])
    if not np.isfinite(costs).any():
        return fallback
    j = int(np.nanargmin(costs))
    best_v = float(trial[j])
    # Refine locally rather than assuming the full-range objective is unimodal.
    if 0 < j < len(trial)-1:
        opt = minimize_scalar(lambda v: fit_at(v)[0],
                              bounds=(trial[j-1],trial[j+1]),
                              method='bounded')
        if opt.success and np.isfinite(opt.fun) and opt.fun < costs[j]:
            best_v = float(opt.x)
    chi_free, flux_free = fit_at(best_v)
    return {'chi2_fixed': chi_fixed, 'chi2_refined': chi_free,
            'velocity_refined': best_v, 'flux_ha_fixed': flux_fixed,
            'flux_ha_refined': flux_free}


def fit_masked_residual_continuum(wl, residual, line_mask, dw, *,
                                  method='spline', degree=11, spline_k=3,
                                  spline_s=0.0, min_points_bin=3):
    """Smooth the residual outside EL masks, but linearly span their gaps.

    The original RSP stellar model is never interpolated or modified here; only the additive smooth
    residual correction is returned. Unmasked pixels preserve the existing median-fit trend exactly.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    residual : array-like
        Residual flux density on the observed wavelength grid.
    line_mask : numpy.ndarray of bool, shape (n_wave,)
        True at pixels excluded from the smooth fit (emission-line windows and bad pixels).
    dw : float
        Wavelength interval or sampling step in Å.
    method : str
        Fitting method of ``median_fit_spectrum``: ``'spline'`` or ``'legendre'``. Defaults to
        ``'spline'``.
    degree : int
        Legendre polynomial degree (``method='legendre'``). Defaults to ``11``.
    spline_k : int
        Spline order (``method='spline'``). Defaults to ``3``.
    spline_s : float
        Spline smoothing factor; 0 interpolates the binned medians. Defaults to ``0.0``.
    min_points_bin : int
        Minimum number of unmasked pixels for a ``dw``-wide bin to give a median node. Defaults
        to ``3``.

    Returns
    -------
    trend : numpy.ndarray, shape (n_wave,)
        Smooth residual correction from ``median_fit_spectrum`` on unmasked pixels, linearly
        interpolated across masked pixels.

    Raises
    ------
    ValueError
        Reported for ``Residual continuum, mask and wave must have equal 1D shapes``.
    """
    wave = np.asarray(wl, float)
    data = np.asarray(residual, float)
    mask = np.asarray(line_mask, bool)
    if wave.ndim != 1 or data.shape != wave.shape or mask.shape != wave.shape:
        raise ValueError('Residual continuum, mask and wave must have equal 1D shapes')
    trend = median_fit_spectrum(
        wave, np.where(mask, np.nan, data), dw,
        method=method, degree=degree, spline_k=spline_k,
        spline_s=spline_s, min_points_bin=min_points_bin,
        return_nodes=False)
    if np.any(mask):
        good = ~mask & np.isfinite(trend)
        if np.count_nonzero(good) >= 2:
            trend[mask] = np.interp(wave[mask], wave[good], trend[good])
    return trend



def _weighted_continuum_mask(args, wave, flux, line_mask, bad_pixels, stellar_selection):
    """Combine the current fit exclusions with invalid observed samples.

    Called by the per-fiber fits before the residual-continuum correction. Only used with the
    masked continuum methods (``wspline`` and ``nspline``); returns None otherwise.

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    flux : array-like
        Flux density in the working units of the fit.
    line_mask : numpy.ndarray of bool, shape (n_wave,)
        Emission-line windows excluded from the continuum fit.
    bad_pixels : array-like of bool
        Mask on the flux grid, with True for excluded samples.
    stellar_selection : numpy.ndarray of bool, shape (n_wave,) or None
        Pixels used by the stellar fit (True = used); pixels outside it are excluded. When None,
        the general mask file and ``args.w_range`` are applied instead.

    Returns
    -------
    excluded : numpy.ndarray of bool or None
        True at pixels excluded from the weighted-spline fit (line windows, non-finite or zero
        flux, bad pixels, pixels outside the stellar selection); for ``nspline`` only non-finite
        or zero flux and bad pixels; None when neither spline is configured.
    """
    from lvmdap.residual_continuum import uses_weighted_spline

    if not uses_weighted_spline(args) and getattr(args, 'smooth_method', None) != 'nspline':
        return None
    if getattr(args, 'smooth_method', None) == 'nspline':
        # nspline: no line windows or stellar selection, only invalid samples.
        excluded = ~np.isfinite(flux) | (flux == 0)
        if bad_pixels is not None:
            excluded |= np.asarray(bad_pixels, dtype=bool)
        return excluded
    excluded = np.asarray(line_mask, dtype=bool) | ~np.isfinite(flux) | (flux == 0)
    if bad_pixels is not None:
        excluded |= bad_pixels
    if stellar_selection is not None:
        excluded |= ~np.asarray(stellar_selection, dtype=bool)
    else:
        # A reused SPS can still carry the previous fiber's selection.
        excluded |= load_general_wavelength_mask(wave, getattr(args, 'mask_file', None))
        low, high = args.w_range
        excluded |= (wave < low) | (wave > high)
    return excluded


def _residual_continuum(args, wave, residual, mask, eflux, dw, *,
                        bad_pixels=None, legacy_direct=False, **legacy_options):
    """Select the configured correction, preserving the legacy call paths.

    Called by the integrated and per-fiber fits to compute the smooth correction added to the
    stellar model before the gas is measured. With ``smooth_method: wspline`` it uses the
    error-weighted spline of ``residual_continuum``. The ``nspline`` method fits a cubic spline
    to bin medians without clipping; it ignores the line-window ``mask`` and excludes only
    ``bad_pixels``. Other methods keep the legacy median/spline fit
    (``median_fit_spectrum`` directly when ``legacy_direct``, else
    ``fit_masked_residual_continuum``).

    Parameters
    ----------
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    residual : array-like
        Residual flux density on the observed wavelength grid.
    mask : numpy.ndarray of bool, shape (n_wave,)
        True at pixels excluded from the fit (line windows); bad pixels are added for the
        weighted spline.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    dw : float
        Wavelength interval or sampling step in Å.
    bad_pixels : array-like of bool
        Mask on the flux grid, with True for excluded samples. Defaults to ``None``.
    legacy_direct : bool
        For the legacy methods, call ``median_fit_spectrum`` directly on the masked residual (no
        linear spanning of masked gaps), as in the original per-fiber path of
        ``fit_individual_rss_spectrum``. Defaults to ``False``.
    **legacy_options : dict
        Extra keyword arguments forwarded by this routine.

    Returns
    -------
    trend : numpy.ndarray, shape (n_wave,)
        Smooth residual correction.
    scale : float
        Spline scale or median-bin width in Å (NaN for the legacy methods).
    n_clipped : int
        Number of pixels rejected by the weighted spline (0 for the legacy methods).
    """
    from lvmdap.residual_continuum import (
        nspline_width, scale_from_args, uses_weighted_spline, weighted_spline,
    )

    if getattr(args, 'smooth_method', None) == 'nspline':
        width = nspline_width(args)
        # The line-window mask is not applied: bin medians already resist narrow
        # lines, and masked gaps let the exact cubic spline overshoot and extrapolate.
        excluded = np.zeros(np.shape(wave), dtype=bool)
        if bad_pixels is not None:
            excluded = excluded | np.asarray(bad_pixels, dtype=bool)
        trend = median_fit_spectrum(
            wave, np.where(excluded, np.nan, residual), width,
            method='spline', spline_k=3, spline_s=0.0, min_points_bin=3,
        )
        if not np.all(np.isfinite(trend)):
            return np.zeros_like(wave, dtype=float), np.nan, 0
        return trend, width, 0

    if uses_weighted_spline(args):

        if bad_pixels is not None:
            mask = np.asarray(mask, dtype=bool) | bad_pixels
        return weighted_spline(wave, residual, mask, eflux, scale_from_args(args))
    if legacy_direct:
        trend = median_fit_spectrum(wave, np.where(mask, np.nan, residual), dw,
                                    return_nodes=False, **legacy_options)
    else:
        trend = fit_masked_residual_continuum(wave, residual, mask, dw, **legacy_options)
    return trend, np.nan, 0


def estimate_rss_gas_velocity_map(wl, rss_flux, rss_eflux, lsf_rss,
                                  tab_el, tab_pt, z_st, args,
                                  bad_pixels=None, integrated_gas_z=None,
                                  integrated_lines=None, spatial_search_lines=None):
    """S/N-ranked [NII]--[SII] gas-velocity prepass, entirely in memory.

    Explore +/- gas_map_velocity_half_range_kms around args.redshift[0]. Unlike the previous
    implementation, neither the stellar-velocity scatter nor the narrow YAML redshift bounds
    restrict the gas search. Stellar redshifts are used as a fallback, not as search boundaries.

    Require gas_map_min_matches distinct matched lines, each with integrated S/N >= gas_map_sn_cut.
    An unusable prepass returns the stellar map; individual failed fibers do not interrupt RSS
    processing. Spatial search identities can be supplied independently of the long catalogue used
    for continuum decomposition.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    rss_flux : array-like
        Flux density on the observed wavelength grid, shape (n_fiber, n_wave), in the fit's
        working flux-density units.
    rss_eflux : array-like
        One-sigma flux-density error, shape (n_fiber, n_wave), in the same units as the RSS
        flux.
    lsf_rss : array-like
        Instrumental Gaussian sigma in Å for each fiber and wavelength.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    tab_pt : astropy.table.Table
        Pointing table aligned with the input data rows.
    z_st : numpy.ndarray, shape (n_fiber,)
        Stellar redshift per fiber; its median is the systemic redshift when
        ``args.redshift[0]`` (or ``gas_prior_redshift``) is not finite.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    bad_pixels : array-like of bool
        Mask on the flux grid, with True for excluded samples. Defaults to ``None``.
    integrated_gas_z : float or None
        Gas redshift of the integrated spectrum; used by the optional Halpha identity guard
        (``gas_map_spatial_halpha_identity_guard``). Defaults to ``None``.
    integrated_lines : astropy.table.Table or None
        Integrated-spectrum line measurements used to weight the supporting lines of the
        optional Halpha-weighted seed (``gas_map_halpha_weighted_seed``). Defaults to ``None``.
    spatial_search_lines : astropy.table.Table or None
        Catalogue (``id``, ``wl`` in Å) restricting which lines in the gas-map interval may
        identify peaks; ``None`` uses the [N II]-[S II] lines of ``tab_el``. Defaults to
        ``None``.

    Returns
    -------
    dict
        Arrays of length n_fiber: ``z_gas_measured`` (NaN where not measured),
        ``z_gas_interpolated`` (measured, spatially interpolated or stellar-fallback redshift),
        ``sn_gas``, ``n_matches`` and ``source`` (``'measured'``, ``'halpha_only'``,
        ``'interpolated'`` or ``'stellar'``).

    Raises
    ------
    ValueError
        Reported for ``Halpha-weighted seeds require joint spatial settings``,
        ``Halpha-weighted seeds require Halpha in the gas-map interval``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    from scipy.interpolate import griddata

    flux = np.asarray(rss_flux, dtype=float)
    stellar_z = np.asarray(z_st, dtype=float)
    nf = flux.shape[0] if flux.ndim == 2 else stellar_z.size
    try:
        gas_prior = getattr(args, 'gas_prior_redshift', None)
        z_system = float(args.redshift[0] if gas_prior is None else gas_prior)
    except (ValueError, TypeError, IndexError, AttributeError):
        z_system = np.nan
    if not np.isfinite(z_system):
        st_valid = stellar_z[np.isfinite(stellar_z)]
        z_system = float(np.median(st_valid)) if st_valid.size else 0.0
    stellar_fallback = np.full(nf, z_system, dtype=float)
    if stellar_z.shape == (nf,):
        stellar_fallback = np.where(np.isfinite(stellar_z), stellar_z,
                                    z_system).astype(float)

    spatial_mode = str_to_bool(getattr(args, 'gas_map_spatial_peak_seed', False))
    if spatial_mode:
        from lvmdap.spatial_gas_seed import measure_peak_seed, filter_spatial_seeds

    def fallback(reason):
        """Construct a prepass fallback for the RSS velocities.

        The fallback keeps the stellar-based starting redshifts and records why the gas map was
        unavailable.

        Parameters
        ----------
        reason : str
            Why the gas map could not be built; printed.

        Returns
        -------
        dict
            Gas-map result in which every fiber uses the systemic redshift (``source = 'stellar'``),
            with NaN measured redshifts and S/N and zero matches.

        Notes
        -----
        May print progress, diagnostics, or the result to the terminal.
        """
        print(f'# Gas map: {reason}; using the interpolated stellar map')
        return {'z_gas_measured': np.full(nf, np.nan),
                'z_gas_interpolated': stellar_fallback.copy(),
                'sn_gas': np.full(nf, np.nan),
                'n_matches': np.zeros(nf, int),
                'source': np.full(nf, 'stellar', dtype='U12')}

    def diagnostic(message):
        """Emit a prepass diagnostic when configured.

        This helper keeps progress and details local to the RSS gas-velocity prepass.

        Parameters
        ----------
        message : str
            Text printed with the ``# Gas map:`` prefix when ``args.verbose`` is set.

        Notes
        -----
        May print progress, diagnostics, or the result to the terminal.
        """
        if bool(getattr(args, 'verbose', False)):
            print(f'# Gas map: {message}')

    try:
        wave = np.asarray(wl, float)
        err = np.asarray(rss_eflux, float)
        lsf = np.asarray(lsf_rss, float)
        if (flux.ndim != 2 or wave.ndim != 1 or
                err.shape != flux.shape or lsf.shape != flux.shape or
                stellar_z.shape != (nf,) or wave.shape != (flux.shape[1],)):
            return fallback('inconsistent RSS prepass dimensions')
        if (not np.all(np.isfinite(wave)) or
                not np.all(np.diff(wave) > 0)):
            return fallback('invalid RSS wavelength grid')
        bad = (np.zeros_like(flux, dtype=bool) if bad_pixels is None
               else np.asarray(bad_pixels, dtype=bool))
        if bad.shape != flux.shape:
            return fallback('invalid RSS bad-pixel mask dimensions')
        rest_min = float(getattr(args, 'gas_map_wave_min', 6548.05))
        rest_max = float(getattr(args, 'gas_map_wave_max', 6730.82))
        sn_cut = float(getattr(args, 'gas_map_sn_cut', 5.0))
        n_matches_min = int(getattr(args, 'gas_map_min_matches', 2))
        half_width = float(getattr(args, 'gas_map_velocity_half_range_kms', 300.0))
        pad = float(getattr(args, 'gas_map_padding', 60.0))
        if not (np.isfinite(rest_min) and np.isfinite(rest_max) and
                0 < rest_min < rest_max and np.isfinite(sn_cut) and
                sn_cut > 0 and n_matches_min >= 1 and
                np.isfinite(half_width) and half_width > 0 and
                np.isfinite(pad) and pad >= 0 and z_system > -1):
            return fallback('invalid gas-map search configuration')

        c_kms = 299792.458
        lo = z_system - half_width / c_kms
        hi = z_system + half_width / c_kms
        if lo <= -1:
            return fallback('unusable gas-map redshift bounds')
        diagnostic(f'search centered on v={z_system*c_kms:.1f} km/s, '
                   f'half-width={half_width:g} km/s '
                   f'([{lo*c_kms:.1f}, {hi*c_kms:.1f}] km/s)')
        select = ((wave >= (rest_min-pad)*(1.0+lo)) &
                  (wave <= (rest_max+pad)*(1.0+hi)))
        if np.count_nonzero(select) < 30:
            return fallback('insufficient [NII]--[SII] wavelength coverage')
        w = wave[select]
        rest_catalog = np.asarray(tab_el['wl'], float)
        if rest_catalog.ndim != 1:
            return fallback('invalid emission-line catalogue')
        catalog = tab_el[(rest_catalog >= rest_min) &
                         (rest_catalog <= rest_max) & np.isfinite(rest_catalog)]
        if len(catalog) < n_matches_min:
            return fallback('insufficient [NII]--[SII] reference lines')
        search_catalog = catalog
        if spatial_search_lines is not None:
            search_wave = np.asarray(spatial_search_lines['wl'], float)
            search_catalog = spatial_search_lines[
                np.isfinite(search_wave) & (search_wave >= rest_min) &
                (search_wave <= rest_max)]
        search_catalog = gas_velocity_reference_lines(search_catalog)
        coords = np.column_stack((np.asarray(tab_pt['ra'], float),
                                  np.asarray(tab_pt['dec'], float)))
        if coords.shape != (nf, 2):
            return fallback('inconsistent RSS fiber coordinates')
    except Exception as exc:
        diagnostic(f'prepass initialization: {exc}')
        return fallback('unusable gas-map inputs')

    # Use the default prepass decomposition when the residual correction is nspline.
    prepass_method = str(getattr(args, 'smooth_method', 'spline'))
    if prepass_method == 'nspline':
        prepass_method = 'spline'

    measured_z = np.full(nf, np.nan)
    sn = np.full(nf, np.nan)
    n_matched = np.zeros(nf, dtype=int)
    dw = np.gradient(w)
    n_failed = 0
    # Opt-in, single-line velocity anchors are kept distinct from multi-line ones.
    halpha_only = np.zeros(nf, dtype=bool)
    use_halpha_only = str_to_bool(getattr(args, 'gas_map_halpha_only_fallback', False))
    ha_rest = float(REFERENCE_LINES['Halpha'])
    spatial_rest = np.asarray(search_catalog['wl'], float)
    halpha_eligible = (spatial_search_lines is None or
                       np.any(np.round(spatial_rest, 2) == ha_rest))
    if spatial_mode:
        from lvmdap.spatial_gas_seed import joint_spatial_settings
        joint_settings = joint_spatial_settings(args)
    else:
        joint_settings = None
    weighted_halpha = spatial_mode and str_to_bool(
        getattr(args, 'gas_map_halpha_weighted_seed', False))
    if weighted_halpha:
        from lvmdap.spatial_gas_seed import integrated_seed_weights, measure_halpha_weighted_seed
        if joint_settings is None:
            raise ValueError('Halpha-weighted seeds require joint spatial settings')
        if not rest_min <= ha_rest <= rest_max:
            raise ValueError('Halpha-weighted seeds require Halpha in the gas-map interval')
        if not halpha_eligible:
            return fallback('Halpha absent from the spatial search catalogue')
        halpha_cut = float(args.gas_map_spatial_peak_sn_cut)
        line_weights = integrated_seed_weights(
            integrated_lines, search_catalog, ha_rest, halpha_cut, lo, hi)
        if len(line_weights) == 1:
            print('# Halpha-primary gas seed: no eligible integrated support weights; using Halpha alone')
        print(f'# Halpha-primary gas seed line weights: {line_weights}')
        matched_halpha_flux = np.full(nf, np.nan)
    if joint_settings is not None and not weighted_halpha:
        # Include sample brackets around all possible Halpha centers, including
        # an optional identity-guard replacement, without keeping whole spectra.
        ia = max(0, np.searchsorted(w, ha_rest * (1 + lo)) - 1)
        ib = min(len(w), np.searchsorted(w, ha_rest * (1 + hi), side='right') + 1)
        ha_slice = slice(ia, ib)
        ha_data = {}
    if spatial_mode:
        peak_wave = np.full(nf, np.nan)
        peak_flux = np.full(nf, np.nan)

    for i in range(nf):
        try:
            good = (~bad[i, select] & np.isfinite(flux[i, select]) &
                    np.isfinite(err[i, select]) & (err[i, select] > 0))
            if np.count_nonzero(good) < 30:
                continue
            lsf_i = np.asarray(lsf[i, select], float)
            good_lsf = np.isfinite(lsf_i) & (lsf_i > 0)
            if np.count_nonzero(good_lsf) < 2:
                continue
            if not np.all(good_lsf):
                lsf_i = np.interp(w, w[good_lsf], lsf_i[good_lsf])

            # Cover all possible line positions over +/-half_width, not only
            # the position implied by the stellar velocity. The decomposition
            # accepts one mask_nsigma for all lines: compute the minimum
            # expansion needed for every catalogue line at the systemic z.
            centers = np.asarray(catalog['wl'], float) * (1.0+z_system)
            sigma_lines = np.interp(centers, w, lsf_i,
                                    left=np.nan, right=np.nan)
            if np.any(~np.isfinite(sigma_lines) | (sigma_lines <= 0)):
                continue
            mask_nsigma = 3.0 + float(np.max(
                (np.asarray(catalog['wl'], float) * half_width / c_kms)
                / sigma_lines))
            d = decompose_spectrum_masked_iterative(
                w, flux[i, select], tab_el=catalog, redshift=z_system,
                lsf=lsf_i, bad_pixel_mask=bad[i, select],
                mask_nsigma=mask_nsigma,
                n_narrow=int(getattr(args, 'n_narrow', 3)),
                n_medium=int(getattr(args, 'n_medium', 5)),
                n_broad=int(getattr(args, 'n_broad', 21)),
                n_iter=int(getattr(args, 'n_iter', 5)),
                method=prepass_method,
                degree=int(getattr(args, 'n_leg', 11)))
            gas = np.asarray(d['eline_residual'], float)
            if weighted_halpha:
                (measured_z[i], peak_wave[i], peak_flux[i], sn[i],
                 matched_halpha_flux[i]) = measure_halpha_weighted_seed(
                    w, gas, err[i, select], lsf_i, good, lo, hi,
                    ha_rest, line_weights, halpha_cut,
                    float(getattr(args, 'gas_map_peak_threshold', 2.0)))
                continue
            if spatial_mode:
                measured_z[i], peak_wave[i], peak_flux[i], sn[i] = measure_peak_seed(
                    w, gas, err[i, select], good, spatial_rest, lo, hi,
                    ha_rest if use_halpha_only and halpha_eligible else None,
                    float(getattr(args, 'gas_map_peak_threshold', 2.0)))
                if joint_settings is not None and np.isfinite(measured_z[i]):
                    ha_data[i] = (gas[ha_slice].copy(), err[i, select][ha_slice],
                                  lsf[i, select][ha_slice], good[ha_slice].copy())
                continue
            candidate = estimate_gas_redshift(
                wl=w, flux=gas, eflux=err[i, select], z=z_system,
                z_min=lo, z_max=hi,
                peak_threshold=float(getattr(args, 'gas_map_peak_threshold', 2.0)),
                n_cut_peaks=float(getattr(args, 'n_cut_peaks', 1.0)),
                velocity_tolerance=float(getattr(args, 'velocity_tolerance', 100.0)),
                min_matches=n_matches_min, bad_pixel_mask=bad[i, select],
                reference_wavelength_range=(rest_min, rest_max),
                reference_catalog=search_catalog if spatial_search_lines is not None else None,
                return_details=True, sn_weighted=True,
                return_all_solutions=True)
            for sol in candidate['solutions']:
                if sol['n_matches'] < n_matches_min:
                    continue
                line_sn = {}
                for match in sol['matches']:
                    key = float(match['rest_wave'])
                    if key in line_sn:
                        continue
                    center = key * (1.0 + sol['z'])
                    width = float(np.interp(center, w, lsf_i,
                                            left=np.nan, right=np.nan))
                    if not np.isfinite(width) or width <= 0:
                        continue
                    region = good & (np.abs(w-center) <= 3.0*width)
                    if np.count_nonzero(region) < 2:
                        continue
                    value = float(np.sum(gas[region] * dw[region]))
                    noise = float(np.sqrt(np.sum((err[i, select][region]
                                                  * dw[region])**2)))
                    if noise > 0:
                        line_sn[key] = value/noise
                significant = [v for v in line_sn.values()
                               if np.isfinite(v) and v >= sn_cut]
                if (len(significant) >= n_matches_min and
                        np.all(np.isfinite(coords[i]))):
                    measured_z[i] = sol['z']
                    sn[i] = float(min(significant))
                    n_matched[i] = len(significant)
                    break

            # A clean, significant Halpha line can supply its OWN velocity
            # when the required multi-line solution is unavailable. Reuse
            # the exact peak selection, systemic search limits, and gas-map
            # S/N requirement above; do not relax any existing threshold.
            if (use_halpha_only and halpha_eligible and not np.isfinite(measured_z[i]) and
                    rest_min <= ha_rest <= rest_max):
                solo = estimate_gas_redshift(
                    wl=w, flux=gas, eflux=err[i, select], z=z_system,
                    z_min=lo, z_max=hi,
                    peak_threshold=float(getattr(args, 'gas_map_peak_threshold', 2.0)),
                    n_cut_peaks=float(getattr(args, 'n_cut_peaks', 1.0)),
                    velocity_tolerance=float(getattr(args, 'velocity_tolerance', 100.0)),
                    min_matches=1, bad_pixel_mask=bad[i, select],
                    reference_wavelength_range=(ha_rest, ha_rest),
                    return_details=True, sn_weighted=True)
                if solo['n_matches'] == 1:
                    center = ha_rest * (1.0 + solo['z'])
                    width = float(np.interp(center, w, lsf_i,
                                            left=np.nan, right=np.nan))
                    if np.isfinite(width) and width > 0:
                        region = good & (np.abs(w - center) <= 3.0 * width)
                        if np.count_nonzero(region) >= 2:
                            value = float(np.sum(gas[region] * dw[region]))
                            noise = float(np.sqrt(np.sum(
                                (err[i, select][region] * dw[region])**2)))
                            if noise > 0 and value / noise >= sn_cut:
                                measured_z[i] = float(solo['z'])
                                sn[i] = value / noise
                                n_matched[i] = 1
                                halpha_only[i] = True
                                diagnostic(f'fiber {i}: Halpha-only velocity '
                                           f'{measured_z[i]*c_kms:.2f} km/s '
                                           f'(S/N={sn[i]:.2f})')
        except Exception as exc:
            n_failed += 1
            diagnostic(f'fiber {i}: {exc}; retained for interpolation/fallback')
            continue
        finally:
            if not getattr(args, 'verbose', False):
                print_progress_bar(i, nf, label='Gas-velocity prepass', bar_width=40)

    identity = {}
    if spatial_mode and not weighted_halpha and str_to_bool(
            getattr(args, 'gas_map_spatial_halpha_identity_guard', False)):
        from lvmdap.spatial_gas_seed import guard_halpha_identity
        original_z = measured_z.copy()
        replaced = np.zeros(nf, dtype=bool)
        if (halpha_eligible and integrated_gas_z is not None and
                np.isfinite(integrated_gas_z) and rest_min <= ha_rest <= rest_max):
            halfwidth = (float(getattr(args, 'velocity_tolerance', 30.0)) *
                         float(args.gas_map_spatial_fit_fraction))
            measured_z, replaced = guard_halpha_identity(
                original_z, peak_wave, sn, rest=ha_rest, integrated_z=integrated_gas_z,
                halfwidth=halfwidth, sn_cut=float(args.gas_map_spatial_peak_sn_cut))
        identity = dict(z_before_halpha_guard=original_z, halpha_identity_replaced=replaced)

    if joint_settings is not None:
        from lvmdap.spatial_gas_seed import filter_joint_spatial_seeds, guess_halpha_flux
        halpha_flux, halpha_sn = np.full((2, nf), np.nan)
        if weighted_halpha:
            halpha_flux, halpha_sn = matched_halpha_flux, sn
        else:
            for i, data in ha_data.items():
                halpha_flux[i], halpha_sn[i] = guess_halpha_flux(
                    w[ha_slice], *data, ha_rest * (1 + measured_z[i]))
        result = filter_joint_spatial_seeds(
            measured_z, halpha_flux, halpha_sn, coords,
            sn_cut=float(args.gas_map_spatial_peak_sn_cut), **joint_settings)
        result['neighbor_halpha_flux_guess'] = result.pop('neighbor_peak_flux')
        result['neighbor_halpha_flux_std'] = result.pop('neighbor_peak_flux_std')
        return dict(result, z_gas_measured=measured_z, sn_gas=sn,
                    n_matches=n_matched, peak_wave=peak_wave, peak_flux=peak_flux,
                    halpha_flux_guess=halpha_flux, halpha_peak_sn=halpha_sn, **identity)

    if spatial_mode:
        seed, source, anchors, rejected, supported, local = filter_spatial_seeds(
            measured_z, sn, coords, sn_cut=float(args.gas_map_spatial_peak_sn_cut),
            difference_kms=float(args.gas_map_spatial_difference_kms))
        return dict(z_gas_measured=measured_z, z_gas_interpolated=seed,
                    source=source, sn_gas=sn, n_matches=n_matched, peak_wave=peak_wave,
                    peak_flux=peak_flux, spatial_anchor=anchors, spatial_rejected=rejected,
                    spatial_supported=supported, neighbor_z=local, **identity)

    anchors = np.isfinite(measured_z)
    interp_z = stellar_fallback.copy()
    sources = np.full(nf, 'stellar', dtype='U12')
    if np.any(anchors):
        keep = np.all(np.isfinite(coords), axis=1)
        idx = np.where(keep)[0]
        try:
            nearest = griddata(coords[anchors], measured_z[anchors],
                               coords[keep], method='nearest')
            valid = np.isfinite(nearest)
            interp_z[idx[valid]] = nearest[valid]
            sources[idx[valid]] = 'interpolated'
        except Exception as exc:
            diagnostic(f'nearest gas interpolation: {exc}; retaining stellar fallback')
        xy = coords[anchors]
        if anchors.sum() >= 3:
            try:
                if np.linalg.matrix_rank(xy - xy.mean(axis=0)) == 2:
                    linear = griddata(xy, measured_z[anchors],
                                      coords[keep], method='linear')
                    valid = np.isfinite(linear)
                    interp_z[idx[valid]] = linear[valid]
                    sources[idx[valid]] = 'interpolated'
            except Exception as exc:
                diagnostic(f'linear gas interpolation: {exc}; retaining nearest/fallback')
        interp_z[anchors] = measured_z[anchors]
        sources[anchors] = 'measured'
        sources[halpha_only] = 'halpha_only'
    else:
        print('# Gas map: no reliable emission-line anchors; adopting the '
              'interpolated stellar redshift map for ALL fibers')
    if n_failed:
        print(f'# Gas map: {n_failed}/{nf} fiber prepass failures; '
              'RSS analysis continues')
    # Optional zero-based RSS row diagnostics; no influence on any fit.
    for idx in (getattr(args, 'gas_map_debug_fibers', None) or []):
        ii = int(idx)
        if 0 <= ii < nf:
            print(f'# Gas map fiber {ii}: source={sources[ii]}, '
                  f'v={interp_z[ii]*c_kms:.3f} km/s, '
                  f'n_matches={n_matched[ii]}, S/N={sn[ii]:.3g}')
    return {'z_gas_measured': measured_z, 'z_gas_interpolated': interp_z,
            'sn_gas': sn, 'n_matches': n_matched, 'source': sources}


def fit_pm_cluster_scipy(wl, gas_spec, eflux, lsf, cluster, z, args,
                         bad_pixel_mask=None, sigma_bounds=None,
                         fit3d_initial_params=None, fixed_velocity=False,
                         velocity_halfwidth=None):
    """Fit a PM cluster with empirical LSF and the existing FIT3D bounds.

    In the DAP PM loop ``sigma_bounds`` contains the same *observed* widths [Angstrom] passed to
    FIT3D. Convert that interval into the common intrinsic velocity-dispersion interval of the SciPy
    model. The conversion accounts for the empirical LSF separately for every line over the allowed
    centroid range. If no intrinsic interval can represent these FIT3D limits, the SciPy candidate
    is unavailable; FIT3D is still independently usable.

    Optimize the gas-only model: its line fluxes, widths and velocities are precisely what the PM
    table and the downstream model reconstruction save. A fitted constant background would not be
    saved and can otherwise cancel an arbitrarily broad, large-amplitude Gaussian.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spec : array-like
        Gas flux density on the observed wavelength grid.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    cluster : astropy.table.Table
        Lines of one PM cluster; ``wl`` gives their rest wavelengths in Å. All members share one
        velocity and one intrinsic dispersion.
    z : float
        Dimensionless redshift.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    sigma_bounds : pair of float or None
        Lower and upper observed Gaussian sigma in Å, the same bounds given to FIT3D; converted
        to intrinsic km/s bounds over the whole allowed centroid range. Ignored when
        ``pm_scipy_sigma_kms_bounds`` is set. Defaults to ``None``.
    fit3d_initial_params : numpy.ndarray, shape (n_line, 4) or None
        FIT3D parameters of the same cluster (columns: rest wavelength, flux, observed sigma in
        Å, velocity in km/s), used only as the starting velocity and intrinsic dispersion in the
        'both' engine mode. Defaults to ``None``.
    fixed_velocity : bool
        If True, the cluster velocity is held at ``z`` and only fluxes and the dispersion are
        fitted. Defaults to ``False``.
    velocity_halfwidth : float or None
        Half-width in km/s of the velocity bounds around ``z``; overrides
        ``pm_scipy_velocity_bounds``. When both are unset the bounds are
        ±``velocity_tolerance``. Defaults to ``None``.

    Returns
    -------
    pars : numpy.ndarray, shape (n_line, 4)
        Rest wavelength, flux, observed sigma (Å) and velocity (km/s) per line, in the FIT3D
        layout.
    errs : numpy.ndarray, shape (n_line, 4)
        Errors in the same layout (NaN for the wavelength column and for undetermined errors).

    Raises
    ------
    ValueError
        Reported for ``Invalid existing FIT3D observed-sigma bounds``.
    RuntimeError
        Reported for ``SciPy PM: invalid LSF in allowed centroid interval``, ``SciPy PM:
        LSF exceeds the FIT3D observed-width maximum``, ``SciPy PM: no intrinsic sigma
        obeys FIT3D width bounds``, ``'SciPy PM cluster has no evaluable line model: ' +
        ans['message']``.
    """
    rest = np.asarray(cluster['wl'], dtype=float)
    wave = np.asarray(wl, dtype=float)
    empirical_lsf = np.asarray(lsf, dtype=float)
    c_kms = 299792.458
    velocity_0 = float(z) * c_kms
    sigma_0 = float(getattr(args, 'pm_scipy_initial_sigma_kms', 30.0))
    # In 'both' mode, refine FIT3D's measured kinematics rather than starting
    # SciPy from an unrelated guess. FIT3D provides observed Gaussian widths
    # in Angstrom; the SciPy model uses a shared intrinsic sigma in km/s.
    # Find the least-squares projection of FIT3D's observed width-squared
    # measurements onto the SciPy (LSF-convolved) width-squared model:
    # sigma_obs_i^2 = lsf_i^2 + (lambda_obs_i*sigma_v/c)^2.
    # This ONLY changes the starting point; the existing bounds, data, masks,
    # signed flux fitting and fitting objective remain unchanged.
    if fit3d_initial_params is not None:
        seed = np.asarray(fit3d_initial_params, dtype=float)
        if (seed.ndim == 2 and seed.shape[0] >= len(rest)
                and seed.shape[1] >= 4):
            seed = seed[:len(rest)]
            fit3d_vel = seed[:, 3]
            fit3d_obs_sigma = seed[:, 2]
            if (np.all(np.isfinite(fit3d_vel))
                    and np.all(np.isfinite(fit3d_obs_sigma))
                    and np.all(fit3d_obs_sigma > 0)):
                fit3d_v = float(np.median(fit3d_vel))
                centers = rest * (1.0 + fit3d_v / c_kms)
                inst = np.interp(centers, wave, empirical_lsf)
                x2 = (centers / c_kms)**2
                if (np.all(np.isfinite(inst)) and np.all(inst > 0)
                        and np.all(np.isfinite(x2))
                        and float(np.dot(x2, x2)) > 0):
                    intrinsic_var = float(
                        np.dot(x2, fit3d_obs_sigma**2 - inst**2)
                        / np.dot(x2, x2))
                    if np.isfinite(intrinsic_var):
                        velocity_0 = fit3d_v
                        sigma_0 = float(np.sqrt(max(0.0, intrinsic_var)))
    velocity_bounds = getattr(args, 'pm_scipy_velocity_bounds', None)
    if velocity_halfwidth is not None:
        center = float(z) * c_kms
        velocity_bounds = (center - velocity_halfwidth, center + velocity_halfwidth)
    if velocity_bounds is None:
        # Match the FIT3D PM velocity interval configured in the YAML.
        velocity_center = float(z) * c_kms
        velocity_range = float(getattr(args, 'velocity_tolerance', 30.0))
        velocity_bounds = (velocity_center - velocity_range,
                           velocity_center + velocity_range)
    velocity_bounds = tuple(map(float, velocity_bounds))
    sigma_kms_bounds = getattr(args, 'pm_scipy_sigma_kms_bounds', None)

    if sigma_kms_bounds is None and sigma_bounds is not None:
        sigma_min, sigma_max = map(float, sigma_bounds)
        if not (0 < sigma_min < sigma_max):
            raise ValueError('Invalid existing FIT3D observed-sigma bounds')
        # Account for all LSF samples between the two allowed line centers.
        # Using the minimum and maximum LSF over that interval guarantees
        # that the derived intrinsic bounds respect the FIT3D observed-width
        # interval across the centroid search, rather than just at its start.
        required_lower = 0.0
        allowed_upper = np.inf
        for rest_wave in rest:
            centers = rest_wave * (1.0 + np.asarray(velocity_bounds) / c_kms)
            cmin, cmax = float(np.min(centers)), float(np.max(centers))
            sample = empirical_lsf[(wave >= cmin) & (wave <= cmax)]
            sample = np.concatenate((sample, np.interp([cmin, cmax], wave, empirical_lsf)))
            if not np.all(np.isfinite(sample)) or np.any(sample <= 0):
                raise RuntimeError('SciPy PM: invalid LSF in allowed centroid interval')
            inst_min, inst_max = float(np.min(sample)), float(np.max(sample))
            # Width is sqrt(LSF**2 + (lambda_obs * sigma_kms/c)**2).
            low = c_kms * np.sqrt(max(0.0, sigma_min**2-inst_min**2)) / cmin
            if inst_max >= sigma_max:
                raise RuntimeError('SciPy PM: LSF exceeds the FIT3D observed-width maximum')
            high = c_kms * np.sqrt(sigma_max**2-inst_max**2) / cmax
            required_lower = max(required_lower, low)
            allowed_upper = min(allowed_upper, high)
        if required_lower >= allowed_upper:
            raise RuntimeError('SciPy PM: no intrinsic sigma obeys FIT3D width bounds')
        sigma_kms_bounds = (required_lower, allowed_upper)

    if fixed_velocity:
        # The linked-line fitter supports exactly fixed group velocities.
        velocity_0 = float(z) * c_kms
    ans = fit_linked_lines(
        wl, gas_spec, eflux, rest, lsf,
        fixed_velocities={0: velocity_0} if fixed_velocity else None,
        initial_velocity=velocity_0,
        initial_sigma_kms=sigma_0,
        velocity_bounds=velocity_bounds,
        sigma_kms_bounds=sigma_kms_bounds,
        bad_pixel_mask=bad_pixel_mask,
        fit_padding=30.0,
        max_nfev=int(getattr(args, 'pm_scipy_max_nfev', 150)),
        background_degree=-1,
    )
    # A non-converged least-squares status or rank-deficient *covariance*
    # does not disqualify an otherwise finite gas-only solution. Errors that
    # cannot be determined remain NaN.
    pars = np.column_stack((rest, ans['flux'], ans['disp'], ans['vel']))
    if (not np.all(np.isfinite(pars[:, 1:])) or
            not np.all(pars[:, 2] > 0)):
        raise RuntimeError('SciPy PM cluster has no evaluable line model: '
                           + ans['message'])
    errs = np.column_stack((np.full(len(rest), np.nan),
                            ans['e_flux'], ans['e_disp'], ans['e_vel']))
    return pars, errs


def score_pm_cluster_common_pixels(wl, gas_spec, eflux, rest_waves,
                                   fit_params, z, bad_pixel_mask=None,
                                   fit_padding=30.0):
    """Rank FIT3D/SciPy using the *saved* Gaussian-only PM spectral model.

    Both fits use the same pixels, original error spectrum and bad-pixel mask. No unconstrained
    nuisance background is fitted during scoring, because it is absent from the PM line table and
    from create_elines_model_pm(). Such a background could hide a huge pathological Gaussian and
    cause it to win despite catastrophically incorrect downstream reconstructed spectra.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spec : array-like
        Gas flux density on the observed wavelength grid.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    rest_waves : array-like
        Rest-frame line wavelengths in Å, one per line.
    fit_params : numpy.ndarray, shape (n_line, 4)
        Candidate PM parameters in the FIT3D layout (rest wavelength, flux, observed sigma in Å,
        velocity in km/s).
    z : float
        Dimensionless redshift.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    fit_padding : float
        Padding in Å around the fitted line wavelengths. Defaults to ``30.0``.

    Returns
    -------
    float
        Reduced chi-square of the Gaussian-only model on the common pixels within
        ``fit_padding`` Å of the line centres (degrees of freedom = pixels − n_line − 2); NaN
        when the parameters are not evaluable or there are no degrees of freedom.

    Raises
    ------
    ValueError
        Reported for ``PM quality arrays must be matching 1D spectra``, ``PM quality mask
        must match wavelength array``.
    """
    wave = np.asarray(wl, dtype=float)
    obs = np.asarray(gas_spec, dtype=float)
    errors = np.asarray(eflux, dtype=float)
    rest = np.asarray(rest_waves, dtype=float)
    pars = np.asarray(fit_params, dtype=float)
    if not (wave.ndim == obs.ndim == errors.ndim == 1
            and wave.shape == obs.shape == errors.shape):
        raise ValueError('PM quality arrays must be matching 1D spectra')
    if pars.ndim != 2 or pars.shape[0] < len(rest) or pars.shape[1] < 4:
        return np.nan
    pars = pars[:len(rest)]
    if not (np.all(np.isfinite(pars[:, [1, 2, 3]]))
            and np.all(pars[:, 2] > 0)):
        return np.nan
    bad = (np.zeros_like(wave, dtype=bool) if bad_pixel_mask is None
           else np.asarray(bad_pixel_mask, dtype=bool))
    if bad.shape != wave.shape:
        raise ValueError('PM quality mask must match wavelength array')
    centers_0 = rest * (1.0 + float(z))
    use = ((wave >= np.min(centers_0) - fit_padding)
           & (wave <= np.max(centers_0) + fit_padding)
           & ~bad & np.isfinite(wave) & np.isfinite(obs)
           & np.isfinite(errors) & (errors > 0))
    n = int(np.count_nonzero(use))
    # Both models have the same nominal free Gaussian parameters; the
    # background is no longer an extra fitted parameter in this statistic.
    dof = n - (len(rest) + 2)
    if dof <= 0:
        return np.nan
    x = wave[use]
    sigma = pars[:, 2]
    centers = rest * (1.0 + pars[:, 3] / 299792.458)
    profiles = np.exp(-0.5 * ((x[:, None] - centers[None, :])
                              / sigma[None, :])**2) / (
                                  np.sqrt(2.0 * np.pi) * sigma[None, :])
    model = profiles @ pars[:, 1]
    # Directly score what is written to the PM model, with no background
    # cancellation or flux-sign restrictions.
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        residual = (obs[use] - model) / errors[use]
        score = np.dot(residual, residual) / dof
    return float(score) if np.isfinite(score) else np.nan



def choose_fit3d_recovery(wl, gas_spec, eflux, rest_waves, z,
                          primary, recovery, bad_pixel_mask=None):
    """Select the better independently fitted FIT3D Gaussian-only PM model.

    Identical scoring pixels, native errors, and masks for both candidates. An exact tie, or no
    evaluable recovery score, retains the original fit. Neither the fitting constraints nor output
    column layout is modified.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spec : array-like
        Gas flux density on the observed wavelength grid.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    rest_waves : array-like
        Rest-frame line wavelengths in Å, one per line.
    z : float
        Dimensionless redshift.
    primary : tuple or None
        First FIT3D fit of the cluster as ``(params, errors)`` arrays in the FIT3D layout.
    recovery : tuple or None
        Independent second FIT3D fit of the same cluster, in the same layout.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.

    Returns
    -------
    selected : tuple
        The chosen ``(params, errors)``.
    first_score : float
        Common-pixel score of ``primary``.
    second_score : float
        Common-pixel score of ``recovery``.
    use_recovery : bool
        True when the recovery fit was chosen: its score is finite and either lower than the
        primary score or the primary is not evaluable.
    """
    def score(candidate):
        """Score a PM recovery candidate on common pixels.

        The score compares the saved Gaussian emission model using the same data selection.

        Parameters
        ----------
        candidate : tuple or None
            ``(params, errors)`` of one FIT3D fit, or None.

        Returns
        -------
        float
            ``score_pm_cluster_common_pixels`` of the candidate parameters; NaN for None.
        """
        if candidate is None:
            return np.nan
        return score_pm_cluster_common_pixels(
            wl, gas_spec, eflux, rest_waves, candidate[0], z,
            bad_pixel_mask=bad_pixel_mask, fit_padding=30.0,
        )

    first_score = score(primary)
    second_score = score(recovery)
    use_recovery = (np.isfinite(second_score) and
                    (not np.isfinite(first_score) or second_score < first_score))
    return (recovery if use_recovery else primary), first_score, second_score, use_recovery


def select_pm_strong_clusters(tab_el, tab_el_strong, max_cluster_span,
                              max_adjacent_distance):
    """Select PM/FIT3D anchors from the configured short emission-line list.

    Keep the IDs and exact wavelengths of the *long* list so that PM and NP output column names
    agree. Matching is wavelength-based, not a new S/N cut. No strong line is silently dropped; the
    short list must be a subset of the long one to the 0.05-A accuracy of the emission-line
    definitions.

    Parameters
    ----------
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    tab_el_strong : astropy.table.Table
        Short list of strong lines (YAML ``emission_lines_file_strong`` or the dynamic list from
        ``select_tab_el_strong``); every entry must match a long-list line within 0.05 Å.
    max_cluster_span : float
        Maximum interval in Å spanned by a line cluster.
    max_adjacent_distance : float
        Maximum separation in Å between adjacent lines in the same cluster.

    Returns
    -------
    clusters : list of astropy.table.Table
        Rows of the long list matched by the strong lines, grouped with
        ``cluster_emission_lines`` using ``max_cluster_span`` and ``max_adjacent_distance``.

    Raises
    ------
    ValueError
        Reported for ``PM strong emission-line list is empty``, ``'PM strong lines missing
        from long line list: ' + ', '.join((f'{w:.3f}' for w in unmatched))``.
    """
    if not len(tab_el_strong):
        raise ValueError('PM strong emission-line list is empty')
    all_waves = np.asarray(tab_el['wl'], dtype=float)
    strong_waves = np.asarray(tab_el_strong['wl'], dtype=float)
    selected = np.zeros(len(tab_el), dtype=bool)
    unmatched = []
    for wave in strong_waves:
        if not len(all_waves):
            unmatched.append(wave)
            continue
        j = int(np.argmin(np.abs(all_waves - wave)))
        if abs(all_waves[j] - wave) > 0.05:
            unmatched.append(wave)
        else:
            selected[j] = True
    if unmatched:
        raise ValueError('PM strong lines missing from long line list: '
                         + ', '.join(f'{w:.3f}' for w in unmatched))
    tab_pm_strong = tab_el[selected]
    clusters, _ = cluster_emission_lines(
        tab_pm_strong,
        max_cluster_span=max_cluster_span,
        max_adjacent_distance=max_adjacent_distance,
    )
    return clusters


def reconstruct_pm_from_strong(wl, gas_spec, eflux, lsf, bad_pixel_mask,
                               tab_el, el_clusters, tab_PM_strong,
                               stellar_model, fit_padding=30.0, *, flux_lower_nsigma=None):
    """Complete PM using fixed strong-line kinematics and linear weak-line fits.

    FIT3D fluxes/kinematics/errors for strong lines are retained unchanged. Each other line inherits
    velocity and *intrinsic velocity dispersion* from its nearest strong line in rest wavelength.
    The instrumental Gaussian sigma is removed at the anchor and recombined at the target wavelength
    using the actual fiber LSF; intrinsic dispersion is scaled with wavelength.

    Fit only the remaining integrated Gaussian fluxes, jointly for each blend, by weighted linear
    least squares on the FINAL gas spectrum. Subtract fixed strong-line templates before solving
    weak amplitudes, and use the original pixel errors and mask. Fluxes may be negative; no new
    S/N/positivity cuts. Formal flux errors are conditional on the inherited kinematics and fixed
    strong-line profiles; they do NOT include strong-line covariance.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spec : array-like
        Gas flux density on the observed wavelength grid.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    el_clusters : list of astropy.table.Table
        All clusters of the long line list; lines not fitted as strong lines inherit kinematics
        within them.
    tab_PM_strong : astropy.table.Table
        One-row PM table with the FIT3D measurements of the strong lines; it is copied and
        completed with the other lines.
    stellar_model : array-like
        Stellar model flux density aligned with the input spectrum.
    fit_padding : float
        Padding in Å around the fitted line wavelengths. Defaults to ``30.0``.
    flux_lower_nsigma : float or None
        When set, the linear weak-line fluxes are solved with lower bounds from
        ``flux_lower_bound.line_limits`` at this number of sigma, and limit flags are recorded
        (``strong_priority`` passes ``pek_flux_lower_nsigma``). ``None`` keeps unbounded signed
        fluxes. Defaults to ``None``.

    Returns
    -------
    result : astropy.table.Table
        One-row PM table with all lines of ``tab_el``.

    Raises
    ------
    ValueError
        Reported for ``PM reconstruction requires same-length spectral arrays``, ``PM
        reconstruction requires increasing wavelength``, ``f'Invalid fiber LSF at
        {center:.2f} A'``.
    """
    wl = np.asarray(wl, float)
    gas_spec = np.asarray(gas_spec, float)
    eflux = np.asarray(eflux, float)
    lsf = np.asarray(lsf, float)
    mask = np.asarray(bad_pixel_mask, bool)
    stellar_model = np.asarray(stellar_model, float)
    if any(arr.shape != wl.shape for arr in
           (gas_spec, eflux, lsf, mask, stellar_model)):
        raise ValueError('PM reconstruction requires same-length spectral arrays')
    if not np.all(np.diff(wl) > 0):
        raise ValueError('PM reconstruction requires increasing wavelength')

    result = tab_PM_strong.copy()
    if flux_lower_nsigma is not None:
        from lvmdap.flux_lower_bound import (
            bounded_coefficients, coefficient_covariance, flags_for_flux, line_limits,
        )
        pixel_step = np.median(np.diff(wl))
        for line in tab_el:
            key = f"{line['id']}_{float(line['wl']):.2f}"
            flag = f'fbound_{key}_pm'
            if flag not in result.colnames:
                result[flag] = np.full(len(result), -1, dtype=np.int8)
    strong_anchors = []
    for line in tab_el:
        key = f"{line['id']}_{float(line['wl']):.2f}"
        if f'flux_{key}_pm' not in tab_PM_strong.colnames:
            continue
        v = float(tab_PM_strong[f'vel_{key}_pm'][0])
        sigma_obs = float(tab_PM_strong[f'disp_{key}_pm'][0])
        if not (np.isfinite(v) and np.isfinite(sigma_obs) and sigma_obs > 0):
            continue
        rest = float(line['wl'])
        wave_obs = rest * (1.0 + v / __c__)
        sigma_inst = float(np.interp(wave_obs, wl, lsf))
        if not (np.isfinite(sigma_inst) and sigma_inst > 0):
            continue
        strong_anchors.append((rest, v, sigma_obs, sigma_inst,
                               float(tab_PM_strong[f'e_vel_{key}_pm'][0]),
                               float(tab_PM_strong[f'e_disp_{key}_pm'][0])))
    if not strong_anchors:
        # A fiber can have no evaluable strong PM fit at all. Preserve all its
        # undefined measurements and continue with NP/PEK/BEST; do not derive
        # weak-line kinematics from nonexistent anchors or abort the RSS run.
        for line in tab_el:
            key = f"{line['id']}_{float(line['wl']):.2f}"
            for field in ('flux', 'e_flux', 'vel', 'e_vel',
                          'disp', 'e_disp', 'EW', 'e_EW'):
                col = f'{field}_{key}_pm'
                if col not in result.colnames:
                    result[col] = np.nan
        return result
    anchors = np.asarray(strong_anchors, dtype=float)

    # Preserve the measured FIT3D strong columns; populate only missing lines.
    weak = {}
    for line in tab_el:
        rest = float(line['wl'])
        key = f"{line['id']}_{rest:.2f}"
        if f'flux_{key}_pm' in tab_PM_strong.colnames:
            continue
        anchor = anchors[np.argmin(np.abs(anchors[:, 0] - rest))]
        rest_a, vel, sigma_a, lsf_a, e_vel, e_sigma_a = anchor
        center = rest * (1.0 + vel / __c__)
        lsf_here = float(np.interp(center, wl, lsf))
        if not (np.isfinite(lsf_here) and lsf_here > 0):
            raise ValueError(f'Invalid fiber LSF at {center:.2f} A')
        intrinsic_sigma2_a = max(0.0, sigma_a**2 - lsf_a**2)
        wave_a = rest_a * (1.0 + vel / __c__)
        scale = center / wave_a
        sigma = float(np.sqrt(intrinsic_sigma2_a * scale**2 + lsf_here**2))
        # Linear propagation of the FIT3D width error with known LSF.
        e_sigma = (abs(scale**2 * sigma_a / sigma) * e_sigma_a
                   if np.isfinite(e_sigma_a) else np.nan)
        weak[key] = (center, sigma)
        for field, val in (('flux', np.nan), ('e_flux', np.nan),
                           ('vel', vel), ('e_vel', e_vel),
                           ('disp', sigma), ('e_disp', e_sigma),
                           ('EW', np.nan), ('e_EW', np.nan)):
            result[f'{field}_{key}_pm'] = val

    valid_pixel = (~mask & np.isfinite(wl) & np.isfinite(gas_spec)
                   & np.isfinite(eflux) & (eflux > 0))

    # Solve weak/blended lines together for each cluster. Strong-line fluxes
    # remain fixed and are removed from the data before fitting the weak ones.
    for cluster in el_clusters:
        if not len(cluster):
            continue
        cluster_keys = [f"{line['id']}_{float(line['wl']):.2f}" for line in cluster]
        pending = [key for key in cluster_keys if key in weak]
        if not pending:
            continue
        # Include measured strong-line centers (not just the redshift guess).
        centers = []
        for key in cluster_keys:
            if key in weak:
                centers.append(weak[key][0])
            else:
                rest = float(key.rsplit('_', 1)[1])
                vel = float(result[f'vel_{key}_pm'][0])
                if np.isfinite(vel):
                    centers.append(rest * (1.0 + vel / __c__))
        if not centers:
            continue
        lo = np.searchsorted(wl, min(centers) - fit_padding, side='left')
        hi = np.searchsorted(wl, max(centers) + fit_padding, side='right')
        indices = np.flatnonzero(valid_pixel[lo:hi]) + lo
        if len(indices) < len(pending):
            continue  # Undefined amplitude, do not replace with NP flux.
        x = wl[indices]
        residual = gas_spec[indices].copy()
        for key in cluster_keys:
            if key in weak:
                continue
            f = float(result[f'flux_{key}_pm'][0])
            vel = float(result[f'vel_{key}_pm'][0])
            sigma = float(result[f'disp_{key}_pm'][0])
            if not (np.isfinite(f) and np.isfinite(vel)
                    and np.isfinite(sigma) and sigma > 0):
                continue
            rest = float(key.rsplit('_', 1)[1])
            center = rest * (1 + vel / __c__)
            template = np.exp(-0.5 * ((x - center) / sigma)**2) / (np.sqrt(2*np.pi) * sigma)
            residual -= f * template
        profiles = np.column_stack([
            np.exp(-0.5 * ((x - weak[key][0]) / weak[key][1])**2)
            / (np.sqrt(2*np.pi) * weak[key][1])
            for key in pending
        ])
        a = profiles / eflux[indices, None]
        b = residual / eflux[indices]
        # Compact SVD: non-iterative; detect under-constrained blends.
        try:
            u, sval, vt = np.linalg.svd(a, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if (len(sval) != len(pending) or not len(sval)
                or sval[-1] <= np.finfo(float).eps * max(a.shape) * sval[0]):
            continue
        fluxes = vt.T @ ((u.T @ b) / sval)
        errors = np.sqrt(np.sum((vt.T / sval[None, :])**2, axis=1))
        if flux_lower_nsigma is not None:
            centers, widths = np.asarray([weak[key] for key in pending]).T
            lower, upper_flag = line_limits(x, residual, eflux[indices], centers, widths,
                                             pixel_step, flux_lower_nsigma)
            try:
                fluxes, active = bounded_coefficients(a, b, lower)
                conditional = coefficient_covariance(a[:, ~active])
            except (FloatingPointError, np.linalg.LinAlgError):
                continue
            errors[~active] = (np.nan if conditional is None
                               else np.sqrt(np.diag(conditional)))
            flags = flags_for_flux(fluxes, lower, upper_flag, active)
            for key, flag in zip(pending, flags):
                result[f'fbound_{key}_pm'][0] = flag
        for key, f, e_f in zip(pending, fluxes, errors):
            result[f'flux_{key}_pm'][0] = float(f)
            result[f'e_flux_{key}_pm'][0] = float(e_f)

    # Recompute PM equivalent widths for the reconstructed lines only; retain
    # FIT3D EWs for the strong lines, and leave NP measurements untouched.
    for key, (center, sigma) in weak.items():
        f = float(result[f'flux_{key}_pm'][0])
        e_f = float(result[f'e_flux_{key}_pm'][0])
        continuum = stellar_model[(wl > center - 20) & (wl < center + 20)]
        continuum = continuum[np.isfinite(continuum)]
        if not len(continuum):
            continue
        cont = float(np.median(continuum))
        if not np.isfinite(cont) or abs(cont) < 1e-20:
            continue
        e_cont = float(np.std(continuum))
        result[f'EW_{key}_pm'][0] = -f / cont
        result[f'e_EW_{key}_pm'][0] = np.sqrt(
            (e_f / cont)**2 + (e_cont * f / cont**2)**2)
    return result


def fit_rss_pm_clusters(wl, gas_spec, eflux, lsf, stellar_model, pm_clusters,
                        tab_PM, z, args, *, i_fib, gas_fit_halfwidth=None,
                        gas_velocity_fixed=False, z_gas_input=None,
                        bad_pixel_mask=None, fit3d_bootstrap_strong=None,
                        empirical_errors=True, plot=False, verbose=False):
    """Fit the same strong PM clusters for primary and residual spectra.

    Called by ``fit_individual_rss_spectrum_or_adopt_result`` for the integrated spectrum and every
    fiber, and by ``strong_priority`` and ``two_component``. For each cluster it fits one shared
    velocity and dispersion with FIT3D, SciPy or both (``pm_fit_engine``), keeps the better fit on
    common pixels, and writes flux, velocity, dispersion and errors of every member into ``tab_PM``
    in place. Clusters without usable data get NaN.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    gas_spec : array-like
        Gas flux density on the observed wavelength grid.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    stellar_model : array-like
        Stellar model flux density aligned with the input spectrum.
    pm_clusters : list of astropy.table.Table
        Clusters to fit (the strong-line clusters when configured, otherwise all clusters).
    tab_PM : astropy.table.Table
        PM emission-line measurements for the input fiber rows.
    z : float
        Dimensionless redshift.
    args : argparse.Namespace
        DAP configuration and run-time settings used by the routine.
    i_fib : int
        Row of the spectrum in the RSS, used in progress messages.
    gas_fit_halfwidth : float or None
        Half-width in km/s of the velocity search around ``z``; ``None`` uses
        ``velocity_tolerance``. Defaults to ``None``.
    gas_velocity_fixed : bool
        If True and ``z_gas_input`` is given, the velocity is held at ``z`` and only fluxes and
        dispersions are fitted. Defaults to ``False``.
    z_gas_input : float or None
        Externally supplied gas redshift (e.g. from the gas-velocity map); required for
        ``gas_velocity_fixed`` to take effect. Defaults to ``None``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    fit3d_bootstrap_strong : astropy.table.Table or None
        One-row table that, in the integrated 'both' engine run, receives the FIT3D-only flux,
        dispersion, velocity and errors of each strong line (used later to choose the RSS strong
        lines; not written to the products). Modified in place. Defaults to ``None``.
    empirical_errors : bool
        If True, flux, velocity and sigma errors are replaced by the joint per-pixel-noise
        errors of ``pm_cluster_weighted_errors`` (with a local constant background) when these
        are finite; otherwise the fitter's own errors are kept. Defaults to ``True``.
    plot : bool
        If True, FIT3D draws its diagnostic plots. Defaults to ``False``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.

    Notes
    -----
    May modify ``fit3d_bootstrap_strong``, ``tab_PM`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """
    for i_cl, cluster in enumerate(pm_clusters):
        if len(cluster) == 0:
            continue

        rest_waves = np.asarray(cluster['wl'], dtype=float)
        # Do not reuse a mean LSF from the integrated spectrum.
        local_lsf = np.interp(rest_waves * (1.0 + z), wl, lsf)
        good_lsf = local_lsf[np.isfinite(local_lsf) & (local_lsf > 0)]
        data_issue = emission_line_data_issue(
            wl, gas_spec, eflux, rest_waves, z,
            fit_padding=30, error_scale=1)
        if data_issue is not None or not len(good_lsf):
            if verbose:
                print(f'# Fiber {i_fib}, PM cluster {i_cl}: '
                      f'{data_issue or "no positive finite fiber LSF"}; '
                      'retaining undefined PM measurements')
            for line in cluster:
                line_name = f"{line['id']}_{float(line['wl']):.2f}"
                for field in ('flux', 'e_flux', 'vel', 'e_vel',
                              'disp', 'e_disp', 'EW', 'e_EW'):
                    tab_PM[f'{field}_{line_name}_pm'] = np.nan
                    if fit3d_bootstrap_strong is not None:
                        fit3d_bootstrap_strong[f'{field}_{line_name}_pm'] = np.nan
            continue

        sigma_guess = float(np.mean(good_lsf))
        sigma_scatter = float(np.std(good_lsf))
        sigma_min = max(1e-3, 0.8 * sigma_guess - sigma_scatter)
        # Upper gas width: max(sigma[3] with the LSF, sigma-gas) at the cluster lines.
        sigma_max = max(sigma_min * 1.01, float(np.nanmax(gas_sigma_max_observed(
            rest_waves * (1.0 + z), local_lsf, float(args.sigma[3]),
            float(getattr(args, 'sigma_gas', np.nan))))))

        if verbose:
            print(f'# Fiber {i_fib}, cluster {i_cl}: '
                  f'{len(cluster)} lines; sigma={sigma_guess:.3f} A')

        engine = str(getattr(args, 'pm_fit_engine', 'fit3d')).lower()
        # The recovery is opt-in, and does not affect the SciPy-only path.
        recovery_enabled = (engine in ('fit3d', 'both') and
                            str_to_bool(getattr(args, 'pm_fit3d_recovery', False)))
        candidates = {}
        failures = {}
        if engine in ('fit3d', 'both'):
            try:
                fit_result = fit_emission_line_system(
                    bad_pixel_mask=bad_pixel_mask,
                    wl=wl,
                    flux=gas_spec,
                    eflux=eflux,
                    line_wavelengths=rest_waves,
                    redshift=z,
                    fit_padding=30,
                    velocity_range=(gas_fit_halfwidth if gas_fit_halfwidth is not None
                                    else float(getattr(args, 'velocity_tolerance', 30.0))),
                    fixed_velocity=bool(gas_velocity_fixed and z_gas_input is not None),
                    sigma_guess=sigma_guess,
                    sigma_bounds=(sigma_min, sigma_max),
                    error_scale=1,
                    n_mc=30,
                    n_loops=5,
                    tie_kinematics=True,
                    add_background=True,
                    plot=int(bool(plot)),
                    bg_order=1,
                    verbose=verbose,
                )
                EL = fit_result['fit']
                _close_fit_diagnostic_figure(fit_result)
                candidates['fit3d'] = (
                    np.asarray(EL.final_fit_params_mean, dtype=float),
                    np.asarray(EL.final_fit_params_std, dtype=float))
            except InsufficientEmissionLineDataError as exc:
                failures['fit3d'] = str(exc)
            except Exception as exc:
                if engine == 'fit3d' and not recovery_enabled:
                    raise
                failures['fit3d'] = str(exc)

            if recovery_enabled:
                # Rerun the original FIT3D RND+LM exploration on exactly
                # the same wavelength interval, errors, mask, and bounds.
                # When possible seed the restart with the first fitted
                # velocity and *observed* width. These are guesses only;
                # the first result is retained unless the second model
                # gives a strictly smaller common-pixel chi-square.
                first = candidates.get('fit3d')
                restart_v = None
                restart_sigma = sigma_guess
                if first is not None and len(first[0]):
                    pars = np.asarray(first[0], dtype=float)
                    if pars.ndim == 2 and pars.shape[1] >= 4:
                        if np.isfinite(pars[0, 3]):
                            restart_v = float(pars[0, 3])
                        if np.isfinite(pars[0, 2]) and pars[0, 2] > 0:
                            restart_sigma = float(np.clip(
                                pars[0, 2], sigma_min, sigma_max))
                try:
                    second_fit = fit_emission_line_system(
                        bad_pixel_mask=bad_pixel_mask,
                        wl=wl,
                        flux=gas_spec,
                        eflux=eflux,
                        line_wavelengths=rest_waves,
                        redshift=z,
                        initial_velocity=restart_v,
                        fit_padding=30,
                        velocity_range=(gas_fit_halfwidth if gas_fit_halfwidth is not None
                                    else float(getattr(args, 'velocity_tolerance', 30.0))),
                        fixed_velocity=bool(gas_velocity_fixed and z_gas_input is not None),
                        sigma_guess=restart_sigma,
                        sigma_bounds=(sigma_min, sigma_max),
                        error_scale=1,
                        n_mc=30,
                        n_loops=5,
                        tie_kinematics=True,
                        add_background=True,
                        plot=int(bool(plot)),
                        bg_order=1,
                        verbose=verbose,
                    )
                    second_el = second_fit['fit']
                    _close_fit_diagnostic_figure(second_fit)
                    second = (
                        np.asarray(second_el.final_fit_params_mean, dtype=float),
                        np.asarray(second_el.final_fit_params_std, dtype=float),
                    )
                except Exception as exc:
                    second = None
                    failures['fit3d_recovery'] = str(exc)
                selected, score_first, score_second, selected_second = choose_fit3d_recovery(
                    wl, gas_spec, eflux, rest_waves, z,
                    first, second, bad_pixel_mask=bad_pixel_mask)
                if selected is not None:
                    candidates['fit3d'] = selected
                if verbose:
                    print(f'# Fiber {i_fib}, PM cluster {i_cl}: '
                          f'FIT3D initial chi2={score_first:.4g}; '
                          f'recovery chi2={score_second:.4g}; '
                          f'using {"recovery" if selected_second else "initial"}')
        if engine in ('scipy', 'both'):
            try:
                candidates['scipy'] = fit_pm_cluster_scipy(
                    wl, gas_spec, eflux, lsf, cluster, z, args,
                    bad_pixel_mask=bad_pixel_mask,
                    sigma_bounds=(sigma_min, sigma_max),
                    fixed_velocity=bool(gas_velocity_fixed and z_gas_input is not None),
                    velocity_halfwidth=gas_fit_halfwidth,
                    fit3d_initial_params=(
                        candidates['fit3d'][0]
                        if engine == 'both' and 'fit3d' in candidates
                        else None))
            except Exception as exc:
                if engine == 'scipy':
                    raise
                failures['scipy'] = str(exc)

        if engine == 'both' or (recovery_enabled and not candidates) or not candidates:
            scores = {name: score_pm_cluster_common_pixels(
                wl, gas_spec, eflux, rest_waves, params, z,
                bad_pixel_mask=bad_pixel_mask, fit_padding=30.0)
                for name, (params, _) in candidates.items()}
            valid_scores = {name: score for name, score in scores.items()
                            if np.isfinite(score)}
            if not valid_scores:
                # No model can be compared on the original pixels. Do not
                # abort the RSS or invent an NP/PM solution for this cluster.
                # Explicit NaNs also prevent the weak-line reconstruction
                # from silently reclassifying failed strong lines as weak.
                if verbose:
                    print(f'# Fiber {i_fib}, PM cluster {i_cl}: '
                          f'no evaluable PM model; '
                          f'scores={scores}, failures={failures}; '
                          'retaining undefined PM measurements')
                for line in cluster:
                    line_name = f"{line['id']}_{float(line['wl']):.2f}"
                    for field in ('flux', 'e_flux', 'vel', 'e_vel',
                                  'disp', 'e_disp', 'EW', 'e_EW'):
                        tab_PM[f'{field}_{line_name}_pm'] = np.nan
                continue
            # Deterministic tie: retain the FIT3D result.
            winner = min(valid_scores,
                         key=lambda name: (valid_scores[name],
                                           0 if name == 'fit3d' else 1))
            if verbose:
                print(f'# Fiber {i_fib}, PM cluster {i_cl}: '
                      f'FIT3D={scores.get("fit3d", np.nan):.3f}, '
                      f'SciPy={scores.get("scipy", np.nan):.3f}; '
                      f'selected {winner}')
        else:
            winner = engine
        fit_params, fit_errors = candidates[winner]
        use_scipy_pm = winner == 'scipy'

        if fit3d_bootstrap_strong is not None:
            # The reference uses exactly the FIT3D measurements, including
            # the same empirical-error calculation as FIT3D-only PM.
            # Compute this for the integrated spectrum only; FIT3D/SciPy
            # are still compared independently for the final PM table.
            ref_candidate = candidates.get('fit3d')
            if ref_candidate is not None:
                fit3d_pars, fit3d_errs = ref_candidate
                fit3d_flux_err = np.full(len(cluster), np.nan)
                fit3d_vel_err = np.nan
                fit3d_disp_err = np.nan
                if empirical_errors:
                    fit3d_flux_err, fit3d_vel_err, fit3d_disp_err = pm_cluster_weighted_errors(
                        wl=wl, eflux=eflux, rest_waves=rest_waves,
                        fluxes=np.asarray(fit3d_pars, float)[:len(cluster), 1],
                        vel=float(fit3d_pars[0, 3]),
                        sigma=float(fit3d_pars[0, 2]),
                        bad_pixel_mask=bad_pixel_mask,
                        fit_padding=30.0, fit_background=True,
                    )
            for i_line, line in enumerate(cluster):
                line_name = f"{line['id']}_{float(line['wl']):.2f}"
                for ip, field in ((1, 'flux'), (2, 'disp'), (3, 'vel')):
                    value = (float(ref_candidate[0][i_line, ip])
                             if ref_candidate is not None else np.nan)
                    fit3d_bootstrap_strong[f'{field}_{line_name}_pm'] = value
                    evalue = (float(ref_candidate[1][i_line, ip])
                              if ref_candidate is not None else np.nan)
                    if empirical_errors and ref_candidate is not None:
                        override = ({1: fit3d_flux_err[i_line],
                                     2: fit3d_disp_err,
                                     3: fit3d_vel_err})[ip]
                        if np.isfinite(override):
                            evalue = float(override)
                    fit3d_bootstrap_strong[f'e_{field}_{line_name}_pm'] = evalue

        # Joint heteroscedastic covariance for this whole emission-line
        # cluster. Uses the SAME per-wavelength eflux as the NP MC.
        # Includes tied velocity/dispersion and the fitted constant background.
        if empirical_errors and not use_scipy_pm:
            fit_pars = np.asarray(fit_params, dtype=float)
            fit_pars = fit_pars[:len(cluster), :]
            pm_flux_errors, pm_vel_error, pm_disp_error = pm_cluster_weighted_errors(
                wl=wl,
                eflux=eflux,
                rest_waves=rest_waves,
                fluxes=fit_pars[:, 1],
                vel=float(fit_pars[0, 3]),
                sigma=float(fit_pars[0, 2]),
                bad_pixel_mask=bad_pixel_mask,
                fit_padding=30.0,
                fit_background=True,
            )

        for i_line, line in enumerate(cluster):
            pars = np.asarray(fit_params[i_line], dtype=float)
            errs = np.asarray(fit_errors[i_line], dtype=float)
            line_name = f"{line['id']}_{float(line['wl']):.2f}"

            tab_PM[f'flux_{line_name}_pm'] = float(pars[1])
            tab_PM[f'e_flux_{line_name}_pm'] = float(errs[1])
            tab_PM[f'vel_{line_name}_pm'] = float(pars[3])
            tab_PM[f'e_vel_{line_name}_pm'] = float(errs[3])
            tab_PM[f'disp_{line_name}_pm'] = float(pars[2])
            tab_PM[f'e_disp_{line_name}_pm'] = float(errs[2])

            if empirical_errors and not use_scipy_pm:
                # The covariance may be undefined for a degenerate blend.
                # In that case retain the original pyFIT3D MC errors.
                if np.isfinite(pm_flux_errors[i_line]):
                    tab_PM[f'e_flux_{line_name}_pm'] = pm_flux_errors[i_line]
                if np.isfinite(pm_vel_error):
                    tab_PM[f'e_vel_{line_name}_pm'] = pm_vel_error
                if np.isfinite(pm_disp_error):
                    # e_disp remains in Angstrom, like 'disp' itself.
                    tab_PM[f'e_disp_{line_name}_pm'] = pm_disp_error

            center = float(line['wl']) * (1 + z)
            window = (wl > center - 20) & (wl < center + 20)
            cont = stellar_model[window]
            cont = cont[np.isfinite(cont)]
            if len(cont) == 0:
                cont_flux = np.nan
                e_cont_flux = np.nan
            else:
                cont_flux = float(np.median(cont))
                e_cont_flux = float(np.std(cont))

            if not np.isfinite(cont_flux) or abs(cont_flux) < 1e-20:
                ew, e_ew = np.nan, np.nan
            else:
                F = float(pars[1])
                e_F = float(tab_PM[f'e_flux_{line_name}_pm'][0])
                ew = -F / cont_flux
                e_ew = np.sqrt(
                    (e_F / cont_flux) ** 2 +
                    (e_cont_flux * F / cont_flux ** 2) ** 2
                )

            tab_PM[f'EW_{line_name}_pm'] = ew
            tab_PM[f'e_EW_{line_name}_pm'] = e_ew
        # Each PM line is judged on its own (non-finite, e_flux > |flux|, or at the width
        # maximum with more flux than its aperture): an invalid line is left undefined, is not subtracted,
        # and BEST uses NP for it. The other lines of the cluster are kept.
        cluster_names = [f"{line['id']}_{float(line['wl']):.2f}" for line in cluster]
        pm_value = lambda field: np.array([float(tab_PM[f'{field}_{name}_pm'][0])
                                           for name in cluster_names])
        reasons = invalid_line_fit(
            wl, gas_spec, eflux,
            np.zeros(len(wl), bool) if bad_pixel_mask is None else bad_pixel_mask,
            rest_waves * (1.0 + pm_value('vel') / __c__), pm_value('disp'),
            pm_value('flux'), pm_value('e_flux'), sigma_max,
            n_width=float(getattr(args, 'line_group_window_n_sigma', 3.0)),
            n_sigma=float(getattr(args, 'best_degenerate_n_sigma', 2.0)),
            background=(None if use_scipy_pm else
                        _pm_fit3d_background(wl, fit_params, len(cluster))))
        for name, reason in zip(cluster_names, reasons):
            if not reason:
                continue
            print(f'# Fiber {i_fib}, PM line {name}: '
                  f'invalid fit ({reason}); PM left undefined, BEST uses NP')
            for field in ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW'):
                tab_PM[f'{field}_{name}_pm'] = np.nan
                if fit3d_bootstrap_strong is not None:
                    fit3d_bootstrap_strong[f'{field}_{name}_pm'] = np.nan


def _stellar_search_parameters(centre, step, low, high):
    """Return a finite, ordered FIT3D search with its input inside the bounds."""
    if not np.all(np.isfinite((centre, step, low, high))) or low > high or step < 0:
        raise ValueError('invalid stellar search range')
    return min(max(centre, low), high), step if low < high else 0., low, high


def stellar_velocity_tolerance(args):
    """Half width (km/s) of the stellar velocity window: YAML ``stellar_velocity_tolerance``.

    When it is missing or null, it is ``velocity_tolerance``. The Local Volume refit sets 500 km/s.
    It is not used in the fits of the gas.
    """
    value = getattr(args, 'stellar_velocity_tolerance', None)
    return float(getattr(args, 'velocity_tolerance', 100.0) if value is None else value)


def _stellar_sigma_settings(args):
    """Return the sigma* search (start, step, min, max) in km/s.

    YAML ``stellar_sigma`` sets it for the stars only; unset or null keeps ``sigma``, whose
    maximum also sets the upper width of the gas lines.
    """
    values = getattr(args, 'stellar_sigma', None)
    if values is None:
        return args.sigma
    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError('stellar_sigma needs four numbers: start, step, min, max') from exc
    if (len(values) != 4 or not np.isfinite(values).all() or values[1] < 0
            or not 0 <= values[2] <= values[0] <= values[3]):
        raise ValueError('stellar_sigma needs start, step, min, max with 0 <= min <= start <= max')
    return values


def _stellar_sigma_fallback(settings):
    values = np.full(4, np.nan)
    try:
        for index, value in enumerate(settings[:4]):
            try:
                values[index] = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
    except (TypeError, ValueError, OverflowError):
        pass
    centre, step, low, high = values
    if not (np.isfinite(low) and np.isfinite(high) and 0 <= low <= high):
        fixed = centre if np.isfinite(centre) and centre >= 0 else 0.
        return fixed, 0., fixed, fixed
    centre = centre if np.isfinite(centre) else low
    step = step if np.isfinite(step) and step > 0 else 0.
    return _stellar_search_parameters(centre, step, low, high)


def _plot_stellar_ccf(ccf, fit3d_z, args, i_fib, *, kind, show):
    """Plot the stellar CCF and its sigma calibration: on screen, or saved as a PNG."""
    curve = ccf.get('_curve') if isinstance(ccf, dict) else None
    if not isinstance(curve, dict) or 'ccf' not in curve:
        return
    from matplotlib.figure import Figure
    if show:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(11, 4.5))
    else:
        fig = Figure(figsize=(11, 4.5))
    ax, ax_cal = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=(1.6, 1)))
    ax.axvspan(*curve['search_kms'], color='0.92', label='search range')
    ax.plot(curve['velocity'], curve['ccf'], color='tab:cyan', lw=1.5, label='CCF')
    ax.axhline(0.2, color='0.6', lw=0.8, ls=':', label='peak threshold 0.2')
    ax.axvline(__c__ * curve['z_centre'], color='0.5', ls=':', label='CCF centre (Ca H+K)')
    if np.isfinite(curve.get('centre', np.nan)):
        ax.axvline(curve['centre'], color='k', ls=':', label='moment v')
    if np.isfinite(ccf.get('ccf_vel', np.nan)):
        ax.axvline(ccf['ccf_vel'], color='tab:red', ls='--', label='CCF v')
    if np.isfinite(fit3d_z):
        ax.axvline(__c__ * fit3d_z, color='tab:green', ls='-.', label='FIT3D v')
    ax.set_xlabel('velocity [km/s]')
    ax.set_ylabel('normalized CCF')
    valid = np.isfinite(ccf.get('ccf_vel', np.nan))
    status = (f"v={ccf['ccf_vel']:.1f}+-{ccf['e_ccf_vel']:.1f}, "
              f"sigma={ccf['ccf_disp']:.1f}+-{ccf['e_ccf_disp']:.1f} km/s"
              if valid else 'not valid: previous method')
    ax.set_title(f"{args.label} {kind} stellar CCF (peak {ccf['ccf_peak']:.2f}): {status}", fontsize=9)
    ax.legend(fontsize=7)
    if curve.get('calibration_sigma'):
        ax_cal.plot(curve['calibration_sigma'], curve['calibration_width'], 'o-', color='tab:blue',
                    label='mock calibration')
    if np.isfinite(curve.get('width', np.nan)):
        ax_cal.axhline(curve['width'], color='k', ls=':', label='measured moment width')
    ax_cal.set_xlabel('intrinsic sigma* [km/s]')
    ax_cal.set_ylabel('moment width [km/s]')
    ax_cal.legend(fontsize=7)
    fig.tight_layout()
    if show:
        import matplotlib.pyplot as plt
        plt.show()
        plt.close(fig)
    else:
        fig.savefig(os.path.join(args.output_path, f'ccf_{kind}.{args.label}.png'), dpi=100)


def fit_individual_rss_spectrum_or_adopt_result(
    wl,
    flux,
    eflux,
    lsf,
    tab_PT,
    i_fib,
    tab_el,
    el_clusters,
    hdr_flux,
    args_copy,
    eline_spec=None,
    z_guess=None,
    z_gas_input=None,
    gas_velocity_fixed=False,
    dap_fwhm=1.0,
    plot=False,
    SPS_master=None,
    list_abs_lines=[3968.469, 3933.663],
    adopt_st_z = True,
    SN_cut_st_z = 10,
    tab_rsp_adopt=None,
    tab_coeffs_adopt=None,
    fit_PM = True,
    fit_NP = True,
    empirical_errors = True,  # True -> per-pixel-noise joint Fisher errors
    pm_strong_clusters = None,  # Optional short-list FIT3D, complete PM by linear amplitudes
    verbose = False,
    bad_pixel_mask=None,
    gas_fit_halfwidth=None,
    continuum_lines=None,
    gas_velocity_search_lines=None,
    continuum_mask=None,
    stellar_redshift_only=False,
    fixed_stellar_redshift=False,
    spectrum_label=None,
    np_direct_names=False,
    np_monte_carlo=True,
    stellar_kinematics=None,
    ccf_template_out=None,
    max_stellar_sigma=None,
    stellar_template_av=None,
):
    """Fit one RSS spectrum and return its DAP products.

    Main fitting routine of the DAP, called by ``dap.py`` for the integrated spectrum (first only
    for its stellar redshift, then fully) and for every RSS fiber. It masks emission lines and fits
    the stellar population with FIT3D (or, with ``tab_rsp_adopt``/``tab_coeffs_adopt``, adopts an
    earlier stellar fit and only renormalizes it), corrects the residual continuum, finds or takes
    the gas redshift, measures the lines with PM (``fit_rss_pm_clusters`` and the weak-line
    reconstruction) and NP, and builds the MODEL planes.

    Parameters
    ----------
    wl, flux, eflux, lsf : (n_wave,) arrays
        Observed wavelength, flux, 1-sigma error and fiber-specific
        instrumental Gaussian sigma, respectively (wavelengths in Angstrom).
    tab_PT : astropy.table.Table
        Pointing table, ordered like the *masked* input RSS.
        Column 'id' preserves the original fiber identity.
    i_fib : int
        Zero-based row index within the masked RSS / tab_PT.
    tab_el : astropy.table.Table
        Emission-line reference table for process_elines_spec and EW fits.
    el_clusters : sequence of astropy tables
        Emission-line clusters, each with 'wl' and 'id' columns.
        Sigma guesses are measured from this fiber's lsf, not cluster means.
    hdr_flux : astropy.io.fits.Header
        Header describing the input wavelength sampling.
    eline_spec : (n_wave,) array, optional
        Already-decomposed emission-line component. If None, decompose
        this individual spectrum using decompose_spectrum().
        Defaults to ``None``.
    z_guess : float, optional
        Adopted redshift for line matching/fitting. Defaults to args.redshift[0].
        This function does NOT estimate redshift.
    dap_fwhm : float
        FWHM parameter forwarded to create_elines_model_pm().
        Defaults to ``1.0``.
    plot : bool
        Plot a diagnostic graph using matplotlib, if requested.
        Defaults to ``False``.

    args_copy : argparse.Namespace
        Fit settings for the current spectrum.
    z_gas_input : float or None
        Gas redshift from the gas-velocity map; when given it is used instead of estimating the
        gas redshift from this spectrum, and its line positions are also masked before the
        stellar fit. Defaults to ``None``.
    gas_velocity_fixed : bool
        If True and ``z_gas_input`` is given, the PM and NP velocities are held at that
        redshift. Defaults to ``False``.
    SPS_master : StellarSynthesis or None
        Synthesis object of the integrated fit. Its configuration and templates are reused for
        the fiber fits; with ``tab_rsp_adopt`` it supplies the template set for the adopted fit.
        Defaults to ``None``.
    list_abs_lines : list of float
        Rest wavelengths in Å of the absorption lines (default Ca II H and K) fitted to estimate
        the stellar velocity; the median S/N within ±20 Å of them decides whether that velocity
        is adopted. Defaults to ``[3968.469, 3933.663]``.
    adopt_st_z : bool
        If True, the absorption-line (``list_abs_lines``) redshift is adopted for the stellar
        fit when its S/N exceeds ``SN_cut_st_z``. Defaults to ``True``.
    SN_cut_st_z : float
        Minimum S/N around ``list_abs_lines`` for adopting the absorption-line redshift (with
        ``adopt_st_z``). Defaults to ``10``.
    tab_rsp_adopt : astropy.table.Table or None
        RSP table of an earlier per-fiber fit; with ``tab_coeffs_adopt`` the stellar redshift,
        dispersion, Av and template weights of row ``i_fib`` are adopted instead of refitting,
        and its flux columns are updated in place. Defaults to ``None``.
    tab_coeffs_adopt : astropy.table.Table or None
        COEFFS table of the same earlier fit (``n_rsp`` rows per fiber). Defaults to ``None``.
    fit_PM : bool
        If True, measure the lines with the parametric (PM) method. Defaults to ``True``.
    fit_NP : bool
        If True, measure the lines with the non-parametric (NP) method and include its gas model
        in the MODEL planes. Defaults to ``True``.
    empirical_errors : bool
        Passed to ``fit_rss_pm_clusters``: use joint per-pixel-noise PM errors. Defaults to
        ``True``.
    pm_strong_clusters : list of astropy.table.Table or None
        Strong-line clusters sent to FIT3D; the other lines are completed by linear amplitudes.
        ``None`` fits all ``el_clusters``. Defaults to ``None``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    gas_fit_halfwidth : float or None
        Half-width in km/s of the PM velocity search; ``None`` uses ``velocity_tolerance``.
        Defaults to ``None``.
    continuum_lines : astropy.table.Table or None
        Lines masked before the stellar fit; ``None`` uses ``tab_el``. Defaults to ``None``.
    gas_velocity_search_lines : astropy.table.Table or None
        Catalogue passed as ``reference_catalog`` to ``estimate_gas_redshift`` when the gas
        redshift is estimated here. Defaults to ``None``.
    continuum_mask : array-like of bool or None
        Exclusions for continuum fitting, aligned with the observed wavelength grid.
        Defaults to ``None``.
    stellar_redshift_only : bool
        If True, stop after the stellar fit and return only its best redshift (float); plotting
        is disabled. ``dap.py`` uses this first on the integrated spectrum. Defaults to
        ``False``.
    fixed_stellar_redshift : bool
        If True, the absorption-line velocity fit is skipped and the stellar redshift is held at
        ``z_guess`` (``dap.py`` sets this for the full integrated fit, after the
        stellar-redshift-only pass). Defaults to ``False``.
    spectrum_label : str or None
        Title of the diagnostic plot; ``None`` gives ``'RSS fiber <i_fib>, PT id=<id>'``.
        Defaults to ``None``.
    np_direct_names : bool
        If True, the NP measurement returns its column names directly instead of a FITS header
        with NAME/WAVE/UNIT cards. Not set by any caller in lvmdap. Defaults to ``False``.
    np_monte_carlo : bool or array-like of bool
        Whether NP errors come from Monte Carlo realizations (True) or analytic propagation
        (False), for all lines or per line. Not set by any caller in lvmdap. Defaults to
        ``True``.
    stellar_kinematics : tuple or None
        Undusted rest-frame integrated template and integrated gas redshift. When given, a CCF
        within +-3.5 ``velocity_tolerance`` precedes the stellar fit (bins, cube spaxels and the full
        integrated fit). A valid CCF sets a narrow FIT3D search; otherwise the previous method
        is used unchanged. The template is None when no integrated mixture is available.
    ccf_template_out : dict or None
        Redshift-only fit only: receives ``'template'``, the undusted rest-frame mixture of the
        positive fitted coefficients, for the CCF of the full integrated fit, plus ``'sigma'``
        and ``'redshift'``, the stellar dispersion and redshift of that fit.
    max_stellar_sigma : float or None
        LV analysis only (owner 2026-12-19): upper limit of the stellar dispersion search in
        km/s (1.2 x sigma* of the brightest continuum spectrum). None leaves ``args.sigma``.

    Returns
    -------
    tab_rsp : astropy.table.Table
        One-row RSP table.
    tab_coeffs : astropy.table.Table
        Template coefficients.
    tab_elines : astropy.table.Table
        FIT3D emission-line components.
    tab_PM : astropy.table.Table
        PM line measurements.
    tab_fe : astropy.table.Table
        NP line measurements.
    hdu_sps : astropy.io.fits.HDUList
        MODEL planes of the spectrum.
    SPS : StellarSynthesis
        Fitted synthesis object. With ``stellar_redshift_only`` only the best stellar redshift
        (float) is returned.

    Raises
    ------
    ValueError
        Reported for ``bad_pixel_mask must have the same shape as wl``, ``pm_fit_engine
        must be fit3d, scipy or both``, ``wl, flux, eflux, and lsf must be 1D arrays of
        equal length``, ``eline_spec and wl must have equal shapes``, ``Supplied gas
        redshift is not finite``, ``f'Expected one flux/EW row, got {len(tab_fe)}'``.
    IndexError
        Reported for ``f'i_fib={i_fib} is outside tab_PT (n={len(tab_PT)})'``.
    KeyError
        Reported for ``tab_PT must contain an 'id' column``.

    Notes
    -----
    - id_fib is the integer RSS row, while id retains tab_PT['id'][i_fib]
      without coercing IDs such as '6112.3' to integers.
    - Assumes process_elines_spec accepts velocity_tolerance and returns
      'stellar_spectrum' and 'emission_model', as in the current DAP version.
    - Does not refit redshift. The redshift can be supplied per fiber.
    """
    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    lsf = np.asarray(lsf, dtype=float)

    # Integrated-spectrum calls do not provide a per-fiber DRP mask.
    # A missing mask therefore means that no extra pixels are excluded.
    if bad_pixel_mask is None:
        bad_pixel_mask = np.zeros(wl.shape, dtype=bool)
    else:
        bad_pixel_mask = np.asarray(bad_pixel_mask, dtype=bool)
        if bad_pixel_mask.shape != wl.shape:
            raise ValueError('bad_pixel_mask must have the same shape as wl')

    i_fib = int(i_fib)
    args = copy(args_copy)
    if stellar_redshift_only:
        args.plot = False
    if stellar_redshift_only or stellar_kinematics is not None:
        args.redshift = list(args.redshift)
    if str(getattr(args, 'pm_fit_engine', 'fit3d')).lower() not in ('fit3d', 'scipy', 'both'):
        raise ValueError('pm_fit_engine must be fit3d, scipy or both')

    if wl.ndim != 1 or any(
        a.ndim != 1 or a.shape != wl.shape for a in (flux, eflux, lsf)
    ):
        raise ValueError("wl, flux, eflux, and lsf must be 1D arrays of equal length")
    if not (0 <= i_fib < len(tab_PT)):
        raise IndexError(f"i_fib={i_fib} is outside tab_PT (n={len(tab_PT)})")
    if 'id' not in tab_PT.colnames:
        raise KeyError("tab_PT must contain an 'id' column")

    pt_id = tab_PT['id'][i_fib]
    z = float(args.redshift[0] if z_guess is None else z_guess)
    z_line_mask = z
    # Starting (integrated z_stars) redshift: centre of the free FIT3D z search
    # used when the per-bin CCF is not valid (owner 2026-12-19).
    z_start = z
    # Fitting bounds are absolute redshifts: recenter their old offsets
    # around the adopted redshift without double-counting the old center.
    z_fit_min = z + (float(args.redshift[2]) - float(args.redshift[0]))
    z_fit_max = z + (float(args.redshift[3]) - float(args.redshift[0]))
    z_fit_step = 0.0
    verbose = bool(getattr(args, 'verbose', False))

    if verbose:
        print(f"# START single-spectrum fit: i_fib={i_fib}, id={pt_id}, z={z}")

    # ------------------------------------------------------------
    # 1. Decompose this fiber (or reuse a supplied decomposition).
    # ------------------------------------------------------------
    if continuum_lines is None:
        continuum_lines = tab_el
    adopting_stellar_fit = tab_rsp_adopt is not None and tab_coeffs_adopt is not None
    if adopting_stellar_fit:
        eline_spec = np.zeros(wl.shape, dtype=float)
        spec_stellar, stellar_emission_mask = interpolate_emission_line_regions(
            wl, flux, lsf, continuum_lines, z,
            mask_nsigma=3.0, bad_pixel_mask=bad_pixel_mask,
            continuum_mask=continuum_mask,
        )
        if verbose:
            print(f'# We do not create an eline_spec for {i_fib}')
    else:
        if verbose:
            print(f'# Decomposing the spectrum for {i_fib}')
        decomp = decompose_spectrum_masked_iterative(
            wl,
            flux,
            tab_el=continuum_lines,
            redshift=z,
            mask_nsigma=3.0,
            lsf=lsf,
            bad_pixel_mask=bad_pixel_mask,
            continuum_mask=continuum_mask,
            n_narrow=int(getattr(args, 'n_narrow', 3)),
            n_medium=int(getattr(args, 'n_medium', 5)),
            n_broad=int(getattr(args, 'n_broad', 21)),
            n_iter=int(getattr(args, 'n_iter', 5)),
        )
        spec_stellar = np.asarray(decomp['stellar_interpolated'], dtype=float)
        stellar_emission_mask = decomp['line_mask']
        if eline_spec is None:
            # Signed residual preserves all observed line information; the
            # Gaussian peak model remains only a detection diagnostic.
            eline_spec = decomp['eline_residual']
        else:
            if verbose:
                print(f'# Using the supplied eline_spec for {i_fib}')
            eline_spec = np.asarray(eline_spec, dtype=float)
            if eline_spec.shape != wl.shape:
                raise ValueError("eline_spec and wl must have equal shapes")

        # ------------------------------------------------------------
        # 2. Subtract preliminary emission-line estimates.
        # ------------------------------------------------------------
        if verbose:
            print(f'# Subtracting preliminary emission-line estimates for {i_fib}')
        initial = process_elines_spec(
            wl=wl,
            flux=flux,
            eflux=eflux,
            eline_spec=eline_spec,
            lsf=lsf,
            tab_el=continuum_lines,
            z_guess=z,
            peak_threshold=float(getattr(args, 'peak_threshold', 1.0)),
            n_cut_peaks=float(getattr(args, 'n_cut_peaks', 2.0)),
            smooth_size=int(getattr(args, 'n_medium', 5)),
            velocity_tolerance=float(getattr(args, 'velocity_tolerance', 100.0)),
            do_plot=args.plot,
            verbose=verbose,
            bad_pixel_mask=bad_pixel_mask,
            interpolate_stellar=False,
        )
        # Do not replace the already interpolated decomposition with
        # flux - preliminary Gaussian peaks: undetected line wings would
        # then re-enter the stellar RSP fit.

        # ------------------------------------------------------------
        # 2.1  Fit the stellar absorptions to derive the velocity
        # ------------------------------------------------------------
        # ... (fitting code here)

        if not fixed_stellar_redshift:
            if verbose:
                print(f'# Fitting the absorption lines for {i_fib}')
            try:
                out_fit_abs_lines = fit_emission_line_system(
                    bad_pixel_mask=(bad_pixel_mask if continuum_mask is None
                                    else bad_pixel_mask | stellar_emission_mask),
                    wl=wl,
                    flux=spec_stellar,
                    eflux=eflux,
                    line_wavelengths=list_abs_lines,
                    redshift=z,
                    fit_padding = 30,
                    # Owner 2026-12-19: Ca H+K velocity range = velocity_tolerance/5.
                    velocity_range=float(getattr(args, 'velocity_tolerance', 100.0)) / 5,
                    sigma_guess=1.2,
                    sigma_bounds=(0.5, 2.0),
                    error_scale=1,
                    tie_kinematics=True,
                    add_background=True,
                    plot=args.plot,
                    bg_order=1,
                    run_mode = 'BOTH',
                    verbose=verbose)
            except InsufficientEmissionLineDataError as exc:
                print(f"# No measurable stellar absorption-line fit: {exc}")
                out_fit_abs_lines = None

            if out_fit_abs_lines is not None:
                args.redshift[0] = z
                abs_out = out_fit_abs_lines["fit"]
                _close_fit_diagnostic_figure(out_fit_abs_lines)
                cf_Ca_HK = out_fit_abs_lines["config"]
                sel_wl_Ca_HK = out_fit_abs_lines["mask"]
                vel_mask_st = True
                vel_map_st = abs_out.final_fit_params_mean[0][3]
                vel_e_map_st = abs_out.final_fit_params_std[0][3]
                z_st = vel_map_st/__c__
                if (verbose == True):
                    print(f'# Velocity derived from abs. lines: {vel_map_st}')
                    print(f'# Redshift derived from abs. lines: {z_st}')
                w_min_st_SN = np.min(list_abs_lines)*(1+z_st)-20
                w_max_st_SN = np.max(list_abs_lines)*(1+z_st)+20
                SN_obs = np.median(spec_stellar[(wl>w_min_st_SN)&(wl<w_max_st_SN)]/eflux[(wl>w_min_st_SN)&(wl<w_max_st_SN)])
                if (verbose == True):
                    print(f'# S/N in the region of the absorption lines: {SN_obs}')
                if (SN_obs > SN_cut_st_z) and adopt_st_z and np.isfinite(z_st):
                    if (verbose == True):
                        print(f'# Adopting the redshift derived from the absorption lines: {z_st}')
                    z = z_st
                    args.redshift[0] = z_st
                    #
                    # Fixing z!
                    #
                    z_fit_min = z + (float(args.redshift[2]) - float(args.redshift[0]))
                    z_fit_max = z + (float(args.redshift[3]) - float(args.redshift[0]))

                    if stellar_redshift_only:
                        # Decision 5: Ca H&K centres the joint RSP velocity search
                        # (half-width velocity_tolerance/5, owner 2026-12-19).
                        half_width = float(getattr(args, 'velocity_tolerance', 100.0)) / (5 * __c__)
                        z_fit_min, z_fit_max = z - half_width, z + half_width
                        z_fit_step = half_width / 10

    if fixed_stellar_redshift:
        z_fit_min = z_fit_max = z

    # The previous decomposition used the stellar redshift. Also mask the
    # independently estimated gas-line locations BEFORE the RSP continuum
    # correction (and before fitting the adopted stellar normalization).
    # The original observed spectrum and errors remain unchanged.
    if z_gas_input is not None and np.isfinite(z_gas_input):
        spec_stellar, gas_emission_mask = interpolate_emission_line_regions(
            wl, spec_stellar, lsf, continuum_lines, float(z_gas_input),
            mask_nsigma=3.0, bad_pixel_mask=bad_pixel_mask)
        stellar_emission_mask = stellar_emission_mask | gas_emission_mask

    # ------------------------------------------------------------
    # 3. Fit the stellar population model on line-subtracted flux.
    # ------------------------------------------------------------

    if continuum_mask is not None:
        stellar_emission_mask |= bad_pixel_mask

    ccf = None
    # Owner procedure (follow-up 02): Ca H+K as before, then a CCF within
    # +-velocity_tolerance. A valid CCF sets a narrow FIT3D search around its
    # velocity; any CCF failure keeps the previous method unchanged.
    direct_kinematics = (stellar_kinematics is not None and not adopting_stellar_fit
                         and not stellar_redshift_only)
    ccf_search = False
    free_z_search = False
    observed_line_mask = None
    z_centre = z
    sigma_centre, sigma_step, sigma_min, sigma_max = _stellar_sigma_settings(args)[:4]
    if direct_kinematics:
        # Owner 2026-12-19: the CCF, FIT3D and NNLS use the observed clean flux with one
        # line mask: the strong lines plus the clearly detected components (the
        # multi-component continuum mask: S/N >= multicomp_scan_sn_cut). Without that
        # mask, the strong-line windows at the stellar and gas redshifts.
        # Any failure keeps spec_stellar.
        try:
            if continuum_mask is not None:
                observed_line_mask = np.asarray(continuum_mask, dtype=bool).copy()
            else:
                from lvmdap.multicomp_continuum import catalogue_prior_mask
                strong = np.asarray(continuum_lines['wl'], dtype=float)
                observed_line_mask = catalogue_prior_mask(wl, lsf, strong, z_line_mask)
                if z_gas_input is not None and np.isfinite(z_gas_input):
                    observed_line_mask |= catalogue_prior_mask(wl, lsf, strong, float(z_gas_input))
        except Exception as exc:
            message = ' '.join(str(exc).splitlines())
            print(f'# Stellar line mask fiber {i_fib}: failed ({type(exc).__name__}: {message}); '
                  f'decomposed stellar spectrum kept')
            observed_line_mask = None
        velocity_search = sigma_search = None
        try:
            from zlib import crc32

            from lvmdap.random_seed import run_random_seed

            z_lo, z_hi = map(float, args.redshift[2:4])
            if not (np.isfinite(z_lo) and np.isfinite(z_hi) and -1 < z_lo <= z_hi):
                raise ValueError('invalid redshift bounds')
            prior = (z_lo, z_hi)
            # Owner 2026-12-19: CCF search +-3.5 x velocity_tolerance; a CCF velocity
            # outside the redshift bounds does not pass the validation.
            half_range_kms = 3.5 * float(getattr(args, 'velocity_tolerance', 100.0))
            template, integrated_gas_z = stellar_kinematics
            if template is None:
                raise ValueError('no integrated RSP template')
            # Owner 2026-12-19: strong lines plus clearly detected components, bad pixels.
            if observed_line_mask is None:
                raise ValueError('no residual line mask')
            ccf_mask = bad_pixel_mask | observed_line_mask
            if continuum_mask is not None:
                ccf_mask |= continuum_mask
            seed_state = run_random_seed.get()
            ccf_seed = np.random.SeedSequence([
                seed_state[0] if seed_state is not None else 0, crc32(str(pt_id).encode()),
            ])
            ccf = measure_stellar_ccf(
                wl, flux, eflux, lsf, ccf_mask, template, z, prior, args.w_range_nl,
                float(getattr(args, 'n_narrow', 3)), seed=ccf_seed,
                half_range_kms=half_range_kms,
            )
            if np.isfinite(ccf['ccf_vel']):
                centre = ccf['ccf_vel'] / __c__
                error = ccf['e_ccf_vel']
                half_width = (max(15., 3 * error) if np.isfinite(error) else 15.) / __c__
                low, high = max(centre - half_width, prior[0]), min(centre + half_width, prior[1])
                velocity_search = _stellar_search_parameters(centre, half_width / 10, low, high)

                sigma_search = _stellar_sigma_fallback(_stellar_sigma_settings(args))
                centre, step, low, high = sigma_search
                unresolved_limit = ccf.get('unresolved_sigma_limit', np.nan)
                if np.isfinite(unresolved_limit):
                    if low <= unresolved_limit:
                        sigma_search = _stellar_search_parameters(
                            centre, step, low, min(high, unresolved_limit))
                elif np.isfinite(ccf['ccf_disp']) and np.isfinite(ccf['e_ccf_disp']):
                    centre = ccf['ccf_disp']
                    half_width = 3 * float(ccf['e_ccf_disp'])
                    if not np.isfinite(half_width):
                        raise ValueError('non-finite CCF dispersion range')
                    sigma_search = _stellar_search_parameters(
                        centre, step, max(low, centre - half_width), min(high, centre + half_width),
                    )
        except Exception as exc:
            message = ' '.join(str(exc).splitlines())
            print(f'# Stellar CCF fiber {i_fib}: failed ({type(exc).__name__}: {message}); '
                  f'previous method kept')
            ccf = dict.fromkeys(CCF_COLUMNS, np.nan)
            velocity_search = sigma_search = None

        if velocity_search is not None and sigma_search is not None:
            ccf_search = True
            z_centre, z_fit_step, z_fit_min, z_fit_max = velocity_search
            sigma_centre, sigma_step, sigma_min, sigma_max = sigma_search
        else:
            # Owner 2026-12-19: CCF not valid -> FIT3D fits z freely over
            # z_stars +- velocity_tolerance (FIT3D's own chi2(z) refinement);
            # sigma* search as before (args.sigma).
            try:
                half_width = float(getattr(args, 'velocity_tolerance', 100.0)) / __c__
                z_lo, z_hi = map(float, args.redshift[2:4])
                low = max(z_start - half_width, z_lo) if np.isfinite(z_lo) else z_start - half_width
                high = min(z_start + half_width, z_hi) if np.isfinite(z_hi) else z_start + half_width
                z_centre, z_fit_step, z_fit_min, z_fit_max = _stellar_search_parameters(
                    z, half_width / 10, low, high)
                free_z_search = True
            except Exception as exc:
                message = ' '.join(str(exc).splitlines())
                print(f'# Stellar free z search fiber {i_fib}: failed ({type(exc).__name__}: '
                      f'{message}); previous method kept')
                z_centre = z
        if fixed_stellar_redshift or verbose:
            kind = 'integrated' if fixed_stellar_redshift else f'fiber {i_fib}'
            print(f"# Stellar CCF {kind}: "
                  f"{'valid' if ccf_search else ('not valid, free z search' if free_z_search else 'not valid, previous method')}; "
                  f"v={ccf['ccf_vel']:.1f}+-{ccf['e_ccf_vel']:.1f} km/s, "
                  f"sigma={ccf['ccf_disp']:.1f}+-{ccf['e_ccf_disp']:.1f} km/s, "
                  f"peak={ccf['ccf_peak']:.3f}")

    if (max_stellar_sigma is not None and not adopting_stellar_fit
            and np.isfinite(max_stellar_sigma) and max_stellar_sigma > 0):
        # LV analysis (owner 2026-12-19): sigma* <= 1.2 sigma* of the brightest spectrum.
        try:
            sigma_min, sigma_max = float(sigma_min), float(sigma_max)
            sigma_max = min(sigma_max, float(max_stellar_sigma))
            sigma_min = min(sigma_min, sigma_max)
            sigma_centre = min(max(float(sigma_centre), sigma_min), sigma_max)
        except Exception as exc:
            print(f'# Stellar sigma limit fiber {i_fib}: not applied ({type(exc).__name__}: {exc})')

    # Optional NNLS stellar kinematics (owner 2026-12-19, YAML stellar_kinematics_method: nnls):
    # the prototype NNLS fit of the rsp-nl-file templates sets z and sigma*; FIT3D then runs
    # with both fixed. z range: as set above (CCF or fallback); sigma* range: args.sigma,
    # with the LV cap. Any failure keeps the FIT3D search configured above.
    nnls_kin = None
    # Owner 2027-01-01: fourier is the default, also when the entry is missing or null.
    kinematics_method = str(getattr(args, 'stellar_kinematics_method', None) or 'fourier').lower()
    if (kinematics_method in ('nnls', 'grid')
            and direct_kinematics and not adopting_stellar_fit):
        try:
            from lvmdap.stellar_nnls import fit_stellar_kinematics_nnls
            s_centre, s_step, s_low, s_high = _stellar_sigma_fallback(_stellar_sigma_settings(args))
            if (kinematics_method == 'nnls' and max_stellar_sigma is not None
                    and np.isfinite(max_stellar_sigma) and max_stellar_sigma > 0):
                s_high = min(s_high, float(max_stellar_sigma))
                s_low = min(s_low, s_high)
            av_nnls = getattr(SPS_master, 'best_AV', None) if SPS_master is not None else None
            if av_nnls is None or not np.isfinite(av_nnls):
                av_nnls = float(args.AV[0])
            nnls_bad = bad_pixel_mask.copy()
            if continuum_mask is not None:
                nnls_bad |= continuum_mask
            if observed_line_mask is not None:
                nnls_bad |= observed_line_mask
            z_range = ((z_fit_min, z_fit_max) if z_fit_step > 0 and z_fit_max > z_fit_min
                       else (z_centre, z_centre))
            if kinematics_method == 'grid':
                # Owner 2026-12-19: 2D (v*, sigma*) grid at 5 km/s with the template of the
                # previous fit (LV: brightest spectrum), shape matched with the 5 A spline;
                # v* over z_start +- velocity_tolerance (within the redshift bounds),
                # sigma* over args.sigma (no 1.2 sigma*_brightest cap); A_V of that fit.
                from lvmdap.stellar_grid import fit_stellar_kinematics_grid, DETECT_NSIGMA
                half_width = stellar_velocity_tolerance(args) / __c__
                g_lo, g_hi = map(float, args.redshift[2:4])
                low = max(z_start - half_width, g_lo) if np.isfinite(g_lo) else z_start - half_width
                high = min(z_start + half_width, g_hi) if np.isfinite(g_hi) else z_start + half_width
                if not low < high:
                    low, high = z_start - half_width, z_start + half_width
                av_grid = (stellar_template_av if stellar_template_av is not None
                           and np.isfinite(stellar_template_av) else av_nnls)
                av_nnls = float(av_grid)
                nnls_kin = fit_stellar_kinematics_grid(
                    wl, flux, eflux, lsf, nnls_bad, template=stellar_kinematics[0],
                    w_range_nl=args.w_range_nl, z0=float(z_start), z_range=(low, high),
                    sigma_range=(s_low, s_high), av=av_nnls,
                    dw=float(getattr(args, 'stellar_ratio_smooth_dw', None) or 5.),
                    # Owner 2026-12-19: optional pass 2 (YAML stellar_grid_two_pass, default
                    # off) masks only bad pixels (+ general/sky mask) and the lines detected
                    # in the pass-1 residual.
                    refine_bad=(bad_pixel_mask if bool(getattr(args, 'stellar_grid_two_pass', False))
                                else None),
                    # Owner 2026-12-19: pass-2 detection threshold, YAML stellar_grid_detect_nsigma.
                    detect_nsigma=(float(args.stellar_grid_detect_nsigma)
                                   if getattr(args, 'stellar_grid_detect_nsigma', None) is not None
                                   else DETECT_NSIGMA))
            else:
                nnls_kin = fit_stellar_kinematics_nnls(
                    wl, flux, eflux, lsf, nnls_bad, rsp_file=args.rsp_nl_file,
                    w_range_nl=args.w_range_nl, z0=float(z_centre), z_range=z_range,
                    sigma_range=(s_low, s_high), av=float(av_nnls),
                    line_rest=None,  # same line mask as CCF/FIT3D: no extra detection pass
                    ratio_dw=getattr(args, 'stellar_ratio_smooth_dw', None),
                    tol_kms=float(getattr(args, 'velocity_tolerance', 100.0)))
            z_centre = z_fit_min = z_fit_max = float(nnls_kin['z'])
            z_fit_step = 0.
            sigma_centre = sigma_min = sigma_max = float(nnls_kin['sigma'])
            sigma_step = 0.
            if fixed_stellar_redshift or verbose:
                kind = 'integrated' if fixed_stellar_redshift else f'fiber {i_fib}'
                print(f"# Stellar {kinematics_method.upper()} {kind}: v={nnls_kin['z']*__c__:.1f}+-{nnls_kin['e_z']*__c__:.1f} km/s"
                      f"{' (edge)' if nnls_kin['z_at_edge'] else ''}, "
                      f"sigma={nnls_kin['sigma']:.1f}+-{nnls_kin['e_sigma']:.1f} km/s"
                      f"{' (edge)' if nnls_kin['sigma_at_edge'] else ''}, AV={av_nnls:.2f}, "
                      f"lines masked {nnls_kin['lines_masked']}")
        except Exception as exc:
            message = ' '.join(str(exc).splitlines())
            print(f'# Stellar {kinematics_method.upper()} fiber {i_fib}: failed ({type(exc).__name__}: {message}); '
                  f'FIT3D search kept')
            nnls_kin = None

    if adopting_stellar_fit:
        if verbose:
            print(f'# Adopting the stellar population fit from the a previous fit for {i_fib}')
        SPS = SPS_master
        ssp = SPS.models
        n_rsp = ssp.flux_models.shape[0]
        i0 = i_fib*n_rsp
        i1 = (i_fib+1)*n_rsp
        coeffs_input = tab_coeffs_adopt["N.Coeff"][i0:i1]/np.sum(tab_coeffs_adopt["N.Coeff"][i0:i1])
        redshift = tab_rsp_adopt["redshift"][i_fib] #- np.min(np.diff(wl))/np.mean(wl)
        wavenorm_corr = ssp.wavenorm*(1 + redshift)
        half_norm_range = 45  # Angstrom
        w_norm_min = wavenorm_corr - half_norm_range
        w_norm_max = wavenorm_corr + half_norm_range
        sigma = tab_rsp_adopt["disp"][i_fib]
        norm = (wl >= w_norm_min) & (wl <= w_norm_max)
        if continuum_mask is not None:
            norm &= ~stellar_emission_mask & np.isfinite(spec_stellar)
        flux_st = np.median(spec_stellar[norm]) if norm.any() else np.nan
        A_V = tab_rsp_adopt['Av'][i_fib]
        model_rsp = np.nansum(ssp.flux_models.T*coeffs_input,axis=1)
        rsp_wave = ssp.wavelength
        model_rsp = shift_convolve(wl, rsp_wave, model_rsp, redshift, sigma,float(getattr(args, "sigma_inst", 0.001)))
        # flux_st is an observed flux, already attenuated: normalize the model after the dust.
        # A negative flux_st would invert the absorption features: only the trend is kept then.
        SPS.spectra['model_ssp_min_uncorr'] = stellar_model_for_negative_flux(
            args, wl, scale_to_observed_flux(
                spec_apply_dust(wl, model_rsp, A_V, R_V=3.1, extlaw='CCM'), norm, flux_st), flux_st)
        tab_rsp_adopt["med_flux"][i_fib] = flux_st
        tab_rsp_adopt["e_med_flux"][i_fib] = np.std(spec_stellar[norm])
        tab_rsp_adopt["flux"][i_fib] = np.sum(spec_stellar[(wl >= args.w_range[0]) & (wl <= args.w_range[1])])

    else:
        if verbose:
            print(f'# Fitting the stellar population model for fiber {i_fib}')

        rsp_mask = args.mask_file
        fit_flux = spec_stellar
        if observed_line_mask is not None:
            # Owner 2026-12-19: whole FIT3D fit on the observed clean flux,
            # masking residual-detected lines, bad pixels and the general mask.
            from lvmdap.multicomp_continuum import intervals
            fit_flux = flux
            exclude = observed_line_mask | bad_pixel_mask
            if continuum_mask is not None:
                exclude |= continuum_mask
            rsp_mask = intervals(wl, exclude)
            if args.mask_file and os.path.isfile(args.mask_file):
                rsp_mask = np.vstack((np.loadtxt(args.mask_file, ndmin=2), rsp_mask))
        elif continuum_mask is not None:
            from lvmdap.multicomp_continuum import intervals
            rsp_mask = intervals(wl, stellar_emission_mask | bad_pixel_mask)
            if args.mask_file and os.path.isfile(args.mask_file):
                rsp_mask = np.vstack((np.loadtxt(args.mask_file, ndmin=2), rsp_mask))
        fit3d_settings = dict(
            ssp_file=args.rsp_file,
            ssp_nl_fit_file=args.rsp_nl_file,
            config_file=args.config_file,
            lvmdap_dir=getattr(args, 'lvmdap_dir', None),
            w_min=args.w_range[0],
            w_max=args.w_range[1],
            nl_w_min=args.w_range_nl[0],
            nl_w_max=args.w_range_nl[1],
            mask_list=rsp_mask,
            min=args.flux_scale[0],
            max=args.flux_scale[1],
            elines_mask_file=args.emission_lines_file,
            fit_gas=not (args.ignore_gas or stellar_redshift_only),
            refine_gas=not args.single_gas_fit,
            sigma_gas=args.sigma_gas,
            input_redshift=z_centre,
            delta_redshift=z_fit_step,
            min_redshift=z_fit_min,
            max_redshift=z_fit_max,
            input_sigma=sigma_centre,
            delta_sigma=sigma_step,
            min_sigma=sigma_min,
            max_sigma=sigma_max,
            input_AV=args.AV[0],
            delta_AV=args.AV[1],
            min_AV=args.AV[2],
            max_AV=args.AV[3],
            sigma_inst=args.sigma_inst,
            spaxel_id=f'{args.label}_{i_fib}',
            out_path=args.output_path,
            plot=int(bool(plot)),
            verbose=verbose,
            full_verbose=bool(getattr(args, 'full_verbose', False)),
            bin_AV=args.bin_AV,
            SPS_master=SPS_master,
            strict_redshift_bounds=stellar_redshift_only or ccf_search or free_z_search,
            strict_sigma_bounds=ccf_search or nnls_kin is not None,
            sigma_error_fallback=(nnls_kin['e_sigma'] if nnls_kin is not None else np.nan),
            # Owner 2026-12-19: optional 5 A ratio continuum in the nonlinear fit (YAML).
            nl_ratio_smooth_dw=(getattr(args, 'stellar_ratio_smooth_dw', None)
                                if direct_kinematics else None),
        )
        _, SPS = auto_rsp_elines_rnd(wl, fit_flux, eflux, **fit3d_settings)
        # Owner 2026-12-30: grid_self outside the Local Volume. The first loop above gives each
        # directly fitted (bright) spectrum its own template, A_V, v* and sigma*; a narrow
        # (v*, sigma*) grid around them follows, and FIT3D is repeated with both fixed. Half
        # widths: YAML stellar_grid_self_{vel,sigma}_range, by default velocity_tolerance / 5.
        # Any failure keeps the first loop.
        # Version 2.1.7: fourier and fourier_grid measure v* and sigma* at the same point with the
        # direct fit of stellar_fourier.py; fourier_grid takes sigma* from the narrow grid.
        grid_self_range, grid_self_sigma = (
            float(getattr(args, 'velocity_tolerance', 100.0)) / 5
            if getattr(args, key, None) is None else float(getattr(args, key))
            for key in ('stellar_grid_self_vel_range', 'stellar_grid_self_sigma_range'))
        if (kinematics_method in ('grid_self', 'fourier', 'fourier_grid')
                and direct_kinematics and not fixed_stellar_redshift):
            try:
                from lvmdap.fiber_parallel import copy_stellar_fit
                from lvmdap.stellar_grid import fit_stellar_kinematics_grid_self
                s_low, s_high = _stellar_sigma_fallback(_stellar_sigma_settings(args))[2:]
                grid_bad = bad_pixel_mask.copy()
                for extra in (continuum_mask, observed_line_mask):
                    if extra is not None:
                        grid_bad |= extra
                # Gas lines outside the strong list bias v* and sigma* in bright nebulae (owner 2027-01-01).
                mask_lines = getattr(args, 'stellar_kinematics_mask_lines', None)
                if mask_lines:
                    from lvmdap.multicomp_continuum import catalogue_prior_mask
                    for z_mask in (z_line_mask, z_gas_input):
                        if z_mask is not None and np.isfinite(z_mask):
                            grid_bad |= catalogue_prior_mask(wl, lsf, np.asarray(mask_lines, dtype=float), z_mask)
                first_v, first_s = float(SPS.best_redshift) * __c__, float(SPS.best_sigma)
                limits = dict(z_bounds=tuple(map(float, args.redshift[2:4])), sigma_bounds=(s_low, s_high),
                              dw=float(getattr(args, 'stellar_ratio_smooth_dw', None) or 5.))
                if kinematics_method == 'grid_self':
                    grid_kin = fit_stellar_kinematics_grid_self(
                        wl, flux, eflux, lsf, grid_bad, SPS=SPS, w_range_nl=args.w_range_nl,
                        vel_range=grid_self_range, sigma_range=grid_self_sigma, **limits)
                else:
                    from lvmdap.stellar_fourier import fit_stellar_kinematics_fourier_grid
                    mdegree = getattr(args, 'stellar_fourier_mdegree', None)
                    half_width = getattr(args, 'stellar_hybrid_vel_range', None)
                    grid_kin = fit_stellar_kinematics_fourier_grid(
                        wl, flux, eflux, lsf, grid_bad, SPS=SPS, w_range_nl=args.w_range_nl,
                        vel_range=5. if half_width is None else float(half_width),
                        sigma_range=grid_self_sigma, mdegree=4 if mdegree is None else int(mdegree),
                        method=kinematics_method, **limits)
                z_best, sigma_best = float(grid_kin['z']), float(grid_kin['sigma'])
                fit3d_settings.update(
                    input_redshift=z_best, min_redshift=z_best, max_redshift=z_best,
                    delta_redshift=0., input_sigma=sigma_best, min_sigma=sigma_best,
                    max_sigma=sigma_best, delta_sigma=0., strict_sigma_bounds=True,
                    sigma_error_fallback=float(grid_kin['e_sigma']),
                    SPS_master=copy_stellar_fit(SPS))
                _, SPS = auto_rsp_elines_rnd(wl, fit_flux, eflux, **fit3d_settings)
                nnls_kin, free_z_search = grid_kin, False
                print(f"# Stellar {kinematics_method.upper()} fiber {i_fib}: v={z_best*__c__:.1f}+-{grid_kin['e_z']*__c__:.1f} km/s"
                      f"{' (edge)' if grid_kin['z_at_edge'] else ''}, "
                      f"sigma={sigma_best:.1f}+-{grid_kin['e_sigma']:.1f} km/s"
                      f"{' (edge)' if grid_kin['sigma_at_edge'] else ''}; "
                      f"first loop v={first_v:.1f}, sigma={first_s:.1f}")
            except Exception as exc:
                message = ' '.join(str(exc).splitlines())
                print(f'# Stellar {kinematics_method.upper()} fiber {i_fib}: failed ({type(exc).__name__}: {message}); '
                      f'first loop kept')
        if nnls_kin is not None:
            # FIT3D ran with z and sigma* fixed at the NNLS values: report the NNLS errors.
            SPS.e_redshift = float(nnls_kin['e_z'])
            SPS.e_sigma = float(nnls_kin['e_sigma'])
        if free_z_search and z_fit_step > 0:
            # Edge flag (log only): z stopped at the search limit is not a measurement.
            best_z = float(SPS.best_redshift)
            if min(best_z - z_fit_min, z_fit_max - best_z) <= z_fit_step:
                print(f'# Stellar z fiber {i_fib}: at the search edge '
                      f'(v={best_z*__c__:.1f} km/s, range {z_fit_min*__c__:.1f}..{z_fit_max*__c__:.1f})')

    # CCF plot: the integrated one is saved as a PNG (on screen with plot=1);
    # bins and spaxels only on screen with plot=1. A plotting failure never stops the fit.
    if ccf is not None and (fixed_stellar_redshift or getattr(args, 'plot', 0)):
        try:
            _plot_stellar_ccf(ccf, float(SPS.best_redshift), args, i_fib,
                              kind='integrated' if fixed_stellar_redshift else f'fiber{i_fib}',
                              show=bool(getattr(args, 'plot', 0)))
        except Exception as exc:
            print(f'# Stellar CCF plot failed ({type(exc).__name__}: {exc})')

    if stellar_redshift_only:
        if ccf_template_out is not None:
            # Integrated CCF template: positive coefficients of this fit, rest
            # frame, no dust and no stellar broadening.
            try:
                coefficients = np.asarray(SPS.coeffs_ssp_MC, dtype=float)
                positive = np.isfinite(coefficients) & (coefficients > 0)
                if positive.any():
                    ccf_template_out['template'] = (
                        SPS.models.wavelength,
                        coefficients[positive] @ SPS.models.flux_models[positive])
                ccf_template_out['sigma'] = float(SPS.best_sigma)
                ccf_template_out['AV'] = float(SPS.best_AV)
                ccf_template_out['redshift'] = float(SPS.best_redshift)
            except Exception as exc:
                print(f'# Integrated CCF template unavailable ({type(exc).__name__}: {exc})')
        return float(SPS.best_redshift)

    # ------------------------------------------------------------
    # 4. Correct low-frequency stellar continuum residuals.
    # ------------------------------------------------------------
    model_uncorr = np.asarray(SPS.spectra['model_ssp_min_uncorr'], dtype=float)
    # The adopted branch updates only the current stellar model. Its shared
    # SPS still holds the preceding spectrum's joint model at this point.
    continuum_reference = (model_uncorr if adopting_stellar_fit else
                           np.asarray(SPS.spectra['model_joint'], dtype=float))
    # wave, spec, dw, method="legendre", degree=11, spline_k=3, spline_s=0.0, min_points_bin=1, return_nodes=False
    spline_mask = _weighted_continuum_mask(
        args, wl, flux, stellar_emission_mask, bad_pixel_mask,
        None if adopting_stellar_fit else SPS.spectra.get('sel_wl'))
    res_smooth, _, _ = _residual_continuum(
        args, wl, spec_stellar - continuum_reference, stellar_emission_mask, eflux,
        float(getattr(args, 'n_medium', 11.0)), bad_pixels=spline_mask,
        method=str(getattr(args, 'smooth_method', 'spline')),
        degree=int(getattr(args, 'n_leg', 11)),
        spline_k=3, spline_s=0.0, min_points_bin=3,
    )

    SPS.spectra['orig_flux'] = flux.copy()
    SPS.spectra['orig_flux_ratio'] = flux.copy()
    SPS.spectra['model_ssp_min'] = model_uncorr + res_smooth
    SPS.spectra['res_ssp'] = flux - SPS.spectra['model_ssp_min']
    SPS.spectra['res_ssp_no_corr'] = flux - model_uncorr

    # ------------------------------------------------------------
    # 5. Fit parametric emission-line complexes; build tab_PM.
    # ------------------------------------------------------------

    #############################################################################
    # We need to find the redshift using the full set of detected emission lines!
    #############################################################################


    tab_PM = Table({'id_fib': np.array([i_fib], dtype=np.int64)})
    # In the integrated dual-engine run, retain FIT3D's *independent* strong
    # solution for the subsequent RSS strong-line bootstrap. Otherwise a SciPy
    # winner changes the lines FIT3D is asked to fit in every RSS fiber.
    # This transient table is NOT added to the DAP FITS products.
    fit3d_bootstrap_strong = (
        Table({'id_fib': np.array([i_fib], dtype=np.int64), 'id': [pt_id]})
        if (fit_PM and SPS_master is None
            and str(getattr(args, 'pm_fit_engine', 'fit3d')).lower() == 'both')
        else None
    )
    # Only the selected strong clusters are sent to FIT3D when configured.
    # The full el_clusters and tab_el remain available for NP and PM recovery.
    pm_clusters = el_clusters if pm_strong_clusters is None else pm_strong_clusters
    if (fit_PM) & (len(pm_clusters)>0):
        tab_PM['id'] = [pt_id]

        gas_spec = np.asarray(SPS.spectra['res_ssp'], dtype=float)
        stellar_model = np.asarray(SPS.spectra['model_ssp_min'], dtype=float)

        ##############################################################

        z_gas = (float(z_gas_input) if z_gas_input is not None else
                 estimate_gas_redshift(
            wl=wl,
            flux=gas_spec,
            eflux=eflux,
            z=args.redshift[0],
            z_min=args.redshift[2],
            z_max=args.redshift[3],
            velocity_tolerance=float(getattr(args, 'velocity_tolerance', 100.0)),
            min_matches=float(getattr(args, 'min_matches', 3)),
            verbose=args.verbose,
            bad_pixel_mask=bad_pixel_mask,
            reference_catalog=gas_velocity_search_lines
        ))
        if not np.isfinite(z_gas):
            raise ValueError('Supplied gas redshift is not finite')
        z = z_gas


        fit_rss_pm_clusters(
            wl, gas_spec, eflux, lsf, stellar_model, pm_clusters, tab_PM, z,
            args, i_fib=i_fib, gas_fit_halfwidth=gas_fit_halfwidth,
            gas_velocity_fixed=gas_velocity_fixed, z_gas_input=z_gas_input,
            bad_pixel_mask=bad_pixel_mask, fit3d_bootstrap_strong=fit3d_bootstrap_strong,
            empirical_errors=empirical_errors, plot=plot, verbose=verbose)

    # ------------------------------------------------------------
    # 6. Build final fitted emission model and joint residual.
    # ------------------------------------------------------------

    SPS.spectra['orig_flux'] = flux.copy()
    SPS.spectra['orig_flux_ratio'] = flux.copy()
    SPS.spectra['raw_model_elines'] = create_elines_model_pm(
        wl, tab_PM, dap_fwhm=dap_fwhm, verbose=verbose
    )[0]
    SPS.spectra['res_joint_no_corr'] = SPS.spectra['orig_flux'] - (SPS.spectra['model_ssp_min_uncorr'] + SPS.spectra['raw_model_elines'])
    res_smooth, smooth_scale, smooth_nclip = _residual_continuum(
        args, wl, SPS.spectra['res_joint_no_corr'], stellar_emission_mask, eflux,
        11, bad_pixels=spline_mask,
        method=str(getattr(args, 'smooth_method', 'spline')),
        degree=11, spline_k=3, spline_s=0.0, min_points_bin=3,
    )
    SPS.spectra['model_ssp_min'] = SPS.spectra['model_ssp_min_uncorr'] + res_smooth

    # Update gas and stellar spectra after the FINAL continuum correction.
    SPS.spectra['res_ssp'] = (
        SPS.spectra['orig_flux'] - SPS.spectra['model_ssp_min']
    )

    gas_spec = np.asarray(SPS.spectra['res_ssp'], dtype=float)
    stellar_model = np.asarray(SPS.spectra['model_ssp_min'], dtype=float)

    SPS.spectra['model_joint'] = (
        SPS.spectra['model_ssp_min'] + SPS.spectra['raw_model_elines']
    )

    SPS.spectra['res_joint'] = SPS.spectra['orig_flux'] - SPS.spectra['model_joint']

    # ------------------------------------------------------------
    # 7. Generate RSP, coefficients, RSP emission-line outputs, HDU.
    # ------------------------------------------------------------
    if (tab_rsp_adopt is not None) and (tab_coeffs_adopt is not None):
        tab_rsp = tab_rsp_adopt[i_fib:i_fib+1]
        # One row per template: the same block of rows as the adopted model uses.
        tab_coeffs = tab_coeffs_adopt[i_fib*n_rsp:(i_fib+1)*n_rsp]
    else:
        tab_rsp = create_rsp_table(i_fib, SPS, ccf=ccf)
        tab_coeffs = create_coeffs_table(i_fib, SPS)
    tab_rsp['res_smooth_scale'] = [smooth_scale] * len(tab_rsp)
    tab_rsp['res_smooth_scale'].unit = 'Angstrom'
    tab_rsp['res_smooth_nclip'] = np.full(len(tab_rsp), smooth_nclip, dtype=np.int32)
    tab_elines = create_elines_table(i_fib, SPS)


    # ------------------------------------------------------------
    # 8. Nonparametric flux / equivalent-width measurements.
    #    flux_elines_RSS_EW_cl expects arrays of shape (n_fib,n_wave).
    # ------------------------------------------------------------
    if fit_NP and len(tab_el):
        if np_direct_names:
            np_header = hdr_flux
        else:
            np_header = hdr_flux.copy()
            np_header['NAXIS2'] = 1
        vel_yx = np.array([z * 299792.458], dtype=float)

        fe_data, metadata = flux_elines_RSS_EW_cl(
            gas_spec[np.newaxis, :],
            np_header,
            max(30, int(getattr(args, "N_MC", 30))),
            tab_el,
            vel_yx,
            0.8,
            eflux__wyx=eflux[np.newaxis, :],
            flux_ssp__wyx=stellar_model[np.newaxis, :],
            w_range=getattr(args, 'w_range_FE', 30),
            plot=int(bool(plot)),
            sigma_we=1.0,
            verbose=verbose,
            template_velocity_range=(min(60., gas_fit_halfwidth)
                                     if gas_fit_halfwidth is not None else 60.),
            fixed_velocity=bool(gas_velocity_fixed and z_gas_input is not None),
            bad_pixel_mask=bad_pixel_mask[np.newaxis, :],
            _direct_names=np_direct_names, _mc_lines=np_monte_carlo,
        )
        if np_direct_names:
            names = metadata
        else:
            names = [
                (str(metadata[f'NAME{k}']) + '_' + str(metadata[f'WAVE{k}']))
                .replace(' ', '_')
                for k in range(fe_data.shape[0])
            ]
        tab_fe = Table(np.asarray(fe_data).T, names=names)
        if len(tab_fe) != 1:
            raise ValueError(f'Expected one flux/EW row, got {len(tab_fe)}')
        tab_fe.add_column(np.array([i_fib], dtype=np.int64), name='id_fib', index=0)
        if verbose:
            print(f'# Fiber {i_fib}: {len(names)} non-parametric flux/EW measurements *******')
        SPS.spectra['gas_model_NP'] = create_elines_model_el(
            wl, tab_fe, dap_fwhm=dap_fwhm, verbose=verbose)[0]
    else:
        tab_fe = Table()
        tab_fe.add_column(np.array([i_fib], dtype=np.int64), name='id_fib', index=0)

    if fit3d_bootstrap_strong is not None:
        # Reconstruct the independent FIT3D integrated reference using its
        # own continuum correction, rather than the hybrid PM correction.
        # This reproduces the strong-line S/N ranking in fit3d-only mode.
        fit3d_model = create_elines_model_pm(
            wl, fit3d_bootstrap_strong, dap_fwhm=dap_fwhm, verbose=verbose
        )[0]
        fit3d_res_smooth, _, _ = _residual_continuum(
            args, wl, SPS.spectra['orig_flux'] -
            (SPS.spectra['model_ssp_min_uncorr'] + fit3d_model),
            stellar_emission_mask, eflux, 11, bad_pixels=spline_mask,
            method=str(getattr(args, 'smooth_method', 'spline')),
            degree=11, spline_k=3, spline_s=0.0, min_points_bin=3,
        )
        fit3d_stellar = SPS.spectra['model_ssp_min_uncorr'] + fit3d_res_smooth
        SPS._pm_fit3d_bootstrap = reconstruct_pm_from_strong(
            wl=wl,
            gas_spec=np.asarray(SPS.spectra['orig_flux'], float) - fit3d_stellar,
            eflux=eflux, lsf=lsf, bad_pixel_mask=bad_pixel_mask,
            tab_el=tab_el, el_clusters=el_clusters,
            tab_PM_strong=fit3d_bootstrap_strong,
            stellar_model=fit3d_stellar, fit_padding=30.0,
        )

    # Fast reconstruction AFTER the final stellar correction and NP run.
    # The FIT3D strong table is retained as tab_PM_strong. This deliberately
    # does not rescale or modify any values in tab_fe.
    if fit_PM and pm_strong_clusters is not None:
        tab_PM_strong = tab_PM
        tab_PM = reconstruct_pm_from_strong(
            wl=wl,
            gas_spec=gas_spec,
            eflux=eflux,
            lsf=lsf,
            bad_pixel_mask=bad_pixel_mask,
            tab_el=tab_el,
            el_clusters=el_clusters,
            tab_PM_strong=tab_PM_strong,
            stellar_model=stellar_model,
            fit_padding=30.0,
        )
        SPS.spectra['raw_model_elines'] = create_elines_model_pm(
            wl, tab_PM, dap_fwhm=dap_fwhm, verbose=verbose
        )[0]
        SPS.spectra['model_joint'] = (
            SPS.spectra['model_ssp_min'] + SPS.spectra['raw_model_elines']
        )
        SPS.spectra['res_joint'] = SPS.spectra['orig_flux'] - SPS.spectra['model_joint']
        SPS.spectra['res_joint_no_corr'] = (
            SPS.spectra['orig_flux'] -
            (SPS.spectra['model_ssp_min_uncorr'] + SPS.spectra['raw_model_elines'])
        )

    # A supplied fixed velocity has no independently fitted uncertainty.
    # Preserve the fitted flux/dispersion errors, but do not report an
    # invented velocity error from the PM optimizer or reconstruction.
    if gas_velocity_fixed and z_gas_input is not None:
        for name in tab_PM.colnames:
            if name.startswith('e_vel_') and name.endswith('_pm'):
                tab_PM[name][:] = np.nan

    # Output-only fit statistics for final PM and NP gas models. Do not
    # confuse these with the stellar-population RSP's own fit statistics.
    if fit_PM and any(c.startswith('flux_') and c.endswith('_pm')
                      for c in tab_PM.colnames):
        add_emission_fit_quality(
            tab_PM, wl, gas_spec, SPS.spectra['raw_model_elines'], eflux,
            bad_pixel_mask=bad_pixel_mask, suffix='_pm')
    if fit_NP and any(c.startswith('flux_') for c in tab_fe.colnames):
        add_emission_fit_quality(
            tab_fe, wl, gas_spec, SPS.spectra['gas_model_NP'], eflux,
            bad_pixel_mask=bad_pixel_mask, suffix='')

    # Add original PT ID to other tables without changing integer id_fib.
    for tab in (tab_rsp, tab_coeffs, tab_elines, tab_fe):
        if 'id' not in tab.colnames:
            tab.add_column([pt_id] * len(tab), name='id', index=0)

    if verbose:
        print(f'# Fiber {i_fib}: Completed single-spectrum fit')
        print(f'#fit_NP: {fit_NP}, fit_PM: {fit_PM} ********')
    hdu_sps = SPS.output_fits_hdu(gas_model_NP=fit_NP, gas_model_PM=fit_PM)
    # ------------------------------------------------------------
    # 9. Optional diagnostic plot; no file output requested.
    # SPS.spectra['model_ssp_min_uncorr']
    # ------------------------------------------------------------
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(wl, spec_stellar, color='cyan', lw=4, label='Decomposed st. spec.')
        ax.plot(wl, np.where(bad_pixel_mask, np.nan, flux),
                color='black', lw=1.5, label='Obs. spec.')
        ax.plot(wl, SPS.spectra['model_joint'], lw=1.5, alpha=0.7, color='yellow', label='Joint model')
        ax.plot(wl, stellar_model, lw=2.0, alpha=0.8, color='tab:red',label='Stellar model')
        # Plot only measured uncertainties. Masked pixels carry artificially
        # inflated fitting errors; showing them distorts the plot y-scale.
        # The original eflux and bad_pixel_mask remain unchanged for all fits.
        display_eflux = np.where(
            ~bad_pixel_mask & np.isfinite(eflux) & (eflux > 0),
            eflux, np.nan)
        ax.fill_between(wl, -display_eflux, display_eflux,
                        color='grey', alpha=0.6)
        ax.plot(wl, SPS.spectra['res_joint'], lw=2.0, color='tab:orange', label='Residual')
        if (fit_NP == True) and (len(tab_el)>0):
            ax.plot(wl, SPS.spectra['gas_model_NP'], lw=2.0, color='tab:blue', label='Non-parametric gas model')
        ax.set(xlabel='Wavelength (Angstrom)', ylabel='Flux',
               title=spectrum_label or f'RSS fiber {i_fib}, PT id={pt_id}')
        ax.legend()
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    if verbose:
        print(f'# END single-spectrum fit: i_fib={i_fib}, id={pt_id}')

    return tab_rsp, tab_coeffs, tab_elines, tab_PM, tab_fe, hdu_sps, SPS


def split_fe_table_org(tab_fe, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI):
    """Split an emission-line flux table into B, R, and I tables.

    Older variant that splits the line columns at the fixed wavelengths ``w_br`` and ``w_ri`` (by
    the rest wavelength at the end of each column name) into blue, red and infrared tables; columns
    without a wavelength go to all three. Not called within lvmdap.

    Parameters
    ----------
    tab_fe : astropy.table.Table
        Emission-line table with column names ending in
        the corresponding wavelength, e.g. flux_Halpha_6562.85.
    w_br : float
        Boundary between B and R channels.
        Defaults to ``FIT_QUALITY_W_BR``.
    w_ri : float
        Boundary between R and I channels.
        Defaults to ``FIT_QUALITY_W_RI``.

    Returns
    -------
    tab_fe_B, tab_fe_R, tab_fe_I : astropy.table.Table
        Tables containing the measurements in each wavelength
        range. Columns without a wavelength suffix (e.g. 'id')
        are preserved in all three tables.
    """

    colnames_B = []
    colnames_R = []
    colnames_I = []
    common_cols = []

    for colname in tab_fe.colnames:

        try:
            wave = float(colname.rsplit('_', 1)[-1])
        except ValueError:
            common_cols.append(colname)
            continue

        if wave < w_br:
            colnames_B.append(colname)
        elif wave < w_ri:
            colnames_R.append(colname)
        else:
            colnames_I.append(colname)

    tab_fe_B = tab_fe[common_cols + colnames_B]
    tab_fe_R = tab_fe[common_cols + colnames_R]
    tab_fe_I = tab_fe[common_cols + colnames_I]

    return tab_fe_B, tab_fe_R, tab_fe_I





def split_fe_table(tab_fe, w_br=FIT_QUALITY_W_BR, w_ri=FIT_QUALITY_W_RI):
    """Split an emission-line table into B, R, and I channels.

    Supported column formats: flux_Halpha_6562.85 flux_Halpha_6562.85_pm e_flux_Halpha_6562.85_pm
    EW_Halpha_6562.85_pm

    Identifier columns are retained in all three tables.

    Parameters
    ----------
    tab_fe : astropy.table.Table
        Wide nonparametric emission-line measurements.
    w_br : float
        Wavelength boundary in Å between the B and R tables. Defaults to
        ``FIT_QUALITY_W_BR``.
    w_ri : float
        Wavelength boundary in Å between the R and I tables. Defaults to
        ``FIT_QUALITY_W_RI``.

    Returns
    -------
    tab_fe_B : astropy.table.Table
        Identifier and global-quality columns plus the line columns with rest wavelength below
        ``w_br``.
    tab_fe_R : astropy.table.Table
        The same identifier columns plus the lines between ``w_br`` and ``w_ri``.
    tab_fe_I : astropy.table.Table
        The same identifier columns plus the lines at or above ``w_ri``.

    Raises
    ------
    ValueError
        Reported for ``'Cannot classify columns without wavelength: ' +
        str(unknown_columns[:20])``.
    """

    id_columns = [
        c for c in tab_fe.colnames
        if c in ('id', 'id_fib', 'fiberid', 'ID',
                  'X_sq', 'RMS', 'X_sq_pm', 'RMS_pm', 'X_sq_PEK', 'RMS_PEK',
                  'X_sq_BEST', 'RMS_BEST')
    ]

    colnames_B = []
    colnames_R = []
    colnames_I = []
    unknown_columns = []

    for colname in tab_fe.colnames:

        if colname in id_columns:
            continue

        # Extract wavelength before optional '_pm' or '_pek' suffix.
        match = re.search(
            r'_(\d+(?:\.\d+)?)(?:_pm|_pek|_best)?(?:_seq|_raw|_analytic_seq)?$',
            colname
        )

        if match is None:
            unknown_columns.append(colname)
            continue

        wave = float(match.group(1))

        if wave < w_br:
            colnames_B.append(colname)
        elif wave < w_ri:
            colnames_R.append(colname)
        else:
            colnames_I.append(colname)

    if unknown_columns:
        raise ValueError(
            'Cannot classify columns without wavelength: '
            + str(unknown_columns[:20])
        )

    tab_fe_B = tab_fe[id_columns + colnames_B]
    tab_fe_R = tab_fe[id_columns + colnames_R]
    tab_fe_I = tab_fe[id_columns + colnames_I]

    # Keep the full in-memory tables. FITS' 999-column limit is enforced
    # during serialization by split_fits_emission_hdus(), not here.
    return tab_fe_B, tab_fe_R, tab_fe_I


def split_fits_emission_hdus(table, ext_name, max_columns=999):
    """Write a wide emission-line table across FITS-safe extensions.

    The first chunk keeps the historical EXTNAME (e.g. NP_ELINES_B), and overflow chunks become
    NP_ELINES_B2, NP_ELINES_B3, etc. Fiber identity columns are repeated in every chunk so the
    reader can validate alignment. No measurement values, masks, or fitting choices are changed.

    Parameters
    ----------
    table : astropy.table.Table
        One band of an NP, PM, PEK or BEST line table; must have an ``id`` column.
    ext_name : str
        EXTNAME of the first chunk (e.g. ``'NP_ELINES_B'``); later chunks get the suffixes 2, 3,
        ...
    max_columns : int
        Maximum number of columns per extension, at most 999 (the FITS limit), including the
        repeated identifier columns. Defaults to ``999``.

    Returns
    -------
    result : list of astropy.io.fits.BinTableHDU
        One HDU per chunk, each with ``NCHUNKS`` and ``CHUNK`` header keywords; ``fbound_*``
        int8 columns are stored as int16 so they are not read back as FITS logicals.

    Raises
    ------
    ValueError
        Reported for ``max_columns must be in 1..999``, ``No room for emission-line
        columns``.
    KeyError
        Reported for ``f'{ext_name}: missing id column'``.
    """
    if not (1 <= int(max_columns) <= 999):
        raise ValueError('max_columns must be in 1..999')
    identifiers = [name for name in ('id', 'id_fib', 'fiberid', 'ID')
                   if name in table.colnames]
    if 'id' not in identifiers:
        raise KeyError(f'{ext_name}: missing id column')
    capacity = int(max_columns) - len(identifiers)
    if capacity < 1:
        raise ValueError('No room for emission-line columns')

    values = [name for name in table.colnames if name not in identifiers]
    parts = [values[start:start + capacity]
             for start in range(0, len(values), capacity)] or [[]]
    result = []
    for idx, value_columns in enumerate(parts, 1):
        name = ext_name if idx == 1 else f'{ext_name}{idx}'
        chunk = table[identifiers + value_columns]
        for col in value_columns:
            if col.startswith(('fbound_', 'degen_')) and chunk[col].dtype == np.dtype('int8'):
                # Astropy interprets signed int8 as FITS logical by default.
                chunk[col] = chunk[col].astype(np.int16)
        hdu = fits.BinTableHDU(chunk, name=name)
        hdu.header['NCHUNKS'] = (len(parts), 'Number of chunks for this emission table')
        hdu.header['CHUNK'] = (idx, 'One-based emission-table chunk index')
        result.append(hdu)
    return result



def propagate_stellar_field_errors(
    ra_st, dec_st, values, errors, ra_target, dec_target,
    min_spline_points=10, k=4, power=2.0,
    method="spline", smoothing=0.0, verbose=False, weight_cache=None,
):
    """Propagate independent source-fit errors through stellar interpolation.

    The interpolation is linear in the measured *values*. For the existing IDW and spline branches
    construct the same interpolation weights W, then use Var(target) = sum_j W_ij**2 * e_j**2. The
    spline weights come from an RBFInterpolator with an identity-valued right-hand side; this uses
    the same kernel, smoothing, source positions and convex-hull selection as
    interpolate_stellar_field. Exact source locations keep their source errors.

    No noise floor, S/N cut or spatial-scatter prior is introduced. If a contributor has no finite
    positive error, the target uncertainty is NaN, not a spurious zero. This propagates formal
    errors only; spatial model uncertainty and correlations between interpolated fibers are
    distinct.

    Parameters
    ----------
    ra_st : array-like
        Sky right ascension of the interpolation samples in degrees, shape (n_source,).
    dec_st : array-like
        Sky declination of the interpolation samples in degrees, shape (n_source,).
    values : array-like, shape (n_source,)
        Measured values at the stellar-fit fibers (masked entries become NaN); only fibers with
        finite values and errors are used.
    errors : array-like, shape (n_source,)
        1-sigma errors of ``values``, assumed independent between fibers.
    ra_target : array-like
        Sky right ascension of the requested positions in degrees, shape (n_target,).
    dec_target : array-like
        Sky declination of the requested positions in degrees, shape (n_target,).
    min_spline_points : int
        Minimum number of distinct source positions for the thin-plate spline to be used inside
        their convex hull; otherwise inverse-distance weights are used. Defaults to ``10``.
    k : int
        Number of nearest source fibers in the inverse-distance weights; must be at least 1.
        Defaults to ``4``.
    power : float
        Exponent of the inverse-distance weights (weight = 1/distance**power); must be positive.
        Defaults to ``2.0``.
    method : str
        ``'spline'`` uses the thin-plate spline inside the hull, as
        ``interpolate_stellar_field`` does; any other value uses inverse-distance weights
        everywhere. Defaults to ``'spline'``.
    smoothing : float
        Smoothing parameter of the thin-plate ``RBFInterpolator``; 0 interpolates exactly.
        Defaults to ``0.0``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.
    weight_cache : dict or None
        Cache of interpolation weight matrices keyed by the pattern of valid source fibers,
        shared between calls for different quantities; holds at most three entries. Defaults to
        ``None`` (no caching).

    Returns
    -------
    result : numpy.ndarray, shape (n_target,)
        Propagated 1-sigma error at each target position, sqrt(sum(w_i^2 sigma_i^2)) with the
        same weights as the value interpolation; NaN where it cannot be computed.

    Raises
    ------
    ValueError
        Reported for ``Source arrays must be aligned one-dimensional arrays``, ``Target
        coordinates must be aligned one-dimensional arrays``, ``k must be positive and
        power must be > 0``.

    Notes
    -----
    May modify ``weight_cache`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import QhullError

    ra_st = np.asarray(ra_st, dtype=float)
    dec_st = np.asarray(dec_st, dtype=float)
    values = np.ma.asarray(values, dtype=float).filled(np.nan)
    errors = np.ma.asarray(errors, dtype=float).filled(np.nan)
    ra_target = np.asarray(ra_target, dtype=float)
    dec_target = np.asarray(dec_target, dtype=float)
    if (ra_st.ndim != 1 or not
            (ra_st.shape == dec_st.shape == values.shape == errors.shape)):
        raise ValueError('Source arrays must be aligned one-dimensional arrays')
    if ra_target.ndim != 1 or ra_target.shape != dec_target.shape:
        raise ValueError('Target coordinates must be aligned one-dimensional arrays')
    if k < 1 or power <= 0:
        raise ValueError('k must be positive and power must be > 0')

    result = np.full(len(ra_target), np.nan, dtype=float)
    valid = np.isfinite(ra_st) & np.isfinite(dec_st) & np.isfinite(values)
    target_valid = np.isfinite(ra_target) & np.isfinite(dec_target)
    if not np.any(valid) or not np.any(target_valid):
        return result

    ra0 = ra_st[valid][0]
    dec0 = float(np.median(dec_st[valid]))
    cosine = np.cos(np.deg2rad(dec0))

    def project(ra, dec):
        """Project stellar sample coordinates into local sky offsets.

        Cosine scaling converts RA offsets to the same angular scale as declination before weighting.

        Parameters
        ----------
        ra : float or array-like
            Right ascension in degrees.
        dec : float or array-like
            Declination in degrees.

        Returns
        -------
        numpy.ndarray, shape (n, 2)
            Offsets in degrees from the reference position: RA offset (wrapped to ±180°) times
            cos(dec0), and Dec offset.
        """
        dra = (ra - ra0 + 180.0) % 360.0 - 180.0
        return np.column_stack((dra * cosine, dec - dec0))

    source_xy = project(ra_st[valid], dec_st[valid])
    source_err = errors[valid]
    unique_xy, inverse = np.unique(source_xy, axis=0, return_inverse=True)
    n_unique = len(unique_xy)
    # A repeated position is assigned its original arithmetic-mean weight,
    # consistent with interpolate_stellar_field's duplicate merging.
    counts = np.bincount(inverse)
    unique_variance = np.bincount(
        inverse, weights=np.where(np.isfinite(source_err) & (source_err > 0),
                                  source_err**2, 0.0), minlength=n_unique
    ) / counts**2
    missing_unique = np.bincount(
        inverse, weights=(~np.isfinite(source_err) | (source_err <= 0)).astype(float),
        minlength=n_unique
    ) > 0

    # Identical valid-source subsets reuse the same spatial interpolation
    # weights across different error columns, avoiding repeated RBF solves.
    cache_key = valid.tobytes()
    weights = None if weight_cache is None else weight_cache.get(cache_key)
    if weights is None:
        target_xy = project(ra_target[target_valid], dec_target[target_valid])
        n_near = min(k, n_unique)
        tree = cKDTree(unique_xy)
        distance, indices = tree.query(target_xy, k=n_near)
        distance = np.asarray(distance).reshape(-1, n_near)
        indices = np.asarray(indices).reshape(-1, n_near)
        idw = 1.0 / np.maximum(distance, 1e-12)**power
        idw /= np.sum(idw, axis=1, keepdims=True)
        weights = np.zeros((len(target_xy), n_unique), dtype=float)
        np.put_along_axis(weights, indices, idw, axis=1)
        exact = distance[:, 0] < 1e-10
        if np.any(exact):
            weights[exact] = 0.0
            weights[np.flatnonzero(exact), indices[exact, 0]] = 1.0

        if method == 'spline' and n_unique >= min_spline_points:
            centered = unique_xy - unique_xy.mean(axis=0)
            if np.linalg.matrix_rank(centered) == 2:
                try:
                    inside = Delaunay(unique_xy).find_simplex(target_xy) >= 0
                    if np.any(inside):
                        # RBF interpolation is linear in the supplied values.
                        # An identity right-hand side yields all weights with
                        # one solve, and is reused for all paired error columns.
                        basis = RBFInterpolator(
                            unique_xy, np.eye(n_unique),
                            kernel='thin_plate_spline', smoothing=smoothing
                        )
                        fitted_weights = basis(target_xy[inside])
                        finite = np.all(np.isfinite(fitted_weights), axis=1)
                        rows = np.flatnonzero(inside)[finite]
                        weights[rows] = fitted_weights[finite]
                except (ValueError, RuntimeError, np.linalg.LinAlgError, QhullError) as exc:
                    if verbose:
                        print(f'# RSP uncertainty RBF unavailable; IDW used: {exc}')

        # Exact source positions retain their original fitted errors.
        if np.any(exact):
            weights[exact] = 0.0
            weights[np.flatnonzero(exact), indices[exact, 0]] = 1.0
        if weight_cache is not None:
            if len(weight_cache) >= 3:
                weight_cache.pop(next(iter(weight_cache)))
            weight_cache[cache_key] = weights
    # Invalid source errors cannot be interpreted as precise measurements.
    # Ignore only numerically negligible interpolation weights.
    required_missing = np.any(
        (np.abs(weights) > 1e-12) & missing_unique[None, :], axis=1
    )
    propagated = np.sqrt(np.maximum((weights**2) @ unique_variance, 0.0))
    propagated[required_missing] = np.nan
    result[target_valid] = propagated
    return result


def interpolate_rsp_coeffs(
    tab_PT_st,
    tab_rsp_st,
    tab_coeffs_st,
    tab_PT,
    method="spline",
    smoothing=0,
    decimals=4,
    verbose=False,
    min_spline_points=10,
    k=4,
    power=2.0,
):
    """Interpolate stellar population results from bright stellar continuum fibers to all science
    fibers.

    Called by ``dap.py`` when the stellar population is fitted only on the fibers with enough
    continuum S/N: the RSP quantities (with error propagation via
    ``propagate_stellar_field_errors``) and the template coefficients of those fibers are
    interpolated on the sky to every fiber of ``tab_PT``. ``preserve_rsp_coeffs_samples`` then
    restores the measured values at the fitted fibers.

    Parameters
    ----------
    tab_PT_st : astropy.table.Table
        Pointing table for the bright stellar continuum fibers.
    tab_rsp_st : astropy.table.Table
        RSP results for those fibers, one row per fiber.
    tab_coeffs_st : astropy.table.Table
        Template coefficients for those fibers, containing
        'id_fib' and 'rsp'.
    method : str
        Interpolation method for interp2d_scattered.
        Defaults to ``'spline'``.
    smoothing : float
        Interpolation smoothing parameter.
        Defaults to ``0``.
    decimals : int
        Number of decimals for interpolated coefficients.
        Defaults to ``4``.
    verbose : bool
        Print progress information.
        Defaults to ``False``.

    tab_PT : astropy.table.Table
        Pointing table aligned with the input data rows.
    min_spline_points : int
        Minimum number of source fibers for the thin-plate spline (see
        ``interpolate_stellar_field``). Defaults to ``10``.
    k : int
        Number of nearest source fibers in the inverse-distance weights. Defaults to ``4``.
    power : float
        Exponent of the inverse-distance weights. Defaults to ``2.0``.

    Returns
    -------
    tab_rsp_interp : astropy.table.Table
        Interpolated RSP properties, one row per target fiber.
    tab_coeffs_interp : astropy.table.Table
        Interpolated coefficients, one row per fiber/template.

    Raises
    ------
    ValueError
        Reported for ``Source and target tables must not be empty``, ``tab_PT_st and
        tab_rsp_st must describe the same fibers``, ``Duplicate id_fib values in
        tab_rsp_st``, ``f'Incomplete or duplicate coefficients for RSP {i_rsp}'``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    # ---------------------------------------------------------
    # 1. Select target fibers
    # ---------------------------------------------------------


    n_fibers = len(tab_PT)
    n_st = len(tab_rsp_st)

    if n_fibers == 0 or n_st == 0:
        raise ValueError("Source and target tables must not be empty")

    # ---------------------------------------------------------
    # 2. Align source pointing table with tab_rsp_st
    # ---------------------------------------------------------

    if len(tab_PT_st) != n_st:
        raise ValueError(
            "tab_PT_st and tab_rsp_st must describe the same fibers"
        )

    source_ids = np.asarray(tab_rsp_st['id_fib'], dtype=int)

    if len(np.unique(source_ids)) != n_st:
        raise ValueError("Duplicate id_fib values in tab_rsp_st")

    if 'id' in tab_PT_st.colnames and 'id' in tab_rsp_st.colnames:

        lookup = {
            str(v): i for i, v in enumerate(tab_PT_st['id'])
        }

        source_order = [
            lookup[str(v)] for v in tab_rsp_st['id']
        ]

    elif 'id_fib' in tab_PT_st.colnames:

        lookup = {
            int(v): i for i, v in enumerate(tab_PT_st['id_fib'])
        }

        source_order = [
            lookup[int(v)] for v in source_ids
        ]

    else:
        # Assume that the two tables have the same row order
        source_order = np.arange(n_st)

    ra_st = np.asarray(tab_PT_st['ra'][source_order], dtype=float)
    dec_st = np.asarray(tab_PT_st['dec'][source_order], dtype=float)

    ra_target = np.asarray(tab_PT['ra'], dtype=float)
    dec_target = np.asarray(tab_PT['dec'], dtype=float)

    # ---------------------------------------------------------
    # 3. Interpolation helper
    # ---------------------------------------------------------

    def interpolate(values):
        """Interpolate one sampled stellar quantity.

        The result aligns with the full pointing table.

        Parameters
        ----------
        values : array-like, shape (n_source,)
            One quantity measured at the stellar-fit fibers.

        Returns
        -------
        numpy.ndarray, shape (n_target,)
            ``interpolate_stellar_field`` result at every target fiber.
        """
        return interpolate_stellar_field(
            ra_st,
            dec_st,
            values,
            ra_target,
            dec_target,
            min_spline_points=min_spline_points,
            k=k,
            power=power,
            method=method,
            smoothing=smoothing,
            verbose=verbose
        )

    def interpolate_many(values):
        """Interpolate values from selected bright fibers to all fibers.

        Older helper kept inside ``interpolate_rsp_coeffs`` but not called: ``interp2d_scattered`` when
        enough valid points are available, otherwise nearest neighbour.

        Parameters
        ----------
        values : array-like, shape (n_source,)
            One quantity measured at the stellar-fit fibers.

        Returns
        -------
        numpy.ndarray, shape (n_target,)
            Interpolated values; all NaN when no source value is valid.

        Notes
        -----
        May print progress, diagnostics, or the result to the terminal.
        """



        values = np.ma.asarray(values, dtype=float).filled(np.nan)

        valid = (
            np.isfinite(ra_st) &
            np.isfinite(dec_st) &
            np.isfinite(values)
        )

        n_valid = np.count_nonzero(valid)

        if n_valid == 0:
            return np.full(n_fibers, np.nan)

        # Source coordinates and values
        points = np.column_stack((
            ra_st[valid],
            dec_st[valid]
        ))
        data = values[valid]

        # Combine duplicate coordinates by averaging their values
        points_unique, inverse = np.unique(
            points, axis=0, return_inverse=True
        )

        data_unique = (
            np.bincount(inverse, weights=data) /
            np.bincount(inverse)
        )

        n_unique = len(points_unique)

        # ---------------------------------------------------------
        # Standard 2D interpolation
        # ---------------------------------------------------------

        if n_unique >= 3:

            rank = np.linalg.matrix_rank(
                points_unique - points_unique.mean(axis=0)
            )

            if rank == 2:
                try:
                    return np.asarray(
                        interp2d_scattered(
                            points_unique[:, 0],
                            points_unique[:, 1],
                            data_unique,
                            ra_target,
                            dec_target,
                            method=method,
                            smoothing=smoothing
                        ),
                        dtype=float
                    ).reshape(-1)

                except (ValueError, np.linalg.LinAlgError) as exc:
                    if verbose:
                        print(f'# 2D interpolation failed: {exc}')

        # ---------------------------------------------------------
        # Fallback: nearest neighbor
        # ---------------------------------------------------------

        if verbose:
            print(
                f'# Using nearest neighbor: '
                f'{n_unique} distinct spatial points'
            )

        tree = cKDTree(points_unique)

        target_points = np.column_stack((
            ra_target, dec_target
        ))

        result = np.full(n_fibers, np.nan)

        valid_target = np.all(
            np.isfinite(target_points), axis=1
        )

        _, idx = tree.query(target_points[valid_target])

        result[valid_target] = data_unique[idx]

        return result



    def interpolate_only_good(values):

        """Interpolate the valid samples of one stellar quantity.

        Older helper kept inside ``interpolate_rsp_coeffs`` but not called.

        Parameters
        ----------
        values : array-like, shape (n_source,)
            One quantity measured at the stellar-fit fibers.

        Returns
        -------
        numpy.ndarray, shape (n_target,)
            Interpolated values; all NaN when no source value is valid.

        Raises
        ------
        ValueError
            Reported for ``Unexpected interpolation output size``.
        """
        values = np.ma.asarray(
            values, dtype=float
        ).filled(np.nan)

        valid = (
            np.isfinite(ra_st) &
            np.isfinite(dec_st) &
            np.isfinite(values)
        )

        if not np.any(valid):
            return np.full(n_fibers, np.nan)

        result = interp2d_scattered(
            ra_st[valid],
            dec_st[valid],
            values[valid],
            ra_target,
            dec_target,
            method=method,
            smoothing=smoothing
        )

        result = np.asarray(result, dtype=float).reshape(-1)

        if len(result) != n_fibers:
            raise ValueError("Unexpected interpolation output size")

        return result

    # ---------------------------------------------------------
    # 4. Interpolate RSP properties
    # ---------------------------------------------------------

    error_weight_cache = {}  # Same source geometry across RSP/COEFFS errors
    tab_rsp_interp = Table()

    tab_rsp_interp['id_fib'] = np.arange(
        n_fibers, dtype=int
    )

    if 'id' in tab_PT.colnames:
        tab_rsp_interp['id'] = tab_PT['id']

    skip_rsp = {'id_fib', 'id', 'ID', 'fiberid'}

    for col in tab_rsp_st.colnames:

        if col in skip_rsp:
            continue
        if col in CCF_COLUMNS:
            tab_rsp_interp[col] = np.full(n_fibers, np.nan)
            continue

        if verbose:
            print(f'# Interpolating RSP: {col}')

        # Formal uncertainties require variance propagation, not ordinary
        # interpolation of their numerical error values.
        if col.startswith('e_') and col[2:] in tab_rsp_st.colnames:
            tab_rsp_interp[col] = propagate_stellar_field_errors(
                ra_st, dec_st, tab_rsp_st[col[2:]], tab_rsp_st[col],
                ra_target, dec_target, min_spline_points=min_spline_points,
                k=k, power=power, method=method, smoothing=smoothing,
                verbose=verbose, weight_cache=error_weight_cache
            )
        else:
            tab_rsp_interp[col] = interpolate(tab_rsp_st[col])

    # ---------------------------------------------------------
    # 5. Identify available RSP templates
    # ---------------------------------------------------------

    templates = np.sort(
        np.unique(np.asarray(tab_coeffs_st['rsp'], dtype=int))
    )

    n_templates = len(templates)

    if verbose:
        print(f'# Stellar fibers: {n_st}')
        print(f'# Target fibers: {n_fibers}')
        print(f'# RSP templates: {n_templates}')

    # ---------------------------------------------------------
    # 6. Initialize coefficient table
    # ---------------------------------------------------------

    # Fiber-major ordering:
    # fiber 0: templates 0 ... N-1
    # fiber 1: templates 0 ... N-1
    # ...

    tab_coeffs_interp = Table()

    tab_coeffs_interp['id_fib'] = np.repeat(
        np.arange(n_fibers, dtype=int),
        n_templates
    )

    tab_coeffs_interp['rsp'] = np.tile(
        templates, n_fibers
    )

    if 'id' in tab_PT.colnames:
        tab_coeffs_interp['id'] = np.repeat(
            np.asarray(tab_PT['id']),
            n_templates
        )

    coeff_cols = [
        col for col in tab_coeffs_st.colnames
        if col not in ('id_fib', 'rsp', 'id', 'ID', 'fiberid')
    ]

    for col in coeff_cols:
        tab_coeffs_interp[col] = np.full(
            n_fibers * n_templates,
            np.nan,
            dtype=float
        )

    # ---------------------------------------------------------
    # 7. Interpolate coefficients template by template
    # ---------------------------------------------------------

    input_rsp = np.asarray(tab_coeffs_st['rsp'], dtype=int)
    input_fib = np.asarray(tab_coeffs_st['id_fib'], dtype=int)

    for j, i_rsp in enumerate(templates):

        mask_rsp = input_rsp == i_rsp
        indices = np.flatnonzero(mask_rsp)

        # Locate source fiber IDs for this template
        coeff_ids = input_fib[indices]

        if len(coeff_ids) != n_st or len(np.unique(coeff_ids)) != n_st:
            raise ValueError(
                f'Incomplete or duplicate coefficients for RSP {i_rsp}'
            )

        lookup = {
            int(fid): idx
            for fid, idx in zip(coeff_ids, indices)
        }

        # Align coefficients with the source RSP table
        ordered_indices = [
            lookup[int(fid)] for fid in source_ids
        ]

        # Positions of this template in the output table
        output_indices = (
            np.arange(n_fibers) * n_templates + j
        )

        for col in coeff_cols:

            if col.startswith('e_') and col[2:] in coeff_cols:
                # Keep precision of propagated errors: decimal rounding can
                # erase a physically meaningful small uncertainty.
                values = propagate_stellar_field_errors(
                    ra_st, dec_st,
                    tab_coeffs_st[col[2:]][ordered_indices],
                    tab_coeffs_st[col][ordered_indices],
                    ra_target, dec_target,
                    min_spline_points=min_spline_points,
                    k=k, power=power, method=method,
                    smoothing=smoothing, verbose=verbose,
                    weight_cache=error_weight_cache
                )
                tab_coeffs_interp[col][output_indices] = values
            else:
                values = interpolate(tab_coeffs_st[col][ordered_indices])
                tab_coeffs_interp[col][output_indices] = (
                    np.around(values, decimals=decimals)
                )

        if verbose:
            print(
                f'# Interpolated template {j + 1}/{n_templates}: '
                f'RSP {i_rsp}'
            )

    return tab_rsp_interp, tab_coeffs_interp



def preserve_rsp_coeffs_samples(
    tab_PT_st,
    tab_rsp_st,
    tab_coeffs_st,
    tab_PT,
    tab_rsp_interp,
    tab_coeffs_interp,
):
    """Preserve measured RSP and coefficient values at sampled fibers.

    Assumes tab_rsp_st and tab_PT_st have the same row order unless tab_rsp_st has an 'id' column.

    Matches target fibers through pt_table['id'], and matches coefficient rows through ('id_fib',
    'rsp').

    Returns copies of both interpolated tables.

    Parameters
    ----------
    tab_PT_st : astropy.table.Table
        Pointing metadata for the retained stellar-fit fibers.
    tab_rsp_st : astropy.table.Table
        Stellar population results measured at the stellar-fit fibers.
    tab_coeffs_st : astropy.table.Table
        Template coefficients measured at the stellar-fit fibers.
    tab_PT : astropy.table.Table
        Pointing table aligned with the input data rows.
    tab_rsp_interp : astropy.table.Table
        Interpolated RSP table from ``interpolate_rsp_coeffs``, one row per fiber of ``tab_PT``.
    tab_coeffs_interp : astropy.table.Table
        Interpolated COEFFS table from ``interpolate_rsp_coeffs``.

    Returns
    -------
    tuple of astropy.table.Table
        Updated RSP and coefficient tables containing the measured values at the original
        sample positions.

    Raises
    ------
    ValueError
        Reported for ``Target table and interpolated RSP row counts differ``, ``Duplicate
        IDs in target pointing table``, ``Cannot align source tables by row order``,
        ``f'Cannot align sampled fiber {key}'``, ``f'Missing target RSP template
        {template}'``.

    Notes
    -----
    May modify ``tab_coeffs_interp``, ``tab_rsp_interp`` in place.
    """

    tab_rsp_interp = tab_rsp_interp.copy()
    tab_coeffs_interp = tab_coeffs_interp.copy()

    # Target fiber table in the same order as the interpolation
    tab_target = tab_PT.copy()

    if len(tab_target) != len(tab_rsp_interp):
        raise ValueError("Target table and interpolated RSP row counts differ")

    # Map original fiber IDs to target positions
    target_map = {
        str(fid): i
        for i, fid in enumerate(tab_target['id'])
    }

    if len(target_map) != len(tab_target):
        raise ValueError("Duplicate IDs in target pointing table")

    # Map fitted RSP rows to source pointing-table rows
    if 'id' in tab_rsp_st.colnames:
        rsp_map = {
            str(fid): i
            for i, fid in enumerate(tab_rsp_st['id'])
        }
    else:
        if len(tab_rsp_st) != len(tab_PT_st):
            raise ValueError(
                "Cannot align source tables by row order"
            )

        rsp_map = {
            str(fid): i
            for i, fid in enumerate(tab_PT_st['id'])
        }

    rsp_cols = [
        col for col in tab_rsp_st.colnames
        if col in tab_rsp_interp.colnames
        and col not in ('id', 'id_fib', 'ID', 'fiberid')
    ]

    coeff_cols = [
        col for col in tab_coeffs_st.colnames
        if col in tab_coeffs_interp.colnames
        and col not in ('id', 'id_fib', 'rsp', 'ID', 'fiberid')
    ]

    source_coeff_fib = np.asarray(
        tab_coeffs_st['id_fib'], dtype=int
    )
    source_coeff_rsp = np.asarray(
        tab_coeffs_st['rsp'], dtype=int
    )

    target_coeff_fib = np.asarray(
        tab_coeffs_interp['id_fib'], dtype=int
    )
    target_coeff_rsp = np.asarray(
        tab_coeffs_interp['rsp'], dtype=int
    )

    for fid in tab_PT_st['id']:

        key = str(fid)

        if key not in target_map or key not in rsp_map:
            raise ValueError(f"Cannot align sampled fiber {key}")

        i_target = target_map[key]
        i_source = rsp_map[key]

        # Restore measured RSP properties
        for col in rsp_cols:
            tab_rsp_interp[col][i_target] = (
                tab_rsp_st[col][i_source]
            )

        # Restore measured coefficients, template by template
        source_fib = int(tab_rsp_st['id_fib'][i_source])

        src_rows = np.flatnonzero(
            source_coeff_fib == source_fib
        )
        dst_rows = np.flatnonzero(
            target_coeff_fib == i_target
        )

        dst_by_rsp = {
            target_coeff_rsp[j]: j for j in dst_rows
        }

        for j_source in src_rows:

            template = source_coeff_rsp[j_source]

            if template not in dst_by_rsp:
                raise ValueError(
                    f"Missing target RSP template {template}"
                )

            j_target = dst_by_rsp[template]

            for col in coeff_cols:
                tab_coeffs_interp[col][j_target] = (
                    tab_coeffs_st[col][j_source]
                )

    return tab_rsp_interp, tab_coeffs_interp



def interpolate_stellar_field(
    ra_st, dec_st, values, ra_target, dec_target,
    min_spline_points=10, k=4, power=2.0,
    method="spline", smoothing=0.0, verbose=False,
):
    """Interpolate a stellar quantity with sparse-sample IDW fallback.

    Sparse sources (<min_spline_points), degenerate geometry, and points outside the source convex
    hull use inverse-distance weights. Within a well-sampled 2D convex hull, use
    interp2d_scattered(). Values are exact at coincident valid source coordinates.

    Parameters
    ----------
    ra_st : array-like
        Sky right ascension of the interpolation samples in degrees, shape (n_source,).
    dec_st : array-like
        Sky declination of the interpolation samples in degrees, shape (n_source,).
    values : array-like, shape (n_source,)
        Quantity measured at the stellar-fit fibers (masked entries become NaN and are ignored).
    ra_target : array-like
        Sky right ascension of the requested positions in degrees, shape (n_target,).
    dec_target : array-like
        Sky declination of the requested positions in degrees, shape (n_target,).
    min_spline_points : int
        Minimum number of valid source fibers for the thin-plate spline inside their convex
        hull. Defaults to ``10``.
    k : int
        Number of nearest source fibers in the inverse-distance weights; must be at least 1.
        Defaults to ``4``.
    power : float
        Exponent of the inverse-distance weights; must be positive. Defaults to ``2.0``.
    method : str
        ``'spline'`` replaces the inverse-distance estimate inside the hull by the thin-plate
        spline of ``interp2d_scattered``; any other value keeps inverse-distance weights
        everywhere. Defaults to ``'spline'``.
    smoothing : float
        Smoothing parameter of the thin-plate spline; 0 interpolates exactly. Defaults to
        ``0.0``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.

    Returns
    -------
    result : numpy.ndarray, shape (n_target,)
        Interpolated value at each target position (exactly the source value at coincident
        positions); NaN where the target coordinates are not finite.

    Raises
    ------
    ValueError
        Reported for ``Source coordinates and values must be 1D, equal-length``, ``Target
        RA and Dec must be 1D, equal-length``, ``k must be positive and power must be >
        0``, ``Unexpected spline output length``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    ra_st = np.asarray(ra_st, dtype=float)
    dec_st = np.asarray(dec_st, dtype=float)
    values = np.ma.asarray(values, dtype=float).filled(np.nan)
    ra_target = np.asarray(ra_target, dtype=float)
    dec_target = np.asarray(dec_target, dtype=float)

    if ra_st.ndim != 1 or not (ra_st.shape == dec_st.shape == values.shape):
        raise ValueError('Source coordinates and values must be 1D, equal-length')
    if ra_target.shape != dec_target.shape or ra_target.ndim != 1:
        raise ValueError('Target RA and Dec must be 1D, equal-length')
    if k < 1 or power <= 0:
        raise ValueError('k must be positive and power must be > 0')

    result = np.full(len(ra_target), np.nan, dtype=float)
    valid = np.isfinite(ra_st) & np.isfinite(dec_st) & np.isfinite(values)
    if not np.any(valid):
        return result

    # Locally project RA with cos(Dec) to use meaningful angular distances.
    ra0 = ra_st[valid][0]
    dec0 = float(np.median(dec_st[valid]))
    cos_dec0 = np.cos(np.deg2rad(dec0))

    def project(ra, dec):
        """Project sky positions onto the local interpolation plane.

        RA offsets are cosine-scaled relative to the reference declination.

        Parameters
        ----------
        ra : float or array-like
            Right ascension in degrees.
        dec : float or array-like
            Declination in degrees.

        Returns
        -------
        numpy.ndarray, shape (n, 2)
            Offsets in degrees: RA offset (wrapped to ±180°) times cos(dec0), and Dec offset.
        """
        dra = (ra - ra0 + 180.0) % 360.0 - 180.0
        return np.column_stack((dra * cos_dec0, dec - dec0))

    xy_source = project(ra_st[valid], dec_st[valid])
    z = values[valid]

    # Repeated sky coordinates cannot be distinguished by interpolation.
    xy_source, inv = np.unique(xy_source, axis=0, return_inverse=True)
    z = np.bincount(inv, weights=z) / np.bincount(inv)
    n_source = len(z)

    valid_target = np.isfinite(ra_target) & np.isfinite(dec_target)
    if not np.any(valid_target):
        return result
    xy_target = project(ra_target[valid_target], dec_target[valid_target])

    # Robust IDW for any number of valid sampled fibers, including one.
    tree = cKDTree(xy_source)
    n_near = min(int(k), n_source)
    distance, indices = tree.query(xy_target, k=n_near)
    distance = np.asarray(distance).reshape(-1, n_near)
    indices = np.asarray(indices).reshape(-1, n_near)

    weights = 1.0 / np.maximum(distance, 1e-12)**power
    interpolated = np.sum(weights * z[indices], axis=1) / weights.sum(axis=1)
    exact = distance[:, 0] < 1e-10
    interpolated[exact] = z[indices[exact, 0]]

    # Use the existing spline only for well-sampled 2D geometry, inside hull.
    if method == 'spline' and n_source >= min_spline_points:
        centered = xy_source - xy_source.mean(axis=0)
        if np.linalg.matrix_rank(centered) == 2:
            try:
                hull = Delaunay(xy_source)
                inside = hull.find_simplex(xy_target) >= 0
                inside_indices = np.flatnonzero(inside)
                if len(inside_indices):
                    smooth_values = np.asarray(
                        interp2d_scattered(
                            xy_source[:, 0], xy_source[:, 1], z,
                            xy_target[inside, 0], xy_target[inside, 1],
                            method=method, smoothing=smoothing,
                        ), dtype=float
                    ).reshape(-1)
                    if len(smooth_values) != len(inside_indices):
                        raise ValueError('Unexpected spline output length')
                    good = np.isfinite(smooth_values)
                    interpolated[inside_indices[good]] = smooth_values[good]
            except (ValueError, RuntimeError, np.linalg.LinAlgError, QhullError) as exc:
                if verbose:
                    print(f'# 2D spline unavailable; using IDW: {exc}')

    # Enforce exact recovery at observed source coordinates.
    interpolated[exact] = z[indices[exact, 0]]
    result[valid_target] = interpolated
    return result





###############################################################################
# MAIN script. Uses the entries from commands lines: Depcreated since version #
###############################################################################

# Expose the original dap.py module-level API to the command-line facade.
# This includes private helper names and imported constants used by _dap_yaml.
# Do not export Python's intrinsic module metadata.
__all__ = tuple(name for name in globals() if name not in {
    '__name__', '__file__', '__package__', '__builtins__',
    '__cached__', '__loader__', '__spec__', '__doc__',
})
