"""Spectral fitting, FITS readers, and diagnostic plotting utilities.

The DAP and downstream tools use these routines to read spectra and products, estimate
kinematics, combine tables, and display results.
"""

import io
import sys
import warnings
import itertools
import numpy as np
from astropy.io import fits, ascii
from copy import deepcopy as copy
from os.path import basename, isfile
import os
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from astropy.io.fits.verify import VerifyWarning

import matplotlib
from matplotlib import use as mpl_use
mpl_use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from lvmdap.pyFIT3D.common.stats import median_filter as st_median_filter
from lvmdap.pyFIT3D.common.stats import hyperbolic_fit_par, std_m, pdl_stats, _STATS_POS
from lvmdap.pyFIT3D.common.io import trim_waves, get_data_from_fits, get_wave_from_header
from lvmdap.pyFIT3D.common.constants import __c__, __sigma_to_FWHM__
from lvmdap.pyFIT3D.common.io import output_spectra, array_to_fits, write_img_header, print_verbose
from lvmdap.pyFIT3D.common.constants import __Hubble_constant__, __Omega_matter__, __Omega_Lambda__
from lvmdap.pyFIT3D.common.constants import __solar_luminosity__, __solar_metallicity__, _figsize_default
from lvmdap.pyFIT3D.common.tools import peak_finder

from astropy.table import Table,join
from astropy.table import vstack as vstack_table
from lvmdap.cmaps_CLC import vel_map_CLC
import re
from collections import Counter

import math
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colors as mpl_colors

from matplotlib import rcParams as rc

from scipy.ndimage import gaussian_filter1d, median_filter

from astropy.convolution import convolve
#from scipy.ndimage import generic_filter

from numpy.polynomial.legendre import Legendre

from scipy.interpolate import UnivariateSpline

from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator,    RBFInterpolator

from packaging.version import Version, InvalidVersion

#from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
#
# Fit emission line systems given emission lines
#

#import numpy as np
#import matplotlib.pyplot as plt

from lvmdap.pyFIT3D.common.gas_tools import (
    fit_elines_main,
    ConfigEmissionModel,
)
from lvmdap.pyFIT3D.common.constants import (
    _MODELS_ELINE_PAR,
    __n_models_params__,
    __c__,
)


class InsufficientEmissionLineDataError(ValueError):
    """A line fitting window lacks the samples needed for a measurement.

    Raised by ``fit_emission_line_system`` when the fitting window has fewer than five valid
    samples, no positive errors, or no valid data around a line. ``dap_core`` catches it so that the
    affected line or cluster is stored as NaN instead of stopping the fiber or the pointing.
    """


def emission_line_data_issue(wl, flux, eflux, line_wavelengths,
                             redshift, fit_padding=25.0, error_scale=0.5,
                             local_window=50.0):
    """Return the existing FIT3D data-validation failure, or None.

    No extra masks or scientific cuts are introduced. This mirrors the checks made by
    fit_emission_line_system before constructing the model.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    flux : array-like
        Flux density in the working units of the fit.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    line_wavelengths : array-like
        Rest-frame wavelengths of the requested lines in Å.
    redshift : float
        Dimensionless redshift used to relate rest and observed wavelengths.
    fit_padding : float
        Padding in Å around the fitted line wavelengths. Defaults to ``25.0``.
    error_scale : float
        Factor applied to ``eflux`` before testing for positive errors, matching the value given
        to ``fit_emission_line_system``. Defaults to ``0.5``.
    local_window : float
        Width parameter in Å for the local data window. Defaults to ``50.0``.

    Returns
    -------
    str or None
        Message describing why the cluster cannot be fitted (too few valid samples in the
        window, no positive errors, or no data within ``local_window`` Å of a line), or None
        when the data are usable.
    """
    observed = np.asarray(line_wavelengths, dtype=float) * (1.0 + redshift)
    w_min = np.min(observed) - fit_padding
    w_max = np.max(observed) + fit_padding
    valid = ((wl > w_min) & (wl < w_max) & np.isfinite(wl) &
             np.isfinite(flux) & np.isfinite(eflux))
    if np.count_nonzero(valid) < 5:
        return (f"Insufficient valid data between {w_min:.2f} and "
                f"{w_max:.2f} Angstrom.")
    errors = error_scale * np.abs(eflux[valid])
    if not np.any(np.isfinite(errors) & (errors > 0)):
        return "eflux does not contain positive uncertainties."
    for rest_wl, obs_wl in zip(line_wavelengths, observed):
        local = ((wl > obs_wl - local_window) &
                 (wl < obs_wl + local_window) & np.isfinite(flux))
        if not np.any(local):
            return f"No valid data around the line at {rest_wl:.2f} Angstrom."
    return None


def fit_emission_line_system(
    wl,
    flux,
    eflux,
    line_wavelengths,
    redshift=0.0,
    velocity_range=200.0,
    fit_padding=25.0,
    local_window=50.0,
    sigma_guess=1.2,
    sigma_bounds=(0.5, 2.0),
    error_scale=0.5,
    tie_kinematics=True,
    add_background=True,
    chi_goal=1.0,
    chi_step=0.05,
    n_mc=30,
    n_loops=15,
    run_mode="both",
    redefine_max=True,
    max_factor=2.0,
    redefine_min=True,
    min_factor=0.012,
    fine_search=False,
    scale_ini=0.15,
    plot=False,
    ax=None,
    bg_order=2,
    verbose=False,
    initial_velocity=None,
    fixed_velocity=False,
    bad_pixel_mask=None,
):
    """Fit a system of emission lines using pyFIT3D.

    Called by ``dap_core`` for the Ca H and K absorption-velocity fit and for every PM cluster
    fitted with FIT3D (integrated and per fiber, including the second 'recovery' fit). It builds a
    FIT3D ``ConfigEmissionModel`` with one Gaussian per line (shared velocity and width when
    ``tie_kinematics``) plus an optional polynomial background, applies the redshift-centred
    velocity bounds and sigma bounds, and runs ``fit_elines_main`` on the masked window.

    Parameters
    ----------
    wl : array-like
        Observed wavelength array.

    flux : array-like
        Flux array. It must have the same shape as ``wl``.

    eflux : array-like
        One-sigma flux uncertainty. It must have the same shape as ``wl``.

    line_wavelengths : array-like
        Rest-frame central wavelengths of the lines to fit.

    redshift : float, optional
        Initial redshift of the emission-line system.
        Defaults to ``0.0``.

    velocity_range : float, optional
        Allowed velocity interval around ``redshift * c``, in km/s.
        Defaults to ``200.0``.
    initial_velocity : float or None, optional
        Alternative initial velocity in km/s, clipped to the existing bounds.
        Does not move the fitted interval, permitted velocity range, or data.
        Defaults to ``None``.

    fit_padding : float, optional
        Wavelength padding added before the first line and after the last
        line when defining the fitted interval, in Angstrom.
        Defaults to ``25.0``.

    local_window : float, optional
        Half-width of the interval used to estimate the initial flux of
        each line, in Angstrom.
        Defaults to ``50.0``.

    sigma_guess : float, optional
        Initial Gaussian sigma, in Angstrom.
        Defaults to ``1.2``.

    sigma_bounds : tuple of float, optional
        Minimum and maximum allowed Gaussian sigma, in Angstrom.
        Defaults to ``(0.5, 2.0)``.

    error_scale : float, optional
        Multiplicative factor applied to ``eflux``. The original cells
        used ``0.5 * abs(eflux)``.
        Defaults to ``0.5``.

    tie_kinematics : bool, optional
        When True, all lines share the same velocity and sigma.
        Defaults to ``True``.

    add_background : bool, optional
        Add a first-order polynomial background.
        Defaults to ``True``.

    chi_goal, chi_step : float, optional
        Parameters passed to ``ConfigEmissionModel``.
        Defaults are ``chi_goal`` = ``1.0``, ``chi_step`` = ``0.05``.

    n_mc, n_loops : int, optional
        Number of Monte Carlo iterations and fitting loops.
        Defaults are ``n_mc`` = ``30``, ``n_loops`` = ``15``.

    run_mode : {"RND", "LM", "both"}, optional
        pyFIT3D fitting mode.
        Defaults to ``'both'``.

    redefine_max, redefine_min : bool, optional
        Allow pyFIT3D to redefine the line-flux boundaries.
        Defaults are ``redefine_max`` = ``True``, ``redefine_min`` = ``True``.

    max_factor, min_factor : float, optional
        Factors used when redefining the flux boundaries.
        Defaults are ``max_factor`` = ``2.0``, ``min_factor`` = ``0.012``.

    fine_search : bool, optional
        Activate the pyFIT3D fine search.
        Defaults to ``False``.

    scale_ini : float, optional
        Initial scale used by the fitting algorithm.
        Defaults to ``0.15``.

    plot : bool, optional
        Plot the input spectrum and fitted model.
        Defaults to ``False``.

    ax : matplotlib.axes.Axes, optional
        Existing axis on which to draw the result.
        Defaults to ``None``.

    bg_order : int
        Background model: 0 = no background, 1 = constant, 2 = constant plus linear term.
        Defaults to ``2``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.
    fixed_velocity : bool
        If True, the velocity is held at the value implied by ``redshift`` (not fitted).
        Defaults to ``False``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.

    Returns
    -------
    result : dict
        Dictionary containing:

        ``fit``
            Result returned by ``fit_elines_main``.

        ``config``
            Generated ``ConfigEmissionModel``.

        ``mask``
            Boolean mask applied to the original arrays.

        ``wavelength``
            Wavelength array passed to the fit.

        ``flux``
            Flux array passed to the fit.

        ``eflux``
            Effective uncertainty passed to the fit.

        ``figure``, ``axis``
            Matplotlib objects, or None when ``plot=False``.

    Raises
    ------
    ValueError
        Reported for ``wl, flux, and eflux must be one-dimensional arrays.``, ``wl, flux,
        and eflux must have the same shape.``, ``line_wavelengths must contain at least one
        wavelength.``, ``line_wavelengths contains non-finite values.``, ``velocity_range
        must be greater than zero.``, ``sigma_bounds must satisfy 0 < minimum < maximum.``,
        ``bad_pixel_mask must have the same shape as wl``, ``initial_velocity must be
        finite``.
    InsufficientEmissionLineDataError
        Reported for ``f'Insufficient valid data between {w_min:.2f} and {w_max:.2f}
        Angstrom.'``, ``eflux does not contain positive uncertainties.``, ``f'No valid data
        around the line at {rest_wl:.2f} Angstrom.'``.
    """

    # --------------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------------
    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    line_wavelengths = np.asarray(line_wavelengths, dtype=float)
    if (bg_order==0):
        add_background=False
    if wl.ndim != 1 or flux.ndim != 1 or eflux.ndim != 1:
        raise ValueError("wl, flux, and eflux must be one-dimensional arrays.")

    if not (wl.shape == flux.shape == eflux.shape):
        raise ValueError("wl, flux, and eflux must have the same shape.")

    if line_wavelengths.ndim != 1 or line_wavelengths.size == 0:
        raise ValueError(
            "line_wavelengths must contain at least one wavelength."
        )

    if not np.all(np.isfinite(line_wavelengths)):
        raise ValueError("line_wavelengths contains non-finite values.")

    if velocity_range <= 0:
        raise ValueError("velocity_range must be greater than zero.")

    if sigma_bounds[0] <= 0 or sigma_bounds[1] <= sigma_bounds[0]:
        raise ValueError(
            "sigma_bounds must satisfy 0 < minimum < maximum."
        )

    # Sorting is important because linked models refer to the
    # immediately preceding model.
    line_wavelengths = np.sort(line_wavelengths)

    bad = (np.zeros(wl.shape, dtype=bool) if bad_pixel_mask is None
           else np.asarray(bad_pixel_mask, dtype=bool))
    if bad.shape != wl.shape:
        raise ValueError('bad_pixel_mask must have the same shape as wl')

    # Approximate observed positions, used only to select the data.
    observed_line_wavelengths = line_wavelengths * (1.0 + redshift)

    w_min = np.min(observed_line_wavelengths) - fit_padding
    w_max = np.max(observed_line_wavelengths) + fit_padding

    fit_mask = (
        ~bad
        & (wl > w_min)
        & (wl < w_max)
        & np.isfinite(wl)
        & np.isfinite(flux)
        & np.isfinite(eflux)
    )

    if np.count_nonzero(fit_mask) < 5:
        raise InsufficientEmissionLineDataError(
            f"Insufficient valid data between {w_min:.2f} and "
            f"{w_max:.2f} Angstrom."
        )

    fit_wl = wl[fit_mask]
    fit_flux = flux[fit_mask]
    fit_eflux = error_scale * np.abs(eflux[fit_mask])

    # Replace zero or invalid uncertainties with a representative
    # positive value.
    valid_errors = fit_eflux[
        np.isfinite(fit_eflux) & (fit_eflux > 0)
    ]

    if valid_errors.size == 0:
        raise InsufficientEmissionLineDataError("eflux does not contain positive uncertainties.")

    representative_error = np.nanmedian(valid_errors)

    fit_eflux = np.where(
        np.isfinite(fit_eflux) & (fit_eflux > 0),
        fit_eflux,
        representative_error,
    )

    # --------------------------------------------------------------
    # pyFIT3D parameter indices
    # --------------------------------------------------------------
    i_wave = _MODELS_ELINE_PAR["central_wavelength"]
    i_flux = _MODELS_ELINE_PAR["flux"]
    i_sigma = _MODELS_ELINE_PAR["sigma"]
    i_v0 = _MODELS_ELINE_PAR["v0"]

    central_velocity = redshift * __c__
    # An optional alternate initial velocity changes only the FIT3D starting
    # point, never the redshift-centered velocity bounds or fitting window.
    if fixed_velocity:
        velocity_guess = central_velocity
    elif initial_velocity is None:
        velocity_guess = central_velocity
    else:
        velocity_guess = float(initial_velocity)
        if not np.isfinite(velocity_guess):
            raise ValueError('initial_velocity must be finite')
        velocity_guess = np.clip(
            velocity_guess,
            central_velocity - velocity_range,
            central_velocity + velocity_range,
        )

    config_model = ConfigEmissionModel(
        filename=None,
        chi_goal=chi_goal,
        chi_step=chi_step,
    )

    # --------------------------------------------------------------
    # Add the emission-line models
    # --------------------------------------------------------------
    for line_number, (rest_wl, observed_wl) in enumerate(
        zip(line_wavelengths, observed_line_wavelengths)
    ):
        local_mask = (
            ~bad
            & (wl > observed_wl - local_window)
            & (wl < observed_wl + local_window)
            & np.isfinite(flux)
        )

        local_flux = flux[local_mask]

        if local_flux.size == 0:
            raise InsufficientEmissionLineDataError(
                f"No valid data around the line at {rest_wl:.2f} Angstrom."
            )

        local_max = np.nanmax(local_flux)
        local_min = np.nanmin(local_flux)
        local_scale = max(
            np.abs(local_max),
            np.abs(local_min),
            np.nanstd(local_flux),
            np.finfo(float).eps,
        )

        # Preserve the original boundary prescription where possible,
        # while ensuring that the interval is valid.
        flux_bound_0 = local_min
        flux_bound_1 = 1.5 * local_max

        flux_lower = min(flux_bound_0, flux_bound_1)
        flux_upper = max(flux_bound_0, flux_bound_1)

        if np.isclose(flux_lower, flux_upper):
            flux_lower -= local_scale
            flux_upper += local_scale

        flux_guess = np.clip(
            local_max,
            flux_lower,
            flux_upper,
        )

        guess = np.zeros(__n_models_params__, dtype=float)
        pars_0 = np.zeros(__n_models_params__, dtype=float)
        pars_1 = np.zeros(__n_models_params__, dtype=float)
        links = -np.ones(__n_models_params__, dtype=int)
        to_fit = np.zeros(__n_models_params__, dtype=bool)

        # Rest-frame central wavelength remains fixed.
        guess[i_wave] = rest_wl

        guess[i_flux] = flux_guess
        pars_0[i_flux] = flux_lower
        pars_1[i_flux] = flux_upper
        to_fit[i_flux] = True

        if tie_kinematics and line_number > 0:
            # Same sigma as the preceding line:
            # sigma_current = 1 * sigma_previous.
            guess[i_sigma] = 1.0
            pars_0[i_sigma] = 1.0
            pars_1[i_sigma] = 1.0
            links[i_sigma] = 1
            to_fit[i_sigma] = True

            # Same velocity as the preceding line:
            # v_current = 0 + v_previous.
            guess[i_v0] = 0.0
            pars_0[i_v0] = 0.0
            pars_1[i_v0] = 0.0
            links[i_v0] = 1
            to_fit[i_v0] = True

        else:
            guess[i_sigma] = sigma_guess
            pars_0[i_sigma] = sigma_bounds[0]
            pars_1[i_sigma] = sigma_bounds[1]
            to_fit[i_sigma] = True

            guess[i_v0] = velocity_guess
            pars_0[i_v0] = central_velocity - velocity_range
            pars_1[i_v0] = central_velocity + velocity_range
            to_fit[i_v0] = not fixed_velocity

        config_model.add_model(
            model_type="eline",
            guess=guess,
            to_fit=to_fit,
            pars_0=pars_0,
            pars_1=pars_1,
            links=links,
        )

    # --------------------------------------------------------------
    # Add a first-order polynomial background
    # --------------------------------------------------------------
    if add_background:
        guess = np.zeros(__n_models_params__, dtype=float)
        pars_0 = np.zeros(__n_models_params__, dtype=float)
        pars_1 = np.zeros(__n_models_params__, dtype=float)
        links = -np.ones(__n_models_params__, dtype=int)
        to_fit = np.zeros(__n_models_params__, dtype=bool)

        flux_scale = max(
            np.abs(np.nanmin(fit_flux)),
            np.abs(np.nanmax(fit_flux)),
            np.nanstd(fit_flux),
            np.finfo(float).eps,
        )

        mean_wavelength = np.nanmean(fit_wl)

        # Constant coefficient.
        guess[0] = np.nanmedian(fit_flux)
        pars_0[0] = -1.5 * flux_scale
        pars_1[0] = 1.5 * flux_scale
        to_fit[0] = True

        # Linear coefficient.
        if (bg_order == 2):
            guess[1] = 0.0
            pars_0[1] = -1.5 * flux_scale / mean_wavelength
            pars_1[1] = 1.5 * flux_scale / mean_wavelength
            to_fit[1] = True

        config_model.add_model(
            model_type="poly1d",
            guess=guess,
            to_fit=to_fit,
            pars_0=pars_0,
            pars_1=pars_1,
            links=links,
        )

    # --------------------------------------------------------------
    # Perform the fit
    # --------------------------------------------------------------
    emission_line_fit = fit_elines_main(
        wavelength=fit_wl,
        flux=fit_flux,
        sigma_flux=fit_eflux,
        config=config_model,
        plot=0,
        n_MC=n_mc,
        n_loops=n_loops,
        redefine_max=redefine_max,
        max_factor=max_factor,
        redefine_min=redefine_min,
        min_factor=min_factor,
        run_mode=run_mode,
        fine_search=fine_search,
        scale_ini=scale_ini,
        verbose=verbose
    )

    # --------------------------------------------------------------
    # Optional plot
    # --------------------------------------------------------------
    figure = None

    if plot:
        if ax is None:
            figure, ax = plt.subplots(figsize=(16, 5))
        else:
            figure = ax.figure

        ax.plot(
            fit_wl,
            fit_flux,
            label="Data",
        )
        ax.plot(
            fit_wl,
            emission_line_fit.model,
            label="Model",
        )

        for observed_wl in observed_line_wavelengths:
            ax.axvline(
                observed_wl,
                linestyle=":",
                alpha=0.4,
            )

        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Flux")
        ax.legend()

        figure.tight_layout()

    return {
        "fit": emission_line_fit,
        "config": config_model,
        "mask": fit_mask,
        "wavelength": fit_wl,
        "flux": fit_flux,
        "eflux": fit_eflux,
        "figure": figure,
        "axis": ax if plot else None,
    }


warnings.simplefilter('ignore', category=VerifyWarning)

__indices__ = {
    'Hd':     [4083.500, 4122.250, 4041.600, 4079.750, 4128.500, 4161.000],
    'Hb':     [4847.875, 4876.625, 4827.875, 4847.875, 4876.625, 4891.625],
    'Mgb':    [5160.125, 5192.625, 5142.625, 5161.375, 5191.375, 5206.375],
    'Fe5270': [5245.650, 5285.650, 5233.150, 5248.150, 5285.650, 5318.150],
    'Fe5335': [5312.125, 5352.125, 5304.625, 5315.875, 5353.375, 5363.375],
    'D4000':  [4050.000, 4250.000, 3750.000, 3950.000, 0.000,    1.000],
    'Hdmod':  [4083.500, 4122.250, 4079,     4083,     4128.500, 4161.000],
    'Hg':     [4319.75,  4363.50,  4283.50,  4319.75,  4367.25,  4419.75]
}
_INDICES_POS_ = {
    'OL1': 0,
    'OL2': 1,
    'OLb1': 2,
    'OLb2': 3,
    'OLr1': 4,
    'OLr2': 5,
    'OLb': 6,
    'OLr': 7
}

__indices_sky_ = {
    'OI5577':  [5557, 5597, 5507, 5547, 5607, 5647],
    'NaID':    [5873, 5893, 5823, 5863, 5903, 5943],
    'OI6300':  [6280, 6320, 6230, 6270, 6330, 6370],
}


class scatter():
    """Draw a scatter plot with marker size in data units.

    The wrapper connects a resize callback to update marker areas when the axes resize.
    """
    def __init__(self,x,y,ax,size=1,**kwargs):
        """Create the scatter artist and register its resize callback.

        The wrapper saves the figure, axes and data-unit marker size.

        Parameters
        ----------
        x : array-like
            Horizontal data coordinates of the markers.
        y : array-like
            Vertical data coordinates of the markers.
        ax : matplotlib.axes.Axes
            Axes on which the markers are drawn.
        size : float
            Marker diameter in data units of the y axis (e.g. the fiber diameter in a map). Defaults
            to ``1``.
        **kwargs : dict
            Extra keyword arguments forwarded by this routine.
        """
        self.n = len(x)
        self.ax = ax
        self.ax.figure.canvas.draw()
        self.size_data=size
        self.size = size
        self.sc = ax.scatter(x,y,s=self.size,**kwargs)
        self._resize()
        self.cid = ax.figure.canvas.mpl_connect('draw_event', self._resize)

    def _resize(self,event=None):
        """Convert the current data-unit marker size to display area.

        Updates the saved scatter artist and schedules a redraw.

        Parameters
        ----------
        event : matplotlib.backend_bases.DrawEvent or None
            Draw event that triggered the update (unused). Defaults to ``None``.
        """
        ppd=72./self.ax.figure.dpi
        trans = self.ax.transData.transform
        s =  ((trans((1,self.size_data))-trans((0,0)))*ppd)[1]
        if s != self.size:
            self.sc.set_sizes(s**2*np.ones(self.n))
            self.size = s
            self._redraw_later()

    def _redraw_later(self):
        """Schedule an idle redraw on a single-shot timer.

        Invoked by the resize callback's timer.
        """
        self.timer = self.ax.figure.canvas.new_timer(interval=10)
        self.timer.single_shot = True
        self.timer.add_callback(lambda : self.ax.figure.canvas.draw_idle())
        self.timer.start()
        


def gamma_scale(flux,gamma):
    """Apply a signed power transform to flux.

    Used by the spectrum plotting routines of this module to compress the dynamic range of the
    plotted flux while keeping its sign: sign(flux) × abs(flux)**gamma. Zero flux gives NaN.

    Parameters
    ----------
    flux : array-like
        Flux density in the working units of the fit.
    gamma : float
        Exponent applied to the absolute flux (e.g. 0.5).

    Returns
    -------
    numpy.ndarray or float
        Signed power-scaled flux, same shape as ``flux``.
    """
    return (flux/np.abs(flux))*(np.abs(flux))**gamma

def gamma_scale_abs(flux,gamma):
    """Apply a power transform to the magnitude of flux.

    Unsigned variant of ``gamma_scale`` (abs(flux)**gamma). Not called within lvmdap.

    Parameters
    ----------
    flux : array-like
        Flux density in the working units of the fit.
    gamma : float
        Exponent applied to the absolute flux.

    Returns
    -------
    numpy.ndarray or float
        ``abs(flux) ** gamma``, same shape as ``flux``.
    """
    return (np.abs(flux))**gamma

def my_medfilt (x, k):
    """Apply a length-k median filter to a 1D array x. Boundaries are extended by repeating endpoints.

    Simple running median used by legacy code; not called within lvmdap.

    Parameters
    ----------
    x : numpy.ndarray, shape (n,)
        One-dimensional array to filter.
    k : int
        Odd window length in samples.

    Returns
    -------
    numpy.ndarray, shape (n,)
        Median of the ``k`` samples centred on each element.
    """
    import numpy as np

    assert k % 2 == 1, "Median filter length must be odd."
    assert x.ndim == 1, "Input must be one-dimensional."
    
    k2 = (k - 1) // 2
    y = np.zeros ((len (x), k), dtype=x.dtype)
    y[:,k2] = x
    for i in range (k2):
        j = k2 - i
        y[j:,i] = x[:-j]
        y[:j,i] = x[0]
        y[:-j,-(i+1)] = x[j:]
        y[-j:,-(i+1)] = x[-1]
    return np.median (y, axis=1)


def my_meanfilt (x, k):
    """Apply a length-k mean filter to a 1D array x. Boundaries are extended by repeating endpoints.

    Simple running mean used by legacy code; not called within lvmdap.

    Parameters
    ----------
    x : numpy.ndarray, shape (n,)
        One-dimensional array to filter.
    k : int
        Odd window length in samples.

    Returns
    -------
    numpy.ndarray, shape (n,)
        Mean of the ``k`` samples centred on each element.
    """
    
    import numpy as np

    assert k % 2 == 1, "Median filter length must be odd."
    assert x.ndim == 1, "Input must be one-dimensional."
    
    k2 = (k - 1) // 2
    y = np.zeros ((len (x), k), dtype=x.dtype)
    y[:,k2] = x
    for i in range (k2):
        j = k2 - i
        y[j:,i] = x[:-j]
        y[:j,i] = x[0]
        y[:-j,-(i+1)] = x[j:]
        y[-j:,-(i+1)] = x[-1]
    return np.mean (y, axis=1)

def replace_nan_inf_with_adjacent_avg(arr):
    # Ensure the input is a numpy array of floats
    """Replace nonfinite cells with an average of finite surrounding cells.

    Used by version 1.2.0 (``dap_v120.py``) and by ``gen_output_model.py`` to fill non-finite RSS values
    with the mean of the finite values in a 5 × 7 neighbourhood (fiber × wavelength). The current
    DAP uses ``repair_masked_rss_spectra`` instead.

    Parameters
    ----------
    arr : array-like, shape (n_fiber, n_wave)
        RSS flux or error array.

    Returns
    -------
    numpy.ndarray
        Floating array of the same shape. A missing cell stays NaN if its neighborhood has
        no finite samples.

    Notes
    -----
    May modify ``arr`` in place.
    """
    arr = np.array(arr, dtype=float)

    # Define a kernel for convolution (4-connected neighbors)
    kernel = np.array([[1, 1, 1, 1, 1, 1, 1],
                       [1, 1, 1, 1, 1, 1, 1],
                       [1, 1, 1, 0, 1, 1, 1],
                       [1, 1, 1, 1, 1, 1, 1],
                       [1, 1, 1, 1, 1, 1, 1]], dtype=float)

    # Handle NaN and inf values
    mask = ~np.isfinite(arr) 
    arr[mask] = 0  # Temporarily set NaN/inf to 0 for convolution

    # Convolve the array with the kernel to get the sum of adjacent values
    convolved_sum = convolve(arr, kernel, boundary='extend', normalize_kernel=False)

    # Convolve the mask to get the count of finite adjacent values
#    convolved_mask = convolve(~mask.astype(float), kernel, boundary='extend', normalize_kernel=False)
    mask_r = ~mask
    convolved_mask = convolve(mask_r.astype(float), kernel, boundary='extend', normalize_kernel=False)
    
    # Compute the average of adjacent values where finite adjacent values are available
    adjacent_avg = convolved_sum / convolved_mask
    adjacent_avg[convolved_mask == 0] = np.nan  # Handle cells with no adjacent finite values

    # Replace NaN and inf values with the computed adjacent average
    arr[mask] = adjacent_avg[mask]

    return arr



        

def repair_masked_rss_spectra(flux, eflux, bad_pixels, error_inflation=1e6):
    """Repair RSS values but keep original bad-pixel map separate.

    Each flagged pixel is replaced by linear interpolation along its fiber's wavelength coordinate
    (pixel index). Bad pixels are never interpolation anchors. Full-invalid fibers use a cross-fiber
    median fallback, retaining enormous errors and their original mask for downstream exclusion.

    Interpolated flux is ONLY for numerical continuity; it is not a measurement. Thus the returned
    error at masked pixels is inflated to suppress their statistical weight in models which cannot
    ingest a pixel mask directly.

    Parameters
    ----------
    flux : array-like
        Flux density in the working units of the fit.
    eflux : array-like
        One-sigma error aligned with the flux samples, in the same flux-density units.
    bad_pixels : array-like of bool
        Mask on the flux grid, with True for excluded samples.
    error_inflation : float
        Factor by which the error of a repaired pixel is set above the larger of its local and
        median error, so that the repaired value carries effectively zero weight in any fit.
        Defaults to ``1000000.0``.

    Returns
    -------
    flux : numpy.ndarray, shape (n_fiber, n_wave)
        Copy of the flux with bad pixels replaced by linear interpolation along wavelength.
    eflux : numpy.ndarray, shape (n_fiber, n_wave)
        Copy of the errors with bad pixels inflated by ``error_inflation``.

    Raises
    ------
    ValueError
        Reported for ``flux, eflux, bad_pixels must have identical 2D shapes``.

    Notes
    -----
    The input arrays are copied and not modified. The bad-pixel map is not changed: downstream
    statistics must still exclude these pixels through the mask.
    """
    flux = np.asarray(flux, dtype=float).copy()
    eflux = np.asarray(eflux, dtype=float).copy()
    bad_pixels = np.asarray(bad_pixels, dtype=bool)
    if flux.ndim != 2 or flux.shape != eflux.shape or flux.shape != bad_pixels.shape:
        raise ValueError('flux, eflux, bad_pixels must have identical 2D shapes')

    good = (~bad_pixels) & np.isfinite(flux) & np.isfinite(eflux) & (eflux > 0)
    typical_errors = eflux[good]
    base_error = float(np.nanmedian(typical_errors)) if typical_errors.size else 1.0
    if not np.isfinite(base_error) or base_error <= 0:
        base_error = 1.0

    fallback = None
    x = np.arange(flux.shape[1])
    for j in range(flux.shape[0]):
        bad_j = ~good[j]
        if not bad_j.any():
            continue
        valid_idx = x[good[j]]
        if valid_idx.size:
            # np.interp also uses nearest valid endpoint for edge pixels.
            flux[j, bad_j] = np.interp(
                x[bad_j], valid_idx, flux[j, good[j]]
            )
        else:
            # Fiber with no usable pixels; never treated as a measurement.
            if fallback is None:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=RuntimeWarning)
                    fallback = np.nanmedian(np.where(good, flux, np.nan), axis=0)
                good_wave = np.flatnonzero(np.isfinite(fallback))
                if good_wave.size:
                    fallback = np.interp(x, good_wave, fallback[good_wave])
                else:
                    fallback = np.zeros(flux.shape[1])
            flux[j] = fallback

        local_errors = eflux[j, good[j]]
        local_error = (float(np.median(local_errors))
                       if local_errors.size else base_error)
        eflux[j, bad_j] = max(local_error, base_error) * error_inflation

    return flux, eflux


def nanaverage(A,weights,axis):
    """Compute a weighted average on finite values.

    Used by ``create_integrated_spectra`` for the Halpha-weighted integrated spectrum: a weighted
    mean that ignores NaN values of ``A`` in both the sum and the normalization.

    Parameters
    ----------
    A : numpy.ndarray
        Data values; NaN entries are ignored.
    weights : numpy.ndarray, broadcastable to ``A``
        Non-negative weights.
    axis : int
        Axis over which to average.

    Returns
    -------
    numpy.ndarray
        sum(A × w) / sum(w) over the non-NaN entries along ``axis``.
    """
    return np.nansum(A*weights,axis=axis)/((~np.isnan(A))*weights).sum(axis=axis)

        
def _sky_map_aspect(dec):
    """Convert RA coordinate degrees to projected angular degrees.

    Used by ``map_plot_DAP`` and ``map_plot_DAP_rgb`` so that an RA-Dec fiber map has equal angular
    scales on both axes: one degree of RA spans 1/cos(Dec) times the height of one degree of Dec.

    Parameters
    ----------
    dec : float or array-like
        Declination in degrees.

    Returns
    -------
    float
        Axes aspect ratio 1/cos(median Dec), or 1.0 when no declination is finite.
    """
    finite = dec[np.isfinite(dec)]
    if not finite.size:
        return 1.0
    return 1.0 / max(np.cos(np.deg2rad(np.median(finite))), 1e-6)


def _map_display_limits(values):
    """Use central percentiles, with a finite interval for constant maps.

    Used by ``map_plot_DAP`` when no explicit colour limits are given: takes the 2nd and 98th
    percentiles of the plotted values and widens a constant map by 1 percent so the colour scale is
    never empty.

    Parameters
    ----------
    values : numpy.ndarray
        Finite values of the fibers shown in the map.

    Returns
    -------
    lo : float
        Lower colour limit.
    hi : float
        Upper colour limit.
    """
    lo, hi = np.percentile(values, (2, 98))
    if lo == hi:
        padding = (abs(lo) or 1.0) * 0.01
        lo, hi = lo - padding, hi + padding
    return lo, hi


def _map_marker_diameter(ax, ra, dec, bin_size, sf):
    diameter = 35.6 / 3600
    if bin_size <= 1:
        return sf * diameter

    from scipy.spatial import cKDTree

    aspect = _sky_map_aspect(dec)
    positions = np.unique(np.column_stack((ra / aspect, dec)), axis=0)
    if len(positions) > 1:
        distances, _ = cKDTree(positions).query(positions, k=2)
        diameter = np.median(distances[:, 1])
    else:
        diameter *= np.sqrt(bin_size)

    radius = sf * diameter / 2
    ax.update_datalim([(ra.min() - radius * aspect, dec.min() - radius),
                       (ra.max() + radius * aspect, dec.max() + radius)])
    return sf * diameter


def map_plot_DAP(tab_DAP,line='flux_Halpha_6562.85', \
                 vmin=0, vmax=0, title=None, filename='junk',\
                 cmap='Spectral', fsize=5, figs_dir='.',fig_type='png',\
                 gamma=1.0, sf=1.0, tab_pt=None, bin_size=1, include_nonpositive=False):

    """Draw a fiber map for one DAP measurement column.

    Called by ``dap.py`` at the end of a run to draw the fiber maps listed in the YAML (e.g. Halpha
    flux, velocities). Each fiber is drawn as a circle with the LVM fiber diameter (35.6 arcsec ×
    ``sf``) at its RA and Dec.

    Parameters
    ----------
    tab_DAP : astropy.table.Table
        Per-fiber DAP table with ``ra``, ``dec`` and the column to be mapped.
    line : str
        Name of the column to map. Defaults to ``'flux_Halpha_6562.85'``.
    vmin : float
        Lower colour limit; when equal to ``vmax`` both limits are set from the 2nd-98th
        percentiles. Defaults to ``0``.
    vmax : float
        Upper colour limit. Defaults to ``0``.
    title : str or None
        Colour-bar label; ``None`` uses ``line`` with underscores replaced by spaces. Defaults
        to ``None``.
    filename : str
        Output file name without directory or extension. Defaults to ``'junk'``.
    cmap : str
        Matplotlib colour map name. Defaults to ``'Spectral'``.
    fsize : float
        Figure width and height in inches. Defaults to ``5``.
    figs_dir : str
        Output directory. Defaults to ``'.'``.
    fig_type : str
        Image format and file extension. Defaults to ``'png'``.
    gamma : float
        Exponent of the power-law colour normalization (1 = linear). Defaults to ``1.0``.
    sf : float
        Scale factor applied to the plotted fiber diameter of 35.6 arcsec. Defaults to ``1.0``.
    tab_pt : astropy.table.Table
        Pointing table aligned with the input data rows. Defaults to ``None``.
    include_nonpositive : bool
        Include finite signed and zero fluxes in automatic limits and the map.

    Returns
    -------
    None
        This routine returns no value.

    Notes
    -----
    Writes ``<figs_dir>/<filename>.<fig_type>``.
    """
    rc.update({'font.size': 19,\
               'font.weight': 900,\
               'text.usetex': False,\
               'path.simplify'           :   True,\
               'xtick.labelsize' : 19,\
               'ytick.labelsize' : 19,\
               'axes.linewidth'  : 2.0,\
               'xtick.major.size'        :   6,\
               'ytick.major.size'        :   6,\
               'xtick.minor.size'        :   3,\
               'ytick.minor.size'        :   3,\
               'xtick.major.width'       :   1,\
               'ytick.major.width'       :   1,\
               'lines.markeredgewidth'   :   1,\
               'legend.numpoints'        :   1,\
               'xtick.minor.width'       :   1,\
               'ytick.minor.width'       :   1,\
               'legend.frameon'          :   False,\
               'legend.handletextpad'    :   0.3,\
               'font.family'    :   'serif',\
               'mathtext.fontset'        :   'stix',\
               'axes.facecolor' : "w",\
               })
    
    X, Y = (np.ma.asarray(tab_DAP[key], dtype=float).filled(np.nan)
            for key in ('ra', 'dec'))
    C = np.ma.asarray(tab_DAP[line], dtype=float).filled(np.nan)
    on_sky = np.isfinite(X) & np.isfinite(Y)
    visible = on_sky & np.isfinite(C)
    if title is None:
        title = line.replace("_", " ")
    if vmin == vmax:
        if line.startswith('flux_') and not include_nonpositive:
            visible &= C > 0
        if not visible.any():
            print(f'# Map skipped: no usable values for {line}')
            return
        vmin, vmax = _map_display_limits(C[visible])
    if not visible.any():
        return
    C = np.clip(C, vmin, vmax)
    fig, ax = plt.subplots(1, 1, figsize=(fsize, fsize))
    ax.set_aspect(_sky_map_aspect(Y), adjustable='box')
    diameter = _map_marker_diameter(ax, X[on_sky], Y[on_sky], bin_size, sf)
    scat = scatter(X[visible], Y[visible], ax, size=diameter,
                   c=C[visible], cmap=cmap,
                   norm=mpl_colors.PowerNorm(vmin=vmin, vmax=vmax, gamma=gamma))
    ax.update_datalim(np.column_stack((X[on_sky], Y[on_sky])))
    ax.autoscale_view()
    ax.set_xlabel('Ra [deg]')#,fontsize=21)
    ax.set_ylabel('Dec [deg]')#,fontsize=21)
    xx = ax.get_xlim()
    ax.set_xlim(xx[1],xx[0])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(scat.sc, cax=cax,label=fr'{title}')#,fontsize=21)
    if (tab_pt != None):
        for tap_pt_now in tab_pt:
            ax.text(tab_pt['ra'],tab_pt['dec'],tab_pt['id'])
#    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    if bin_size > 1:
        fig.canvas.draw()
    fig.savefig(f'{figs_dir}/{filename}.{fig_type}')
    plt.close(fig)


def map_plot_DAP_rgb(tab_DAP,\
                     rgb_key=('flux_pe_6583.45','flux_pe_6562.85','flux_pe_5006.84'), \
                     rgb_scale=(1.0,1.0,1.0),\
                 vmin=0, vmax=0, titles=('r','g','b'), filename='junk',\
                fsize=5, figs_dir='.',fig_type='png',\
                     gamma=1.0, sf=1.0, tab_pt=None,fs=18, equal=True, bin_size=1,
                     include_nonpositive=False):

    """Draw an RGB map from three DAP measurements.

    Called by ``dap.py`` to draw a three-colour fiber map (by default [N II] 6583, Halpha and [O
    III] 5007 fluxes in red, green and blue). Each channel is multiplied by its ``rgb_scale``,
    scaled between ``vmin`` and ``vmax``, clipped to [0, 1] and raised to ``gamma``. The map is
    skipped (nothing written) when no channel has positive flux.

    Parameters
    ----------
    tab_DAP : astropy.table.Table
        Per-fiber DAP table with ``ra``, ``dec`` and the three columns of ``rgb_key``.
    rgb_key : tuple of str
        Column names used for the red, green and blue channels. Defaults to
        ``('flux_pe_6583.45', 'flux_pe_6562.85', 'flux_pe_5006.84')``.
    rgb_scale : tuple of float
        Multiplicative factor applied to each channel before scaling. Defaults to ``(1.0, 1.0,
        1.0)``.
    vmin : float
        Lower flux limit common to the three channels; when equal to ``vmax`` the limits are 0
        and the 98th percentile of the positive fluxes. Defaults to ``0``.
    vmax : float
        Upper flux limit. Defaults to ``0``.
    titles : tuple of str
        Labels of the three channels, written in red, green and blue. Defaults to ``('r', 'g',
        'b')``.
    filename : str
        Output file name without directory or extension. Defaults to ``'junk'``.
    fsize : float
        Figure width in inches (height is 0.95 times this); also scales the font size. Defaults
        to ``5``.
    figs_dir : str
        Output directory. Defaults to ``'.'``.
    fig_type : str
        Image format and file extension. Defaults to ``'png'``.
    gamma : float
        Exponent applied to the scaled channel values (1 = linear). Defaults to ``1.0``.
    sf : float
        Scale factor applied to the plotted fiber diameter of 35.6 arcsec. Defaults to ``1.0``.
    tab_pt : astropy.table.Table
        Pointing table aligned with the input data rows. Defaults to ``None``.
    fs : float
        Base font size for ``fsize = 5``. Defaults to ``18``.
    equal : bool
        If True, use equal angular scales on both axes (aspect 1/cos(Dec)). Defaults to
        ``True``.
    include_nonpositive : bool
        Include fibers with finite zero or signed flux in the map.

    Returns
    -------
    None
        This routine returns no value.

    Notes
    -----
    Writes ``<figs_dir>/<filename>.<fig_type>`` unless the map is skipped.
    """
    rc.update({'font.size': fs*fsize/5,\
               'font.weight': 900,\
               'text.usetex': False,\
               'path.simplify'           :   True,\
               'xtick.labelsize' : fs*fsize/5,\
               'ytick.labelsize' : fs*fsize/5,\
               'axes.linewidth'  : 2.0,\
               'xtick.major.size'        :   6,\
               'ytick.major.size'        :   6,\
               'xtick.minor.size'        :   3,\
               'ytick.minor.size'        :   3,\
               'xtick.major.width'       :   1,\
               'ytick.major.width'       :   1,\
               'lines.markeredgewidth'   :   1,\
               'legend.numpoints'        :   1,\
               'xtick.minor.width'       :   1,\
               'ytick.minor.width'       :   1,\
               'legend.frameon'          :   False,\
               'legend.handletextpad'    :   0.3,\
               'font.family'    :   'serif',\
               'mathtext.fontset'        :   'stix',\
               'axes.facecolor' : "w",\
               })
    
    X, Y = (np.ma.asarray(tab_DAP[key], dtype=float).filled(np.nan)
            for key in ('ra', 'dec'))
    on_sky = np.isfinite(X) & np.isfinite(Y)
    rgb = np.column_stack([
        np.ma.asarray(tab_DAP[key], dtype=float).filled(np.nan)
        for key in rgb_key
    ]) * rgb_scale
    visible = on_sky & np.any(np.isfinite(rgb), axis=1)
    if vmin == vmax and include_nonpositive and visible.any():
        finite_rgb = rgb[visible]
        vmin, vmax = _map_display_limits(finite_rgb[np.isfinite(finite_rgb)])
        vmin, vmax = min(0.0, vmin), max(0.0, vmax)
    elif vmin == vmax:
        positive = np.isfinite(rgb) & (rgb > 0) & on_sky[:, None]
        if not positive.any():
            print('# RGB map skipped: no positive channel fluxes')
            return
        vmin, vmax = 0.0, np.percentile(rgb[positive], 98)
        visible = np.any(positive, axis=1)
    if not (np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin
            and visible.any()):
        print('# RGB map skipped: no usable flux dynamic range')
        return
    rgb = np.where(np.isfinite(rgb[visible]), rgb[visible], vmin)
    colors = np.clip((rgb - vmin) / (vmax - vmin), 0.0, 1.0) ** gamma

    fig, ax = plt.subplots(1, 1, figsize=(fsize, fsize*0.95))
    if equal:
        ax.set_aspect(_sky_map_aspect(Y), adjustable='box')
    diameter = _map_marker_diameter(ax, X[on_sky], Y[on_sky], bin_size, sf)
    scat = scatter(X[visible], Y[visible], ax, color=colors, size=diameter)
    ax.update_datalim(np.column_stack((X[on_sky], Y[on_sky])))
    ax.autoscale_view()
    ax.set_xlabel('Ra [deg]')
    ax.set_ylabel('Dec [deg]')
    ax.invert_xaxis()
    for j, (title, color) in enumerate(zip(titles, ('tomato', 'forestgreen', 'steelblue'))):
        ax.text(.03, .97 - .075*j, title, transform=ax.transAxes, va='top',
                fontsize=fs*(fsize/5), color=color)

    if (tab_pt != None):
        for tap_pt_now in tab_pt:
            ax.text(tab_pt['ra'],tab_pt['dec'],tab_pt['id'])
    fig.tight_layout()
    if bin_size > 1:
        fig.canvas.draw()
    fig.savefig(f'{figs_dir}/{filename}.{fig_type}', facecolor='white')
    plt.close(fig)

    
    
def list_columns(obj, cols=4, columnwise=True, gap=2):
    """Print the given list in evenly-spaced columns.

    Used by ``read_DAP_file`` and similar helpers with ``verbose`` to print the column names of the
    DAP tables compactly.

    Parameters
    ----------
    obj : list
        The list to be printed.
    cols : int
        The number of columns in which the list should be printed.
        Defaults to ``4``.
    columnwise : bool, default=True
        If True, the items in the list will be printed column-wise.
        If False the items in the list will be printed row-wise.
    gap : int
        The number of spaces that should separate the longest column
        item/s from the next column. This is the effective spacing
        between columns based on the maximum len() of the list items.
        Defaults to ``2``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    sobj = [str(item) for item in obj]
    if cols > len(sobj): cols = len(sobj)
    max_len = max([len(item) for item in sobj])
    if columnwise: cols = int(math.ceil(float(len(sobj)) / float(cols)))
    plist = [sobj[i: i+cols] for i in range(0, len(sobj), cols)]
    if columnwise:
        if not len(plist[-1]) == cols:
            plist[-1].extend(['']*(len(sobj) - len(plist[-1])))
        plist = zip(*plist)
    printer = '\n'.join([
        ''.join([c.ljust(max_len + gap) for c in p])
        for p in plist])
    print(printer)

def dap_indices_spec(wave__w, flux_ssp__w, res__w, redshift, n_sim, plot=0, wl_half_range=200, verbose=False,\
                      __indices__=__indices__, _INDICES_POS=_INDICES_POS_):
    """Measure spectral indices and propagate their Monte Carlo scatter.

    Measures the stellar absorption indices defined in ``__indices__`` (Lick-type indices with a
    central band and two pseudo-continuum bands) on a redshifted model spectrum, repeating the
    measurement on ``n_sim`` noise realizations. Not called within lvmdap.

    Parameters
    ----------
    wave__w : array-like
        Wavelength grid in Å, shape (n_wave,).
    flux_ssp__w : array-like or None
        Stellar model flux density on the same wavelength grid, shape (n_wave,).
    res__w : numpy.ndarray, shape (n_wave,) or None
        Per-pixel noise amplitude added (times a unit normal deviate) in each realization;
        ``None`` uses 100 at every pixel.
    redshift : float
        Dimensionless redshift used to relate rest and observed wavelengths.
    n_sim : int
        Number of noise realizations.
    plot : int
        If non-zero, draw the spectrum and the index bands. Defaults to ``0``.
    wl_half_range : float
        Margin in Å added around the outermost index band to select the spectral range. Defaults
        to ``200``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.
    __indices__ : dict
        Index definitions: name to band limits in Å. Defaults to the module table
        ``__indices__``.
    _INDICES_POS : dict
        Positions of the band limits (e.g. ``'OLb1'``, ``'OLr2'``) within each definition.
        Defaults to ``_INDICES_POS_``.

    Returns
    -------
    EW__ki : numpy.ndarray, shape (n_sim, n_index)
        Index value of every realization and index.
    med_flux : float
        Median of the finite input fluxes.
    std_flux : float
        Standard deviation of the finite input fluxes.
    """
    if plot:
        from matplotlib import use as mpl_use
        mpl_use('Agg')
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt

        #plt.style.use('dark_background')
        f, ax = plt.subplots()
        ax.set_xlabel('Wavelength')
        ax.set_ylabel('Flux')

    nw = wave__w.size
    cdelt = wave__w[1] - wave__w[0]
    names__i = list(__indices__.keys())
    _ind = np.array(list(__indices__.values()))
    wmin = _ind.T[_INDICES_POS['OLb1']].min() - wl_half_range
    wmax = _ind.T[_INDICES_POS['OLr2']].max() + wl_half_range
    n_ind = _ind.shape[0]

    FWHM = __sigma_to_FWHM__*3*cdelt

    stflux = pdl_stats(flux_ssp__w)
    if (stflux[_STATS_POS['mean']] == 0) and (stflux[_STATS_POS['min']] == stflux[_STATS_POS['max']]):
        flux_ssp__w = np.ones_like(flux_ssp__w)
        res__w = 100*np.ones_like(flux_ssp__w)

    med_res__w = median_filter(res__w, size=int(3*FWHM/cdelt), mode='reflect')

    _ind_corr = _ind*(1 + redshift)
    _ind_corr.T[_INDICES_POS['OLb']] = (_ind_corr.T[_INDICES_POS['OLb1']] + _ind_corr.T[_INDICES_POS['OLb2']])/2
    _ind_corr.T[_INDICES_POS['OLr']] = (_ind_corr.T[_INDICES_POS['OLr1']] + _ind_corr.T[_INDICES_POS['OLr2']])/2
    wmin = _ind_corr.T[_INDICES_POS['OLb1']].min() - wl_half_range
    wmax = _ind_corr.T[_INDICES_POS['OLr2']].max() + wl_half_range

    med_flux = np.median(flux_ssp__w[np.isfinite(flux_ssp__w)])
    std_flux = np.std(flux_ssp__w[np.isfinite(flux_ssp__w)])
    EW__ki = np.zeros((n_sim, n_ind))
    for k in range(n_sim):
        noise = np.random.normal(size=nw)
        noise *= res__w
        _flux__w = flux_ssp__w + noise
        _med_flux = np.median(_flux__w)
        _min_flux = -0.1*np.abs(_med_flux)
        _max_flux = 3.5*_med_flux
        for ii in range(n_ind):
            if plot:
                plt.cla()
                ax = plt.gca()
                ax.set_xlim(wmin, wmax)
                ax.set_ylim(_min_flux - 0.2*np.abs(_min_flux), _max_flux + 0.2*np.abs(_max_flux))
                ax.plot(wave__w, _flux__w, 'k-')
            name = names__i[ii]
            Lb1 = _ind_corr[ii][_INDICES_POS['OLb1']]
            Lb2 = _ind_corr[ii][_INDICES_POS['OLb2']]
            Lr1 = _ind_corr[ii][_INDICES_POS['OLr1']]
            Lr2 = _ind_corr[ii][_INDICES_POS['OLr2']]
            L1 = _ind_corr[ii][_INDICES_POS['OL1']]
            L2 = _ind_corr[ii][_INDICES_POS['OL2']]
            Lb = _ind_corr[ii][_INDICES_POS['OLb']]
            Lr = _ind_corr[ii][_INDICES_POS['OLr']]

            str_verbose = f'L1:{L1}, L2:{L2}\nblue: Lb:{Lb}, Lb1:{Lb1}, Lb2:{Lb2}\nred: Lr:{Lr}, Lr1:{Lr1}, Lr2:{Lr2}'
            print_verbose(str_verbose, verbose=verbose, level=1)

            if name != 'D4000':
                iw1_b = (Lb1 - wave__w[0] - 0.5*cdelt)/cdelt
                iw2_b = (Lb2 - wave__w[0] - 0.5*cdelt)/cdelt
                Sb = 0
                nb = 0
                for iw in range(int(iw1_b + 1), int(iw2_b)):
                    Sb += _flux__w[iw]*cdelt
                    nb += 1
                iw = int(iw1_b)
                ff = iw + 1 - iw1_b
                Sb += (_flux__w[iw]*ff*cdelt)
                iw = int(iw2_b)
                ff = iw2_b - iw
                Sb += (_flux__w[iw]*ff*cdelt)
                Sb = Sb/(Lb2 - Lb1)

                iw1_r = (Lr1 - wave__w[0] - 0.5*cdelt)/cdelt
                iw2_r = (Lr2 - wave__w[0] - 0.5*cdelt)/cdelt
                Sr = 0
                nr = 0
                for iw in range(int(iw1_r + 1), int(iw2_r)):
                    Sr += _flux__w[iw]*cdelt
                    nr += 1
                iw = int(iw1_r)
                ff = iw + 1 - iw1_r
                Sr += (_flux__w[iw]*ff*cdelt)
                iw = int(iw2_r)
                ff = iw2_r - iw
                Sr += (_flux__w[iw]*ff*cdelt)
                Sr = Sr/(Lr2 - Lr1)
                EW = 0
                CK = []
                waveK = []
                iw1 = (L1 - wave__w[0] - 0.5*cdelt)/cdelt
                iw2 = (L2 - wave__w[0] - 0.5*cdelt)/cdelt
                for iw in range(int(iw1 + 1), int(iw2)):
                    C = Sb*((Lr - wave__w[iw])/(Lr - Lb)) + Sr*((wave__w[iw] - Lb)/(Lr - Lb))
                    EW = EW + (1 - _flux__w[iw]/C)*(wave__w[iw] - wave__w[iw - 1])
                    CK.append(C)
                    waveK.append(wave__w[iw])
                iw = int(iw1)
                ff = iw + 1 - iw1
                C = Sb*((Lr - wave__w[iw])/(Lr - Lb)) + Sr*((wave__w[iw] - Lb)/(Lr - Lb))
                EW = EW + (1 - _flux__w[iw]/C)*(wave__w[iw] - wave__w[iw - 1])*ff
                iw = int(iw2)
                ff = iw2 - iw
                C = Sb*((Lr - wave__w[iw])/(Lr - Lb)) + Sr*((wave__w[iw] - Lb)/(Lr - Lb))
                EW = EW + (1 - _flux__w[iw]/C)*(wave__w[iw] - wave__w[iw - 1])*ff
                EW = EW/(1 + redshift)
                if plot:
                    _xy, dx, dy = (Lb1, _max_flux*0.5), Lb2-Lb1, _max_flux*0.3
                    rectLb1Lb2 = patches.Rectangle(_xy, dx, dy, edgecolor='b', facecolor='none')
                    ax.add_patch(rectLb1Lb2)
                    _xy, dx, dy = (Lr1, _max_flux*0.5), Lr2-Lr1, _max_flux*0.3
                    rectLr1Lr2 = patches.Rectangle(_xy, dx, dy, edgecolor='r', facecolor='none')
                    ax.add_patch(rectLr1Lr2)
                    _xy, dx, dy = (L1, _max_flux*0.5), L2-L1, _max_flux*0.3
                    rectL1L2 = patches.Rectangle(_xy, dx, dy, edgecolor='g', facecolor='none')
                    ax.add_patch(rectL1L2)
                    ax.plot(waveK, CK, ls='--', c='gray')
                    ax.scatter(Lb, Sb, marker='x', color='b', s=50)
                    ax.scatter(Lr, Sr, marker='x', color='r', s=50)
                    ax.set_xlim(Lb1 - 0.02*Lb1, Lr2 + 0.02*Lr2)
                    ax.text(0.98, 0.98, name, transform=ax.transAxes, va='top', ha='right')
                    plt.pause(0.001)
            else:
                Sb = 0
                nb = 0
                iw1_b = (Lb1 - wave__w[0] - 0.5*cdelt)/cdelt
                iw2_b = (Lb2 - wave__w[0] - 0.5*cdelt)/cdelt
                for iw in range(int(iw1_b + 1), int(iw2_b)):
                    Sb += _flux__w[iw]*cdelt
                    nb += 1
                iw = int(iw1_b)
                ff = iw + 1 - iw1_b
                Sb += _flux__w[iw]*ff*cdelt
                iw = int(iw2_b)
                ff = iw2_b - iw
                Sb += _flux__w[iw]*ff*cdelt
                Sb = Sb/(Lb2 - Lb1)

                S = 0
                K = 0
                iw1 = (L1 - wave__w[0] - 0.5*cdelt)/cdelt
                iw2 = (L2 - wave__w[0] - 0.5*cdelt)/cdelt
                for iw in range(int(iw1 + 1), int(iw2)):
                    S += _flux__w[iw]*cdelt
                    K += 1
                iw = int(iw1)
                ff = iw + 1 - iw1
                S += _flux__w[iw]*ff*cdelt
                iw = int(iw2)
                ff = iw2 - iw
                S += _flux__w[iw]*ff*cdelt
                S = S/(L2 - L1)
                if Sb != 0:
                    EW = S/Sb
                else:
                    EW = 1e16
                if plot:
                    _xy, dx, dy = (Lb1, _max_flux*0.5), Lb2-Lb1, _max_flux*0.3
                    rectLb1Lb2 = patches.Rectangle(_xy, dx, dy, edgecolor='b', facecolor='none')
                    ax.add_patch(rectLb1Lb2)
                    # _xy, dx, dy = (Lr1, _max_flux*0.5), Lr2-Lr1, _max_flux*0.3
                    # rectLr1Lr2 = patches.Rectangle(_xy, dx, dy, edgecolor='r', facecolor='none')
                    # ax.add_patch(rectLr1Lr2)
                    _xy, dx, dy = (L1, _max_flux*0.5), L2-L1, _max_flux*0.3
                    rectL1L2 = patches.Rectangle(_xy, dx, dy, edgecolor='r', facecolor='none')
                    ax.add_patch(rectL1L2)
                    # ax.plot(waveK, CK, '--k')
                    ax.scatter(Lb, Sb, marker='x', color='b', s=50)
                    ax.scatter((L1 + L2)/2, S, marker='x', color='r', s=50)
                    ax.set_xlim(Lb1 - 0.02*Lb1, L2 + 0.02*L2)
                    ax.text(0.98, 0.98, name, transform=ax.transAxes, va='top', ha='right')
                    plt.pause(0.001)
            EW__ki[k, ii] = EW
    if plot:
        plt.close(f)
    return EW__ki, med_flux, std_flux


#
# data = FLUX_RSS ['FLUX'] extension
# sdata = SKY_RSS ['SKY'] extension
# hdr = header extension of flux extension
# Band: wavelengthg of the emission line, and wavelegnth of two non-emission line regimes
# This could be refined, of course
#
def sky_hack_f(data, sdata, hdr, m2a=10e9, band=np.array((7238,7242,7074,7084,7194,7265))):
    #nx=hdr['NAXIS1']
    #ny=hdr['NAXIS2']
    """Apply the configured sky-band correction to the RSS data.

    Optional correction of the sky subtraction, used by ``load_LVM_rss`` when ``sky_hack`` is set:
    for each fiber it measures the line flux in the sky band 7238-7242 Å (minus the mean of the
    7074-7084 and 7194-7265 Å continuum bands) in both the science and sky spectra, and subtracts
    the sky spectrum scaled by their ratio.

    Parameters
    ----------
    data : numpy.ndarray, shape (n_fiber, n_wave)
        Sky-subtracted science spectra.
    sdata : numpy.ndarray, shape (n_fiber, n_wave)
        Sky spectra of the same fibers.
    hdr : astropy.io.fits.Header
        FITS header containing the spectral or exposure metadata.
    m2a : float
        Unused. Defaults to ``10000000000.0``.
    band : numpy.ndarray of float, shape (6,)
        Wavelength limits in Å: line band, blue continuum band and red continuum band. Defaults
        to ``(7238, 7242, 7074, 7084, 7194, 7265)``.

    Returns
    -------
    data_c : numpy.ndarray, shape (n_fiber, n_wave)
        Corrected spectra.
    """
    ny=hdu['FLUX'].data.shape[0]
    nx=hdu['FLUX'].data.shape[1]

    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    i_band = ((band-crval)/cdelt).astype(int)

    map_b=np.mean(data[:,i_band[0]:i_band[1]],axis=1)
    map_0=np.mean(data[:,i_band[2]:i_band[3]],axis=1)
    map_1=np.mean(data[:,i_band[4]:i_band[5]],axis=1)
    map_c = map_b-0.5*(map_0+map_1)

    smap_b=np.mean(sdata[:,i_band[0]:i_band[1]],axis=1)
    smap_0=np.mean(sdata[:,i_band[2]:i_band[3]],axis=1)
    smap_1=np.mean(sdata[:,i_band[4]:i_band[5]],axis=1)
    smap_c = smap_b-0.5*(smap_0+smap_1)

    scale=map_c/smap_c
    data_c=data-np.transpose(np.transpose(sdata)*scale)
    return data_c

def eline(w,W,F,D,V,dap_fwhm=2.354):
  """Evaluate a Gaussian emission line on a sampled wavelength grid.

  The rest wavelength and velocity set the observed centre, and the width and flux set
  the profile.

  Parameters
  ----------
  w : float or array-like
      Observed wavelength in Å, used to sample the line profile.
  W : float
      Rest wavelength of the line in Å.
  F : float
      Integrated line flux in the working flux units.
  D : float
      Width parameter in Å. The routine divides it by dap_fwhm to obtain the Gaussian
      sigma.
  V : float
      Line velocity in km/s, used to shift the rest wavelength.
  dap_fwhm : float
      Factor that converts the specified width to Gaussian sigma by division. Defaults to
      ``2.354``.

  Returns
  -------
  numpy.ndarray or float
      Gaussian flux density at the input wavelengths, with the same shape as the sampling
      grid.
  """
  c = 299792.00
  w0 = W*(1+(V/c))
  sigma=D/dap_fwhm
  e1=np.exp(-0.5*((w-w0)/sigma)**2)
  return F*e1/(sigma*((2*3.1416)**0.5))     
#
# Load an standard LVM RSS file
#
# m2a=10e9 : Pre v1.0 reduction!
def load_LVM_rss(lvm_file, m2a=1, flux_scale=1e16, ny_range=None, sky_hack=True, nx_range=None, get_lsf=False, get_mask=False):
    """Return the RSS from the given and LVM filename in the parsed command line arguments

    Called by ``load_input_data`` for LVM SFrame/CFrame files (the default input). Reads FLUX, the
    errors (from IVAR as 1/sqrt(IVAR), or from ERR or ERROR), MASK and optionally LSF, builds the
    wavelength grid from the header, multiplies flux and errors by the same ``flux_scale`` and
    applies the optional row and wavelength trimming.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.
    m2a : float
        Factor converting the header wavelength unit to Å (1 for current LVM frames). Defaults
        to ``1``.
    flux_scale : float
        Factor applied to both flux and errors (1e16 gives units of 1e-16 erg/s/cm^2/Å). It is
        reset to 1 when the median flux in pixels 5000-6000 exceeds 1e-3, i.e. the data appear
        to be already scaled. Defaults to ``1e+16``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    sky_hack : bool
        If True, try the sky correction of ``sky_hack_f`` (see its Notes). Defaults to ``True``.
    nx_range : pair of int or None
        Lower and upper wavelength indices for slicing the input. Defaults to ``None``.
    get_lsf : bool
        If True, also return the LSF extension converted from FWHM to Gaussian sigma (divided by
        2.354), in Å. Defaults to ``False``.
    get_mask : bool
        If True, also return the DRP MASK extension (0 = valid). Defaults to ``False``.

    Returns
    -------
    result : tuple
        ``(wl, flux, eflux, hdr_flux, hdr_0)``, followed by ``LSF`` when ``get_lsf`` and
        ``mask`` when ``get_mask``. Arrays have shape (n_fiber, n_wave); errors are absolute
        values.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    hdu = fits.open(lvm_file, memmap=False)
    rss_0_hdr = hdu[0].header
    rss_f_spectra = hdu['FLUX'].data
    rss_f_hdr = hdu['FLUX'].header
    # Preserve the native DRP bitmask: 0=valid, nonzero=flagged.
    # When missing (generic/older files), supply an all-good mask.
    mask = (np.array(hdu['MASK'].data, copy=True) if 'MASK' in hdu
            else np.zeros(rss_f_spectra.shape, dtype=np.uint8))
    if (get_lsf == True):
        LSF_rss = np.float32(hdu['LSF'].data/2.354)
    else:
        LSF_rss = np.float32(rss_f_spectra*0.0)

#    rss_f_spectra[mask==1]=np.nan
    
    try:
        crval1=rss_f_hdr['CRVAL1']
    except:
        rss_f_hdr = hdu[0].header
    #    rss_f_hdr = hdu['FLUX'].header
    #    rss_sky = hdu['SKY'].data
    
    try:
        rss_ivar = hdu['IVAR'].data
        hdu_e = fits.ImageHDU(data=1/np.sqrt(rss_ivar),header=hdu[1].header,name='ERROR')
        hdu.append(hdu_e)
        Cframe=False
    except:
        Cframe=True

    try: 
        rss_e_spectra = hdu['ERR'].data
        hdu_e = fits.ImageHDU(data=rss_e_spectra,header=hdu[1].header,name='ERROR')
    except:
        print('# No ERR extension') 

    try:
        rss_e_spectra = hdu['ERROR'].data
 #       rss_e_spectra[mask==1]=np.nan


    except:
        rss_e_spectra = np.ones(rss_f_spectra.shape)
        std_spectra = 0.1*np.nanstd(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51)),axis=1)
        for I,std_now in enumerate(std_spectra):
            rss_e_spectra[I,:]=std_now*rss_e_spectra[I,:]
    wl__w = np.array([rss_f_hdr["CRVAL1"] + i*rss_f_hdr["CDELT1"] for i in range(hdu['FLUX'].data.shape[1])])
    wl__w = wl__w*m2a
    #
    # We need to revise the errors!
    #
    mean_flux = np.nanmedian(rss_f_spectra[:,5000:6000])
    #print(f'# mean_flux = {mean_flux}')
    if (mean_flux>1e-3):
        flux_scale=1
        print(f'# mean_flux = {mean_flux} does not seem to be in 10^-16 cgs')
    rss_f_spectra=rss_f_spectra*flux_scale
    rss_e_spectra=rss_e_spectra*flux_scale
    rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]*m2a
    rss_f_hdr["CDELT1"]=rss_f_hdr["CDELT1"]*m2a
    rss_f_hdr['NAXIS1']=hdu['FLUX'].data.shape[1]
    rss_f_hdr['NAXIS2']=hdu['FLUX'].data.shape[0]
    #ny=hdr['NAXIS2']
    
    if (sky_hack == True):
        print(f'# sky re-evaluated')
        try:
            rss_sky = hdu['SKY'].data
            rss_f_spectra=sky_hack_f(rss_f_spectra, rss_sky, rss_f_hdr)
        except:
            print('# sky-hack did not work')
            sky_hack = False

    if (nx_range != None):
        print(f'# X-axis trimmed: {nx_range}')
        rss_f_spectra=rss_f_spectra[:,nx_range[0]:nx_range[1]]
        rss_e_spectra=rss_e_spectra[:,nx_range[0]:nx_range[1]]
        mask=mask[:,nx_range[0]:nx_range[1]]
        LSF_rss=LSF_rss[:,nx_range[0]:nx_range[1]]
        wl__w=wl__w[nx_range[0]:nx_range[1]]
        rss_f_hdr['NAXIS1']=nx_range[1]-nx_range[0]+1
        rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]+nx_range[0]*rss_f_hdr["CDELT1"]
    
    if (ny_range != None):
        print(f'# Y-axis trimmed: {ny_range}')
        rss_f_spectra=rss_f_spectra[ny_range[0]:ny_range[1],:]
        rss_e_spectra=rss_e_spectra[ny_range[0]:ny_range[1],:]
        mask=mask[ny_range[0]:ny_range[1],:]
        LSF_rss=LSF_rss[ny_range[0]:ny_range[1],:]
        rss_f_hdr['NAXIS2']=ny_range[1]-ny_range[0]+1

    rss_e_spectra=np.abs(rss_e_spectra)
    hdu.close()
    result = (wl__w, rss_f_spectra, rss_e_spectra, rss_f_hdr, rss_0_hdr)
    if get_lsf:
        result += (LSF_rss,)
    if get_mask:
        result += (mask,)
    return result


def load_LVM_rss_old(lvm_file, m2a=1, flux_scale=1e16, ny_range=None, sky_hack= True,nx_range=None):
    """Return the RSS+lsf from the given and LVM filename in the parsed command line arguments

    Earlier version of ``load_LVM_rss`` without the LSF and mask outputs. Not called within lvmdap.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.
    m2a : float
        Factor converting the header wavelength unit to Å. Defaults to ``1``.
    flux_scale : float
        Factor applied to both flux and errors; reset to 1 when the data appear already scaled.
        Defaults to ``1e+16``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    sky_hack : bool
        If True, try the ``sky_hack_f`` correction. Defaults to ``True``.
    nx_range : pair of int or None
        Lower and upper wavelength indices for slicing the input. Defaults to ``None``.

    Returns
    -------
    wl__w : numpy.ndarray, shape (n_wave,)
        Wavelength in Å.
    rss_f_spectra : numpy.ndarray, shape (n_fiber, n_wave)
        Scaled flux.
    rss_e_spectra : numpy.ndarray, shape (n_fiber, n_wave)
        Scaled 1-sigma errors.
    rss_f_hdr : astropy.io.fits.Header
        FLUX header.
    rss_0_hdr : astropy.io.fits.Header
        Primary header.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    hdu = fits.open(lvm_file, memmap=False)
    rss_0_hdr = hdu[0].header
    rss_f_spectra = hdu['FLUX'].data
    rss_f_hdr = hdu['FLUX'].header
    mask = hdu['MASK'].data


#    rss_f_spectra[mask==1]=np.nan
    
    try:
        crval1=rss_f_hdr['CRVAL1']
    except:
        rss_f_hdr = hdu[0].header
    #    rss_f_hdr = hdu['FLUX'].header
    #    rss_sky = hdu['SKY'].data
    
    try:
        rss_ivar = hdu['IVAR'].data
        hdu_e = fits.ImageHDU(data=1/np.sqrt(rss_ivar),header=hdu[1].header,name='ERROR')
        hdu.append(hdu_e)
        Cframe=False
    except:
        Cframe=True

    try:
        rss_e_spectra = hdu['ERROR'].data
 #       rss_e_spectra[mask==1]=np.nan


    except:
        rss_e_spectra = np.ones(rss_f_spectra.shape)
        std_spectra = 0.1*np.nanstd(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51)),axis=1)
        for I,std_now in enumerate(std_spectra):
            rss_e_spectra[I,:]=std_now*rss_e_spectra[I,:]
    wl__w = np.array([rss_f_hdr["CRVAL1"] + i*rss_f_hdr["CDELT1"] for i in range(hdu['FLUX'].data.shape[1])])
    wl__w = wl__w*m2a
    #
    # We need to revise the errors!
    #
    mean_flux = np.nanmedian(rss_f_spectra[:,5000:6000])
    #print(f'# mean_flux = {mean_flux}')
    if (mean_flux>1e-3):
        flux_scale=1
        print(f'# mean_flux = {mean_flux} does not seem to be in 10^-16 cgs')
    rss_f_spectra=rss_f_spectra*flux_scale
    rss_e_spectra=rss_e_spectra*flux_scale
    rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]*m2a
    rss_f_hdr["CDELT1"]=rss_f_hdr["CDELT1"]*m2a
    rss_f_hdr['NAXIS1']=hdu['FLUX'].data.shape[1]
    rss_f_hdr['NAXIS2']=hdu['FLUX'].data.shape[0]
    #ny=hdr['NAXIS2']
    
    if (sky_hack == True):
        print(f'# sky re-evaluated')
        try:
            rss_sky = hdu['SKY'].data
            rss_f_spectra=sky_hack_f(rss_f_spectra, rss_sky, rss_f_hdr)
        except:
            print('# sky-hack did not work')
            sky_hack = False

    if (nx_range != None):
        print(f'# X-axis trimmed: {nx_range}')
        rss_f_spectra=rss_f_spectra[:,nx_range[0]:nx_range[1]]
        rss_e_spectra=rss_e_spectra[:,nx_range[0]:nx_range[1]]
        wl__w=wl__w[nx_range[0]:nx_range[1]]
        rss_f_hdr['NAXIS1']=nx_range[1]-nx_range[0]+1
        rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]+nx_range[0]*rss_f_hdr["CDELT1"]
    
    if (ny_range != None):
        print(f'# Y-axis trimmed: {ny_range}')
        rss_f_spectra=rss_f_spectra[ny_range[0]:ny_range[1],:]
        rss_e_spectra=rss_e_spectra[ny_range[0]:ny_range[1],:]
        rss_f_hdr['NAXIS2']=ny_range[1]-ny_range[0]+1
    rss_e_spectra=np.abs(rss_e_spectra)
    return wl__w, rss_f_spectra, rss_e_spectra, rss_f_hdr, rss_0_hdr


#
# Load an standard LVM RSS file
#
def load_LVMSIM_rss(lvm_file, m2a=1, flux_scale=1e16, ny_range=None, nx_range=None):
    """Return the RSS from the given and LVM filename in the parsed command line arguments

    Called by ``load_input_data`` for LVM simulator files (``--lvmsim``): reads the TARGET and ERR
    extensions (or a constant error of 3 × the flux standard deviation when ERR is missing) and
    scales flux and errors by the same ``flux_scale``.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.
    m2a : float
        Factor converting the header wavelength unit to Å. Defaults to ``1``.
    flux_scale : float
        Factor applied to both flux and errors. Defaults to ``1e+16``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    nx_range : pair of int or None
        Lower and upper wavelength indices for slicing the input. Defaults to ``None``.

    Returns
    -------
    wl__w : numpy.ndarray, shape (n_wave,)
        Wavelength in Å.
    rss_f_spectra : numpy.ndarray, shape (n_fiber, n_wave)
        Scaled flux.
    rss_e_spectra : numpy.ndarray, shape (n_fiber, n_wave)
        Scaled 1-sigma errors.
    rss_f_hdr : astropy.io.fits.Header
        TARGET header.
    rss_0_hdr : astropy.io.fits.Header
        Primary header.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    hdu = fits.open(lvm_file, memmap=False)
    rss_0_hdr = hdu[0].header
    rss_f_spectra = hdu['TARGET'].data
    rss_f_hdr = hdu['TARGET'].header
    rss_sky = hdu['SKY'].data
    try:
        rss_e_spectra = hdu['ERR'].data#+np.abs(rss_f_spectra)
    except:
        rss_e_spectra = 3*np.nanstd(np.abs(rss_f_spectra))*np.ones(rss_f_spectra.shape)
        #rss_e_spectra = 3*np.nanstd(np.abs(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51))))*np.ones(rss_f_spectra.shape)
        #rss_e_spectra = np.abs(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51)))  
    # We force an arbitrary (?) error      
    #rss_e_spectra = np.abs(0.07*rss_f_spectra)+0.07*np.nanmean(np.abs(rss_f_spectra[rss_f_spectra>0]))
    #rss_e_spectra = np.abs(0.07*rss_f_spectra)+0.07*np.nanmean(np.abs(rss_f_spectra[rss_f_spectra>0]))
#    rss_e_spectra = 2*median_filter(np.abs(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51))),size=(1,51))        
    wl__w = np.array([rss_f_hdr["CRVAL1"] + i*rss_f_hdr["CDELT1"] for i in range(rss_f_hdr["NAXIS1"])])
    wl__w = wl__w*m2a
    rss_f_spectra=rss_f_spectra*flux_scale
    #
    # We need to revise the errors!
    #
    rss_e_spectra=rss_e_spectra*flux_scale
    rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]*m2a
    rss_f_hdr["CDELT1"]=rss_f_hdr["CDELT1"]*m2a

    if (nx_range != None):
        print(f'# X-axis trimmed: {nx_range}')
        rss_f_spectra=rss_f_spectra[:,nx_range[0]:nx_range[1]]
        rss_e_spectra=rss_e_spectra[:,nx_range[0]:nx_range[1]]
        wl__w=wl__w[nx_range[0]:nx_range[1]]
        rss_f_hdr['NAXIS1']=nx_range[1]-nx_range[0]+1
        rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]+nx_range[0]*rss_f_hdr["CDELT1"]
    
    if (ny_range != None):
        print(f'# Y-axis trimmed: {ny_range}')
        rss_f_spectra=rss_f_spectra[ny_range[0]:ny_range[1],:]
        rss_e_spectra=rss_e_spectra[ny_range[0]:ny_range[1],:]
        rss_f_hdr['NAXIS2']=ny_range[1]-ny_range[0]+1
    return wl__w, rss_f_spectra, rss_e_spectra, rss_f_hdr, rss_0_hdr


#
# Load an standard LVM RSS file
#
def load_in_rss(lvm_file, nHDU=0, m2a=1, flux_scale=1e16, ny_range=None, nx_range=None,
                get_lsf=False, get_mask=False):
    """Return the RSS from the given and LVM filename in the parsed command line arguments

    Called by ``load_input_data`` for generic RSS files (``--in_rss``): flux from extension ``nHDU``
    and errors from ERR, or, when ERR is missing, a per-fiber constant of 0.1 × the standard
    deviation of the flux minus its 51-pixel median filter. Flux and errors are scaled by the same
    ``flux_scale``.

    Parameters
    ----------
    lvm_file : str or pathlib.Path
        Input LVM spectral FITS file.
    nHDU : int
        Index of the extension holding the flux. Defaults to ``0``.
    m2a : float
        Factor converting the header wavelength unit to Å. Defaults to ``1``.
    flux_scale : float
        Factor applied to both flux and errors. Defaults to ``1e+16``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    nx_range : pair of int or None
        Lower and upper wavelength indices for slicing the input. Defaults to ``None``.

    Returns
    -------
    wl__w : numpy.ndarray, shape (n_wave,)
        Wavelength in Å.
    rss_f_spectra : numpy.ndarray, shape (n_fiber, n_wave)
        Scaled flux.
    rss_e_spectra : numpy.ndarray, shape (n_fiber, n_wave)
        Scaled 1-sigma errors.
    rss_f_hdr : astropy.io.fits.Header
        Header of the flux extension.
    rss_0_hdr : astropy.io.fits.Header
        Primary header.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    hdu = fits.open(lvm_file, memmap=False)
    rss_0_hdr = hdu[0].header
    rss_f_spectra = hdu[nHDU].data
    rss_f_hdr = hdu[nHDU].header
    if 'ERR' in hdu:
        rss_e_spectra = hdu['ERR'].data
    elif 'ERROR' in hdu:
        rss_e_spectra = hdu['ERROR'].data
    else:
        rss_e_spectra = np.ones(rss_f_spectra.shape)
        std_spectra = 0.1*np.nanstd(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51)),axis=1)
        for I,std_now in enumerate(std_spectra):
            rss_e_spectra[I,:]=std_now*rss_e_spectra[I,:]
        #0.03*np.abs(median_filter(rss_f_spectra,size=(1,51)))+3*np.nanstd(np.abs(rss_f_spectra))*np.ones(rss_f_spectra.shape)
#        rss_e_spectra = 3*np.nanstd(np.abs(rss_f_spectra))*np.ones(rss_f_spectra.shape)
        #rss_e_spectra = np.nanstd(rss_f_spectra-median_filter(rss_f_spectra,size=(1,51)))*np.ones(rss_f_spectra.shape)
        #rss_e_spectra = 0.03*np.abs(median_filter(rss_f_spectra,size=(1,51)))  
    lsf = hdu['LSF'].data if get_lsf and 'LSF' in hdu else None
    mask = hdu['MASK'].data if get_mask and 'MASK' in hdu else None
    hdu.close()
    for name, array in (('LSF', lsf), ('MASK', mask)):
        if array is not None and array.shape != rss_f_spectra.shape:
            raise ValueError(f'{name} shape {array.shape} != FLUX shape {rss_f_spectra.shape}')
    wl__w = np.array([rss_f_hdr["CRVAL1"] + i*rss_f_hdr["CDELT1"] for i in range(rss_f_hdr["NAXIS1"])])
    wl__w = wl__w*m2a
    rss_f_spectra=rss_f_spectra*flux_scale
    #
    # We need to revise the errors!
    #
    rss_e_spectra=rss_e_spectra*flux_scale
    rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]*m2a
    rss_f_hdr["CDELT1"]=rss_f_hdr["CDELT1"]*m2a

    if (nx_range != None):
        print(f'# X-axis trimmed: {nx_range}')
        rss_f_spectra=rss_f_spectra[:,nx_range[0]:nx_range[1]]
        rss_e_spectra=rss_e_spectra[:,nx_range[0]:nx_range[1]]
        wl__w=wl__w[nx_range[0]:nx_range[1]]
        rss_f_hdr['NAXIS1']=nx_range[1]-nx_range[0]+1
        rss_f_hdr["CRVAL1"]=rss_f_hdr["CRVAL1"]+nx_range[0]*rss_f_hdr["CDELT1"]
    
    if (ny_range != None):
        print(f'# Y-axis trimmed: {ny_range}')
        rss_f_spectra=rss_f_spectra[ny_range[0]:ny_range[1],:]
        rss_e_spectra=rss_e_spectra[ny_range[0]:ny_range[1],:]
        rss_f_hdr['NAXIS2']=ny_range[1]-ny_range[0]+1
    result = (wl__w, rss_f_spectra, rss_e_spectra, rss_f_hdr, rss_0_hdr)
    rows = slice(*ny_range) if ny_range is not None else slice(None)
    columns = slice(*nx_range) if nx_range is not None else slice(None)
    if get_lsf:
        result += (None if lsf is None else lsf[rows, columns] / 2.354,)
    if get_mask:
        result += (np.zeros(rss_f_spectra.shape, dtype=np.uint8) if mask is None
                   else mask[rows, columns],)
    return result



PLATESCALE = 112.36748321030637


def rotate(xx,yy,angle):
    # rotate x and y cartesian coordinates by angle (in degrees)
    # about the point (0,0)
    """Rotate the supplied planar coordinates.

    Used by ``make_radec`` to rotate focal-plane offsets by the position angle before converting
    them to RA and Dec.

    Parameters
    ----------
    xx : array-like
        X coordinates.
    yy : array-like
        Y coordinates.
    angle : float or None
        Rotation angle in degrees (None = 0); the coordinates are rotated by −angle.

    Returns
    -------
    xx1 : numpy.ndarray
        Rotated x.
    yy1 : numpy.ndarray
        Rotated y.
    """
    if (angle == None):
        angle=0.0
    theta = -1.*angle * np.pi / 180. # in radians
    xx1 = np.cos(theta) * xx - np.sin(theta) * yy
    yy1 = np.sin(theta) * xx + np.cos(theta) * yy
    return xx1, yy1

def make_radec(xx0,yy0,ra,dec,pa):
    """Transform focal-plane offsets into sky coordinates.

    Used by ``read_PT`` (and the diagnostic ``read_file``) when SLITMAP has no fiber coordinates:
    focal-plane positions in mm are rotated by the position angle, converted to arcsec with the LVM
    plate scale of 112.367 arcsec/mm and added to the pointing centre, with the RA offset divided by
    cos(Dec).

    Parameters
    ----------
    xx0 : array-like
        Fiber x positions in the focal plane in mm (SLITMAP ``xpmm``).
    yy0 : array-like
        Fiber y positions in mm (SLITMAP ``ypmm``).
    ra : float or array-like
        Right ascension in degrees.
    dec : float or array-like
        Declination in degrees.
    pa : float or None
        Position angle in degrees (None = 0).

    Returns
    -------
    ra_fib : array-like
        Fiber right ascension in degrees.
    dec_fib : array-like
        Fiber declination in degrees.
    """
    PLATESCALE = 112.36748321030637
    if (pa == None):
        pa = 0.0
    if (ra == None):
        ra = 0.0
    if (dec == None):
        dec = 0.0
    xx, yy = rotate(xx0,yy0,pa)
    ra_fib = ra + xx*PLATESCALE/3600./np.cos(dec*np.pi/180.) 
    dec_fib = dec - yy*PLATESCALE/3600. 
    return ra_fib, dec_fib

    
def make_line(wave, r1, sci, wl_shift_vel, whichone):

    # Halpha
    """Extract an emission-band map from the science spectra.

    Quick-look band sums used by ``read_file`` for diagnostic maps; not part of the DAP
    measurements. Each quantity is the sum of the spectra in fixed rest-frame windows shifted by
    ``wl_shift_vel``.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    r1 : numpy.ndarray, shape (n_fiber, n_wave)
        RSS flux.
    sci : numpy.ndarray of bool or int
        Selection of the science fibers to return.
    wl_shift_vel : float
        Velocity in km/s used to shift the windows (λ × (1 + v/3e5)).
    whichone : str
        Quantity to return: ``'ha'``, ``'ha_sub'`` (continuum-subtracted Halpha), ``'sii'``,
        ``'sii_ratio'`` (6717/6731, NaN where the sum is below 10), ``'siii'``, ``'oiii'``,
        ``'oii'``, ``'oiii4363'``, ``'nii5755'`` or ``'r_cont'``.

    Returns
    -------
    numpy.ndarray, shape (n_selected,)
        The requested band sum or ratio per selected fiber.
    """
    wl_ha = (wave > 6560 + wl_shift_vel/3e5*6560) & (wave < 6570+ wl_shift_vel/3e5*6570)
    iis_ha = np.where(wl_ha)[0]
    ha = np.sum(r1[:,iis_ha],axis=1)[sci]

    wl_ha_cont = (wave > 6600+ wl_shift_vel/3e5*6600) & (wave < 6610+ wl_shift_vel/3e5*6610)
    iis_ha_cont = np.where(wl_ha_cont)[0]
    ha_cont = np.sum(r1[:,iis_ha_cont],axis=1)[sci]
        
        
    # SII doublet

    wl_sii1 = (wave > 6715+ wl_shift_vel/3e5*6715) & (wave < 6725+ wl_shift_vel/3e5*6725)
    iis_sii1 = np.where(wl_sii1)[0]
    sii1 = np.sum(r1[:,iis_sii1],axis=1)[sci]

    wl_sii2 = (wave > 6730+ wl_shift_vel/3e5*6730) & (wave < 6740+ wl_shift_vel/3e5*6740)
    iis_sii2 = np.where(wl_sii2)[0]
    sii2 = np.sum(r1[:,iis_sii2],axis=1)[sci]


    wl_sii_cont = (wave > 6700+ wl_shift_vel/3e5*6700) & (wave < 6710+ wl_shift_vel/3e5*6710)
    iis_sii_cont = np.where(wl_sii_cont)[0]
    sii_cont = np.sum(r1[:,iis_sii_cont],axis=1)[sci]
        
        
    # [SIII]9069

    wl_siii9068 = (wave > 9065+ wl_shift_vel/3e5*9065) & (wave < 9075+ wl_shift_vel/3e5*9075)
    iis_siii9068 = np.where(wl_siii9068)[0]
    siii9068 = np.sum(r1[:,iis_siii9068],axis=1)[sci]
    
    # [OIII]5007
    wl_oiii = (wave > 5000 + wl_shift_vel/3e5*5000) & (wave < 5015+ wl_shift_vel/3e5*5015)
    iis_oiii = np.where(wl_oiii)[0]
    oiii = np.sum(r1[:,iis_oiii],axis=1)[sci]
    
    
    # [OIII]4363    
    wl_oiii4363 = (wave > 4360 + wl_shift_vel/3e5*4360) & (wave < 4365+ wl_shift_vel/3e5*4365)
    iis_oiii4363 = np.where(wl_oiii4363)[0]
    oiii4363 = np.sum(r1[:,iis_oiii4363],axis=1)[sci]

    wl_oiii4363_cont = (wave > 4375+ wl_shift_vel/3e5*4375) & (wave < 4380+ wl_shift_vel/3e5*4380)
    iis_oiii4363_cont = np.where(wl_oiii4363_cont)[0]
    oiii4363_cont = np.sum(r1[:,iis_oiii4363_cont],axis=1)[sci]
   
    # [OII]3727
    wl_oii = (wave > 3720 + wl_shift_vel/3e5*3720) & (wave < 3732+ wl_shift_vel/3e5*3732)
    iis_oii = np.where(wl_oii)[0]
    oii = np.sum(r1[:,iis_oii],axis=1)[sci]
    
    #[NII]5755
    wl_nii5755 = (wave > 5752 + wl_shift_vel/3e5*5752) & (wave < 5758+ wl_shift_vel/3e5*5758)
    iis_nii5755 = np.where(wl_nii5755)[0]
    nii5755 = np.sum(r1[:,iis_nii5755],axis=1)[sci]

    wl_nii5755_cont = (wave > 5710+ wl_shift_vel/3e5*5710) & (wave < 5715+ wl_shift_vel/3e5*5715)
    iis_nii5755_cont = np.where(wl_nii5755_cont)[0]
    nii5755_cont = np.sum(r1[:,iis_nii5755_cont],axis=1)[sci]
    
    wl_nii5755_cont2 = (wave > 5770+ wl_shift_vel/3e5*5770) & (wave < 5775+ wl_shift_vel/3e5*5775)
    iis_nii5755_cont2 = np.where(wl_nii5755_cont2)[0]
    nii5755_cont2 = np.sum(r1[:,iis_nii5755_cont2],axis=1)[sci]
   
    #r band
    wl_r = (wave > 5500 + wl_shift_vel/3e5*5500) & (wave < 6900+ wl_shift_vel/3e5*6900)
    iis_r = np.where(wl_r)[0]
    r = np.sum(r1[:,iis_r],axis=1)[sci]


    if whichone == 'ha':
        return ha
    if whichone == 'ha_sub':
        return ha - ha_cont
    if whichone == 'sii':
        return sii1 + sii2
    if whichone == 'sii_ratio':
        ratio = sii1/sii2
        ratio[sii1+sii2 < 10] = np.nan
        return ratio
    if whichone == 'siii':
        return siii9068
    
    if whichone == 'oiii': 
        return oiii
    
    if whichone == 'oii':
        return oii
    
    if whichone == 'oiii4363':
        return oiii4363 - oiii4363_cont
    
    if whichone == 'nii5755':
        return nii5755 - (nii5755_cont + nii5755_cont2)/2.
   
    if whichone == 'r_cont':
        return r


#
# Routine to aveage all rows in a table
#
def Table_mean_rows(input_table):
    """Average the columns of a table over its rows.

    Used by archival ``_cmdline`` scripts to build a one-row pointing table for the integrated
    spectrum: numeric columns are averaged with ``nanmean``, other columns take the first row's
    value.

    Parameters
    ----------
    input_table : astropy.table.Table
        Table to average.

    Returns
    -------
    astropy.table.Table
        One row, with the NaN-aware mean for numeric columns and the first row value for
        other columns.
    """
    mean_values = {}
    for col in input_table.colnames:
        if np.issubdtype(input_table[col].dtype, np.number):
            mean_values[col] = np.nanmean(input_table[col])
        else:
            mean_values[col] = input_table[col][0]  # Handle non-numeric columns if necessary
    mean_row = {col: [mean_values[col]] for col in input_table.colnames if mean_values[col] is not None}
    output_table = Table(mean_row)
    return output_table


#
# routine to read into an astropy table the Emission line list file
#

def read_tab_EL(el_file='_legacy/emission_lines_long_list.LVM'):
    # Use a wide string column: S2 silently truncates e.g. Halpha -> Ha.
    """Read emission-line wavelengths and identifiers.

    Called by ``dap.py`` to read the emission-line lists given in the YAML (``emission_lines_file``,
    ``emission_lines_file_long``, sky lists). Each line of the file holds a wavelength in Å followed
    by the line identifier.

    Parameters
    ----------
    el_file : str or pathlib.Path
        Path of the line-list file. Defaults to ``'_legacy/emission_lines_long_list.LVM'``.

    Returns
    -------
    tab_el : astropy.table.Table
        Columns ``id`` (str) and ``wl`` (float32, Å), in file order.
    """
    tab_el=Table(names=('id','wl'), dtype=('U64', 'f4'))
    with open(el_file) as my_file:
        for line in my_file:
            line=line.replace('\n','')
            a_line= re.split(' +', line)#.rstrip('\n'))
            tab_el.add_row((a_line[1],a_line[0]))
    return tab_el


    
def read_file(file_ID, mjd, whichone = 'ha', wl_shift_vel = 0., nobad=False):
    """Read an LVM exposure and extract a selected science-line map.

    Old diagnostic helper that reads ``lvmCFrame-<file_ID>.fits`` from the module-level
    ``DIR_redux`` directory and returns fiber coordinates and a ``make_line`` quick-look quantity.
    Not called within lvmdap.

    Parameters
    ----------
    file_ID : str
        Exposure number as written in the file name.
    mjd : str
        MJD sub-directory of ``DIR_redux``.
    whichone : str
        Quantity passed to ``make_line``. Defaults to ``'ha'``.
    wl_shift_vel : float
        Velocity in km/s used to shift the ``make_line`` windows. Defaults to ``0.0``.
    nobad : bool
        If True, keep only good science fibers. Defaults to ``False``.

    Returns
    -------
    tuple
        ``(ra_fib, dec_fib, line_flux)`` arrays for the selected fibers.
    """
    pref = DIR_redux + (mjd) + '/'
    
    # read in the rss file
    rsshdu = fits.open(pref+'lvmCFrame-'+file_ID+'.fits')

    hdr = rsshdu[0].header

    r1 = rsshdu[1].data
    r1_hdr = rsshdu[1].header
    r1_err = rsshdu[2]

    wave=rsshdu[4].data 

    tab = Table(rsshdu[6].data)
    sci = (tab['targettype']=='science')
    if nobad:
        sci = (tab['targettype']=='science') & (tab['fibstatus'] == 0)

    rsshdu.close()

    # get ra/dec measured from coadd guiders?
    agcam_coadd = DIR_agcam+mjd+'/'+'lvm.sci.coadd_s'+file_ID+'.fits'
    if os.path.isfile(agcam_coadd):
        agcam_hdu = fits.open(agcam_coadd)
        agcam_hdr = agcam_hdu[1].header
        w = WCS(agcam_hdr)
        cen = w.pixel_to_world(2500,1000)
        racen = cen.ra.deg  #agcam_hdr['RAMEAS']
        deccen = cen.dec.deg #agcam_hdr['DECMEAS']
        pa = agcam_hdr['PAMEAS'] - 180.
        agcam_hdu.close()
    else:
        racen = hdr['POSCIRA']
        deccen = hdr['POSCIDE']
        try:
            pa = hdr['POSCIPA']
        except:
            pa = 0.0
            hdr['POSCIPA'] = pa

    if (pa == None):
        pa = 0.0
        hdr['POSCIPA'] = pa

    if 'fib_ra' in tab.colnames and 'fib_dec' in tab.colnames:
        ra_fib = tab['fib_ra'][sci]
        dec_fib = tab['fib_dec'][sci]
    else:
        ra_fib, dec_fib = make_radec(tab['xpmm'][sci], tab['ypmm'][sci], racen, deccen, pa)
    #ra_fib, dec_fib = make_radec(tab['xpmm'][sci], tab['ypmm'][sci], racen, deccen, pa)

    line_flux = make_line(wave, r1,sci, wl_shift_vel, whichone)

    return ra_fib.data, dec_fib.data, line_flux

def plotty(line_dict, vmin, vmax, title, filename, size=30):
#    size = 30

    """Plot a selected line map in sky coordinates.

    Old diagnostic scatter plot of a ``read_file`` result. Not called within lvmdap.

    Parameters
    ----------
    line_dict : dict
        Arrays under ``'ra_fib'``, ``'dec_fib'`` and ``'line'``.
    vmin : float
        Lower colour limit.
    vmax : float
        Upper colour limit.
    title : str
        Plot title.
    filename : str
        File name without extension; written to ``figs/<filename>.png``.
    size : float
        Marker area in points squared. Defaults to ``30``.

    Notes
    -----
    Writes ``figs/<filename>.png``.
    """
    fig = plt.figure(figsize=(8,8))
#    for dd in line_dict:
#        d = line_dict[dd]
#        print(dd,d)
    plt.scatter(line_dict['ra_fib'],line_dict['dec_fib'], c =line_dict['line'] ,s=size,vmin = vmin, vmax = vmax)

    plt.title(title)
    plt.xlabel('Ra [deg]')
    plt.ylabel('Dec [deg]')
    plt.colorbar()

    ax = plt.gca()

    xx = ax.get_xlim()
    plt.xlim(xx[1],xx[0])

    ax.set_aspect('equal', adjustable='box')
    plt.draw()
    plt.show()
    fig.savefig('figs/'+filename+'.png')

    plt.close()

def read_RSS_PT(fitsfile, nobad=False, ny_range=None, exposure=666):
    """Read pointing metadata associated with RSS rows.

    Called by ``load_input_data`` for generic RSS input with a ``PT`` extension: reads it and adds
    ``id`` (from ``fiberid`` or ``<exposure>.<row>``), ``mask`` (all True), ``fiberid`` and
    ``exposure`` columns.

    Parameters
    ----------
    fitsfile : str or pathlib.Path
        RSS FITS file containing a ``PT`` extension.
    nobad : bool
        Unused. Defaults to ``False``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    exposure : int
        Exposure number written into the ``id`` and ``exposure`` columns. Defaults to ``666``.

    Returns
    -------
    tab : astropy.table.Table
        Pointing table, one row per RSS row (after ``ny_range``).
    """
    rsshdu = fits.open(fitsfile)
    hdr = rsshdu[0].header
    hdr['exposure']=exposure
    tab = Table(rsshdu['PT'].data)
    sci = np.full(len(tab), True)
    fiberid=tab['id']
    exp_fib=[]
    for IfibID,fibID in enumerate(fiberid):
        exp_fib.append(str(hdr['exposure'])+'.'+str(IfibID))
    try:
        tab['id'] = tab['fiberid']
    except:
        tab['id'] = np.array(exp_fib)
    tab['mask']=sci
    tab['fiberid']=fiberid
    tab['exposure']=hdr['exposure']*np.ones(len(tab),dtype=int)
    if (ny_range != None):
        tab=tab[ny_range[0]:ny_range[1]]
    return tab


def read_MaStar_PT(fitsfile, agcam_coadd, nobad=False, ny_range=None, exposure=666):
    """Build pointing metadata for MaStar-format input.

    Called by ``load_input_data`` for MaStar-format input: builds the pointing table from the
    ``CATALOGUE`` extension.

    Parameters
    ----------
    fitsfile : str or pathlib.Path
        Input FITS file containing a ``CATALOGUE`` extension.
    agcam_coadd : str
        Unused (callers pass ``'none'``).
    nobad : bool
        Unused. Defaults to ``False``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    exposure : int
        Exposure number written into the ``id`` and ``exposure`` columns. Defaults to ``666``.

    Returns
    -------
    tab : astropy.table.Table
        Pointing table with ``id``, ``ra``, ``dec``, ``mask``, ``fiberid`` and ``exposure``.
    """
    rsshdu = fits.open(fitsfile)

    hdr = rsshdu[0].header
    hdr['exposure']=exposure
    tab = Table(rsshdu['CATALOGUE'].data)
    sci = np.full(len(tab), True)
    fiberid=tab['ID']
    exp_fib=[]
    for fibID in fiberid:
        exp_fib.append(str(hdr['exposure'])+'.'+str(fibID))
    tab['id']=np.array(exp_fib)
    tab['ra']=tab['RA']
    tab['dec']=tab['DEC']
    tab['mask']=sci
    tab['fiberid']=fiberid
    tab['exposure']=hdr['exposure']*np.ones(len(tab),dtype=int)
    if (ny_range != None):
        tab=tab[ny_range[0]:ny_range[1]]
    return tab
    

def read_LVMSIM_PT(fitsfile, agcam_coadd, nobad=False, ny_range=None, exposure=666):
    """Build the pointing table for simulated LVM spectra.

    Called by ``load_input_data`` for LVM simulator files: builds the pointing table from the
    ``FIBERID`` extension and the RA/DEC of the primary header.

    Parameters
    ----------
    fitsfile : str or pathlib.Path
        Simulator FITS file.
    agcam_coadd : str
        Unused (callers pass ``'none'``).
    nobad : bool
        Unused. Defaults to ``False``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.
    exposure : int
        Exposure number written into the ``id`` and ``exposure`` columns. Defaults to ``666``.

    Returns
    -------
    tab : astropy.table.Table
        Pointing table with ``id``, ``ra``, ``dec``, ``mask``, ``fiberid`` and ``exposure``.
    """
    rsshdu = fits.open(fitsfile)

    hdr = rsshdu[0].header
    hdr['exposure']=exposure
    tab = Table(rsshdu['FIBERID'].data)
    sci = np.full(len(tab), True)
    racen = hdr['RA']
    deccen = hdr['DEC']
    pa = 0

    ra_fib = racen+tab['x']/3600./np.cos(deccen*np.pi/180.) 
    dec_fib = deccen- tab['y']/3600. 

    fiberid=tab['id']
    exp_fib=[]
    for fibID in fiberid:
        exp_fib.append(str(hdr['exposure'])+'.'+str(fibID))
    tab=Table()
    tab['id']=np.array(exp_fib)
    tab['ra']=ra_fib.data
    tab['dec']=dec_fib.data
    tab['mask']=sci
    tab['fiberid']=fiberid
    tab['exposure']=hdr['exposure']*np.ones(len(tab),dtype=int)
    if (ny_range != None):
        tab=tab[ny_range[0]:ny_range[1]]
    return tab
    

def read_PT(fitsfile, agcam_coadd, nobad=False, ny_range=None):
    """Read science-fiber pointing metadata from a native exposure.

    Called by ``load_input_data`` for LVM SFrame/CFrame files. Builds the pointing table (PT) from
    SLITMAP: fiber RA/Dec from its ``ra``/``dec`` or ``fib_ra``/``fib_dec`` columns or, failing
    that, from ``xpmm``/``ypmm`` with ``make_radec`` and the pointing centre (guide-camera coadd WCS
    if given, else ``POSCIRA``/``POSCIDE``/``POSCIPA``).

    Parameters
    ----------
    fitsfile : str or pathlib.Path
        LVM frame with a ``SLITMAP`` extension.
    agcam_coadd : str
        Path of a guide-camera coadd whose WCS gives the pointing centre and PA; a non-existing
        path (callers pass ``'none'``) uses the header keywords.
    nobad : bool
        If True, only good science fibers (``targettype == 'science'`` and ``fibstatus == 0``)
        are kept. Defaults to ``False``.
    ny_range : pair of int or None
        Lower and upper spectrum-row indices for slicing the input. Defaults to ``None``.

    Returns
    -------
    tab : astropy.table.Table
        Columns ``id`` (``'<exposure>.<fiberid>'``), ``ra``, ``dec`` (degrees), ``mask`` (True
        for good science fibers), ``fiberid`` and ``exposure``, after ``ny_range``.
    """
    rsshdu = fits.open(fitsfile)

    hdr = rsshdu[0].header
    tab = Table(rsshdu['SLITMAP'].data)
    sci = np.full(len(tab), True)
    mask_bad = (tab['targettype']=='science') & (tab['fibstatus'] == 0) 
    if nobad:
        sci = (tab['targettype']=='science') & (tab['fibstatus'] == 0)
    rsshdu.close()

    # get ra/dec measured from coadd guiders?
    # agcam_coadd = DIR_agcam+mjd+'/'+'lvm.sci.coadd_s'+file_ID+'.fits'
    if os.path.isfile(agcam_coadd):
        agcam_hdu = fits.open(agcam_coadd)
        agcam_hdr = agcam_hdu[1].header
        w = WCS(agcam_hdr)
        cen = w.pixel_to_world(2500,1000)
        racen = cen.ra.deg  #agcam_hdr['RAMEAS']
        deccen = cen.dec.deg #agcam_hdr['DECMEAS']
        pa = agcam_hdr['PAMEAS'] - 180.
        agcam_hdu.close()
    else:
        racen = hdr['POSCIRA']
        deccen = hdr['POSCIDE']
        try:
            pa = hdr['POSCIPA']
        except:
            pa = 0.0
            hdr['POSCIPA'] = pa
    if (pa == None):
        pa = 0.0
        hdr['POSCIPA'] = pa
    if (('ra' in tab.colnames) and ('dec' in tab.colnames)):
        ra_fib = tab['ra']
        dec_fib = tab['dec']
    else:
        if 'fib_ra' in tab.colnames and 'fib_dec' in tab.colnames:
            ra_fib = tab['fib_ra'][sci]
            dec_fib = tab['fib_dec'][sci]
        else:
            ra_fib, dec_fib = make_radec(tab['xpmm'][sci], tab['ypmm'][sci], racen, deccen, pa)
#        ra_fib, dec_fib = make_radec(tab['xpmm'][sci], tab['ypmm'][sci], racen, deccen, pa)
    fiberid=tab['fiberid'][sci]
    exp_fib=[]
    for fibID in fiberid:
        exp_fib.append(str(hdr['exposure'])+'.'+str(fibID))
    tab=Table()
    tab['id']=np.array(exp_fib)
    tab['ra']=ra_fib.data
    tab['dec']=dec_fib.data
    tab['mask']=mask_bad
    tab['fiberid']=fiberid
    tab['exposure']=hdr['exposure']*np.ones(len(tab),dtype=int)
    if (ny_range != None):
        tab=tab[ny_range[0]:ny_range[1]]
#    print(len(sci))
#    tab['mask']=sci
#    print(sci)
    return tab


def rsp_print_header(filename,wavenorm=None):
    """Writes the main output file header.

    Legacy writer of the commented column list of the RSP text output (minimum chi-square,
    luminosity- and mass-weighted ages and metallicities, Av, redshift, dispersion, ...). Not called
    within lvmdap.

    Parameters
    ----------
    filename : str
        Output filename.

    wavenorm : float or None
        Normalization wavelength in Å written in the ``# WAVE_NORM`` line (written as ``None``
        when not given). Defaults to ``None``.

    Notes
    -----
    Copied from a ``StellarSynthesis`` method: it refers to ``self.filename`` and
    ``self.filename_nl_fit``, which do not exist in this module-level function, so a call raises
    ``NameError``. Not called within lvmdap.
    """
    if isinstance(filename, io.TextIOWrapper):
        f_outfile = filename
    else:
        f_outfile = open(filename, 'a')
        
    print(f'# (1) MIN_CHISQ', file=f_outfile)
    print(f'# (2) LW Age (Gyr)', file=f_outfile)
    print(f'# (3) LW Age error', file=f_outfile)
    print(f'# (4) LW metallicity', file=f_outfile)
    print(f'# (5) LW metallicity error', file=f_outfile)
    print(f'# (6) Av', file=f_outfile)
    print(f'# (7) AV error', file=f_outfile)
    print(f'# (8) redshift', file=f_outfile)
    print(f'# (9) redshift error', file=f_outfile)
    print(f'# (10) velocity dispersion sigma, in AA', file=f_outfile)
    print(f'# (11) velocity dispersion error', file=f_outfile)
    print(f'# (12) median_FLUX', file=f_outfile)
    print(f'# (13) redshift_ssp', file=f_outfile)
    print(f'# (14) med_flux', file=f_outfile)
    print(f'# (15) StdDev_residual', file=f_outfile)
    print(f'# (16) MW Age (Gyr)', file=f_outfile)
    print(f'# (17) MW Age error', file=f_outfile)
    print(f'# (18) MW metallicity', file=f_outfile)
    print(f'# (19) MW metallicity error', file=f_outfile)
    print(f'# (20) Systemic Velocity km/s ', file=f_outfile)
    print(f'# (21) Log10 Average Mass-to-Light Ratio', file=f_outfile)
    print(f'# (22) Log10 Mass', file=f_outfile)
    print(f'# SSP_SFH {self.filename} ', file=f_outfile)
    print(f'# SSP_KIN {self.filename_nl_fit} ', file=f_outfile)
    print(f'# WAVE_NORM {wavenorm} AA', file=f_outfile)
    
    if not isinstance(filename, io.TextIOWrapper):
        f_outfile.close()


#
# Tool to plot a single spectrum in a simple way
#
def plot_spec_simple(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',\
              name='none',cmap=None,\
              x_min=3600,x_max=9400,y_min=-0.2,y_max=2,text='',\
              file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
             id_lines=None,output='junk.pdf',figsize=(22,12)):
    """Plot integrated observed and model spectra.

    The diagnostic uses the configured model planes, wavelength range and output path.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file (planes: observed, stellar, joint model, ...) inside ``dir``. Defaults
        to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit of the plot in Å. Defaults to ``9400``.
    y_min : float
        Lower flux limit (flux normalized to the median of the central 10 percent of pixels).
        Defaults to ``-0.2``.
    y_max : float
        Upper flux limit in the same normalized units. Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Legacy RSP text output read with ``read_rsp``. Defaults to
        ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    figsize : tuple of float
        Figure size in inches. Defaults to ``(22, 12)``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    tab_SSP=read_rsp(file_ssp)
    
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    data=hdu[0].data
    (ny,nx)=data.shape
#    data=np.mean(data,axis=1)
    i0 = int(nx*0.45)
    i1 = int(nx*0.55)

    data = data / np.median(data[0,i0:i1])
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    fig = plt.figure(figsize=figsize) 
    gs = fig.add_gridspec(nrows=5, ncols=7, left=0.075, right=0.97, hspace=0.0, wspace=0.05, bottom=0.12, top=0.99)
    ax0 = fig.add_subplot(gs[:-1, 0:6])
    ax1 = fig.add_subplot(gs[-1:, 0:6], sharex=ax0)
    ax2 = fig.add_subplot(gs[:, 6:7])
    ax2.axis('off')
    ax0.set_xlim(x_min,x_max)
    ax1.set_xlim(x_min,x_max)
    ax0.set_ylim(y_min,y_max)
    colors=color_cm_now(np.linspace(0,1,10))
    if (no_st==False):
        ax0.plot(wave,data[0,:],color=colors[7],alpha=1.0,label=r'Observed (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,data[1,:],color=colors[0],alpha=1.0,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,res,color=colors[4],alpha=1.0,\
             label=r'Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gas_model,color=colors[9],alpha=1.0,\
                 label=r'EL model')
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])
    ax0.axvspan(5600, 5850, alpha=1.0, color='grey',zorder=10)
    ax0.axvspan(7400, 7800, alpha=1.0, color='grey',zorder=10)
    
    
#    print(len(res),std_res,flux,flux/std_res)
    
#    ax0.plot(wave,data[1,:],color=colors[9],alpha=1.0)
    #ticks = np.arange(crval,crval+nx*cdelt, 500*cdelt)
    #print(ticks)
    #ax0.set_xticks(ticks)
    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    ax0.legend(handles, labels,loc=(0.5,0.7),frameon=False,handlelength=1.5,\
               ncol=2,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    ax1.fill_between(x, y0, y1,color=colors[4],alpha=1.0)
#    ax1.plot(wave,100*res,color=colors[4],alpha=1.0,label=r'Residual (O$_\lambda$-M$_\lambda$)')    
    ax1.plot(wave,100*res,color='white',alpha=1.0,label=r'Residual (O$_\lambda$-M$_\lambda$)')   
    if (id_lines != None):
        # #fb6f92
        # #fb6f92
        colors=['black','#ffc09f','#79addc','#fb6f92','#adf7b6','#ffee93']
        #colors=['darkred','firebrick','indianred']
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax1.plot([line['wl'],line['wl']],[-1+2.5*even,6],color=colors[even])
            ax1.text(line['wl'],-4+2.5*even,line['eline'],color=colors[even],\
                     fontsize='16',horizontalalignment='center')
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
    ax1.set_ylim(-6.5,6.5)
    ax1.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax1.set_ylabel(r'$<$R$_\lambda$/O$_{5500}$$>$[\%]', fontsize=23)
    ax0.set_ylabel(r'$<$O$_\lambda$/O$_{5500}$$>$', fontsize=23)
    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)

    if (no_model==False):
        cols=('MIN_CHISQ','Teff','e_Teff','Log_g','e_Log_g','Fe','e_Fe','alpha','e_alpha','z','e_z','disp','e_disp','Av','e_Av')
#        cols=('MIN_CHISQ','Av','AV_error','vel_sys','Teff','e_Teff','log_g','e_log_g','Fe_H','e_Fe_H','a_Fe','e_a_Fe')
        d=0.95/len(cols)
        for i,key in enumerate(cols):
            val=np.round(tab_SSP[key].value[0],3)
            skey=key.replace('_','\_')
            ax2.text(0.05,0.95-d*i,f'{skey} : {val}');   
    if (log==True):
        ax0.set_yscale('log')
#    fig.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)


#
# Simple routine to plot the output models of the DAP
# 
    
def plot_spectra_simple(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',n_sp=0,\
              name='none',cmap=None,\
              x_min=3600,x_max=9400,y_min=-0.2,y_max=2,text='',\
              file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
             id_lines=None,output='junk.pdf'):
    """Plot a selected RSS spectrum and its model.

    The diagnostic selects the requested fiber row and writes a figure.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file (planes: observed, stellar, joint model, ...) inside ``dir``. Defaults
        to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    n_sp : int
        Row (fiber) of the RSS MODEL file and of the RSP table to plot. Defaults to ``0``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit of the plot in Å. Defaults to ``9400``.
    y_min : float
        Lower flux limit (flux normalized to the median of the central 10 percent of pixels).
        Defaults to ``-0.2``.
    y_max : float
        Upper flux limit in the same normalized units. Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Legacy RSP text output read with ``read_rsp``. Defaults to
        ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    tab_SSP_RSS=read_rsp(file_ssp)
    tab_SSP=tab_SSP_RSS[n_sp]
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    data=hdu[0].data
    data=data[n_sp,:,:]
    (ny,nx)=data.shape
#    data=np.mean(data,axis=1)
    i0 = int(nx*0.45)
    i1 = int(nx*0.55)

    data = data / np.median(data[0,i0:i1])
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    fig = plt.figure(figsize=(22,12)) 
    gs = fig.add_gridspec(nrows=5, ncols=7, left=0.075, right=0.97, hspace=0.0, wspace=0.05, bottom=0.12, top=0.99)
    ax0 = fig.add_subplot(gs[:-1, 0:6])
    ax1 = fig.add_subplot(gs[-1:, 0:6], sharex=ax0)
    ax2 = fig.add_subplot(gs[:, 6:7])
    ax2.axis('off')
    ax0.set_xlim(x_min,x_max)
    ax1.set_xlim(x_min,x_max)
    ax0.set_ylim(y_min,y_max)
    colors=color_cm_now(np.linspace(0,1,10))
    if (no_st==False):
        ax0.plot(wave,data[0,:],color=colors[7],alpha=1.0,label=r'Observed (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,data[1,:],color=colors[0],alpha=1.0,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,res,color=colors[4],alpha=1.0,\
             label=r'Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gas_model,color=colors[9],alpha=1.0,\
                 label=r'EL model')
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])
    ax0.axvspan(5600, 5850, alpha=1.0, color='grey',zorder=10)
    ax0.axvspan(7400, 7800, alpha=1.0, color='grey',zorder=10)
    
    
#    print(len(res),std_res,flux,flux/std_res)
    
#    ax0.plot(wave,data[1,:],color=colors[9],alpha=1.0)
    #ticks = np.arange(crval,crval+nx*cdelt, 500*cdelt)
    #print(ticks)
    #ax0.set_xticks(ticks)
    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    ax0.legend(handles, labels,loc=(0.5,0.7),frameon=False,handlelength=1.5,\
               ncol=2,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    ax1.fill_between(x, y0, y1,color=colors[4],alpha=1.0)
#    ax1.plot(wave,100*res,color=colors[4],alpha=1.0,label=r'Residual (O$_\lambda$-M$_\lambda$)')    
    ax1.plot(wave,100*res,color='white',alpha=1.0,label=r'Residual (O$_\lambda$-M$_\lambda$)')   
    if (id_lines != None):
        colors=['black','#ffc09f','#79addc','#fb6f92','#adf7b6','#ffee93']
        #colors=['darkred','firebrick','indianred']
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax1.plot([line['wl'],line['wl']],[-1+2.5*even,6],color=colors[even])
            ax1.text(line['wl'],-4+2.5*even,line['eline'],color=colors[even],\
                     fontsize='16',horizontalalignment='center')
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
    ax1.set_ylim(-6.5,6.5)
    ax1.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax1.set_ylabel(r'$<$R$_\lambda$/O$_{5500}$$>$[\%]', fontsize=23)
    ax0.set_ylabel(r'$<$O$_\lambda$/O$_{5500}$$>$', fontsize=23)
    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)

    if (no_model==False):
        cols=('MIN_CHISQ','Teff','e_Teff','Log_g','e_Log_g','Fe','e_Fe','alpha','e_alpha','z','e_z','disp','e_disp','Av','e_Av')
#        cols=('MIN_CHISQ','Av','AV_error','vel_sys','Teff','e_Teff','log_g','e_log_g','Fe_H','e_Fe_H','a_Fe','e_a_Fe')
        d=0.95/len(cols)
        for i,key in enumerate(cols):
            try:
                val=np.round(tab_SSP[key].value,3)
            except:
                val=np.round(tab_SSP[key],3)
            skey=key.replace('_','\_')
            ax2.text(0.05,0.95-d*i,fr'{skey} : {val}');   
    if (log==True):
        ax0.set_yscale('log')
#    fig.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)

def read_rsp(file_ssp = 'output/m_lvmSCFrame-00006109'):
    """Read the stellar population fit summary.

    Used by the legacy plotting helpers to read the comma-separated RSP text output, taking the
    column names from its commented header (``header_columns_space``).

    Parameters
    ----------
    file_ssp : str
        Path of the RSP text output. Defaults to ``'output/m_lvmSCFrame-00006109'``.

    Returns
    -------
    tab_SSP : astropy.table.Table
        One row per fitted spectrum; ``BAD`` entries become NaN.
    """
    col_SSP=header_columns_space(file_ssp,2)
    tab_SSP=ascii.read(file_ssp, delimiter=',', guess=True, comment='\s*#', names=col_SSP,\
                       fill_values=[('BAD', np.nan)])
    return tab_SSP

#tab_SSP=read_rsp()
#list_columns(tab_SSP.columns)

def header_columns_space(filename,column):
    """Extract a column token from comment-header lines.

    The returned strings provide labels for legacy text products.

    Parameters
    ----------
    filename : str
        Text file with ``# (n) NAME ...`` comment lines.
    column : int
        Index of the whitespace-separated token in each comment line used as the column name.

    Returns
    -------
    col_NAME_NEW : list of str
        Column names in header order.
    """
    COMMENT_CHAR = '#'
    col_NAME = []
    with open(filename, 'r') as td:
        for line in td:
            if ((line[0] == COMMENT_CHAR) and (line.find('HEADER')==-1) and (line.find(')')>-1)):
                line.replace("\)","")
                line.replace("\(","")
                line.replace("\/","")
                info = re.split(' +', line.rstrip('\n'))
                info_now=info[column]
                for i in np.arange(column+1,len(info)):
                    if ((info[i]) and not (")" in info[i])):
                        info_now=info_now+'_'+info[i]
                col_NAME.append(info_now)
    counts = {k:v for k,v in Counter(col_NAME).items() if v > 1}
    col_NAME_NEW = col_NAME[:]
    for i in reversed(range(len(col_NAME))):
        item = col_NAME[i]
        if item in counts and counts[item]:
            if (counts[item]>1):
                col_NAME_NEW[i] += str(counts[item]-1)
            counts[item]-=1                
    return col_NAME_NEW


def read_coeffs_RSP(coeffs_file='output_dap/dap-4-00006109.coeffs.txt'):
    """Read template coefficients from the legacy RSP text product.

    Used by archival ``_cmdline`` scripts and ``sim_spec_rsp`` to read the legacy ``.coeffs.txt``
    output of the RSP fit into a table.

    Parameters
    ----------
    coeffs_file : str
        Path of the coefficients text file. Defaults to
        ``'output_dap/dap-4-00006109.coeffs.txt'``.

    Returns
    -------
    tab : astropy.table.Table
        Template coefficients, one row per template and fiber, with an ``id_fib`` column.
    """
    COMMENT_CHAR = '#'
    tab=Table()
    nfb=0
    vals_max=-1
    a_vals=[]
    with open(coeffs_file, 'r') as td:
        for line in td:
            if line[0] == COMMENT_CHAR:
                cols=line.split()
                cols=cols[1:]
                cols[0]='rsp'
            else:
                vals=line.split()
                a_vals.append(vals)
    a_vals=np.array(a_vals, dtype=float)
    n_models=int(np.max(a_vals[:,0]))
    n_fib=int(a_vals.shape[0]/n_models)
    id_fib=[]
    i_fib=0
    for i in a_vals[:,0]:
        if (i==0):
            i_fib=i_fib+1
        I_fib=i_fib-1
        id_fib.append(I_fib)
    tab=Table()
    tab['id_fib']=id_fib
    for i,col_now in enumerate(cols):
        val_now=a_vals[:,i]
        if (col_now=='rsp'):
            val_now=val_now.astype(int)
        tab.add_column(val_now,name=col_now)
    return(tab)

def read_elines_RSP(elines_file='output_dap/dap-4-00006109.elines.txt'):
    """Read emission-line results from the legacy RSP text product.

    Used by archival ``_cmdline`` scripts and ``sim_spec_rsp`` to read the legacy ``.elines.txt``
    FIT3D emission-line output into a table.

    Parameters
    ----------
    elines_file : str
        Path of the emission-line text file. Defaults to
        ``'output_dap/dap-4-00006109.elines.txt'``.

    Returns
    -------
    tab : astropy.table.Table
        One row per fitted line component, with an ``id_fib`` column.
    """
    COMMENT_CHAR = '#'
    tab=Table()
    nfb=0
    vals_max=-1
    a_vals=[]
    id_fib=0
    with open(elines_file, 'r') as td:
        for line in td:
            if line[0] == COMMENT_CHAR:
                cols=line.split()
                id_fib=int(cols[1])
            else:
                vals=line.split()
                vals=np.array(vals)
                if ((vals[0]=='eline') or (vals[0]=='poly1d')):
                    line_new=str(id_fib)+' '+line
                    vals=line_new.split()
                    a_vals.append(vals)
    a_vals=np.array(a_vals)
    a_vals=a_vals[:,0:10]
    tab=Table()
    tab.add_column(a_vals[:,0].astype(int),name='id_fib')
    tab.add_column(a_vals[:,1],name='model')
    tab.add_column(a_vals[:,2].astype(float),name='wl')
    tab.add_column(a_vals[:,4].astype(float),name='flux')
    tab.add_column(a_vals[:,5].astype(float),name='e_flux')
    tab.add_column(a_vals[:,6].astype(float),name='disp')
    tab.add_column(a_vals[:,7].astype(float),name='e_disp')
    tab.add_column(a_vals[:,8].astype(float),name='vel')
    tab.add_column(a_vals[:,9].astype(float),name='e_vel')    
    return tab



#
# routine to plot the spectra
#
def plot_spec(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',\
              name='none',cmap=None,\
              x_min=3600,x_max=9600,y_min=-0.2,y_max=2,text='',\
              file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
              id_lines=None,output='junk.pdf',c_map='carlos',do_legend=True, insets=None,y0_d=0.5,y1_d=2.5,plot_el=False,tab_el=None,
              colors_in=['black','red','deepskyblue','blue','gold','forestgreen'],plot_res=False,show_scale=True,n_ord=11,figsize=(19,6)):

    """Plot the integrated observed spectrum and fit components.

    The diagnostic can show residuals and line-identification insets on the fitted wavelength grid.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file (planes: observed, stellar, joint model, ...) inside ``dir``. Defaults
        to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit of the plot in Å. Defaults to ``9600``.
    y_min : float
        Lower flux limit (flux normalized to the median of the central 10 percent of pixels).
        Defaults to ``-0.2``.
    y_max : float
        Upper flux limit in the same normalized units. Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Legacy RSP text output read with ``read_rsp``. Defaults to
        ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    c_map : str
        Unused. Defaults to ``'carlos'``.
    do_legend : bool
        If True, draw the legend. Defaults to ``True``.
    insets : list of sequence or None
        Zoom insets; each item is ``(x0, y0, width, height, xmin, xmax, ymin, ymax, label)``
        with the inset position in axes fractions and its data limits. Defaults to ``None``.
    y0_d : float
        Lower limit of the lower panel. Defaults to ``0.5``.
    y1_d : float
        Upper limit of the lower panel. Defaults to ``2.5``.
    plot_el : bool
        If True, mark the lines of ``tab_el`` with ticks in the main panel and the insets.
        Defaults to ``False``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å. Defaults to ``None``.
    colors_in : list of str
        Colours of the observed spectrum, stellar model, joint model, gas model, residual and
        extra curves, in this order. Defaults to ``['black', 'red', 'deepskyblue', 'blue',
        'gold', 'forestgreen']``.
    plot_res : bool
        If True, also draw the residual plane. Defaults to ``False``.
    show_scale : bool
        If True, plot the unscaled stellar model plane; set to False internally when the
        polynomial rescaling fails. Defaults to ``True``.
    n_ord : int
        Order of the polynomial fitted to the stellar-model/observed ratio to rescale both
        before plotting; values of 2 or less disable it. Defaults to ``11``.
    figsize : tuple of float
        Figure size in inches. Defaults to ``(19, 6)``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    tab_SSP=read_rsp(file_ssp)
    
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    data=hdu[0].data
    (ny,nx)=data.shape
    
    
#    data=np.mean(data,axis=1)
    i0 = int(nx*0.45)
    i1 = int(nx*0.55)
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    
    data = data / np.median(data[0,i0:i1])
    if (ny==7):
        ssp_model=data[6,:]
    else:
        gas = data[0,:] - data[5,:]
        smooth = data[3,:] - data[4,:] - gas        
        ssp_model = data[1,:]-smooth
        if (n_ord>2):
            try:
                f_rat = ssp_model/data[0,:]
                c_rat0 = np.polyfit(wave, f_rat, n_ord)
                p_rat0 = np.poly1d(c_rat0)(wave)
                ssp_model = ssp_model*(1+1/p_rat0)*0.5
                data[0,:]=(data[0,:]-smooth)*(1+1/p_rat0)*0.5
            except:
                show_scale=False
        if (show_scale==True):
            ssp_model = data[1,:]


    fig = plt.figure(figsize=figsize) 
    gs = fig.add_gridspec(nrows=5, ncols=6,  left=0.075, right=0.97, \
                          hspace=0.0, wspace=0.05, bottom=0.15, top=0.9)
    ax0 = fig.add_subplot(gs[:-1, :])
    ax1 = fig.add_subplot(gs[-1:, :], sharex=ax0)   
    ax0.set_xlim(x_min,x_max)
    ax1.set_xlim(x_min,x_max)
    ax0.set_ylim(y_min,y_max)        

        
 #   colors=['black','maroon','steelblue','darkorange','olive','grey']
#    colors=['black','palegreen','steelblue','darkorange','olive','grey']
#    colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
    colors=colors_in
    if (no_st==False):
        ax0.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3.0,label=r'Obs. Spectrum (O$_\lambda$)')
        ax1.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=2.0)#,label=r'Observed (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'St. Model (M$_\lambda$)',linestyle="solid")
            ax1.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,linestyle="solid")#,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]+smooth
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,res,color=colors[2],alpha=1.0,\
             label=r'St. Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                 label=r'Em. Lines model (E$_\lambda$)',linestyle="solid")
    if (plot_res==True):
        ax0.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                 label=r'Final residual (R$_\lambda$)',linestyle="solid")
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])
    ax1.axvspan(5650, 5850, alpha=0.3, color='grey',zorder=10)
    ax1.axvspan(7500, 7700, alpha=0.3, color='grey',zorder=10)
    

    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    #ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    if (do_legend):
        ax0.legend(handles, labels,loc=(0.03,1.01),frameon=True,handlelength=1.5,\
                   ncol=5,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    if (id_lines != None):
        #colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
        #        colors=['black','palegreen','steelblue','darkorange','olive','grey']
        #colors=['darkred','firebrick','indianred']
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
        
    if (insets != None):
        for inst in insets:
            #x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image
            axins = ax0.inset_axes(
                [inst[0], inst[1], inst[2], inst[3]],
                xlim=(inst[4], inst[5]), ylim=(inst[6], inst[7]),yticklabels=[])#, xticklabels=[], yticklabels=[])
            if (no_st==False):
                axins.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Observed (O$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'Model (M$_\lambda$)',linestyle="solid")
            axins.plot(wave,res,color=colors[2],alpha=1.0,linewidth=3,\
                       label=r'Residual (O$_\lambda$-M$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                           label=r'E. lines model',linestyle="solid")
            if (plot_res==True):
                axins.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                           label=r'Em. lines model (E$_\lambda$)',linestyle="solid")
                
            if (plot_el == True):
                tab_el_now=tab_el[(tab_el['wl']>inst[4]) & (tab_el['wl']<inst[5])]
                for vals in tab_el_now:
                    axins.plot([vals['wl'],vals['wl']],\
                             [inst[7]-0.05*abs(inst[7]-inst[6]),\
                              inst[7]-0.15*abs(inst[7]-inst[6])],\
                             color='darkorange',linewidth=2)
                axins.text(inst[4]+0.65*np.abs(inst[5]-inst[4]),\
                           inst[7]-0.15*abs(inst[7]-inst[6]),f'{inst[8]}')#,\
                           #color='darkorange')
            ax0.indicate_inset_zoom(axins, edgecolor="black")

        
    ax0.set_ylabel(r'$<$O$_\lambda$/O$_{5500}$$>$', fontsize=23)
    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)
    ax1.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax1.set_ylim(y0_d,y1_d)
    if (plot_el == True):
        for vals in tab_el:
            ax0.plot([vals['wl'],vals['wl']],\
                     [y_min+0.01*abs(y_max-y_min),y_min+0.03*abs(y_max-y_min)],\
                     color='darkorange')
    if (log==True):
        ax0.set_yscale('log')
    plt.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)



#
# routine to plot the spectra
#
def plot_spec_no_sc(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',\
              name='none',cmap=None,\
              x_min=3600,x_max=9600,y_min=-0.2,y_max=2,text='',\
              file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
              id_lines=None,output='junk.pdf',c_map='carlos',do_legend=True, insets=None,y0_d=0.5,y1_d=2.5,plot_el=False,tab_el=None,
              colors_in=['black','red','deepskyblue','blue','gold','forestgreen'],plot_res=False,show_scale=True,n_ord=11):

    """Plot an integrated spectrum and its model components.

    The routine builds the configured diagnostic figure from FITS planes and optional line
    annotations.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file (planes: observed, stellar, joint model, ...) inside ``dir``. Defaults
        to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit of the plot in Å. Defaults to ``9600``.
    y_min : float
        Lower flux limit (flux normalized to the median of the central 10 percent of pixels).
        Defaults to ``-0.2``.
    y_max : float
        Upper flux limit in the same normalized units. Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Legacy RSP text output read with ``read_rsp``. Defaults to
        ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    c_map : str
        Unused. Defaults to ``'carlos'``.
    do_legend : bool
        If True, draw the legend. Defaults to ``True``.
    insets : list of sequence or None
        Zoom insets; each item is ``(x0, y0, width, height, xmin, xmax, ymin, ymax, label)``
        with the inset position in axes fractions and its data limits. Defaults to ``None``.
    y0_d : float
        Lower limit of the lower panel. Defaults to ``0.5``.
    y1_d : float
        Upper limit of the lower panel. Defaults to ``2.5``.
    plot_el : bool
        If True, mark the lines of ``tab_el`` with ticks in the main panel and the insets.
        Defaults to ``False``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å. Defaults to ``None``.
    colors_in : list of str
        Colours of the observed spectrum, stellar model, joint model, gas model, residual and
        extra curves, in this order. Defaults to ``['black', 'red', 'deepskyblue', 'blue',
        'gold', 'forestgreen']``.
    plot_res : bool
        If True, also draw the residual plane. Defaults to ``False``.
    show_scale : bool
        If True, plot the unscaled stellar model plane; set to False internally when the
        polynomial rescaling fails. Defaults to ``True``.
    n_ord : int
        Order of the polynomial fitted to the stellar-model/observed ratio to rescale both
        before plotting; values of 2 or less disable it. Defaults to ``11``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    tab_SSP=read_rsp(file_ssp)
    
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    data=hdu[0].data
    (ny,nx)=data.shape
    
    
#    data=np.mean(data,axis=1)
    i0 = int(nx*0.45)
    i1 = int(nx*0.55)
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    
    data = data / np.median(data[0,i0:i1])
    if (ny==7):
        ssp_model=data[6,:]
    else:
        gas = data[0,:] - data[5,:]
        smooth = data[3,:] - data[4,:] - gas        
        ssp_model = data[1,:]-smooth
        if (n_ord>2):
            try:
                f_rat = ssp_model/data[0,:]
                c_rat0 = np.polyfit(wave, f_rat, n_ord)
                p_rat0 = np.poly1d(c_rat0)(wave)
                ssp_model = ssp_model*(1+1/p_rat0)*0.5
            except:
                show_scale=False
        if (show_scale==True):
            ssp_model = data[1,:]


    fig = plt.figure(figsize=(19,6)) 
    gs = fig.add_gridspec(nrows=5, ncols=6,  left=0.075, right=0.97, \
                          hspace=0.0, wspace=0.05, bottom=0.15, top=0.9)
    ax0 = fig.add_subplot(gs[:-1, :])
    ax1 = fig.add_subplot(gs[-1:, :], sharex=ax0)   
    ax0.set_xlim(x_min,x_max)
    ax1.set_xlim(x_min,x_max)
    ax0.set_ylim(y_min,y_max)        

        
 #   colors=['black','maroon','steelblue','darkorange','olive','grey']
#    colors=['black','palegreen','steelblue','darkorange','olive','grey']
#    colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
    colors=colors_in
    if (no_st==False):
        ax0.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3.0,label=r'Obs. Spectrum (O$_\lambda$)')
        ax1.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=2.0)#,label=r'Observed (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'St. Model (M$_\lambda$)',linestyle="solid")
            ax1.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,linestyle="solid")#,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,res,color=colors[2],alpha=1.0,\
             label=r'St. Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                 label=r'Em. Lines model (E$_\lambda$)',linestyle="solid")
    if (plot_res==True):
        ax0.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                 label=r'Final residual (R$_\lambda$)',linestyle="solid")
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])
    ax1.axvspan(5650, 5850, alpha=0.3, color='grey',zorder=10)
    ax1.axvspan(7500, 7700, alpha=0.3, color='grey',zorder=10)
    

    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    #ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    if (do_legend):
        ax0.legend(handles, labels,loc=(0.03,1.01),frameon=True,handlelength=1.5,\
                   ncol=5,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    if (id_lines != None):
        #colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
        #        colors=['black','palegreen','steelblue','darkorange','olive','grey']
        #colors=['darkred','firebrick','indianred']
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
        
    if (insets != None):
        for inst in insets:
            #x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image
            axins = ax0.inset_axes(
                [inst[0], inst[1], inst[2], inst[3]],
                xlim=(inst[4], inst[5]), ylim=(inst[6], inst[7]),yticklabels=[])#, xticklabels=[], yticklabels=[])
            if (no_st==False):
                axins.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Observed (O$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'Model (M$_\lambda$)',linestyle="solid")
            axins.plot(wave,res,color=colors[2],alpha=1.0,linewidth=3,\
                       label=r'Residual (O$_\lambda$-M$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                           label=r'E. lines model',linestyle="solid")
            if (plot_res==True):
                axins.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                           label=r'Em. lines model (E$_\lambda$)',linestyle="solid")
                
            if (plot_el == True):
                tab_el_now=tab_el[(tab_el['wl']>inst[4]) & (tab_el['wl']<inst[5])]
                for vals in tab_el_now:
                    axins.plot([vals['wl'],vals['wl']],\
                             [inst[7]-0.05*abs(inst[7]-inst[6]),\
                              inst[7]-0.15*abs(inst[7]-inst[6])],\
                             color='darkorange',linewidth=2)
                axins.text(inst[4]+0.65*np.abs(inst[5]-inst[4]),\
                           inst[7]-0.15*abs(inst[7]-inst[6]),f'{inst[8]}')#,\
                           #color='darkorange')
            ax0.indicate_inset_zoom(axins, edgecolor="black")

        
    ax0.set_ylabel(r'$<$O$_\lambda$/O$_{5500}$$>$', fontsize=23)
    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)
    ax1.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax1.set_ylim(y0_d,y1_d)
    if (plot_el == True):
        for vals in tab_el:
            ax0.plot([vals['wl'],vals['wl']],\
                     [y_min+0.01*abs(y_max-y_min),y_min+0.03*abs(y_max-y_min)],\
                     color='darkorange')
    if (log==True):
        ax0.set_yscale('log')
    plt.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)

def plot_spectra(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',n_sp=0,\
                 name='none',cmap=None,\
                 x_min=3600,x_max=9400,y_min=-0.2,y_max=2,text='',\
                 file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
                 id_lines=None,output='junk.pdf',\
                 c_map='carlos',do_legend=True, insets=None,y0_d=0.5,y1_d=2.5,plot_el=False,tab_el=None,\
                 colors_in=['black','red','deepskyblue','blue','gold','forestgreen'],plot_res=False,show_scale=True,\
                 n_ord=11):
                 #colors_in=['black','#ffc09f','#79addc','#fb6f92','#adf7b6','#ffee93']):
#    tab_SSP_RSS=read_rsp(file_ssp)
#    tab_SSP=tab_SSP_RSS[n_sp]
    """Plot an individual RSS spectrum and its fit components.

    Selects the spectrum by row, then plots the observed and model data in the requested windows.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file inside ``dir``. Defaults to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    n_sp : int
        Row (fiber) of the RSS MODEL file to plot. Defaults to ``0``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit in Å. Defaults to ``9400``.
    y_min : float
        Lower flux limit of the main panel. Defaults to ``-0.2``.
    y_max : float
        Upper flux limit of the main panel. Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Unused. Defaults to ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    c_map : str
        Unused. Defaults to ``'carlos'``.
    do_legend : bool
        If True, draw the legend. Defaults to ``True``.
    insets : sequence of sequence or None
        Zoom insets; each item is ``(x0, y0, width, height, xmin, xmax, ymin, ymax, label)``
        with the inset position in axes fractions, its wavelength (Å) and flux limits, and its
        label. Defaults to ``None``.
    y0_d : float
        Lower limit of the lower panel. Defaults to ``0.5``.
    y1_d : float
        Upper limit of the lower panel. Defaults to ``2.5``.
    plot_el : bool
        If True, mark the lines of ``tab_el`` with ticks in the main panel and the insets.
        Defaults to ``False``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å. Defaults to ``None``.
    colors_in : list of str
        Colours of the observed spectrum, stellar model, joint model, gas model, residual and
        extra curves, in this order. Defaults to ``['black', 'red', 'deepskyblue', 'blue',
        'gold', 'forestgreen']``.
    plot_res : bool
        If True, also draw the residual. Defaults to ``False``.
    show_scale : bool
        If True, plot the stellar model plane without the polynomial rescaling. Defaults to
        ``True``.
    n_ord : int
        Order of the polynomial fitted to the stellar-model/observed ratio used to rescale both
        before plotting; 2 or less disables it. Defaults to ``11``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    data=hdu[0].data
#    print(f'SHAPE output ={data.shape}')
    data=data[:,n_sp,:]
    (ny,nx)=data.shape
    
#    print(f'SHAPE output  ={data.shape} {n_sp}')
#    data=np.mean(data,axis=1)
    i0 = int(nx*0.45)
    i1 = int(nx*0.55)

    data = data / np.median(data[0,i0:i1])

    if (ny==7):
        ssp_model=data[6,:]
    else:
        gas = data[0,:] - data[5,:]
        smooth = data[3,:] - data[4,:] - gas        
        ssp_model = data[1,:]-smooth
        if (n_ord>2):
            try:
                f_rat = ssp_model/data[0,:]
                c_rat0 = np.polyfit(wave, f_rat, n_ord)
                p_rat0 = np.poly1d(c_rat0)(wave)
                ssp_model = ssp_model*(1+1/p_rat0)*0.5
            except:
                show_scale=False
        if (show_scale==True):
            ssp_model = data[1,:]
    


    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    fig = plt.figure(figsize=(19,6)) 
    gs = fig.add_gridspec(nrows=5, ncols=6,  left=0.075, right=0.97, \
                          hspace=0.0, wspace=0.05, bottom=0.15, top=0.9)
    ax0 = fig.add_subplot(gs[:-1, :])
    ax1 = fig.add_subplot(gs[-1:, :], sharex=ax0)   
    ax0.set_xlim(x_min,x_max)
    ax1.set_xlim(x_min,x_max)
    ax0.set_ylim(y_min,y_max)        


        
    colors=colors_in
    #['black','maroon','steelblue','darkorange','olive','grey']
    if (no_st==False):
        ax0.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Obs. Spectrum (O$_\lambda$)')
        ax1.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3)#,label=r'Observed (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'St. Model (M$_\lambda$)')
            ax1.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5)#,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,res,color=colors[2],alpha=1.0,\
             label=r'St. Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                 label=r'Em. Lines model (E$_\lambda$)')
    if (plot_res==True):
        ax0.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                 label=r'Final residual (R$_\lambda$)',linestyle="solid")


        
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])
    ax1.axvspan(5650, 5850, alpha=0.3, color='grey',zorder=10)
    ax1.axvspan(7500, 7700, alpha=0.3, color='grey',zorder=10)
    

    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    #ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    if (do_legend):
        ax0.legend(handles, labels,loc=(0.03,1.01),frameon=True,handlelength=1.5,\
                   ncol=5,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    if (id_lines != None):
        colors=colors_in
        #['darkred','firebrick','indianred']
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
        
    if (insets != None):
        for inst in insets:
            #x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image
            axins = ax0.inset_axes(
                [inst[0], inst[1], inst[2], inst[3]],
                xlim=(inst[4], inst[5]), ylim=(inst[6], inst[7]),yticklabels=[])#, xticklabels=[], yticklabels=[])
            if (no_st==False):
                axins.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Observed (O$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'Model (M$_\lambda$)')
            axins.plot(wave,res,color=colors[2],alpha=1.0,\
                       label=r'Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
            if (no_model==False):
                axins.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                           label=r'E. lines model')
            if (plot_res==True):
                axins.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                           label=r'Em. Lines residual (R$_\lambda$)',linestyle="solid")
            if (plot_el == True):
                tab_el_now=tab_el[(tab_el['wl']>inst[4]) & (tab_el['wl']<inst[5])]
                for vals in tab_el_now:
                    axins.plot([vals['wl'],vals['wl']],\
                             [inst[7]-0.05*abs(inst[7]-inst[6]),\
                              inst[7]-0.15*abs(inst[7]-inst[6])],\
                             color='darkorange',linewidth=2)
                axins.text(inst[4]+0.65*np.abs(inst[5]-inst[4]),\
                           inst[7]-0.15*abs(inst[7]-inst[6]),f'{inst[8]}',\
                           color='darkorange')
            ax0.indicate_inset_zoom(axins, edgecolor="black")

        
    ax0.set_ylabel(r'$<$O$_\lambda$/O$_{5500}$$>$', fontsize=23)
    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)
    ax1.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax1.set_ylim(y0_d,y1_d)
    if (plot_el == True):
        for vals in tab_el:
            ax0.plot([vals['wl'],vals['wl']],\
                     [y_min+0.01*abs(y_max-y_min),y_min+0.03*abs(y_max-y_min)],\
                     color='darkorange')
    if (log==True):
        ax0.set_yscale('log')
    plt.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)


#    
# Routine used plot the integrated fitted spectra for the presentation article
#
#
# routine to plot the spectra
#
def plot_spec_art_working(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',\
              name='none',cmap=None,\
              x_min=3600,x_max=9600,y_min=-0.2,y_max=2,text='',\
              file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
              id_lines=None,output='junk.pdf',c_map='carlos',do_legend=True, insets=None,y0_d=0.5,y1_d=2.5,plot_el=False,tab_el=None,
              colors_in=['black','red','deepskyblue','blue','gold','forestgreen'],plot_res=False,\
                  show_scale=True,n_ord=11,gamma=0.3, props=dict(facecolor='lightgrey', alpha=0.5, edgecolor='darkgrey')):

    """Produce a publication-layout integrated spectrum figure.

    The routine uses the configured spectral panels and label options to build the diagnostic.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file inside ``dir``. Defaults to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit in Å. Defaults to ``9600``.
    y_min : float
        Lower flux limit before the power scaling (the axis lower limit is sign(y_min) ×
        abs(y_min)**gamma). Defaults to ``-0.2``.
    y_max : float
        Upper flux limit before the power scaling (axis limit y_max**gamma). Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Legacy RSP text output read with ``read_rsp``. Defaults to
        ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    c_map : str
        Unused. Defaults to ``'carlos'``.
    do_legend : bool
        If True, draw the legend. Defaults to ``True``.
    insets : sequence of sequence or None
        Zoom insets; each item is ``(x0, y0, width, height, xmin, xmax, ymin, ymax, label)``
        with the inset position in axes fractions, its wavelength (Å) and flux limits, and its
        label. Defaults to ``None``.
    y0_d : float
        Lower limit of the lower panel. Defaults to ``0.5``.
    y1_d : float
        Upper limit of the lower panel. Defaults to ``2.5``.
    plot_el : bool
        If True, mark the lines of ``tab_el`` with ticks in the main panel and the insets.
        Defaults to ``False``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å. Defaults to ``None``.
    colors_in : list of str
        Colours of the observed spectrum, stellar model, joint model, gas model, residual and
        extra curves, in this order. Defaults to ``['black', 'red', 'deepskyblue', 'blue',
        'gold', 'forestgreen']``.
    plot_res : bool
        If True, also draw the residual. Defaults to ``False``.
    show_scale : bool
        If True, plot the stellar model plane without the polynomial rescaling. Defaults to
        ``True``.
    n_ord : int
        Order of the polynomial fitted to the stellar-model/observed ratio used to rescale both
        before plotting; 2 or less disables it. Defaults to ``11``.
    gamma : float
        Exponent of the signed power scaling (``gamma_scale``) applied to the plotted fluxes and
        to the flux limits, to show faint and bright features together. Defaults to ``0.3``.
    props : dict
        Matplotlib ``bbox`` properties of the inset labels. Defaults to
        ``dict(facecolor='lightgrey', alpha=0.5, edgecolor='darkgrey')``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    tab_SSP=read_rsp(file_ssp)
    
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    data=hdu[0].data
    (ny,nx)=data.shape
    
    
#    data=np.mean(data,axis=1)
    i0 = int(nx*0.45)
    i1 = int(nx*0.55)
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    
    data = data / np.median(data[0,i0:i1])
    if (ny==7):
        ssp_model=data[6,:]
    else:
        gas = data[0,:] - data[5,:]
        smooth = data[3,:] - data[4,:] - gas        
        ssp_model = data[1,:]-smooth
        if (n_ord>2):
            try:
                f_rat = ssp_model/data[0,:]
                c_rat0 = np.polyfit(wave, f_rat, n_ord)
                p_rat0 = np.poly1d(c_rat0)(wave)
                ssp_model = ssp_model*(1+1/p_rat0)*0.5
                data[0,:]=(data[0,:]-smooth)*(1+1/p_rat0)*0.5
            except:
                show_scale=False
        if (show_scale==True):
            ssp_model = data[1,:]


    fig = plt.figure(figsize=(19,11)) 
    gs = fig.add_gridspec(nrows=10, ncols=6,  left=0.075, right=0.97, \
                          hspace=0.0, wspace=0.05, bottom=0.15, top=0.9)

    ax2 = fig.add_subplot(gs[:, :])
    ax0 = fig.add_subplot(gs[0:3, :])#, sharex=ax2)   
    ax2.set_xticks([])
    ax2.set_yticks([])
    plt.setp(ax2.spines.values(), color=None)
    
    
    ax0.set_xlim(x_min,x_max)

    if (y_min>=0):
        sign=1
    else:
        sign=-1
    ax0.set_ylim(sign*np.abs(y_min**gamma),y_max**gamma)        

        
 #   colors=['black','maroon','steelblue','darkorange','olive','grey']
#    colors=['black','palegreen','steelblue','darkorange','olive','grey']
#    colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
    colors=colors_in
    if (no_st==False):
        ax0.plot(wave,data[0,:]**gamma,color=colors[0],alpha=1.0,linewidth=3.0,label=r'Obs. Spectrum (O$_\lambda$)')
        #ax1.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=2.0)#,label=r'Observed (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,ssp_model**gamma,color=colors[1],alpha=1.0,linewidth=1.5,label=r'St. Model (M$_\lambda$)',linestyle="solid")
            #ax1.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,linestyle="solid")#,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]+smooth
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,(data[0,:]+smooth)**gamma-data[1,:]**gamma,color=colors[2],alpha=1.0,\
             label=r'St. Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,data[2,:]**gamma-data[1,:]**gamma,color=colors[3],alpha=1.0,linewidth=1.5,\
                 label=r'Em. Lines model (E$_\lambda$)',linestyle="solid")
    if (plot_res==True):
#        ax0.plot(wave,data[4,:]**gamma,color=colors[4],alpha=1.0,linewidth=1.5,\
        ax0.plot(wave,(data[0,:]+smooth)**gamma-data[1,:]**gamma-(data[2,:]**gamma-data[1,:]**gamma),color=colors[4],alpha=1.0,linewidth=1.5,\
                 label=r'Final residual (R$_\lambda$)',linestyle="solid")
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])
    #ax1.axvspan(5650, 5850, alpha=0.3, color='grey',zorder=10)
    #ax1.axvspan(7500, 7700, alpha=0.3, color='grey',zorder=10)
    

    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    #ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    if (do_legend):
        ax0.legend(handles, labels,loc=(0.03,1.01),frameon=True,handlelength=1.5,\
                   ncol=5,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    if (id_lines != None):
        #colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
        #        colors=['black','palegreen','steelblue','darkorange','olive','grey']
        #colors=['darkred','firebrick','indianred']
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
        
    if (insets != None):
        for Iinst,inst in enumerate(insets):
            #x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image
            axins = ax0.inset_axes(
                [inst[0], inst[1], inst[2], inst[3]],
                xlim=(inst[4], inst[5]), ylim=(inst[6], inst[7]),yticklabels=[])#, xticklabels=[], yticklabels=[])
            if ((Iinst==0)|(Iinst==9)):
                axins.set_ylabel(r'Flux$_\lambda$', fontsize=23)

            if (no_st==False):
                axins.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Observed (O$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'Model (M$_\lambda$)',linestyle="solid")
            axins.plot(wave,res,color=colors[2],alpha=1.0,linewidth=3,\
                       label=r'Residual (O$_\lambda$-M$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                           label=r'E. lines model',linestyle="solid")
            if (plot_res==True):
                axins.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                           label=r'Em. lines model (E$_\lambda$)',linestyle="solid")
                
            if (plot_el == True):
                tab_el_now=tab_el[(tab_el['wl']>inst[4]) & (tab_el['wl']<inst[5])]
                for vals in tab_el_now:
                    axins.plot([vals['wl'],vals['wl']],\
                             [inst[7]-0.05*abs(inst[7]-inst[6]),\
                              inst[7]-0.15*abs(inst[7]-inst[6])],\
                             color='darkorange',linewidth=2)
                axins.text(inst[4]+0.1*np.abs(inst[5]-inst[4]),\
                           inst[7]-0.15*abs(inst[7]-inst[6]),fr'\bf {inst[8]}',bbox=props)#,\
                           #color='darkorange')
            #ax0.indicate_inset_zoom(axins, edgecolor="black")

        
    #ax0.set_ylabel(r'$<$O$_\lambda$/O$_{5500}$$>$', fontsize=23)
    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)
    ax2.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax2.set_ylim(y0_d,y1_d)
    if (plot_el == True):
        for vals in tab_el:
            ax0.plot([vals['wl'],vals['wl']],\
                     [y_max**gamma-0.02*abs(y_max**gamma-y_min**gamma),y_max**gamma-0.10*abs(y_max**gamma-y_min**gamma)],\
                     color='darkorange')
#            ax0.plot([vals['wl'],vals['wl']],\
#                     [y_max-0.05*abs(y_max-y_min),y_max-0.15*abs(y_max-y_min)],\
#                     color='darkorange')
    if (log==True):
        ax0.set_yscale('log')
    ax0.axvspan(5600, 5850, alpha=0.7, color='grey',zorder=10)
    ax0.axvspan(7400, 7800, alpha=0.7, color='grey',zorder=10)        
    sgamma=str(gamma)
#    ax0.set_ylabel(r'Flux$^{0.5}_\lambda$ [10$^{-16}$ erg/cm$^2$/s]', fontsize=23)  
    ax0.set_ylabel(r'Flux$^{0.5}_\lambda$', fontsize=23)  
    
    plt.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)

def plot_spec_art(dir='output/',file='output.m_lvmSCFrame-00006109.fits.gz',\
              name='none',cmap=None,\
              x_min=3600,x_max=9600,y_min=-0.2,y_max=2,text='',\
              file_ssp = 'output/m_lvmSCFrame-00006109',no_st=False,no_model=False,log=False,\
              id_lines=None,output='junk.pdf',c_map='carlos',do_legend=True, insets=None,y0_d=0.5,y1_d=2.5,plot_el=False,tab_el=None,
              colors_in=['black','red','deepskyblue','blue','gold','forestgreen'],plot_res=False,\
                  show_scale=True,n_ord=11,gamma=0.3, props=dict(facecolor='lightgrey', alpha=0.5, edgecolor='darkgrey'),\
                  alpha=1.0):

#    tab_SSP=read_rsp(file_ssp)
    
    """Produce a publication-layout figure from an integrated MODEL file.

    The output shows the selected components with the requested wavelength insets and figure
    styling.

    Parameters
    ----------
    dir : str
        Directory prepended to ``file``. Defaults to ``'output/'``.
    file : str
        MODEL FITS file inside ``dir``. Defaults to ``'output.m_lvmSCFrame-00006109.fits.gz'``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit in Å. Defaults to ``9600``.
    y_min : float
        Lower flux limit before the power scaling (the axis lower limit is sign(y_min) ×
        abs(y_min)**gamma). Defaults to ``-0.2``.
    y_max : float
        Upper flux limit before the power scaling (axis limit y_max**gamma). Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    file_ssp : str
        Unused. Defaults to ``'output/m_lvmSCFrame-00006109'``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    c_map : str
        Unused. Defaults to ``'carlos'``.
    do_legend : bool
        If True, draw the legend. Defaults to ``True``.
    insets : sequence of sequence or None
        Zoom insets; each item is ``(x0, y0, width, height, xmin, xmax, ymin, ymax, label)``
        with the inset position in axes fractions, its wavelength (Å) and flux limits, and its
        label. Defaults to ``None``.
    y0_d : float
        Lower limit of the lower panel. Defaults to ``0.5``.
    y1_d : float
        Upper limit of the lower panel. Defaults to ``2.5``.
    plot_el : bool
        If True, mark the lines of ``tab_el`` with ticks in the main panel and the insets.
        Defaults to ``False``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å. Defaults to ``None``.
    colors_in : list of str
        Colours of the observed spectrum, stellar model, joint model, gas model, residual and
        extra curves, in this order. Defaults to ``['black', 'red', 'deepskyblue', 'blue',
        'gold', 'forestgreen']``.
    plot_res : bool
        If True, also draw the residual. Defaults to ``False``.
    show_scale : bool
        If True, plot the stellar model plane without the polynomial rescaling. Defaults to
        ``True``.
    n_ord : int
        Order of the polynomial fitted to the stellar-model/observed ratio used to rescale both
        before plotting; 2 or less disables it. Defaults to ``11``.
    gamma : float
        Exponent of the signed power scaling (``gamma_scale``) applied to the plotted fluxes and
        to the flux limits, to show faint and bright features together. Defaults to ``0.3``.
    props : dict
        Matplotlib ``bbox`` properties of the inset labels. Defaults to
        ``dict(facecolor='lightgrey', alpha=0.5, edgecolor='darkgrey')``.
    alpha : float
        Opacity of the model and residual curves. Defaults to ``1.0``.

    Notes
    -----
    Writes the figure to ``output``. Legacy plotting helper: not called by the current DAP (only by
    archival ``_cmdline`` scripts or interactively).
    """
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    file=dir+'/'+file
    hdu=fits.open(file)
    
#    hdu[0].data=gamma_scale(hdu[0].data,0.5)
#    gamma=1.0
    
    data=hdu[0].data
    (ny,nx)=data.shape
    
    
#    data=np.mean(data,axis=1)
#    i0 = int(nx*0.45)
#    i1 = int(nx*0.55)
    i0 = int(nx*0.15)
    i1 = int(nx*0.25)
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    
    med_sc = np.abs(np.nanmedian(data[0,i0:i1]))
    std_sc = np.nanstd(data[0,i0:i1])
    SN_sc = med_sc / std_sc
    print(f'# S/N: {SN_sc} {med_sc} {std_sc}')
    #     data = data / np.abs(np.nanmedian(data[0,i0:i1]))
    data = data / (med_sc+0.05*std_sc)
    if (ny==7):
        ssp_model=data[6,:]
    else:
        gas = data[0,:] - data[5,:]
        smooth = data[3,:] - data[4,:] - gas        
        ssp_model = data[1,:]-smooth

        mean_val_ssp = np.nanmean(ssp_model)
        print(f'# mean_val_ssp : {mean_val_ssp}')
        if (np.mean(ssp_model)<1e-5):
            ssp_model = data[1,:]
        
        if ((n_ord>2) and (SN_sc>3)):
            base = np.abs(data[0,:])
            f_rat = ssp_model/base
            #data[0,:]
            c_rat0 = np.polyfit(wave, f_rat, n_ord)
            p_rat0 = np.poly1d(c_rat0)(wave)
            ssp_model = ssp_model*(1+1/p_rat0)*0.5
            data[0,:]=(data[0,:]-smooth)*(1+1/p_rat0)*0.5
#            print(data[1,:])
            #except:
            #    show_scale=False  
            #    print('# Not scaling')
        if (show_scale==True):
            ssp_model = data[1,:]


    fig = plt.figure(figsize=(19,11)) 
    gs = fig.add_gridspec(nrows=10, ncols=6,  left=0.075, right=0.97, \
                          hspace=0.0, wspace=0.05, bottom=0.15, top=0.9)

    ax2 = fig.add_subplot(gs[:, :])
    ax0 = fig.add_subplot(gs[0:3, :])#, sharex=ax2)   
    ax2.set_xticks([])
    ax2.set_yticks([])
    plt.setp(ax2.spines.values(), color=None)
    
    
    ax0.set_xlim(x_min,x_max)

    if (y_min>=0):
        sign=1
    else:
        sign=-1
    ax0.set_ylim(sign*np.abs(y_min**gamma),y_max**gamma)        

        
 #   colors=['black','maroon','steelblue','darkorange','olive','grey']
#    colors=['black','palegreen','steelblue','darkorange','olive','grey']
#    colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
    colors=colors_in
            #ax1.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,linestyle="solid")#,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]+smooth
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,gamma_scale((data[0,:]+smooth),gamma)-gamma_scale(data[1,:],gamma),color=colors[2],alpha=alpha,\
             label=r'St. Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gamma_scale(data[2,:],gamma)-gamma_scale(data[1,:],gamma),color=colors[3],alpha=alpha,linewidth=1.5,\
                 label=r'Em. Lines model (E$_\lambda$)',linestyle="solid")
    if (plot_res==True):
#        ax0.plot(wave,data[4,:]**gamma,color=colors[4],alpha=1.0,linewidth=1.5,\
        ax0.plot(wave,gamma_scale((data[0,:]+smooth),gamma)-gamma_scale(data[1,:],gamma)-(gamma_scale(data[2,:],gamma)-gamma_scale(data[1,:],gamma)),color=colors[4],alpha=alpha,linewidth=1.5,\
                 label=r'Final residual (R$_\lambda$)',linestyle="solid")
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])

    if (no_st==False):
        ax0.plot(wave,gamma_scale(data[0,:],gamma),\
                 color=colors[0],alpha=1.0,linewidth=3.0,\
                 label=r'Obs. Spectrum (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,gamma_scale(ssp_model,gamma),color=colors[1],\
                     alpha=alpha,linewidth=1.5,\
                     label=r'St. Model (M$_\lambda$)',linestyle="solid")
    

    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    #ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    if (do_legend):
        ax0.legend(handles, labels,loc=(0.03,1.01),frameon=True,handlelength=1.5,\
                   ncol=5,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    if (id_lines != None):
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
        
    if (insets != None):
        for Iinst,inst in enumerate(insets):
            #x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image
            axins = ax0.inset_axes(
                [inst[0], inst[1], inst[2], inst[3]],
                xlim=(inst[4], inst[5]), ylim=(inst[6], inst[7]),yticklabels=[])#, xticklabels=[], yticklabels=[])
            if ((Iinst==0)|(Iinst==9)):
                axins.set_ylabel(r'Flux$_\lambda$', fontsize=23)

            if (no_st==False):
                axins.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Observed (O$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'Model (M$_\lambda$)',linestyle="solid")
            axins.plot(wave,res,color=colors[2],alpha=1.0,linewidth=3,\
                       label=r'Residual (O$_\lambda$-M$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                           label=r'E. lines model',linestyle="solid")
            if (plot_res==True):
                axins.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                           label=r'Em. lines model (E$_\lambda$)',linestyle="solid")
                
            if (plot_el == True):
                tab_el_now=tab_el[(tab_el['wl']>inst[4]) & (tab_el['wl']<inst[5])]
                for vals in tab_el_now:
                    axins.plot([vals['wl'],vals['wl']],\
                             [inst[7]-0.05*abs(inst[7]-inst[6]),\
                              inst[7]-0.15*abs(inst[7]-inst[6])],\
                             color='darkorange',linewidth=2)
                axins.text(inst[4]+0.1*np.abs(inst[5]-inst[4]),\
                           inst[7]-0.15*abs(inst[7]-inst[6]),fr'\bf {inst[8]}',bbox=props)#,\



        

    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)
    ax2.set_xlabel(r'rest-frame wavelength [\AA]', fontsize=23)
    ax2.set_ylim(y0_d,y1_d)
    if (plot_el == True):
        for vals in tab_el:
            ax0.plot([vals['wl'],vals['wl']],\
                     [y_max**gamma-0.02*abs(y_max**gamma-y_min**gamma),y_max**gamma-0.10*abs(y_max**gamma-y_min**gamma)],\
                     color='darkorange')
    if (log==True):
        ax0.set_yscale('log')
    ax0.axvspan(5600, 5850, alpha=0.7, color='grey',zorder=10)
    ax0.axvspan(7400, 7800, alpha=0.7, color='grey',zorder=10)        
    sgamma=str(gamma)

    ax0.set_ylabel(r'Norm. Flux$^{0.5}_\lambda$', fontsize=23)  
    
    plt.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)

def plot_spec_art_hdu(dir='output/', hdu = None,\
              name='none',cmap=None,\
              x_min=3600,x_max=9600,y_min=-0.2,y_max=2,text='',\
              no_st=False,no_model=False,log=False,\
              id_lines=None,output='junk.pdf',c_map='carlos',do_legend=True, insets=None,y0_d=0.5,y1_d=2.5,plot_el=False,tab_el=None,
              colors_in=['black','red','deepskyblue','blue','gold','forestgreen'],plot_res=False,\
                  show_scale=True,n_ord=11,gamma=0.3, props=dict(facecolor='lightgrey', alpha=0.5, edgecolor='darkgrey'),\
                  alpha=1.0):

    
    """Produce a publication-layout spectrum figure from an HDU.

    Called by ``dap.py`` to draw the integrated (``output_m.<label>``) and average
    (``output_avg.<label>``) spectrum figures: the observed spectrum, stellar model, gas model and
    residual on a signed power-law flux scale (``gamma``), with zoom insets on key lines. The
    5600-5850 and 7400-7800 Å intervals are shaded grey.

    Parameters
    ----------
    dir : str
        Unused. Defaults to ``'output/'``.
    hdu : astropy.io.fits.HDUList or None
        MODEL product whose primary data hold the planes (observed, stellar, joint, ...) and
        whose header gives the wavelength solution; ``None`` returns 0 without plotting.
        Defaults to ``None``.
    name : str
        Unused. Defaults to ``'none'``.
    cmap : matplotlib colormap or None
        Colour map; ``None`` builds ``vel_map_CLC()``. Not used by the plotted curves. Defaults
        to ``None``.
    x_min : float
        Lower wavelength limit of the plot in Å. Defaults to ``3600``.
    x_max : float
        Upper wavelength limit in Å. Defaults to ``9600``.
    y_min : float
        Lower flux limit before the power scaling (the axis lower limit is sign(y_min) ×
        abs(y_min)**gamma). Defaults to ``-0.2``.
    y_max : float
        Upper flux limit before the power scaling (axis limit y_max**gamma). Defaults to ``2``.
    text : str
        Label written in the upper left of the main panel. Defaults to ``''``.
    no_st : bool
        If True, do not draw the observed spectrum. Defaults to ``False``.
    no_model : bool
        If True, do not draw the model curves. Defaults to ``False``.
    log : bool
        If True, use a logarithmic flux axis. Defaults to ``False``.
    id_lines : astropy.table.Table or None
        Lines (``wl`` in Å, ``id``) to label inside the plotted range. Defaults to ``None``.
    output : str
        Output figure path (format from its extension). Defaults to ``'junk.pdf'``.
    c_map : str
        Unused. Defaults to ``'carlos'``.
    do_legend : bool
        If True, draw the legend. Defaults to ``True``.
    insets : sequence of sequence or None
        Zoom insets; each item is ``(x0, y0, width, height, xmin, xmax, ymin, ymax, label)``
        with the inset position in axes fractions, its wavelength (Å) and flux limits, and its
        label. Defaults to ``None``.
    y0_d : float
        Lower limit of the lower panel. Defaults to ``0.5``.
    y1_d : float
        Upper limit of the lower panel. Defaults to ``2.5``.
    plot_el : bool
        If True, mark the lines of ``tab_el`` with ticks in the main panel and the insets.
        Defaults to ``False``.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å. Defaults to ``None``.
    colors_in : list of str
        Colours of the observed spectrum, stellar model, joint model, gas model, residual and
        extra curves, in this order. Defaults to ``['black', 'red', 'deepskyblue', 'blue',
        'gold', 'forestgreen']``.
    plot_res : bool
        If True, also draw the residual. Defaults to ``False``.
    show_scale : bool
        If True, plot the stellar model plane without the polynomial rescaling. Defaults to
        ``True``.
    n_ord : int
        Order of the polynomial fitted to the stellar-model/observed ratio used to rescale both
        before plotting; 2 or less disables it. Defaults to ``11``.
    gamma : float
        Exponent of the signed power scaling (``gamma_scale``) applied to the plotted fluxes and
        to the flux limits, to show faint and bright features together. Defaults to ``0.3``.
    props : dict
        Matplotlib ``bbox`` properties of the inset labels. Defaults to
        ``dict(facecolor='lightgrey', alpha=0.5, edgecolor='darkgrey')``.
    alpha : float
        Opacity of the model and residual curves. Defaults to ``1.0``.

    Returns
    -------
    int or None
        0 when ``hdu`` is None (nothing drawn); otherwise None.

    Notes
    -----
    Writes the figure to ``output``.
    """
    if (cmap==None):
        color_cm_now = vel_map_CLC()
        cmap=color_cm_now
    if (hdu==None):
        return 0
    
    
    data=hdu[0].data
    (ny,nx)=data.shape
    
    
#    data=np.mean(data,axis=1)
#    i0 = int(nx*0.45)
#    i1 = int(nx*0.55)
    i0 = int(nx*0.15)
    i1 = int(nx*0.25)
    hdr=hdu[0].header
    crval = hdr['crval1']
    cdelt = hdr['cdelt1']
    crpix = hdr['crpix1']
    #print(data.shape)
    (ny,nx) = data.shape
    wave = crval+cdelt*(np.arange(0,nx)-(crpix-1))
    
    med_sc = np.abs(np.nanmedian(data[0,i0:i1]))
    std_sc = np.nanstd(data[0,i0:i1])
    SN_sc = med_sc / std_sc
    print(f'# S/N: {SN_sc} {med_sc} {std_sc}')
    #     data = data / np.abs(np.nanmedian(data[0,i0:i1]))
    data = data / (med_sc+0.05*std_sc)
    if (ny==7):
        ssp_model=data[6,:]
    else:
        gas = data[0,:] - data[5,:]
#        smooth = data[3,:] - data[4,:] - gas        
        smooth = np.zeros_like(data[3,:])
#        smooth = data[3,:] - data[4,:] - gas        
        ssp_model = data[1,:]-smooth

        mean_val_ssp = np.nanmean(ssp_model)
        print(f'# mean_val_ssp : {mean_val_ssp}')
        if (np.mean(ssp_model)<1e-5):
            ssp_model = data[1,:]
        
        if ((n_ord>2) and (SN_sc>3)):
            base = np.abs(data[0,:])
            f_rat = ssp_model/base
            #data[0,:]
            c_rat0 = np.polyfit(wave, f_rat, n_ord)
            p_rat0 = np.poly1d(c_rat0)(wave)
            ssp_model = ssp_model*(1+1/p_rat0)*0.5
            data[0,:]=(data[0,:]-smooth)*(1+1/p_rat0)*0.5
#            print(data[1,:])
            #except:
            #    show_scale=False  
            #    print('# Not scaling')
        if (show_scale==True):
            ssp_model = data[1,:]


    fig = plt.figure(figsize=(21,11)) 
    gs = fig.add_gridspec(nrows=10, ncols=6,  left=0.075, right=0.97, \
                          hspace=0.0, wspace=0.05, bottom=0.15, top=0.9)

    ax2 = fig.add_subplot(gs[:, :])
    ax0 = fig.add_subplot(gs[0:3, :])#, sharex=ax2)   
    ax2.set_xticks([])
    ax2.set_yticks([])
    plt.setp(ax2.spines.values(), color=None)
    
    
    ax0.set_xlim(x_min,x_max)

    if (y_min>=0):
        sign=1
    else:
        sign=-1
    ax0.set_ylim(sign*np.abs(y_min**gamma),y_max**gamma)        

        
 #   colors=['black','maroon','steelblue','darkorange','olive','grey']
#    colors=['black','palegreen','steelblue','darkorange','olive','grey']
#    colors=['black','lightsalmon','steelblue','darkorange','olive','grey']
    colors=colors_in
            #ax1.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,linestyle="solid")#,label=r'Model (M$_\lambda$)')
    res = data[0,:]-data[1,:]+smooth
    gas_model = data[2,:]-data[1,:]
    ax0.plot(wave,gamma_scale((data[0,:]+smooth),gamma)-gamma_scale(data[1,:],gamma),color=colors[2],alpha=alpha,\
             label=r'St. Residual (O$_\lambda$-M$_\lambda$)',linewidth=3)
    if (no_model==False):
        ax0.plot(wave,gamma_scale(data[2,:],gamma)-gamma_scale(data[1,:],gamma),color=colors[3],alpha=alpha,linewidth=1.5,\
                 label=r'Em. Lines model (E$_\lambda$)',linestyle="solid")
    if (plot_res==True):
#        ax0.plot(wave,data[4,:]**gamma,color=colors[4],alpha=1.0,linewidth=1.5,\
        ax0.plot(wave,gamma_scale((data[0,:]+smooth),gamma)-gamma_scale(data[1,:],gamma)-(gamma_scale(data[2,:],gamma)-gamma_scale(data[1,:],gamma)),color=colors[4],alpha=alpha,linewidth=1.5,\
                 label=r'Final residual (R$_\lambda$)',linestyle="solid")
    
    std_res = np.std(res[2000:2500])
    flux = np.median(data[1,2000:2500])

    if (no_st==False):
        ax0.plot(wave,gamma_scale(data[0,:],gamma),\
                 color=colors[0],alpha=1.0,linewidth=3.0,\
                 label=r'Obs. Spectrum (O$_\lambda$)')
        if (no_model==False):
            ax0.plot(wave,gamma_scale(ssp_model,gamma),color=colors[1],\
                     alpha=alpha,linewidth=1.5,\
                     label=r'St. Model (M$_\lambda$)',linestyle="solid")
    

    ax0.xaxis.set_minor_locator(MultipleLocator(100))
    #ax0.axes.get_xaxis().set_visible(False)
    handles, labels = ax0.get_legend_handles_labels()
    if (do_legend):
        ax0.legend(handles, labels,loc=(0.03,1.01),frameon=True,handlelength=1.5,\
                   ncol=5,columnspacing=0.15, prop={'size': 22})
    x = np.arange(x_min,1.1*x_max,100)
    y1 = 5+0*x
    y0 = -5+0*x

    if (id_lines != None):
        mask_lines = (id_lines['wl'].value>=x_min) & (id_lines['wl'].value<x_max)
        tab_elines = id_lines[mask_lines]
        even=0
        for line in tab_elines:
            ax0.text(line['wl'],y_max-0.16*(even+1)*(y_max-y_min),\
                     f"{line['wl']}",color=colors[even],\
                     fontsize='16',horizontalalignment='center',rotation='vertical')
            even=even+1
            if (even>2):
                even=0
        #print(tab_elines)
        
    if (insets != None):
        for Iinst,inst in enumerate(insets):
            #x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image
            axins = ax0.inset_axes(
                [inst[0], inst[1], inst[2], inst[3]],
                xlim=(inst[4], inst[5]), ylim=(inst[6], inst[7]),yticklabels=[])#, xticklabels=[], yticklabels=[])
            if ((Iinst==0)|(Iinst==9)):
                axins.set_ylabel(r'Flux$_\lambda$', fontsize=23)

            if (no_st==False):
                axins.plot(wave,data[0,:],color=colors[0],alpha=1.0,linewidth=3,label=r'Observed (O$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,ssp_model,color=colors[1],alpha=1.0,linewidth=1.5,label=r'Model (M$_\lambda$)',linestyle="solid")
            axins.plot(wave,res,color=colors[2],alpha=1.0,linewidth=3,\
                       label=r'Residual (O$_\lambda$-M$_\lambda$)')
            if (no_model==False):
                axins.plot(wave,gas_model,color=colors[3],alpha=1.0,linewidth=1.5,\
                           label=r'E. lines model',linestyle="solid")
            if (plot_res==True):
                axins.plot(wave,data[4,:],color=colors[4],alpha=1.0,linewidth=1.5,\
                           label=r'Em. lines model (E$_\lambda$)',linestyle="solid")
                
            if (plot_el == True):
                tab_el_now=tab_el[(tab_el['wl']>inst[4]) & (tab_el['wl']<inst[5])]
                for vals in tab_el_now:
                    axins.plot([vals['wl'],vals['wl']],\
                             [inst[7]-0.05*abs(inst[7]-inst[6]),\
                              inst[7]-0.15*abs(inst[7]-inst[6])],\
                             color='darkorange',linewidth=2)
                axins.text(inst[4]+0.1*np.abs(inst[5]-inst[4]),\
                           inst[7]-0.15*abs(inst[7]-inst[6]),fr'\bf {inst[8]}',bbox=props)#,\



        

    ax0.text(x_min+0.05*(x_max-x_min),y_min+0.85*(y_max-y_min),text,fontsize=21)
    ax2.set_xlabel(r'observed-frame wavelength [\AA]', fontsize=23)
    ax2.set_ylim(y0_d,y1_d)
    if (plot_el == True):
        for vals in tab_el:
            ax0.plot([vals['wl'],vals['wl']],\
                     [y_max**gamma-0.02*abs(y_max**gamma-y_min**gamma),y_max**gamma-0.10*abs(y_max**gamma-y_min**gamma)],\
                     color='darkorange')
    if (log==True):
        ax0.set_yscale('log')
    ax0.axvspan(5600, 5850, alpha=0.7, color='grey',zorder=10)
    ax0.axvspan(7400, 7800, alpha=0.7, color='grey',zorder=10)        
    sgamma=str(gamma)

    ax0.set_ylabel(r'Norm. Flux$^{0.5}_\lambda$', fontsize=23)  
    
    plt.tight_layout()
    fig.savefig(output, transparent=False, facecolor='white', edgecolor='white')#.pdf")
    plt.close(fig)


def adaptive_smooth(data, start_width, end_width):
    """Smooth an array with a filter that adapts in size from start_width to end_width.

    Running median whose window grows linearly from ``start_width`` to ``end_width`` pixels along
    the array; used by ``find_continuum``.

    Returns:
    - np.array: The smoothed array.

    Parameters
    ----------
    data : numpy.ndarray, shape (n,)
        Spectrum to smooth.
    start_width : int
        Window width in pixels at the first element.
    end_width : int
        Window width in pixels at the last element.

    Returns
    -------
    smoothed_data : numpy.ndarray, shape (n,)
        Running median.
    """
    # Create an array of kernel sizes changing linearly from start_width to end_width
    n_points = len(data)
    kernel_sizes = np.linspace(start_width, end_width, n_points).astype(int)
    # Output array initialization
    smoothed_data = np.zeros_like(data)
    
    # Apply varying filter
    for i in range(n_points):
        # Handle boundary effects by determining effective kernel size
        half_width = kernel_sizes[i] // 2
        start_index = max(0, i - half_width)
        end_index = min(n_points, i + half_width + 1)
        
        # Apply uniform filter to the local segment of the data
        smoothed_data[i] = np.median(data[start_index:end_index])
    
    return smoothed_data




    
def find_continuum(spec_s,niter=15,thresh=0.8,median_box_max=100,median_box_min=1):
    """find the continuum from a spectrum by smoothing and masking the values above the smoothed
    version in an iterative way.

    Legacy pseudo-continuum estimate used by archival ``_cmdline`` scripts before the automatic
    redshift search: pixels lying above the smoothed curve by more than ``1/thresh`` are masked and
    interpolated over, iteratively with a shrinking window. Not used by the current DAP.

    Returns:
    - np.array: continuum spectrum.

    Parameters
    ----------
    spec_s : numpy.ndarray, shape (n_wave,)
        Input spectrum.
    niter : int
        Maximum number of iterations. Defaults to ``15``.
    thresh : float
        A pixel is kept while (smoothed / observed) exceeds this value, i.e. emission peaks
        above the smooth curve are removed. Defaults to ``0.8``.
    median_box_max : int
        Initial window width in pixels; halved at each iteration. Defaults to ``100``.
    median_box_min : int
        Minimum window width; above 3 a final median filter of this width is applied. Defaults
        to ``1``.

    Returns
    -------
    spec_s_out : numpy.ndarray, shape (n_wave,)
        Estimated continuum.
    """
    median_box=median_box_max
    spec_s_org = spec_s.copy()
    lim_spec = (-1)*np.abs(np.nanmin(spec_s))
    mask = (spec_s>lim_spec)
    #print(f'lim: {lim_spec}')
    #print(mask)
    #m_spec_s = adaptive_smooth(spec_s, median_box, int(median_box_max*0.5))
    m_spec_s = st_median_filter(median_box, spec_s)
    pixels = np.arange(0,spec_s.shape[0])
    i_len_in = len(spec_s_org[mask])
    for i in range(niter):
        mask = mask & (np.divide(m_spec_s, spec_s, where=spec_s != 0, out=np.zeros_like(spec_s)) > thresh)
        i_len = len(spec_s_org[mask])
        if (i_len==i_len_in):
            break
        else:
            i_len_in=i_len
        spec_s = np.interp(pixels, pixels[mask], spec_s[mask])
        m_spec_s = adaptive_smooth(spec_s, median_box, median_box_max)
#        m_spec_s = median_filter(median_box, spec_s)
        median_box = int(median_box*0.5)
        if (median_box<median_box_min):
            median_box=median_box_min
        

    spec_s = np.interp(pixels, pixels[mask], spec_s_org[mask])
    if (median_box_min>3):
        spec_s_out = median_filter(spec_s, size=median_box_min, mode='reflect')
    else:
        spec_s_out = spec_s
    return spec_s_out



    
def find_redshift(w_peak=np.array((6548.07,6562.84)),f_peak=np.array((1,1,1)),\
                  w_ref=(6548.05,6562.85,6583.45,6678.15,6716.44,6730.82),\
                  z_min=0,z_max=0.1,d_z=0.01,ds=0.5):
    """Search candidate redshifts by matching observed wavelengths to a line list.

    Grid search used by ``spatial_gas_seed`` for the per-fiber gas seed and by
    ``find_redshift_spec``: for each trial redshift it sums Gaussian kernels exp(-0.5 ((w_peak −
    w_ref(1+z))/ds)²) over all peak/reference pairs and returns the redshift with the largest sum.

    Parameters
    ----------
    w_peak : numpy.ndarray
        Observed peak wavelengths in Å. Defaults to ``np.array((6548.07, 6562.84))``.
    f_peak : numpy.ndarray
        Peak fluxes (unused by the score). Defaults to ``np.array((1, 1, 1))``.
    w_ref : sequence of float
        Rest wavelengths in Å of the reference lines. Defaults to ``(6548.05, 6562.85, 6583.45,
        6678.15, 6716.44, 6730.82)``.
    z_min : float
        Lower dimensionless redshift bound. Defaults to ``0``.
    z_max : float
        Upper dimensionless redshift bound. Defaults to ``0.1``.
    d_z : float
        Step of the redshift grid between ``z_min`` and ``z_max`` (``spatial_gas_seed`` uses 5
        km/s / c). Defaults to ``0.01``.
    ds : float
        Gaussian kernel width in Å for matching a peak to a shifted reference line. Defaults to
        ``0.5``.

    Returns
    -------
    z : float
        Redshift of the grid point with the highest match score.
    """
    W_z=[]
    for z in np.arange(z_min,z_max,d_z):
        W=0
        for w_p in w_peak:
            for w_r in w_ref:
                w_r_z=w_r*(1+z)
                W=W+np.exp(-0.5*((w_p-w_r_z)/ds)**2)/len(w_ref)
        W_z.append(W)
    W_z=np.array(W_z)
    z_z=np.arange(z_min,z_max,d_z)
    i_max=np.argmax(W_z)
    z=z_z[i_max]
    return z

def find_redshift_spec(wave,spec,w_min=6500,w_max=6800,\
                       w_min_ne=6350,w_max_ne=6500,\
                       w_ref=(6548.05,6562.85,6583.45,6678.15,6716.44,6730.82),do_plot=0,\
                       z_min=0,z_max=0.1,d_z=0.01,ds=0.5):

    """Detect peaks and search redshift on a selected spectral interval.

    Legacy automatic redshift of archival ``_cmdline`` scripts: peaks of the normalized spectrum
    between ``w_min`` and ``w_max`` (threshold from the noise 30-60 Å blueward of ``w_min``) are
    matched with ``find_redshift``; when fewer than 1.5 × len(w_ref) peaks are found but more than
    one, all references are used, with one peak only Halpha is used, otherwise ``z_min`` is
    returned.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    spec : numpy.ndarray, shape (n_wave,)
        Continuum-subtracted spectrum.
    w_min : float
        Lower limit in Å of the peak search. Defaults to ``6500``.
    w_max : float
        Upper limit in Å of the peak search. Defaults to ``6800``.
    w_min_ne : float
        Unused (lower limit of a former noise window). Defaults to ``6350``.
    w_max_ne : float
        Unused. Defaults to ``6500``.
    w_ref : sequence of float
        Rest wavelengths in Å of the reference lines. Defaults to ``(6548.05, 6562.85, 6583.45,
        6678.15, 6716.44, 6730.82)``.
    do_plot : int
        If non-zero, ``peak_finder`` plots the detected peaks. Defaults to ``0``.
    z_min : float
        Lower dimensionless redshift bound. Defaults to ``0``.
    z_max : float
        Upper dimensionless redshift bound. Defaults to ``0.1``.
    d_z : float
        Redshift grid step passed to ``find_redshift``. Defaults to ``0.01``.
    ds : float
        Unused. Defaults to ``0.5``.

    Returns
    -------
    z : float
        Estimated redshift.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    mask_w = (wave>w_min) & (wave<w_max)
    mask_w_b = (wave>(w_min-60)) & (wave<(w_min-30))
    mask_ne = (wave>w_min_ne) & (wave<w_max_ne)
    std_dev = np.nanstd(spec[mask_w_b])
#    print(f'std_dev: {std_dev}')
#    print(f'vals = {spec[mask_w_b]}')
#    peak_threshold = 50*std_dev/np.nanmax(spec[mask_w])
#    plt.plot(spec[mask_w])
#    plt.show()
    nanmax = np.nanmax(spec[mask_w])
    peak_threshold = 50*std_dev/nanmax

    
    if (peak_threshold<0.1):
        peak_threshold=0.1

    if (peak_threshold>0.8):
        peak_threshold=0.8

        
    
#    print(f'peak_threshold: {peak_threshold} , {std_dev}, {np.nanmax(spec[mask_w])}')
    
#    peak_threshold=(np.nanmedian(spec[mask_ne])+3*np.nanstd(spec[mask_ne]))/np.nanmax(spec[mask_w])
#    if (peak_threshold>0.8):
#       peak_threshold=0.8
#    if (peak_threshold<0.2):
#       peak_threshold=0.2
    i_peak,peaks,w_peaks,f_peaks=peak_finder(wave[mask_w], spec[mask_w]/nanmax, 1,\
        peak_threshold=peak_threshold, dmin=2, plot=do_plot, verbose=0)

    mask_thrs = f_peaks>peak_threshold
    i_peak = i_peak[mask_thrs]
    f_peaks = f_peaks[mask_thrs]
    w_peaks = w_peaks[mask_thrs]

    print(f'# f_peaks auto_redshift : {f_peaks} using threshold: {peak_threshold}')
    if ((len(f_peaks)<1.5*len(w_ref))):

        if (len(f_peaks)>1):
            z=find_redshift(w_peak=w_peaks,f_peak=f_peaks, w_ref=w_ref, z_min=z_min,z_max=z_max,d_z=d_z)
        else:
            z=find_redshift(w_peak=w_peaks,f_peak=f_peaks, w_ref=(6562.85,6562.85), z_min=z_min,z_max=z_max,d_z=d_z)
    else:
        z=z_min
    return z


def binArray(data, axis, binstep, binsize, func=np.nanmean):
    """Apply a reduction over successive array windows.

    Used by ``auto_rsp_tools`` to bin the template fluxes along the wavelength axis (``bin_AV``) for
    the fast dust-attenuation fit.

    Parameters
    ----------
    data : array-like
        Array to bin.
    axis : int
        Axis along which to bin.
    binstep : int
        Step in samples between the starts of consecutive bins.
    binsize : int
        Number of samples per bin.
    func : callable
        Reducer applied to each bin along that axis. Defaults to ``np.nanmean``.

    Returns
    -------
    numpy.ndarray
        Binned array; the binned axis has length ``n // binstep``.
    """
    data = np.array(data)
    dims = np.array(data.shape)
    argdims = np.arange(data.ndim)
    argdims[0], argdims[axis]= argdims[axis], argdims[0]
    data = data.transpose(argdims)
    data = [func(np.take(data,np.arange(int(i*binstep),int(i*binstep+binsize)),0),0) for i in np.arange(dims[axis]//binstep)]
    data = np.array(data).transpose(argdims)
    return data

def bin1D(data,width):
   """Compute means for consecutive blocks of a one-dimensional array.

   Used by ``auto_rsp_tools`` to bin the wavelength, flux, error and ratio arrays of the spectrum
   by ``bin_AV`` pixels for the fast dust-attenuation fit; trailing samples that do not fill a
   block are dropped.

   Parameters
   ----------
   data : numpy.ndarray, shape (n,)
       Array to bin.
   width : int
       Number of samples per block.

   Returns
   -------
   bindata : numpy.ndarray, shape (n // width,)
       Mean of each complete block.
   """
   bindata = data[:(data.size // width) * width].reshape(-1, width).mean(axis=1)
   return bindata



def read_DAP_file(dap_file, verbose=False):
    """Read an LVM-DAP FITS product and return the combined per-fiber table.

    The reader aligns component-tagged emission columns to the pointing table and preserves
    stored names. It uses this layout for compact products and when the primary-header
    ``PRODVER`` is ``2.0`` or a dotted numeric version of at least ``2.1.3``.

    The primary-header ``DAP_VER`` controls the requirements for older products. Versions
    below ``2.0.0`` require the long ``PM_ELINES`` extension. In the 2.x format that
    extension is optional and distinct from the wide-band PM measurements.

    Optional in either legacy format: PM_KEL and ELINES_SIGMA_CHI.
    Missing DAP_VER is treated as legacy, for backwards compatibility.

    Legacy output column names are preserved where possible:
      RSP: 'Av_st', 'z_st', 'flux_st', etc.
      PM_ELINES (long): 'flux_pe_<wavelength>', etc.
      PM_KEL (long): 'flux_pek_<wavelength>', etc.
      COEFFS: 'n_W_rsp_<rsp index>', etc.
      NP_ELINES bands: original wide column names, including optional
      vel_w_<line> and e_vel_w_<line> cluster diagnostics.
      New PM_ELINES bands: original wide column names (``*_pm``).
      Global output diagnostics: X_sq/RMS (NP), X_sq_pm/RMS_pm (PM),
      X_sq_PEK/RMS_PEK (PEK), and optional X_sq_BEST/RMS_BEST.
      Optional GAS_SPATIAL_SEED diagnostics use the ``gas_seed_`` prefix.
      Integrated gas redshift is available in result.meta['GASZINT'] when present.
      Optional BEST_ELINES_{B,R,I} include line-by-line method provenance.
      Older files with unsuffixed PM/PEK globals are also supported.

    Parameters
    ----------
    dap_file : str or pathlib.Path
        DAP FITS product to read.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.

    Returns
    -------
    astropy.table.Table
        One row per PT fiber, with the stellar properties, spectral-line
        measurements, and SSP-template coefficients merged on 'id'.

    Raises
    ------
    ValueError
        Reported for ``f'Invalid DAP_VER in primary header: {version_string!r}'``, ``PT
        already contains HVCOR; refusing to overwrite it``.
    KeyError
        Reported for ``Legacy DAP product missing required PM_ELINES``,
        ``f'DAP_VER={version_string}: missing required extension {ext}'``, ``Incomplete
        BEST_ELINES_B/R/I extensions``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    from lvmdap.production_products import compact_extension_name

    def renamed(tab, mapping):
        """Rename table columns according to an alias map.

        Applies the mapping only when the old column exists and the new name is free.

        Parameters
        ----------
        tab : astropy.table.Table
            Table whose columns are renamed in place.
        mapping : dict of str to str
            Old to new column names.

        Returns
        -------
        tab : astropy.table.Table
            The same table.

        Notes
        -----
        May modify ``tab`` in place.
        """
        for before, after in mapping.items():
            if before in tab.colnames and after not in tab.colnames:
                tab.rename_column(before, after)
        return tab

    def text_values(col):
        """Decode and strip text values used for FITS row matching.

        Produces comparable strings from FITS byte or Unicode columns.

        Parameters
        ----------
        col : array-like
            Column of bytes or str values.

        Returns
        -------
        numpy.ndarray of str
            UTF-8 decoded, whitespace-stripped strings.
        """
        array = np.asarray(col)
        if array.dtype.kind == 'S':
            array = np.char.decode(array, encoding='utf-8')
        return np.char.strip(array.astype(str))

    def right_join(left, right, extension_name):
        """Join on id without repeated id_fib or accidental column renaming.

        Called within ``read_DAP_file``.

        Parameters
        ----------
        left : astropy.table.Table
            Combined per-fiber table built so far (starting from PT).
        right : astropy.table.Table
            Extension table to add; must have an ``id`` column with unique values. Its repeated
            identity columns (``id_fib``, ``fiberid``, ``ID``) are dropped when already in ``left``.
        extension_name : str
            Name of the extension, used in error messages.

        Returns
        -------
        astropy.table.Table
            Left join on ``id``: every fiber of ``left`` is kept, with masked values where ``right``
            has no row.

        Raises
        ------
        KeyError
            Reported for ``f"{extension_name}: missing 'id' column"``.
        ValueError
            Reported for ``f'{extension_name}: duplicate fiber IDs in input'``,
            ``f'{extension_name}: conflicting columns: {sorted(duplicates)[:10]}'``.
        """
        if 'id' not in right.colnames:
            raise KeyError(f"{extension_name}: missing 'id' column")

        # Identity columns are repeated in chunked emission tables.
        right = right[[col for col in right.colnames
                       if col == 'id' or col not in ('id_fib', 'fiberid', 'ID')
                       or col not in left.colnames]]

        # Guard against accidentally multiplying rows when joining.
        if len(np.unique(text_values(right['id']))) != len(right):
            raise ValueError(f"{extension_name}: duplicate fiber IDs in input")

        duplicates = (set(right.colnames) & set(left.colnames)) - {'id'}
        if duplicates:
            raise ValueError(
                f"{extension_name}: conflicting columns: {sorted(duplicates)[:10]}"
            )
        return join(left, right, keys='id', join_type='left')

    def normalize_line_identifiers(tab, suffix=''):
        r"""Use exactly two decimal places in NP and PM wavelength identifiers.

        Examples: NP 6562.85009765625 -> 6562.85; PM 3758.9_pm -> 3758.90_pm. Values are unchanged;
        collisions are rejected instead of overwritten.

        Parameters
        ----------
        tab : astropy.table.Table
            Emission-line table whose column names end in a wavelength (and suffix); renamed in
            place.
        suffix : str
            Method suffix after the wavelength (``''`` for NP, ``'_pm'`` for PM). Defaults to
            ``''``.

        Returns
        -------
        tab : astropy.table.Table
            The same table with wavelengths in the names written with two decimals.

        Raises
        ------
        ValueError
            Reported for ``f'Line wavelength-name collision: {col} -> {new}'``.

        Notes
        -----
        May modify ``tab`` in place.
        """
        import re
        pattern = r'_(\d+(?:\.\d+)?)' + re.escape(suffix) + r'$'
        for col in list(tab.colnames):
            match = re.search(pattern, col)
            if not match:
                continue
            old = match.group(1)
            new = col[:match.start(1)] + f'{float(old):.2f}' + suffix
            if new != col:
                if new in tab.colnames:
                    raise ValueError(f'Line wavelength-name collision: {col} -> {new}')
                tab.rename_column(col, new)
        return tab

    def emission_extension(hdus, stem):
        """Resolve the first extension name for an emission band.

        The primary name depends on the compact-product convention and available extensions.

        Parameters
        ----------
        hdus : astropy.io.fits.HDUList
            Open DAP product.
        stem : str
            Base extension name, e.g. ``'NP_ELINES_B'``.

        Returns
        -------
        str
            ``stem`` for non-compact products; otherwise the compact name of the first chunk of
            component 1 (or ``<stem>_C01``).
        """
        if not compact:
            return stem
        name = compact_extension_name(stem, 1, 1)
        return name if name in hdus else f'{stem}_C01'

    def read_wide_emission_band(hdus, stem, suffix='', component=1):
        """Reassemble FITS-safe chunks of an emission-line band table.

        A single-extension (legacy) band is read unchanged. For a chunked table, every identity column
        must match in the same row order.

        Parameters
        ----------
        hdus : astropy.io.fits.HDUList
            Open DAP product.
        stem : str
            Base extension name of the band, e.g. ``'NP_ELINES_B'``.
        suffix : str
            Method suffix used to normalize the wavelength in the column names (untagged products
            only). Defaults to ``''``.
        component : int
            Gas component (1 = primary) for component-tagged products. Defaults to ``1``.

        Returns
        -------
        astropy.table.Table
            The band table with all chunks joined column-wise (``KeyError`` when the extension is
            missing).

        Raises
        ------
        KeyError
            Reported for ``f'Missing emission table extension {ext_name}'``, ``f'{ext_name}:
            missing chunk {chunk_name}'``.
        ValueError
            Reported for ``f'{ext_name}: invalid NCHUNKS={n_chunks}'``, ``f'{chunk_name}:
            inconsistent NCHUNKS'``, ``f'{chunk_name}: inconsistent identity column {key}'``,
            ``f'{chunk_name}: fiber order differs for {key}'``, ``f'{chunk_name}: duplicated
            column {column}'``.
        """
        if tagged:
            ext_name = compact_extension_name(stem, 1, component)
            if ext_name not in hdus:
                ext_name = f'{stem}_C{component:02d}'
        else:
            ext_name = emission_extension(hdus, stem)
        if ext_name not in hdus:
            raise KeyError(f'Missing emission table extension {ext_name}')
        table = Table(hdus[ext_name].data)
        n_chunks = int(hdus[ext_name].header.get('NCHUNKS', 1))
        if n_chunks < 1:
            raise ValueError(f'{ext_name}: invalid NCHUNKS={n_chunks}')
        identity = ('id', 'id_fib', 'fiberid', 'ID')
        for part in range(2, n_chunks + 1):
            if tagged and ext_name == compact_extension_name(stem, 1, component):
                chunk_name = compact_extension_name(stem, part, component)
            else:
                chunk_name = f'{ext_name}{part}'
            if chunk_name not in hdus:
                raise KeyError(f'{ext_name}: missing chunk {chunk_name}')
            chunk = Table(hdus[chunk_name].data)
            if int(hdus[chunk_name].header.get('NCHUNKS', n_chunks)) != n_chunks:
                raise ValueError(f'{chunk_name}: inconsistent NCHUNKS')
            for key in identity:
                if (key in table.colnames) != (key in chunk.colnames):
                    raise ValueError(f'{chunk_name}: inconsistent identity column {key}')
                if key in table.colnames and not np.array_equal(
                    text_values(table[key]), text_values(chunk[key])
                ):
                    raise ValueError(f'{chunk_name}: fiber order differs for {key}')
            for column in chunk.colnames:
                if column in identity:
                    continue
                if column in table.colnames:
                    raise ValueError(f'{chunk_name}: duplicated column {column}')
                table.add_column(chunk[column].copy())
        return table if tagged else normalize_line_identifiers(table, suffix=suffix)

    def combine_band_global_metrics(tables, method):
        """Keep one global diagnostic per method when joining B/R/I.

        New FITS products store NP X_sq/RMS, PM X_sq_pm/RMS_pm, and PEK X_sq_PEK/RMS_PEK. Older products
        stored unsuffixed globals in all three methods; normalize those to the new names on read.

        Parameters
        ----------
        tables : dict of str to astropy.table.Table
            Band tables keyed by ``'B'``, ``'R'``, ``'I'``; modified in place.
        method : str
            ``'np'``, ``'pm'``, ``'pek'`` or ``'best'``; selects the suffix of the global
            ``X_sq``/``RMS`` columns.

        Returns
        -------
        None
            This routine returns no value.

        Raises
        ------
        ValueError
            Reported for ``f'Unknown emission-line method: {method}'``, ``f'{method}: ambiguous
            global metric names {present}'``, ``f'{method}: inconsistent {metric} columns in
            {band}'``, ``f'{method}: inconsistent global {metric} across bands'``.

        Notes
        -----
        May modify ``tables`` in place.
        """
        if not tables:
            return
        if method not in ('np', 'pm', 'pek', 'best'):
            raise ValueError(f'Unknown emission-line method: {method}')
        ending = {'np': '', 'pm': '_pm', 'pek': '_PEK', 'best': '_BEST'}[method]
        for metric in ('X_sq', 'RMS'):
            target = metric + ending
            # Support both new files and the previous diagnostic schema.
            legacy = [metric]
            if method == 'np':
                legacy.append(metric + '_np')
            if method == 'pek':
                legacy.append(metric + '_pek')
            candidates = [target] + [name for name in legacy if name != target]
            present = [name for name in candidates if name in tables['B'].colnames]
            if not present:
                continue  # Original products without these diagnostics.
            if len(present) != 1:
                raise ValueError(f'{method}: ambiguous global metric names {present}')
            source = present[0]
            reference = np.asarray(tables['B'][source], dtype=float)
            for band in ('R', 'I'):
                available = [name for name in candidates if name in tables[band].colnames]
                if len(available) != 1:
                    raise ValueError(f'{method}: inconsistent {metric} columns in {band}')
                comparison = np.asarray(tables[band][available[0]], dtype=float)
                if not np.allclose(reference, comparison, equal_nan=True,
                                   rtol=1e-10, atol=1e-12):
                    raise ValueError(f'{method}: inconsistent global {metric} across bands')
                tables[band].remove_column(available[0])
            if source != target:
                tables['B'].rename_column(source, target)

    def wide_by_key(long_tab, group_col, values, group_fmt='{}'):
        """Pivot long emission-line/template rows to one row per id.

        Called within ``read_DAP_file``.

        Parameters
        ----------
        long_tab : astropy.table.Table
            Long table with one row per fiber and group (e.g. per line or per template); must have
            ``id``.
        group_col : str
            Column defining the groups: ``'wl'`` (line wavelength, written with two decimals) or
            ``'id_rsp'`` (template index).
        values : list of str
            Columns copied into the wide table as ``<col>_<group>``.
        group_fmt : str
            Format of the group label for non-wavelength groups. Defaults to ``'{}'``.

        Returns
        -------
        astropy.table.Table or None
            One row per ``id`` with the pivoted columns (masked where a fiber lacks the group); None
            for an empty input or no columns.

        Raises
        ------
        KeyError
            Reported for ``Input long table lacks the 'id' column``.
        ValueError
            Reported for ``f'{group_col}={suffix}: duplicate fiber IDs in input'``,
            ``f'{group_col}: output column collision: {name}'``.
        """
        if len(long_tab) == 0:
            return None
        if 'id' not in long_tab.colnames:
            raise KeyError("Input long table lacks the 'id' column")

        # Build the wide result once instead of repeatedly joining an
        # increasingly wide table (costly for thousands of fibers/templates).
        ids, id_inverse = np.unique(np.asarray(long_tab['id']),
                                    return_inverse=True)
        groups, group_inverse = np.unique(np.asarray(long_tab[group_col]),
                                          return_inverse=True)
        result = Table()
        result['id'] = ids
        for group_index, group in enumerate(groups):
            if group_col == 'wl' and (not np.isfinite(group) or group <= 0):
                continue
            suffix = (f'{float(group):.2f}' if group_col == 'wl'
                      else group_fmt.format(group))
            rows = np.flatnonzero(group_inverse == group_index)
            indices = id_inverse[rows]
            if len(np.unique(indices)) != len(indices):
                raise ValueError(f'{group_col}={suffix}: duplicate fiber IDs in input')
            for col in values:
                name = f'{col}_{suffix}'
                if name in result.colnames:
                    raise ValueError(f'{group_col}: output column collision: {name}')
                source = np.ma.asarray(long_tab[col][rows])
                output = np.ma.masked_all(len(ids), dtype=source.dtype)
                output[indices] = source
                result[name] = output
        return result if len(result.colnames) > 1 else None

    with fits.open(dap_file, memmap=True) as dap_hdu:
        version_string = str(dap_hdu[0].header.get('DAP_VER', '0.0.0')).strip()
        try:
            is_v2 = Version(version_string) >= Version('2.0.0')
        except InvalidVersion as exc:
            raise ValueError(
                f"Invalid DAP_VER in primary header: {version_string!r}"
            ) from exc

        if verbose:
            print(f'# LVM-DAP version: {version_string} ({"2.x" if is_v2 else "legacy"})')

        tab_PT = Table(dap_hdu['PT'].data)
        # DRP velocities are topocentric: the header correction is to be
        # ADDED to a measured velocity to obtain its heliocentric value.
        # Propagate the original correction; do not alter any fitted velocity.
        header = dap_hdu[0].header
        compact = header.get('OUTPROF') == 'compact'
        product_version = header.get('PRODVER')
        tagged = compact or product_version == '2.0'
        if not tagged and isinstance(product_version, str):
            parts = product_version.split('.')
            if len(parts) > 1 and all(part.isascii() and part.isdecimal() for part in parts):
                tagged = tuple(map(int, parts)) >= (2, 1, 3)
        helio = next((header[key] for key in
                      ('WAVE HELIORV_SCI', 'HELIORV_SCI', 'HVCOR')
                      if key in header), np.nan)
        helio = float(helio)
        if not np.isfinite(helio):
            warnings.warn(f'{dap_file}: no finite heliocentric correction in primary header')
        if 'HVCOR' in tab_PT.colnames:
            raise ValueError('PT already contains HVCOR; refusing to overwrite it')
        tab_PT['HVCOR'] = np.full(len(tab_PT), helio, dtype=float)
        tab_PT['HVCOR'].unit = 'km / s'
        tab_PT['HVCOR'].description = ('Add to uncorrected observed velocity '
                                       'to obtain heliocentric velocity')
        tab_RSP = Table(dap_hdu['RSP'].data)
        tab_COEFFS = Table(dap_hdu['COEFFS'].data)
        tab_PE = (Table(dap_hdu['PM_ELINES'].data)
                  if 'PM_ELINES' in dap_hdu else None)
        tagged_bands = {}
        if tagged:
            import re
            band_pattern = re.compile(r'((?:NP|PM|PEK|BEST)_ELINES_[BRI])(?:_1)?_C(\d{2})')
            for hdu in dap_hdu:
                match = band_pattern.fullmatch(hdu.name)
                if match:
                    stem, component = match[1], int(match[2])
                    tagged_bands[hdu.name] = read_wide_emission_band(
                        dap_hdu, stem, component=component)
        else:
            tab_NPE_B = read_wide_emission_band(dap_hdu, 'NP_ELINES_B')
            tab_NPE_R = read_wide_emission_band(dap_hdu, 'NP_ELINES_R')
            tab_NPE_I = read_wide_emission_band(dap_hdu, 'NP_ELINES_I')

        # The long SPS PM_ELINES extension is optional for 2.x files; it is
        # not the same product as the wide PM_ELINES_B/R/I measurements.
        if tab_PE is None and not is_v2:
            raise KeyError('Legacy DAP product missing required PM_ELINES')

        # Read optional tables for either version.
        tab_KEL = (Table(dap_hdu['PM_KEL'].data)
                   if 'PM_KEL' in dap_hdu else None)
        tab_SIGMA = (Table(dap_hdu['ELINES_SIGMA_CHI'].data)
                     if 'ELINES_SIGMA_CHI' in dap_hdu else None)

        gas_seed_hdu = dap_hdu['GAS_SPATIAL_SEED'] if 'GAS_SPATIAL_SEED' in dap_hdu else None
        tab_SEED = None
        if gas_seed_hdu is not None:
            tab_SEED = Table.read(gas_seed_hdu)
            tab_SEED.remove_columns([name for name in ('ra', 'dec')
                                     if name in tab_SEED.colnames])
            for name in list(tab_SEED.colnames):
                if name != 'id':
                    tab_SEED.rename_column(name, 'gas_seed_' + name)
            integrated_gas_z = gas_seed_hdu.header.get('GASZINT')
            tab_SEED.meta.clear()

        # New in DAP 2.0.0: parametric line measurements in B/R/I wide tables.
        tab_PM_bands = {}
        if is_v2 and not tagged:
            for band in ('B', 'R', 'I'):
                ext = f'PM_ELINES_{band}'
                if ext not in dap_hdu:
                    raise KeyError(
                        f'DAP_VER={version_string}: missing required extension {ext}'
                    )
                tab_PM_bands[band] = read_wide_emission_band(
                    dap_hdu, ext, suffix='_pm')

        # Optional BEST measurements, chosen per line and fiber using X_sq.
        tab_BEST_bands = {}
        for band in ('B', 'R', 'I'):
            ext = f'BEST_ELINES_{band}'
            if not tagged and emission_extension(dap_hdu, ext) in dap_hdu:
                tab_BEST_bands[band] = read_wide_emission_band(
                    dap_hdu, ext, suffix='_best')

        # Optional PEK second-pass output (wide, suffix '_pek').
        tab_PEK_bands = {}
        for band in ('B', 'R', 'I'):
            ext = f'PEK_ELINES_{band}'
            if not tagged and emission_extension(dap_hdu, ext) in dap_hdu:
                tab_PEK_bands[band] = read_wide_emission_band(
                    dap_hdu, ext, suffix='_pek')

    if not tagged:
        np_bands = {'B': tab_NPE_B, 'R': tab_NPE_R, 'I': tab_NPE_I}
        combine_band_global_metrics(np_bands, 'np')
    combine_band_global_metrics(tab_PM_bands, 'pm')
    if set(tab_PEK_bands) == {'B', 'R', 'I'}:
        combine_band_global_metrics(tab_PEK_bands, 'pek')
    if tab_BEST_bands:
        if set(tab_BEST_bands) != {'B', 'R', 'I'}:
            raise KeyError('Incomplete BEST_ELINES_B/R/I extensions')
        combine_band_global_metrics(tab_BEST_bands, 'best')

    # Rename stellar-population properties (old and new format).
    renamed(tab_RSP, {
        'Av': 'Av_st', 'e_Av': 'e_Av_st',
        'z': 'z_st', 'e_z': 'e_z_st',
        'disp': 'disp_st', 'e_disp': 'e_disp_st',
        'flux': 'flux_st', 'redshift': 'redshift_st',
        'med_flux': 'med_flux_st', 'e_med_flux': 'e_med_flux_st',
        'sys_vel': 'vel_st',
    })

    # Long-form parametric emission-line values.
    pe_columns = ('flux', 'e_flux', 'disp', 'e_disp', 'vel', 'e_vel')
    if tab_PE is not None:
        renamed(tab_PE, {col: f'{col}_pe' for col in pe_columns})
    pe_values = [f'{col}_pe' for col in pe_columns]

    if tab_KEL is not None:
        renamed(tab_KEL, {col: f'{col}_pek' for col in pe_columns})
        pek_values = [f'{col}_pek' for col in pe_columns]

    # SSP-template coefficient names (old and new format).
    renamed(tab_COEFFS, {
        'rsp': 'id_rsp', 'TEFF': 'Teff_rsp', 'LOGG': 'Log_g_rsp',
        'META': 'Fe_rsp', 'ALPHAM': 'alpha_rsp',
        'COEFF': 'W_rsp', 'Min.Coeff': 'min_W_rsp',
        'log(M/L)': 'log_ML_rsp', 'AV': 'Av_rsp',
        'N.Coeff': 'n_W_rsp', 'Err.Coeff': 'e_W_rsp',
    })
    coeff_values = [
        'Teff_rsp', 'Log_g_rsp', 'Fe_rsp', 'alpha_rsp',
        'W_rsp', 'min_W_rsp', 'log_ML_rsp', 'Av_rsp',
        'n_W_rsp', 'e_W_rsp',
    ]

    # Begin with one entry per original pointing-table fiber.
    tab_DAP = tab_PT.copy()
    tab_DAP = right_join(tab_DAP, tab_RSP, 'RSP')

    if tagged:
        for name, table in tagged_bands.items():
            # Global metrics are repeated in the three wavelength bands.
            repeated = [column for column in table.colnames
                        if column in tab_DAP.colnames
                        and column.startswith(('X_sq_', 'RMS_'))
                        and (column.startswith(('X_sq_C', 'RMS_C', 'X_sq_c', 'RMS_c'))
                             or column.split('_')[-2].lower() in ('np', 'pm', 'pek', 'best'))]
            if repeated:
                table = table.copy(copy_data=False)
                table.remove_columns(repeated)
            if len(table):
                tab_DAP = right_join(tab_DAP, table, name)
    else:
        for band, tab in zip(('B', 'R', 'I'), (tab_NPE_B, tab_NPE_R, tab_NPE_I)):
            tab_DAP = right_join(tab_DAP, tab, f'NP_ELINES_{band}')

    # Preserve the legacy flux_pe_6562.85 columns in BOTH formats.
    # The new 2.x PM_ELINES_{B,R,I} columns end in _pm, so names do not collide.
    tab_PE_ord = None
    if tab_PE is not None:
        pe_eline = tab_PE[text_values(tab_PE['model']) == 'eline']
        tab_PE_ord = wide_by_key(pe_eline, 'wl', pe_values)
    if tab_PE_ord is not None:
        tab_DAP = right_join(tab_DAP, tab_PE_ord, 'PM_ELINES (pivot)')

    # For DAP 2.0.0+, add all three new parametric wide tables as well.
    if tab_PM_bands:
        for band in ('B', 'R', 'I'):
            tab_DAP = right_join(
                tab_DAP, tab_PM_bands[band], f'PM_ELINES_{band}'
            )

    # Wide PEK has '_pek' suffix; historical PM_KEL has 'flux_pek_<wl>'.
    for band, pek_band in tab_PEK_bands.items():
        tab_DAP = right_join(tab_DAP, pek_band, f'PEK_ELINES_{band}')
    for band, best_band in tab_BEST_bands.items():
        tab_DAP = right_join(tab_DAP, best_band, f'BEST_ELINES_{band}')

    tab_KEL_ord = None
    if tab_KEL is not None:
        pek_eline = tab_KEL[text_values(tab_KEL['model']) == 'eline']
        tab_KEL_ord = wide_by_key(pek_eline, 'wl', pek_values)
        if tab_KEL_ord is not None:
            tab_DAP = right_join(tab_DAP, tab_KEL_ord, 'PM_KEL (pivot)')

    tab_C_ord = wide_by_key(tab_COEFFS, 'id_rsp', coeff_values)
    if tab_C_ord is not None:
        tab_DAP = right_join(tab_DAP, tab_C_ord, 'COEFFS (pivot)')

    if tab_SIGMA is not None:
        tab_DAP = right_join(tab_DAP, tab_SIGMA, 'ELINES_SIGMA_CHI')

    if tab_SEED is not None:
        # Preserve the existing reader order even when extension rows are shuffled.
        tab_DAP['__gas_seed_join_order'] = np.arange(len(tab_DAP))
        tab_DAP = right_join(tab_DAP, tab_SEED, 'GAS_SPATIAL_SEED')
        tab_DAP.sort('__gas_seed_join_order')
        tab_DAP.remove_column('__gas_seed_join_order')
        if integrated_gas_z is not None:
            tab_DAP.meta['GASZINT'] = integrated_gas_z

    if verbose:
        print(f'# PT fibers: {len(tab_PT)}')
        print(f'# Combined table: {len(tab_DAP)} rows, '
              f'{len(tab_DAP.colnames)} columns')
        for name, table in (
            ('PT', tab_PT), ('RSP', tab_RSP),
            *tagged_bands.items(),
            *(() if tagged else (('NP_ELINES_B', tab_NPE_B),
                                 ('NP_ELINES_R', tab_NPE_R),
                                 ('NP_ELINES_I', tab_NPE_I))),
            ('PM_ELINES (pivot)', tab_PE_ord),
            ('PM_KEL (pivot)', tab_KEL_ord),
            ('COEFFS (pivot)', tab_C_ord),
            ('ELINES_SIGMA_CHI', tab_SIGMA),
        ):
            if table is not None:
                print(f'\n---- {name}: {len(table.colnames)} columns ----')
                print(*table.colnames, sep='\n')
        if tab_PM_bands:
            for band, table in tab_PM_bands.items():
                print(f'\n---- PM_ELINES_{band}: '
                      f'{len(table.colnames)} columns ----')
                print(*table.colnames, sep='\n')
            for band, table in tab_PEK_bands.items():
                print(f'\n---- PEK_ELINES_{band}: '
                      f'{len(table.colnames)} columns ----')
                print(*table.colnames, sep='\n')

    return tab_DAP


def read_DAP_file_v120(dap_file,verbose=False):
    """Read and combine legacy DAP version 1.2.0 tables.

    This reader uses the historical FITS extension and measurement names.

    Parameters
    ----------
    dap_file : str or pathlib.Path
        DAP FITS product to read.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.

    Returns
    -------
    astropy.table.Table
        The joined per-fiber measurements in the legacy product layout.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    dap_hdu=fits.open(dap_file)
    tab_PT=Table(dap_hdu['PT'].data)
    tab_RSP=Table(dap_hdu['RSP'].data)
    tab_COEFFS=Table(dap_hdu['COEFFS'].data)
    tab_PE=Table(dap_hdu['PM_ELINES'].data)
    tab_NPE_B=Table(dap_hdu['NP_ELINES_B'].data)
    tab_NPE_R=Table(dap_hdu['NP_ELINES_R'].data)
    tab_NPE_I=Table(dap_hdu['NP_ELINES_I'].data)
    kel_ext = 0
    try:
        kel_ext = 1
        tab_KEL=Table(dap_hdu['PM_KEL'].data)
    except:
        kel_ext = 0
        print('No PM_KEL extension')

    sig_ext = 0
    try:
        sig_ext = 1
        tab_SIGMA = Table(dap_hdu['ELINES_SIGMA_CHI'].data)
    except:
        sig_ext = 0
        print('No SIGMA_CHI extension')

    #
    # Rename some entries!
    #
    tab_RSP.rename_column('Av','Av_st')
    tab_RSP.rename_column('e_Av','e_Av_st')
    tab_RSP.rename_column('z','z_st')
    tab_RSP.rename_column('e_z','e_z_st')
    tab_RSP.rename_column('disp','disp_st')
    tab_RSP.rename_column('e_disp','e_disp_st')
    tab_RSP.rename_column('flux','flux_st')
    tab_RSP.rename_column('redshift','redshift_st')
    tab_RSP.rename_column('med_flux','med_flux_st')
    tab_RSP.rename_column('e_med_flux','e_med_flux_st')
    tab_RSP.rename_column('sys_vel','vel_st')
    #
    # Parametric elines
    #
    tab_PE.rename_column('flux','flux_pe')
    tab_PE.rename_column('e_flux','e_flux_pe')
    tab_PE.rename_column('disp','disp_pe')
    tab_PE.rename_column('e_disp','e_disp_pe')
    tab_PE.rename_column('vel','vel_pe')
    tab_PE.rename_column('e_vel','e_vel_pe')

    if (kel_ext == 1):
        tab_KEL.rename_column('flux','flux_pek')
        tab_KEL.rename_column('e_flux','e_flux_pek')
        tab_KEL.rename_column('disp','disp_pek')
        tab_KEL.rename_column('e_disp','e_disp_pek')
        tab_KEL.rename_column('vel','vel_pek')
        tab_KEL.rename_column('e_vel','e_vel_pek')
    #
    # id	id_fib	rsp	TEFF	LOGG	META	ALPHAM	COEFF	Min.Coeff	log(M/L)	AV	N.Coeff	Err.Coeff
    #
    tab_COEFFS.rename_column('rsp','id_rsp')
    tab_COEFFS.rename_column('TEFF','Teff_rsp')
    tab_COEFFS.rename_column('LOGG','Log_g_rsp')
    tab_COEFFS.rename_column('META','Fe_rsp')
    tab_COEFFS.rename_column('ALPHAM','alpha_rsp')
    tab_COEFFS.rename_column('COEFF','W_rsp')
    tab_COEFFS.rename_column('Min.Coeff','min_W_rsp')
    tab_COEFFS.rename_column('log(M/L)','log_ML_rsp')
    tab_COEFFS.rename_column('AV','Av_rsp')
    tab_COEFFS.rename_column('N.Coeff','n_W_rsp')
    tab_COEFFS.rename_column('Err.Coeff','e_W_rsp')
    
    tab_DAP=Table(dap_hdu['PT'].data)
    tab_DAP=join(tab_DAP,tab_RSP,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_NPE_B,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_NPE_R,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_NPE_I,keys=['id'],join_type='left')

    #
    # order parametric emission line table
    #
    mask_elines = (tab_PE['model']=='eline')
    tab_PE = tab_PE[mask_elines]
    
    a_wl = np.unique(tab_PE['wl'])
    I=0
    for wl_now in a_wl:
        if (wl_now>0.0):
            tab_PE_now=tab_PE[tab_PE['wl']==wl_now]
            tab_PE_tmp=tab_PE_now['id','flux_pe','e_flux_pe','disp_pe','e_disp_pe','vel_pe','e_vel_pe']
            for cols in tab_PE_tmp.colnames:        
                if (cols != 'id'):
                    tab_PE_tmp.rename_column(cols,f'{cols}_{wl_now}')
            if (I==0):
                tab_PE_ord=tab_PE_tmp
            else:
                tab_PE_ord=join(tab_PE_ord,tab_PE_tmp,keys=['id'],join_type='left')
            I=I+1        
    tab_DAP=join(tab_DAP,tab_PE_ord,keys=['id'],join_type='left')


    #
    # order parametric emission line table with fixed kinematics
    #
    if (kel_ext == 1):
        mask_elines = (tab_KEL['model']=='eline')
        tab_KEL = tab_KEL[mask_elines]
    
        a_wl = np.unique(tab_KEL['wl'])
        I=0
        for wl_now in a_wl:
            if (wl_now>0.0):
                tab_KEL_now=tab_KEL[tab_KEL['wl']==wl_now]
                tab_KEL_tmp=tab_KEL_now['id','flux_pek','e_flux_pek','disp_pek','e_disp_pek','vel_pek','e_vel_pek']
                for cols in tab_KEL_tmp.colnames:        
                    if (cols != 'id'):
                        tab_KEL_tmp.rename_column(cols,f'{cols}_{wl_now}')
                if (I==0):
                    tab_KEL_ord=tab_KEL_tmp
                else:
                    tab_KEL_ord=join(tab_KEL_ord,tab_KEL_tmp,keys=['id'],join_type='left')
                I=I+1        
        tab_DAP=join(tab_DAP,tab_KEL_ord,keys=['id'],join_type='left')

    #
    # Order COEFFS table
    #
    a_rsp=np.unique(tab_COEFFS['id_rsp'])
    for I,rsp_now in enumerate(a_rsp):
        tab_C_now=tab_COEFFS[tab_COEFFS['id_rsp']==rsp_now]
        tab_C_tmp=tab_C_now['id','Teff_rsp', 'Log_g_rsp', 'Fe_rsp',\
                            'alpha_rsp', 'W_rsp', 'min_W_rsp',\
                            'log_ML_rsp', 'Av_rsp', 'n_W_rsp', 'e_W_rsp']
        for cols in tab_C_tmp.colnames:        
            if (cols != 'id'):
                tab_C_tmp.rename_column(cols,f'{cols}_{rsp_now}')
        if (I==0):
            tab_C_ord=tab_C_tmp
        else:
            tab_C_ord=join(tab_C_ord,tab_C_tmp,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_C_ord,keys=['id'],join_type='left')

    if (sig_ext == 1):
        tab_DAP=join(tab_DAP,tab_SIGMA,keys=['id'],join_type='left')
     
    if (verbose==True):
        print('---- ALL Table Columns -----')
        print('-------------------------------')
        print('|        PT                   |')
        print('-------------------------------')
        list_columns(tab_PT.colnames)
        print('----------------------------------')
        print('|        RSP                      |')
        print('----------------------------------')
        list_columns(tab_RSP.colnames)
        print('----------------------------------')
        print('|        PE_ord                   |')
        print('----------------------------------')
        list_columns(tab_PE_ord.colnames)
        if (kel_ext == 1):
            print('----------------------------------')
            print('|        PEK_ord                   |')
            print('----------------------------------')
            list_columns(tab_KEL_ord.colnames)
        print('----------------------------------')
        print('|        NPE_B                    |')
        print('----------------------------------')
        list_columns(tab_NPE_B.colnames,3)
        print('----------------------------------')
        print('|        NPE_R                    |')
        print('----------------------------------')
        list_columns(tab_NPE_R.colnames,3)
        print('----------------------------------')
        print('|        NPE_I                    |')
        print('----------------------------------')
        list_columns(tab_NPE_I.colnames,3)
        print('----------------------------------')
        print('|        C_ord                    |')
        print('----------------------------------')
        list_columns(tab_C_ord.colnames,4)
        if (sig_ext == 1):
            print('----------------------------------')
            print('|        SIGMA_CHI                   |')
            print('----------------------------------')
            list_columns(tab_SIGMA.colnames)
        
    return tab_DAP


def get_DAP_tab(tab_PT,tab_RSP,tab_COEFFS,tab_PE,tab_NPE_B,tab_NPE_R,tab_NPE_I,tab_KEL = None, kel_ext = 0, verbose=False):
    #
    # Rename some entries!
    #
     

    """Combine legacy pointing, stellar and emission tables.

    Legacy combiner of archival ``_cmdline`` scripts: renames the RSP, COEFFS and line-table columns
    and joins them with the pointing table into one per-fiber table. The current DAP builds this
    table through ``read_DAP_file``.

    Parameters
    ----------
    tab_PT : astropy.table.Table
        Pointing table aligned with the input data rows.
    tab_RSP : astropy.table.Table
        RSP results, one row per fiber.
    tab_COEFFS : astropy.table.Table
        Template coefficients, one row per fiber and template.
    tab_PE : astropy.table.Table
        FIT3D emission-line components (ELINES), one row per fiber and component.
    tab_NPE_B : astropy.table.Table
        NP line measurements of the blue band.
    tab_NPE_R : astropy.table.Table
        NP line measurements of the red band.
    tab_NPE_I : astropy.table.Table
        NP line measurements of the infrared band.
    tab_KEL : astropy.table.Table or None
        Additional emission-line component table. Defaults to ``None``.
    kel_ext : int
        If 1, ``tab_KEL`` is included with its columns renamed with the ``_pek`` suffix.
        Defaults to ``0``.
    verbose : bool
        Enable additional diagnostic output. Defaults to ``False``.

    Returns
    -------
    tab_DAP : astropy.table.Table
        Combined per-fiber table.

    Notes
    -----
    May modify ``tab_COEFFS``, ``tab_KEL``, ``tab_PE``, ``tab_RSP`` in place.

    May print progress, diagnostics, or the result to the terminal.
    """
    tab_RSP.rename_column('Av','Av_st')
    tab_RSP.rename_column('e_Av','e_Av_st')
    tab_RSP.rename_column('z','z_st')
    tab_RSP.rename_column('e_z','e_z_st')
    tab_RSP.rename_column('disp','disp_st')
    tab_RSP.rename_column('e_disp','e_disp_st')
    tab_RSP.rename_column('flux','flux_st')
    tab_RSP.rename_column('redshift','redshift_st')
    tab_RSP.rename_column('med_flux','med_flux_st')
    tab_RSP.rename_column('e_med_flux','e_med_flux_st')
    tab_RSP.rename_column('sys_vel','vel_st')
    #
    # Parametric elines
    #
    tab_PE.rename_column('flux','flux_pe')
    tab_PE.rename_column('e_flux','e_flux_pe')
    tab_PE.rename_column('disp','disp_pe')
    tab_PE.rename_column('e_disp','e_disp_pe')
    tab_PE.rename_column('vel','vel_pe')
    tab_PE.rename_column('e_vel','e_vel_pe')

    if (kel_ext == 1):
        tab_KEL.rename_column('flux','flux_pek')
        tab_KEL.rename_column('e_flux','e_flux_pek')
        tab_KEL.rename_column('disp','disp_pek')
        tab_KEL.rename_column('e_disp','e_disp_pek')
        tab_KEL.rename_column('vel','vel_pek')
        tab_KEL.rename_column('e_vel','e_vel_pek')
    #
    # id	id_fib	rsp	TEFF	LOGG	META	ALPHAM	COEFF	Min.Coeff	log(M/L)	AV	N.Coeff	Err.Coeff
    #
    tab_COEFFS.rename_column('rsp','id_rsp')
    tab_COEFFS.rename_column('TEFF','Teff_rsp')
    tab_COEFFS.rename_column('LOGG','Log_g_rsp')
    tab_COEFFS.rename_column('META','Fe_rsp')
    tab_COEFFS.rename_column('ALPHAM','alpha_rsp')
    tab_COEFFS.rename_column('COEFF','W_rsp')
    tab_COEFFS.rename_column('Min.Coeff','min_W_rsp')
    tab_COEFFS.rename_column('log(M/L)','log_ML_rsp')
    tab_COEFFS.rename_column('AV','Av_rsp')
    tab_COEFFS.rename_column('N.Coeff','n_W_rsp')
    tab_COEFFS.rename_column('Err.Coeff','e_W_rsp')
    
    tab_DAP=tab_PT
    tab_DAP=join(tab_DAP,tab_RSP,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_NPE_B,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_NPE_R,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_NPE_I,keys=['id'],join_type='left')

    #
    # order parametric emission line table
    #
    mask_elines = (tab_PE['model']=='eline')
    tab_PE = tab_PE[mask_elines]
    
    a_wl = np.unique(tab_PE['wl'])
    I=0
    for wl_now in a_wl:
        if (wl_now>0.0):
            tab_PE_now=tab_PE[tab_PE['wl']==wl_now]
            tab_PE_tmp=tab_PE_now['id','flux_pe','e_flux_pe','disp_pe','e_disp_pe','vel_pe','e_vel_pe']
            for cols in tab_PE_tmp.colnames:        
                if (cols != 'id'):
                    tab_PE_tmp.rename_column(cols,f'{cols}_{wl_now}')
            if (I==0):
                tab_PE_ord=tab_PE_tmp
            else:
                tab_PE_ord=join(tab_PE_ord,tab_PE_tmp,keys=['id'],join_type='left')
            I=I+1        
    tab_DAP=join(tab_DAP,tab_PE_ord,keys=['id'],join_type='left')


    #
    # order parametric emission line table with fixed kinematics
    #
    if (kel_ext == 1):
        mask_elines = (tab_KEL['model']=='eline')
        tab_KEL = tab_KEL[mask_elines]
    
        a_wl = np.unique(tab_KEL['wl'])
        I=0
        for wl_now in a_wl:
            if (wl_now>0.0):
                tab_KEL_now=tab_KEL[tab_KEL['wl']==wl_now]
                tab_KEL_tmp=tab_KEL_now['id','flux_pek','e_flux_pek','disp_pek','e_disp_pek','vel_pek','e_vel_pek']
                for cols in tab_KEL_tmp.colnames:        
                    if (cols != 'id'):
                        tab_KEL_tmp.rename_column(cols,f'{cols}_{wl_now}')
                if (I==0):
                    tab_KEL_ord=tab_KEL_tmp
                else:
                    tab_KEL_ord=join(tab_KEL_ord,tab_KEL_tmp,keys=['id'],join_type='left')
                I=I+1        
        tab_DAP=join(tab_DAP,tab_KEL_ord,keys=['id'],join_type='left')

    #
    # Order COEFFS table
    #
    a_rsp=np.unique(tab_COEFFS['id_rsp'])
    for I,rsp_now in enumerate(a_rsp):
        tab_C_now=tab_COEFFS[tab_COEFFS['id_rsp']==rsp_now]
        tab_C_tmp=tab_C_now['id','Teff_rsp', 'Log_g_rsp', 'Fe_rsp',\
                            'alpha_rsp', 'W_rsp', 'min_W_rsp',\
                            'log_ML_rsp', 'Av_rsp', 'n_W_rsp', 'e_W_rsp']
        for cols in tab_C_tmp.colnames:        
            if (cols != 'id'):
                tab_C_tmp.rename_column(cols,f'{cols}_{rsp_now}')
        if (I==0):
            tab_C_ord=tab_C_tmp
        else:
            tab_C_ord=join(tab_C_ord,tab_C_tmp,keys=['id'],join_type='left')
    tab_DAP=join(tab_DAP,tab_C_ord,keys=['id'],join_type='left')
     
    if (verbose==True):
        print('---- ALL Table Columns -----')
        print('-------------------------------')
        print('|        PT                   |')
        print('-------------------------------')
        list_columns(tab_PT.colnames)
        print('----------------------------------')
        print('|        RSP                      |')
        print('----------------------------------')
        list_columns(tab_RSP.colnames)
        print('----------------------------------')
        print('|        PE_ord                   |')
        print('----------------------------------')
        list_columns(tab_PE_ord.colnames)
        if (kel_ext == 1):
            print('----------------------------------')
            print('|        PEK_ord                   |')
            print('----------------------------------')
            list_columns(tab_KEL_ord.colnames)
        print('----------------------------------')
        print('|        NPE_B                    |')
        print('----------------------------------')
        list_columns(tab_NPE_B.colnames,3)
        print('----------------------------------')
        print('|        NPE_R                    |')
        print('----------------------------------')
        list_columns(tab_NPE_R.colnames,3)
        print('----------------------------------')
        print('|        NPE_I                    |')
        print('----------------------------------')
        list_columns(tab_NPE_I.colnames,3)
        print('----------------------------------')
        print('|        C_ord                    |')
        print('----------------------------------')
        list_columns(tab_C_ord.colnames,4)
        
    return tab_DAP
    

def fit_legendre_polynomial(x, y, degree):
    """Fits a Legendre polynomial to the given data points.

    Used by archival ``_cmdline`` scripts to smooth a continuum-correction curve.

    Returns:
    - Legendre: The fitted Legendre polynomial object.
    - callable: A callable function representing the fitted polynomial.

    Parameters
    ----------
    x : numpy.ndarray
        Abscissa (e.g. wavelength in Å); mapped to [-1, 1] before fitting.
    y : numpy.ndarray
        Values to fit.
    degree : int
        Polynomial degree.

    Returns
    -------
    vals : numpy.ndarray
        Fitted polynomial evaluated at ``x``.
    """
    # Normalize x to the interval [-1, 1] for Legendre polynomial fitting
    x_min, x_max = np.min(x), np.max(x)
    x_normalized = 2 * (x - x_min) / (x_max - x_min) - 1
    
    # Fit the Legendre polynomial
    coeffs = Legendre.fit(x_normalized, y, degree).convert().coef
    legendre_poly = Legendre(coeffs)
    vals = legendre_poly(2 * (x - x_min) / (x_max - x_min) - 1) 
    return vals


def sort_table_by_id(table_to_sort,reference_table):
    """Sorts `table_to_sort` based on the order of 'id' values in `reference_table`.

    Used by archival ``_cmdline`` scripts to put a table in the fiber order of the pointing table;
    rows whose ``id`` is not in the reference are dropped.

    Parameters
    ----------
    table_to_sort : astropy.table.Table
        The table you want to reorder.

    reference_table : astropy.table.Table
        The reference table containing 'id' values in the desired order.

    Returns
    -------
    sorted_table : astropy.table.Table
        A new table with the content of `table_to_sort` sorted to match the order in `reference_table`.

    Notes
    -----
    May modify ``table_to_sort`` in place.
    """
    # Build a dictionary of {id: index} from the reference table
    order_dict = {id_val: i for i, id_val in enumerate(reference_table['id'])}

    # Add a temporary column that maps each row to its position in the reference
    table_to_sort['__order__'] = [order_dict.get(id_val, -1) for id_val in table_to_sort['id']]

    # Filter out rows whose id is not in the reference table
    filtered_table = table_to_sort[table_to_sort['__order__'] >= 0]

    # Sort by the temporary order column
    sorted_table = filtered_table.copy()
    sorted_table.sort('__order__')

    # Remove the temporary column
    sorted_table.remove_column('__order__')

    return sorted_table


def find_closest_indices(array, target_value):
    """Returns the indices of the elements in 'array' that are closest to 'target_value'.

    Used by ``dap.py`` to find the wavelength pixel closest to each catalogue line (to read the LSF
    there).

    Parameters
    ----------
    array : array-like
        Values to search (e.g. the wavelength grid in Å).
    target_value : float
        Value to match.

    Returns
    -------
    indices : numpy.ndarray of int
        Indices of all elements at the minimum distance.
    """
    array = np.asarray(array)
    diff = np.abs(array - target_value)
    min_diff = np.min(diff)
    indices = np.where(diff == min_diff)[0]
    return indices

def find_closest_indices_different(array, target_value):
    """Returns indices of elements in 'array' that are closest to 'target_value' but not equal to
    'target_value'.

    Used by ``dap.py`` to find the nearest other catalogue line of each line; lines closer than 4 ×
    ``sigma_gas`` are flagged as blended.

    Parameters
    ----------
    array : array-like
        Values to search (e.g. catalogue wavelengths in Å).
    target_value : float
        Value to match; elements equal to it are ignored.

    Returns
    -------
    numpy.ndarray of int
        Indices of the closest elements different from ``target_value``; empty when there are
        none.
    """
    array = np.asarray(array)

    # Mask to ignore elements equal to the target value
    mask = array != target_value
    if not np.any(mask):
        return np.array([], dtype=int)  # No valid alternatives

    # Filtered array and corresponding indices
    filtered_array = array[mask]
    original_indices = np.where(mask)[0]

    # Compute distances to the target
    diff = np.abs(filtered_array - target_value)
    min_diff = np.min(diff)

    # Get indices within the filtered array
    closest_mask = diff == min_diff
    return original_indices[closest_mask]


def DAP_extract_coeffs(tab_C_ord): 
    """This routine extract the original coeffs table from a DAP table. To be used for plotting the
    PDFs of the stellar population parameters.

    Inverse of the COEFFS pivot made by ``read_DAP_file``: rebuilds the long per-template table for
    plotting the stellar-population PDFs (``PDF_plot``). Not called within lvmdap.

    Parameters
    ----------
    tab_C_ord : astropy.table.Table
        Wide per-fiber table with ``<quantity>_rsp_<n>`` columns per template (from
        ``read_DAP_file``).

    Returns
    -------
    tab_COEFFS : astropy.table.Table
        Long table with one row per fiber and template, using the original COEFFS column names
        (TEFF, LOGG, META, ALPHAM, COEFF, ...), sorted by template.
    """
    # Extract unique RSP IDs from column names
    rsp_ids = [col.split('_')[-1] for col in tab_C_ord.colnames if col.startswith('Teff_rsp_')]
    rsp_ids = list(set(rsp_ids))  # Get unique RSP IDs

    # Initialize an empty list to store individual tables
    tables = []

    for I,rsp_id in enumerate(rsp_ids):
        # Extract columns for the current RSP ID
        cols_to_extract = ['id'] + [col for col in tab_C_ord.colnames if col.endswith(f'_{rsp_id}')]
        tab_tmp = tab_C_ord[cols_to_extract]

        # Rename columns to remove the RSP ID suffix
        for col in tab_tmp.colnames:
            if col != 'id':
                tab_tmp.rename_column(col, col.replace(f'_{rsp_id}', ''))

        # Add the RSP ID as a column
        tab_tmp['id_rsp'] = rsp_id
        #tab_tmp['id_fib'] = I
        # Append the table to the list
        tables.append(tab_tmp)

        # Combine all tables into a single table
    tab_COEFFS = vstack_table(tables)    
    tab_COEFFS['id_fib'] = [int(rsp.split(".")[1]) for rsp in tab_COEFFS['id']]
    tab_COEFFS['id_rsp'] = tab_COEFFS['id_rsp'].astype(int)
    tab_COEFFS.rename_column('id_rsp', 'rsp')
    tab_COEFFS.rename_column('Teff_rsp', 'TEFF')
    tab_COEFFS.rename_column('Log_g_rsp', 'LOGG')
    tab_COEFFS.rename_column('Fe_rsp', 'META')
    tab_COEFFS.rename_column('alpha_rsp', 'ALPHAM')
    tab_COEFFS.rename_column('W_rsp', 'COEFF')
    tab_COEFFS.rename_column('min_W_rsp', 'Min.Coeff')
    tab_COEFFS.rename_column('log_ML_rsp', 'log(M/L)')
    tab_COEFFS.rename_column('Av_rsp', 'AV')
    tab_COEFFS.rename_column('n_W_rsp', 'N.Coeff')
    tab_COEFFS.rename_column('e_W_rsp', 'Err.Coeff')

    tab_COEFFS.sort('rsp', reverse=False)
    #tab_COEFFS.sort('id_fib', reverse=False)
    return tab_COEFFS





def get_den_levels(den_map=None,conts=[0.99,0.65,0.40,0.0]):    
    """Find contour thresholds for a normalized density map.

    Used by the PDF plotting helpers. The density map is normalized to its maximum, and for each
    value c of ``conts`` the fraction of the total density in pixels above c is returned
    (interpolated on a 0.01 grid of c); these values are used as contour levels.

    Parameters
    ----------
    den_map : numpy.ndarray, shape (ny, nx)
        Two-dimensional density (PDF) map. Defaults to ``None``.
    conts : list of float
        Normalized density thresholds between 0 and 1. Defaults to ``[0.99, 0.65, 0.4, 0.0]``.

    Returns
    -------
    levels_cont : numpy.ndarray
        Contour level for each entry of ``conts``.
    den_map_p : numpy.ndarray, shape (ny, nx)
        Density map normalized to its maximum.
    """
    vals=[]
    levels=[]
    den_map_p = den_map/np.max(den_map)
    for idx,cuts in enumerate(np.arange(0.00,1.0,0.01)):
        mask_now= den_map_p>cuts
        levels.append(cuts)
        vals.append(den_map_p[mask_now].sum()/den_map_p.sum())
    vals_cont=np.array(conts)
    levels_cont=np.interp(vals_cont,np.array(levels),np.array(vals))
    return levels_cont,den_map_p


def PDF_plot(ax=None,hdu_now=None,xlabel=None,ylabel=None,\
             n_fib=None,tab_coeffs=None,\
             conts=[0.99,0.65,0.40,0.0],color_PDF='tomato',\
             pXhist = False, pYhist = False):
    """Draw PDF contours for the selected stellar fit.

    Legacy plot of the stellar-population PDF of one fiber in a two-parameter plane (e.g.
    age-metallicity): grey image and black contours of the average over all templates, plus coloured
    contours of the average weighted by the fiber's template coefficients. Not called within lvmdap.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Defaults to ``None``.
    hdu_now : astropy.io.fits.ImageHDU
        Cube (n_template, ny, nx) of per-template 2D PDFs, with CRVAL/CDELT for both axes.
        Defaults to ``None``.
    xlabel : str
        X-axis label. Defaults to ``None``.
    ylabel : str
        Y-axis label. Defaults to ``None``.
    n_fib : int
        Fiber (``id_fib``) whose coefficients weight the PDF. Defaults to ``None``.
    tab_coeffs : astropy.table.Table
        Template coefficient table from stellar fitting. Defaults to ``None``.
    conts : list of float
        Unused; the default thresholds of ``get_den_levels`` are used. Defaults to ``[0.99,
        0.65, 0.4, 0.0]``.
    color_PDF : str
        Colour of the fiber's contours and marginal histograms. Defaults to ``'tomato'``.
    pXhist : bool
        If True, add the marginal distribution along x above the panel. Defaults to ``False``.
    pYhist : bool
        If True, add the marginal distribution along y to the right. Defaults to ``False``.

    Returns
    -------
    den_map_few : numpy.ndarray, shape (ny, nx)
        Coefficient-weighted PDF of the fiber.
    """
    (nz,ny,nx)=hdu_now.data.shape
    xLims=(hdu_now.header['CRVAL1']-0.5*hdu_now.header['CDELT1'],\
           hdu_now.header['CRVAL1']-0.5*hdu_now.header['CDELT1']+nx*hdu_now.header['CDELT1'])
    yLims=(hdu_now.header['CRVAL2']-0.5*hdu_now.header['CDELT2'],\
           hdu_now.header['CRVAL2']-0.5*hdu_now.header['CDELT2']+ny*hdu_now.header['CDELT2'])
    extent=(xLims[0], xLims[1], yLims[0], yLims[1])
    mask_fib = (tab_coeffs['id_fib']==n_fib)
    tab_now=tab_coeffs[mask_fib]
    den_map=np.average(hdu_now.data,axis=0)
    den_map_few=np.average(hdu_now.data,weights=tab_now['COEFF'],axis=0)

    ax.imshow(den_map,extent=extent,cmap='Greys',origin='lower', aspect='auto')
    levels_cont,den_map_p=get_den_levels(den_map=den_map) 
    p_cont=ax.contour(den_map_p,levels_cont,colors='k',origin='lower', extent=extent)

    levels_cont,den_map_p=get_den_levels(den_map=den_map_few) 
    p_cont_few=ax.contour(den_map_p,levels_cont, colors=color_PDF,origin='lower', extent=extent)
    p_cont_few=ax.contourf(den_map_p,levels_cont, colors=color_PDF,origin='lower', extent=extent,alpha=0.3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    xhist = den_map_few.sum(axis=0)
    yhist = den_map_few.sum(axis=1)
    divider = make_axes_locatable(ax)
    if (pXhist):
        axLSX = divider.append_axes("top", 0.35, pad=0.0, sharex=ax)
        axLSX.plot(np.linspace(xLims[0], xLims[1], len(xhist)), xhist, color=color_PDF)
        axLSX.axis('off')  # Remove the labels and the borders of the axis           
        axLSX.set_xlim(ax.get_xlim())
        axLSX.tick_params(labelbottom=False)
        axLSX.set_ylim(0.001*np.max(xhist),1.01*np.max(xhist))
    if (pYhist):
        axLSY = divider.append_axes("right", 0.35, pad=0.0, sharey=ax)
        axLSY.plot(yhist,np.linspace(yLims[0],yLims[1],len(yhist)),color=color_PDF)
        axLSY.set_ylim(ax.get_ylim())  
        axLSY.axis('off') 
        axLSY.set_xlim(0.001*np.max(yhist),1.01*np.max(yhist))


    return den_map_few


def PDF_get(ax=None,hdu_now=None,xlabel=None,ylabel=None,\
             n_fib=None,tab_coeffs=None,\
             conts=[0.99,0.65,0.40,0.0],color_PDF='tomato'):
    """Return the coefficient-weighted density for a fiber.

    Same computation as ``PDF_plot`` without drawing. Not called within lvmdap.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Unused. Defaults to ``None``.
    hdu_now : astropy.io.fits.ImageHDU
        Cube (n_template, ny, nx) of per-template 2D PDFs. Defaults to ``None``.
    xlabel : str or None
        Unused. Defaults to ``None``.
    ylabel : str or None
        Unused. Defaults to ``None``.
    n_fib : int
        Fiber (``id_fib``) whose coefficients weight the PDF. Defaults to ``None``.
    tab_coeffs : astropy.table.Table
        Template coefficient table from stellar fitting. Defaults to ``None``.
    conts : list of float
        Unused. Defaults to ``[0.99, 0.65, 0.4, 0.0]``.
    color_PDF : str
        Unused. Defaults to ``'tomato'``.

    Returns
    -------
    den_map_few : numpy.ndarray, shape (ny, nx)
        Coefficient-weighted PDF of the fiber.
    """
    (nz,ny,nx)=hdu_now.data.shape
    xLims=(hdu_now.header['CRVAL1'],hdu_now.header['CRVAL1']+nx*hdu_now.header['CDELT1'])
    yLims=(hdu_now.header['CRVAL2'],hdu_now.header['CRVAL2']+ny*hdu_now.header['CDELT2'])
    extent=(xLims[0], xLims[1], yLims[0], yLims[1])
    mask_fib = (tab_coeffs['id_fib']==n_fib)
    tab_now=tab_coeffs[mask_fib]
    den_map=np.average(hdu_now.data,axis=0)
    den_map_few=np.average(hdu_now.data,weights=tab_now['COEFF'],axis=0)
    return den_map_few



def PDF_plot_cl(ax=None,hdu_now=None,xlabel=None,ylabel=None,\
             n_fibs=None,\
             conts=[0.99,0.65,0.40,0.0],cmap='Spectral',c_cut=0.8):
    """Draw probability contours for a set of fibers.

    Legacy plot of the PDF contours of several fibers over the template-averaged PDF, each fiber in
    a colour of ``cmap``. Not called within lvmdap.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Defaults to ``None``.
    hdu_now : astropy.io.fits.ImageHDU
        Cube (n_template, ny, nx) of per-template 2D PDFs. Defaults to ``None``.
    xlabel : str
        X-axis label. Defaults to ``None``.
    ylabel : str
        Y-axis label. Defaults to ``None``.
    n_fibs : sequence of int
        Fibers (``id_fib``) to draw. Defaults to ``None``.
    conts : list of float
        Unused. Defaults to ``[0.99, 0.65, 0.4, 0.0]``.
    cmap : str
        Colour map for the fibers' contours (the background image is grey). Defaults to
        ``'Spectral'``.
    c_cut : float
        Upper end of the colour-map interval used for the fibers. Defaults to ``0.8``.
    """
    (nz,ny,nx)=hdu_now.data.shape
    xLims=(hdu_now.header['CRVAL1'],hdu_now.header['CRVAL1']+nx*hdu_now.header['CDELT1'])
    yLims=(hdu_now.header['CRVAL2'],hdu_now.header['CRVAL2']+ny*hdu_now.header['CDELT2'])
    extent=(xLims[0], xLims[1], yLims[0], yLims[1])
    

    den_map=np.average(hdu_now.data,axis=0)

    
    ax.imshow(den_map,extent=extent,cmap='Greys',origin='lower', aspect='auto')
    levels_cont,den_map_p=get_den_levels(den_map=den_map) 
    p_cont=ax.contour(den_map_p,levels_cont,colors='k',origin='lower', extent=extent)


    cmap_class = mpl.colormaps[cmap]
    colors = cmap_class(np.linspace(0, c_cut, len(n_fibs)))
    for I,n_fib in enumerate(n_fibs):
        den_map_few=hdu_now.data[n_fib,:,:]
        levels_cont,den_map_p=get_den_levels(den_map=den_map_few) 
        p_cont_few=ax.contour(den_map_p,levels_cont, colors=colors[I],origin='lower', extent=extent, label=f'\#{n_fib}')
        color_now = mpl.colors.to_hex(colors[I], keep_alpha=True)
#        print(I,colors[I])
        p_cont_few=ax.contourf(den_map_p,levels_cont, colors=color_now,origin='lower', extent=extent, alpha=0.3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def get_X_sq_out_mod(wave,data,wmin,wmax):
    """Compute three nominal fit statistics over a wavelength interval.

    Legacy fit-quality numbers of ``dap_v120.py`` for an average MODEL spectrum in a wavelength
    interval: sum(r²/abs(observed))/(N − 4) for r = observed (plane 0), observed − plane 8, and
    observed − (NP gas + stellar). Not used by the current DAP.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    data : numpy.ndarray, shape (n_plane, n_wave)
        MODEL planes of one spectrum.
    wmin : float
        Lower wavelength limit in Å.
    wmax : float
        Upper wavelength limit in Å.

    Returns
    -------
    numpy.ndarray, shape (3,)
        The three statistics in the order above.
    """
    wave_mask = (wave>wmin) & (wave<wmax)
    n_p = len(data[4,:][wave_mask])
    chi_sq_org = np.sum(((data[0,:])[wave_mask])**2/np.abs((data[0,:])[wave_mask]))/(n_p-3-1)
    chi_sq = np.sum(((data[0,:]-data[8,:])[wave_mask])**2/np.abs((data[0,:])[wave_mask]))/(n_p-3-1)
    chi_sq_np = np.sum(((data[0,:]-(data[6,:]+data[1,:]))[wave_mask])**2/np.abs((data[0,:])[wave_mask]))/(n_p-3-1)

    return np.array((chi_sq_org, chi_sq, chi_sq_np))


def median_fit_spectrum(wave, spec, dw, method="legendre", degree=11, spline_k=3, spline_s=0.0, min_points_bin=1, return_nodes=False):
    """Median-bin a spectrum in wavelength intervals of width `dw`, then fit: - method='legendre' ->
    Legendre polynomial - method='spline' -> spline (UnivariateSpline)

    Used by the residual-continuum correction (``_residual_continuum``,
    ``fit_masked_residual_continuum``), the spectral decompositions and the noise estimates of this
    module. Non-finite pixels are ignored, so masked pixels can be passed as NaN.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    spec : numpy.ndarray, shape (n_wave,)
        Spectrum to fit; NaN pixels are excluded from the bins.
    dw : float
        Wavelength interval or sampling step in Å.
    method : str
        ``'legendre'`` (polynomial on the bin medians) or ``'spline'`` (``UnivariateSpline``).
        Defaults to ``'legendre'``.
    degree : int
        Legendre degree, reduced to (number of nodes − 1) when needed. Defaults to ``11``.
    spline_k : int
        Spline order, reduced to (number of nodes − 1) and at least 1. Defaults to ``3``.
    spline_s : float
        Spline smoothing factor; 0 interpolates the nodes. Defaults to ``0.0``.
    min_points_bin : int
        Minimum number of finite pixels for a bin to give a node. Defaults to ``1``.
    return_nodes : bool
        If True, also return the node positions and values. Defaults to ``False``.

    Returns
    -------
    out : numpy.ndarray, shape (n_wave,)
        Fitted trend on the full grid; all NaN when fewer than two finite pixels or nodes exist.
        With ``return_nodes`` a tuple ``(out, x_nodes, y_nodes)``.

    Raises
    ------
    ValueError
        Reported for ```wave` and `spec` must be 1D arrays with the same length.``, ```dw`
        must be > 0.``, ```method` must be 'legendre' or 'spline'.``.
    """
    wave = np.asarray(wave, dtype=float)
    spec = np.asarray(spec, dtype=float)

    if wave.ndim != 1 or spec.ndim != 1 or wave.size != spec.size:
        raise ValueError("`wave` and `spec` must be 1D arrays with the same length.")
    if dw <= 0:
        raise ValueError("`dw` must be > 0.")

    finite = np.isfinite(wave) & np.isfinite(spec)
    if finite.sum() < 2:
        out = np.full_like(wave, np.nan, dtype=float)
        return (out, np.array([]), np.array([])) if return_nodes else out

    w = wave[finite]
    s = spec[finite]

    # Sort by wavelength
    idx = np.argsort(w)
    w = w[idx]
    s = s[idx]

    # Build bins and compute median points
    bins = np.arange(w.min(), w.max() + dw, dw)
    if bins.size < 2:
        bins = np.array([w.min(), w.max() + 1e-6])

    x_nodes, y_nodes = [], []
    for i in range(len(bins) - 1):
        m = (w >= bins[i]) & (w < bins[i + 1])
        if np.count_nonzero(m) >= min_points_bin:
            x_nodes.append(np.nanmedian(w[m]))
            y_nodes.append(np.nanmedian(s[m]))

    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)

    if x_nodes.size < 2:
        out = np.full_like(wave, np.nan, dtype=float)
        return (out, x_nodes, y_nodes) if return_nodes else out

    # Fit on median nodes and evaluate on original wave
    if method.lower() == "legendre":
        deg = int(min(degree, x_nodes.size - 1))
        x0, x1 = x_nodes.min(), x_nodes.max()
        x_nodes_n = 2.0 * (x_nodes - x0) / (x1 - x0) - 1.0
        wave_n = 2.0 * (wave - x0) / (x1 - x0) - 1.0
        poly = Legendre.fit(x_nodes_n, y_nodes, deg).convert()
        trend = poly(wave_n)

    elif method.lower() == "spline":
        k = int(min(spline_k, x_nodes.size - 1))
        if k < 1:
            k = 1
        spl = UnivariateSpline(x_nodes, y_nodes, k=k, s=spline_s)
        trend = spl(wave)

    else:
        raise ValueError("`method` must be 'legendre' or 'spline'.")

    return (trend, x_nodes, y_nodes) if return_nodes else trend


def stddev_fit_spectrum(wave, spec, dw, method="legendre", degree=11, spline_k=3, spline_s=0.0, min_points_bin=1, return_nodes=False):
    """Fit the per-bin standard deviation of a spectrum.

    Copy of ``median_fit_spectrum`` that takes the standard deviation instead of the median in each
    bin, also for the node wavelength (so the node positions are not bin centres). Not called within
    lvmdap.

    Parameters
    ----------
    wave : array-like
        Wavelength samples in Å, shape (n_wave,). Use the same wavelength frame as the
        associated spectrum.
    spec : numpy.ndarray, shape (n_wave,)
        Spectrum; NaN pixels are excluded.
    dw : float
        Wavelength interval or sampling step in Å.
    method : str
        ``'legendre'`` or ``'spline'``. Defaults to ``'legendre'``.
    degree : int
        Legendre degree. Defaults to ``11``.
    spline_k : int
        Spline order. Defaults to ``3``.
    spline_s : float
        Spline smoothing factor. Defaults to ``0.0``.
    min_points_bin : int
        Minimum number of finite pixels per bin. Defaults to ``1``.
    return_nodes : bool
        If True, also return the nodes. Defaults to ``False``.

    Returns
    -------
    out : numpy.ndarray, shape (n_wave,)
        Fitted curve, or ``(out, x_nodes, y_nodes)`` with ``return_nodes``.

    Raises
    ------
    ValueError
        Reported for ```wave` and `spec` must be 1D arrays with the same length.``, ```dw`
        must be > 0.``, ```method` must be 'legendre' or 'spline'.``.
    """
    wave = np.asarray(wave, dtype=float)
    spec = np.asarray(spec, dtype=float)

    if wave.ndim != 1 or spec.ndim != 1 or wave.size != spec.size:
        raise ValueError("`wave` and `spec` must be 1D arrays with the same length.")
    if dw <= 0:
        raise ValueError("`dw` must be > 0.")

    finite = np.isfinite(wave) & np.isfinite(spec)
    if finite.sum() < 2:
        out = np.full_like(wave, np.nan, dtype=float)
        return (out, np.array([]), np.array([])) if return_nodes else out

    w = wave[finite]
    s = spec[finite]

    # Sort by wavelength
    idx = np.argsort(w)
    w = w[idx]
    s = s[idx]

    # Build bins and compute median points
    bins = np.arange(w.min(), w.max() + dw, dw)
    if bins.size < 2:
        bins = np.array([w.min(), w.max() + 1e-6])

    x_nodes, y_nodes = [], []
    for i in range(len(bins) - 1):
        m = (w >= bins[i]) & (w < bins[i + 1])
        if np.count_nonzero(m) >= min_points_bin:
            x_nodes.append(np.nanstd(w[m]))
            y_nodes.append(np.nanstd(s[m]))

    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)

    if x_nodes.size < 2:
        out = np.full_like(wave, np.nan, dtype=float)
        return (out, x_nodes, y_nodes) if return_nodes else out

    # Fit on median nodes and evaluate on original wave
    if method.lower() == "legendre":
        deg = int(min(degree, x_nodes.size - 1))
        x0, x1 = x_nodes.min(), x_nodes.max()
        x_nodes_n = 2.0 * (x_nodes - x0) / (x1 - x0) - 1.0
        wave_n = 2.0 * (wave - x0) / (x1 - x0) - 1.0
        poly = Legendre.fit(x_nodes_n, y_nodes, deg).convert()
        trend = poly(wave_n)

    elif method.lower() == "spline":
        k = int(min(spline_k, x_nodes.size - 1))
        if k < 1:
            k = 1
        spl = UnivariateSpline(x_nodes, y_nodes, k=k, s=spline_s)
        trend = spl(wave)

    else:
        raise ValueError("`method` must be 'legendre' or 'spline'.")

    return (trend, x_nodes, y_nodes) if return_nodes else trend


def decompose_spectrum(
    wl,
    int_flux_cw,
    n_narrow=3,
    n_medium=5,
    n_broad=11,
    *,
    config=None,
    n_iter=11,
    method="spline",
    degree=11,
    spline_k=3,
    spline_s=0.0,
    min_points_bin=1,
    fit_func=None,
):
    """Split a spectrum into continuum, emission lines and background.

    Used by ``estimate_integrated_redshift`` and ``fit_individual_rss_spectrum`` to obtain a
    gas-only spectrum for the peak search and a line-free spectrum for the stellar fit, without any
    line catalogue.

    Parameters
    ----------
    wl : array
        Wavelength array.
    int_flux_cw : array
        Integrated flux to decompose.
    n_narrow, n_medium, n_broad : int
        Smoothing sizes, in the units ``median_fit_spectrum`` expects.
        ``n_medium`` sets the trend subtracted to isolate the emission
        lines, ``n_broad`` the upper envelope that caps the background,
        and ``n_narrow`` the scale of the iterative background erosion.
        Typical values: 3, 5, 11.
        Defaults are ``n_narrow`` = ``3``, ``n_medium`` = ``5``, ``n_broad`` = ``11``.
    config : dict, optional
        Kept for drop-in compatibility with the original inline code,
        which called ``config.get("smooth_size", n_x)``.  **If this dict
        contains "smooth_size", that single value replaces all three
        scales** and n_narrow/n_medium/n_broad have no effect; a warning
        is issued when that happens.  Leave it as None to use the three
        scales as intended.
        Defaults to ``None``.
    n_iter : int
        Number of erosion iterations for the background.  Defaults to 11,
        as in the original code.  This is unrelated to ``degree``, which
        also happened to be 11 there.
    method, degree, spline_k, spline_s, min_points_bin
        Passed straight through to ``median_fit_spectrum``.  Note
        ``return_nodes`` is not exposed: every call here consumes the
        fitted spectrum arithmetically, so it is always False.
    fit_func : callable, optional
        Override for ``median_fit_spectrum``, mainly for testing.
        Defaults to ``None``.


    Returns
    -------
    dict
        ``trend_cw`` : medium-scale trend, the pseudo-continuum.
        ``trend_cw_broad`` : broad-scale trend, used only as an upper
        bound on the background.
        ``eline_only`` : emission-line component.  Strictly positive:
        where the raw residual was negative it is set to the smallest
        positive residual, not to zero (see Notes).
        ``st_flux_cw`` : ``int_flux_cw - eline_only``, the line-free
        spectrum.
        ``pos_abs_flux_cw`` : ``trend_cw - st_flux_cw``.  This is zero
        wherever the raw residual was already positive, and positive
        only where it was clipped, so it isolates the absorption
        component.
        ``bg_spec`` : the lower-envelope background.
        ``res_bg_spec`` : ``int_flux_cw - bg_spec``.

    Raises
    ------
    ImportError
        Reported for ``median_fit_spectrum could not be imported from lvmdap.dap_tools;
        pass fit_func= explicitly.``.
    ValueError
        Reported for ``f'wl and int_flux_cw must have the same shape, got {wl.shape} and
        {int_flux_cw.shape}.'``.

    Notes
    -----
    The negative values of ``eline_only`` are replaced by the *minimum
    positive* value rather than by zero (the commented-out alternative in
    the original code).  That leaves a small positive pedestal across
    every absorption region, which then propagates into ``st_flux_cw``.
    It is preserved here because it is what the original did, but it is
    worth being deliberate about: if a spectrum has no positive residual
    at all the original would raise on an empty ``nanmin``; this version
    falls back to 0.0 and warns instead.
    """
    fit = fit_func if fit_func is not None else median_fit_spectrum
    if fit is None:
        raise ImportError(
            "median_fit_spectrum could not be imported from lvmdap.dap_tools; "
            "pass fit_func= explicitly."
        )

    wl = np.asarray(wl)
    int_flux_cw = np.asarray(int_flux_cw, dtype=float)
    if wl.shape != int_flux_cw.shape:
        raise ValueError(
            f"wl and int_flux_cw must have the same shape, got "
            f"{wl.shape} and {int_flux_cw.shape}."
        )

    # Reproduce config.get("smooth_size", n_x) exactly: a present key
    # overrides all three scales at once.
    s_narrow, s_medium, s_broad = n_narrow, n_medium, n_broad
    if config is not None and "smooth_size" in config:
        s = config["smooth_size"]
        warnings.warn(
            f"config['smooth_size']={s} overrides n_narrow={n_narrow}, "
            f"n_medium={n_medium} and n_broad={n_broad}: all three stages "
            f"will use {s}. Drop 'smooth_size' from config to use the three "
            f"separate scales.",
            stacklevel=2,
        )
        s_narrow = s_medium = s_broad = s

    def _fit(y, smooth_size):
        """Smooth one component on the requested scale.

        Calls the configured fitting routine using the shared wavelength coordinates.

        Parameters
        ----------
        y : numpy.ndarray, shape (n_wave,)
            Spectrum to smooth.
        smooth_size : float
            Bin width passed to the fitting function.

        Returns
        -------
        numpy.ndarray, shape (n_wave,)
            Smoothed trend.
        """
        return fit(
            wl, y, smooth_size,
            method=method, degree=degree,
            spline_k=spline_k, spline_s=spline_s,
            min_points_bin=min_points_bin, return_nodes=False,
        )

    # --- trends -----------------------------------------------------------
    trend_cw = _fit(int_flux_cw, s_medium)
    trend_cw_broad = _fit(int_flux_cw, s_broad)

    # --- emission lines ---------------------------------------------------
    eline_only = int_flux_cw - trend_cw
    neg = eline_only < 0
    if neg.any():
        pos = eline_only[eline_only > 0]
        if pos.size:
            eline_only[neg] = np.nanmin(pos)
        else:
            warnings.warn(
                "No positive residual in int_flux_cw - trend_cw; clipping "
                "eline_only at 0 instead of the minimum positive value.",
                stacklevel=2,
            )
            eline_only[neg] = 0.0

    st_flux_cw = int_flux_cw - eline_only
    pos_abs_flux_cw = trend_cw - st_flux_cw

    # --- background: iterative erosion towards the lower envelope ---------
    bg_spec_0 = np.minimum(trend_cw, int_flux_cw)
    bg_spec = bg_spec_0                      # guards n_iter == 0
    for _ in range(int(n_iter)):
        bg_spec = _fit(bg_spec_0, s_narrow)
        bg_spec_0 = np.minimum(bg_spec, int_flux_cw)

    bg_spec = np.minimum(bg_spec, trend_cw_broad)
    bg_spec = np.minimum(bg_spec, int_flux_cw)
    bg_spec = _fit(bg_spec, s_narrow)
    res_bg_spec = int_flux_cw - bg_spec

    return {
        "trend_cw": trend_cw,
        "trend_cw_broad": trend_cw_broad,
        "eline_only": eline_only,
        "st_flux_cw": st_flux_cw,
        "pos_abs_flux_cw": pos_abs_flux_cw,
        "bg_spec": bg_spec,
        "res_bg_spec": res_bg_spec,
    }



def decompose_spectrum_masked_iterative(
    wl,
    int_flux_cw,
    n_narrow=3,
    n_medium=5,
    n_broad=11,
    *,
    tab_el=None,
    redshift=0.0,
    mask_nsigma=3.0,
    lsf=None,
    bad_pixel_mask=None,
    config=None,
    n_iter=11,
    method="spline",
    degree=11,
    spline_k=3,
    spline_s=0.0,
    min_points_bin=1,
    fit_func=None,
    continuum_mask=None,
):
    """Decompose a spectrum with LSF-masked trend fits and iterative line removal.

    Used by ``fit_individual_rss_spectrum_or_adopt_result`` (the main per-spectrum fit) and the
    gas-velocity pre-pass: unlike ``decompose_spectrum`` it masks ±``mask_nsigma`` LSF sigma around
    every catalogue line at the given redshift and the bad pixels before fitting the trends.

    Parameters
    ----------
    wl, int_flux_cw : 1D array
        Wavelengths (Angstrom) and integrated spectral flux density.
    n_narrow, n_medium, n_broad : float
        The three median-fit bin widths, as in ``decompose_spectrum``.
        Defaults are ``n_narrow`` = ``3``, ``n_medium`` = ``5``, ``n_broad`` = ``11``.
    tab_el : Astropy Table, optional
        Emission-line catalogue with rest-frame ``wl``. Every supplied line
        is masked whether detected or not. ``tab_el['lsf']`` is used only
        for backward compatibility when no individual ``lsf`` is supplied.
        Defaults to ``None``.
    redshift : float, optional
        Shift reference line wavelengths into the observed frame using
        ``lambda_obs = lambda_rest * (1 + redshift)``. Default is zero.
    mask_nsigma : float, optional
        Exclude +/- this many measured instrumental Gaussian sigmas from
        the trend/background fits and interpolate the stellar proxy there.
        Default 3.0.
    lsf : 1D array, optional
        Individual fiber's measured Gaussian instrumental LSF sigma in Angstrom,
        on ``wl``. Interpolated at each redshifted catalogue line wavelength.
        Defaults to ``None``.
    bad_pixel_mask : 1D Boolean array, optional
        Invalid pixels excluded from trend fits and interpolation anchors.
    config, n_iter, method, degree, spline_k, spline_s, min_points_bin, fit_func
        As in ``decompose_spectrum``. Each erosion iteration now also updates
        the pseudo-continuum and therefore ``eline_only``.
        Defaults to ``None``.

    continuum_mask : array-like of bool or None
        Exclusions for continuum fitting, aligned with the observed wavelength grid.
        Defaults to ``None``.

    Returns
    -------
    dict
        The original seven fields (``trend_cw``, ``trend_cw_broad``,
        ``eline_only``, ``st_flux_cw``, ``pos_abs_flux_cw``, ``bg_spec``,
        ``res_bg_spec``), plus ``line_mask`` (Boolean array),
        ``stellar_interpolated`` (continuum proxy with line windows
        interpolated), and ``eline_residual`` (signed observed minus that
        proxy). Their sum equals the original spectrum on valid pixels.
        Original inputs and the legacy decomposition outputs are unchanged.

    Raises
    ------
    ImportError
        Reported for ``median_fit_spectrum is unavailable; pass fit_func=``.
    ValueError
        Reported for ``wl and int_flux_cw must be 1D arrays of equal length``, ``wl must
        contain finite wavelengths``, ``redshift must be finite and greater than -1``,
        ``mask_nsigma must be finite and nonnegative``, ``bad_pixel_mask must have the same
        shape as wl``, ``continuum_mask must match the wavelength grid``, ``tab_el must
        contain the 'wl' column``, ``tab_el['wl'] must contain finite wavelengths``, ``lsf
        and wl must have the same shape``, ``tab_el must contain 'lsf' when lsf is
        omitted``, ``tab_el['lsf'] must match tab_el['wl']``.
    InsufficientEmissionLineDataError
        Reported for ``Fewer than two valid continuum samples outside emission-line
        masks``.

    Notes
    -----
    Excluded pixels are set to NaN only for ``median_fit_spectrum``;
    trends are evaluated across the full wavelength grid. The cleaned
    stellar proxy is interpolated across the same windows after the
    iterative decomposition and before emission-line peak detection.

    First fit masked medium- and broad-scale trends. For every iteration:
    (1) subtract the current positive emission estimate to obtain a line-free
    proxy; (2) erode its lower envelope and fit it ignoring line windows;
    (3) refit a masked medium-scale trend on the line-free proxy; and
    (4) recompute the emission-only component relative to the new trend.
    This avoids treating the *lower background envelope* as the stellar
    continuum, which would misclassify continuum as line emission.

    The original negative-residual replacement by the minimum positive
    residual is preserved, including its zero/warning fallback.
    """
    fit = fit_func if fit_func is not None else median_fit_spectrum
    if fit is None:
        raise ImportError('median_fit_spectrum is unavailable; pass fit_func=')

    wave = np.asarray(wl, dtype=float)
    flux = np.asarray(int_flux_cw, dtype=float)
    if wave.ndim != 1 or flux.ndim != 1 or wave.shape != flux.shape:
        raise ValueError('wl and int_flux_cw must be 1D arrays of equal length')
    if not np.all(np.isfinite(wave)):
        raise ValueError('wl must contain finite wavelengths')
    if not np.isfinite(redshift) or redshift <= -1:
        raise ValueError('redshift must be finite and greater than -1')
    if not np.isfinite(mask_nsigma) or mask_nsigma < 0:
        raise ValueError('mask_nsigma must be finite and nonnegative')

    s_narrow, s_medium, s_broad = n_narrow, n_medium, n_broad
    if config is not None and 'smooth_size' in config:
        s = config['smooth_size']
        warnings.warn(
            f"config['smooth_size']={s} overrides n_narrow={n_narrow}, "
            f"n_medium={n_medium} and n_broad={n_broad}: all three stages "
            f"will use {s}. Drop 'smooth_size' from config to use the three "
            'separate scales.',
            stacklevel=2,
        )
        s_narrow = s_medium = s_broad = s

    if bad_pixel_mask is None:
        bad = np.zeros(wave.shape, dtype=bool)
    else:
        bad = np.asarray(bad_pixel_mask, dtype=bool)
        if bad.shape != wave.shape:
            raise ValueError('bad_pixel_mask must have the same shape as wl')

    # Use the individual, wavelength-dependent LSF when available; the
    # existing catalogue LSF remains the fallback for older callers.
    line_mask = np.zeros(wave.shape, dtype=bool)
    if continuum_mask is not None:
        line_mask = np.asarray(continuum_mask, dtype=bool).copy()
        if line_mask.shape != wave.shape:
            raise ValueError("continuum_mask must match the wavelength grid")
    if tab_el is not None:
        names = (tab_el.colnames if hasattr(tab_el, 'colnames') else
                 tab_el.dtype.names if getattr(tab_el, 'dtype', None) is not None
                 and tab_el.dtype.names else tab_el.keys())
        if 'wl' not in names:
            raise ValueError("tab_el must contain the 'wl' column")
        rest = np.asarray(tab_el['wl'], dtype=float)
        if rest.ndim != 1 or not np.all(np.isfinite(rest)):
            raise ValueError("tab_el['wl'] must contain finite wavelengths")
        centers = rest * (1.0 + redshift)
        if lsf is not None:
            measured_lsf = np.asarray(lsf, dtype=float)
            if measured_lsf.shape != wave.shape:
                raise ValueError('lsf and wl must have the same shape')
            sigma_inst = np.interp(centers, wave, measured_lsf,
                                   left=np.nan, right=np.nan)
        else:
            if 'lsf' not in names:
                raise ValueError("tab_el must contain 'lsf' when lsf is omitted")
            sigma_inst = np.asarray(tab_el['lsf'], dtype=float)
            if sigma_inst.shape != rest.shape:
                raise ValueError("tab_el['lsf'] must match tab_el['wl']")
        for center, sigma in zip(centers, sigma_inst):
            if np.isfinite(sigma) and sigma > 0:
                line_mask |= np.abs(wave - center) <= mask_nsigma * sigma

    def _fit(y, bin_width):
        # Fit to the continuum pixels, but interpolate over *all* wavelengths.
        """Smooth the available continuum samples on the given bin width.

        This is the fit evaluator used at each iteration of masked decomposition.

        Parameters
        ----------
        y : numpy.ndarray, shape (n_wave,)
            Spectrum to smooth; line-window and bad pixels are set to NaN before the fit.
        bin_width : float
            Bin width passed to the fitting function.

        Returns
        -------
        out : numpy.ndarray, shape (n_wave,)
            Trend evaluated on all wavelengths.

        Raises
        ------
        ValueError
            Reported for ``Masked median_fit_spectrum returned an invalid trend. Check whether
            tab_el leaves sufficient unmasked continuum pixels for the requested smoothing
            method.``.
        """
        fit_y = np.where(line_mask | bad, np.nan, y)
        out = np.asarray(fit(
            wave, fit_y, bin_width,
            method=method, degree=degree,
            spline_k=spline_k, spline_s=spline_s,
            min_points_bin=min_points_bin, return_nodes=False,
        ), dtype=float)
        if out.shape != wave.shape or not np.all(np.isfinite(out[np.isfinite(flux)])):
            raise ValueError(
                'Masked median_fit_spectrum returned an invalid trend. '
                'Check whether tab_el leaves sufficient unmasked continuum '
                'pixels for the requested smoothing method.'
            )
        return out

    def _emission_from_trend(trend):
        """Extract the positive emission candidate relative to a trend.

        The decomposition uses this residual to update its emission estimate.

        Parameters
        ----------
        trend : numpy.ndarray, shape (n_wave,)
            Current pseudo-continuum.

        Returns
        -------
        line : numpy.ndarray, shape (n_wave,)
            Observed minus trend, with negative values replaced by the smallest positive value (0
            when there is none).
        """
        line = flux - trend
        neg = line < 0
        if np.any(neg):
            pos = line[(line > 0) & np.isfinite(line)]
            if pos.size:
                line[neg] = np.nanmin(pos)
            else:
                warnings.warn(
                    'No positive residual in int_flux_cw - trend_cw; clipping '
                    'eline_only at 0 instead of the minimum positive value.',
                    stacklevel=2,
                )
                line[neg] = 0.0
        return line

    trend_cw = _fit(flux, s_medium)
    eline_only = _emission_from_trend(trend_cw)
    line_free = flux - eline_only

    # Erosion operates on a line-cleaned proxy, not on unmasked emission peaks.
    bg_input = np.minimum(trend_cw, line_free)
    bg_spec = bg_input.copy()
    for _ in range(int(n_iter)):
        bg_spec = _fit(bg_input, s_narrow)
        bg_input = np.minimum(bg_spec, line_free)
        trend_cw = _fit(line_free, s_medium)
        eline_only = _emission_from_trend(trend_cw)
        line_free = flux - eline_only
        # Apply each new emission estimate at the next erosion iteration.
        bg_input = np.minimum(bg_input, line_free)

    st_flux_cw = flux - eline_only
    pos_abs_flux_cw = trend_cw - st_flux_cw
    trend_cw_broad = _fit(st_flux_cw, s_broad)

    # The final masked fit is evaluated everywhere, including the line cores.
    bg_spec = np.minimum(bg_input, trend_cw_broad)
    bg_spec = np.minimum(bg_spec, st_flux_cw)
    bg_spec = _fit(bg_spec, s_narrow)
    res_bg_spec = flux - bg_spec

    # The stellar proxy must not depend on which Gaussian peaks were found.
    # Interpolate only the masked line regions of the decomposed stellar
    # spectrum. Keep the complementary gas spectrum signed and unmodified by
    # the initial positive-line clipping prescription.
    stellar_interpolated = st_flux_cw.copy()
    if np.any(line_mask):
        anchors = ~line_mask & ~bad & np.isfinite(st_flux_cw)
        if np.count_nonzero(anchors) < 2:
            raise InsufficientEmissionLineDataError(
                'Fewer than two valid continuum samples outside emission-line masks')
        stellar_interpolated[line_mask] = np.interp(
            wave[line_mask], wave[anchors], st_flux_cw[anchors])
    eline_residual = flux - stellar_interpolated

    return {
        'trend_cw': trend_cw,
        'trend_cw_broad': trend_cw_broad,
        'eline_only': eline_only,
        'st_flux_cw': st_flux_cw,
        'pos_abs_flux_cw': pos_abs_flux_cw,
        'bg_spec': bg_spec,
        'res_bg_spec': res_bg_spec,
        'line_mask': line_mask,
        'stellar_interpolated': stellar_interpolated,
        'eline_residual': eline_residual,
    }

#
# Redshift match emission lines
#


C_KMS = 299792.458


@dataclass
class RedshiftSolution:
    """Store a matched emission-line redshift solution.

    Returned by ``find_redshift_weights`` and used by ``estimate_gas_redshift`` to choose and report
    the gas redshift.

    Attributes
    ----------
    z : float
        Dimensionless redshift.
    velocity_kms : float
        Velocity c·z in km/s.
    n_matches : int
        Number of observed peaks matched to reference lines.
    score : float
        Matching score (higher is better), optionally weighted by line weights and peak S/N.
    rms_velocity_kms : float
        RMS in km/s of the velocity offsets ``dv_kms`` of the matched lines.
    matches : list of dict
        One dict per matched line with ``name``, ``rest_wave``, ``observed_wave``,
        ``predicted_wave`` (Å), ``dv_kms`` (observed minus predicted velocity) and ``z_line``.
    """
    z: float
    velocity_kms: float
    n_matches: int
    score: float
    rms_velocity_kms: float
    matches: list


def redshift_to_velocity(z, relativistic=True):
    """Convert redshift to radial velocity.

    For small z: v = c*z

    Relativistic Doppler interpretation: beta = ((1+z)^2 - 1) / ((1+z)^2 + 1)

    Note: for cosmological redshifts this velocity should not generally be interpreted as the
    recession velocity.

    Parameters
    ----------
    z : float
        Dimensionless redshift.
    relativistic : bool
        If True, use the relativistic Doppler relation v = c((1+z)² − 1)/((1+z)² + 1); if False,
        v = c·z. Defaults to ``True``.

    Returns
    -------
    float or numpy.ndarray
        Radial velocity in km/s.
    """
    if relativistic:
        x = (1.0 + z) ** 2
        beta = (x - 1.0) / (x + 1.0)
        return beta * C_KMS

    return z * C_KMS


def velocity_residual(obs_wave, predicted_wave):
    """Velocity difference between an observed line and the predicted wavelength at a given redshift.

    Used by ``match_lines`` to decide whether an observed peak matches a predicted line position
    within ``velocity_tolerance``.

    Parameters
    ----------
    obs_wave : float or numpy.ndarray
        Observed wavelength in Å.
    predicted_wave : float or numpy.ndarray
        Rest wavelength × (1 + z) in Å.

    Returns
    -------
    float or numpy.ndarray
        c × (obs/predicted − 1) in km/s.
    """
    return C_KMS * (obs_wave / predicted_wave - 1.0)


def match_lines(
    z,
    rest_waves,
    obs_waves,
    rest_names=None,
    velocity_tolerance=200.0,
):
    """Find the optimal one-to-one matching between reference and observed emission lines for a given
    redshift.

    Missing reference lines and spurious observed lines are allowed.

    Parameters
    ----------
    z : float
        Dimensionless redshift.
    rest_waves : array-like
        Rest-frame line wavelengths in Å, one per line.
    obs_waves : numpy.ndarray
        Observed peak wavelengths in Å.
    rest_names : sequence of str or None
        Names of the reference lines, copied into the matches. Defaults to ``None``.
    velocity_tolerance : float
        Maximum allowed velocity difference in km/s. Defaults to ``200.0``.

    Returns
    -------
    matches : list of dict
        One dict per matched pair with ``name``, ``rest_wave``, ``observed_wave``,
        ``predicted_wave``, ``dv_kms`` and ``z_line``.
    """

    rest_waves = np.asarray(rest_waves, dtype=float)
    obs_waves = np.asarray(obs_waves, dtype=float)

    if rest_names is None:
        rest_names = [f"line_{i}" for i in range(len(rest_waves))]

    predicted = rest_waves * (1.0 + z)

    nobs = len(obs_waves)
    nref = len(rest_waves)

    # -----------------------------------------------------------
    # Cost matrix
    #
    # Columns 0:nref correspond to real reference lines.
    # Additional columns allow every observed line to remain unmatched.
    # -----------------------------------------------------------

    UNMATCHED_COST = 1.0
    INVALID_COST = 1000.0

    cost = np.full((nobs, nref + nobs), INVALID_COST)

    velocity_matrix = np.zeros((nobs, nref))

    for i, obs in enumerate(obs_waves):
        for j, pred in enumerate(predicted):

            dv = velocity_residual(obs, pred)
            velocity_matrix[i, j] = dv

            if abs(dv) <= velocity_tolerance:

                # Keep valid matches much cheaper than leaving
                # a detection unmatched.
                #
                # Number of matches therefore dominates the score,
                # while residual velocity breaks ties.
                cost[i, j] = 0.1 * (
                    abs(dv) / velocity_tolerance
                ) ** 2

        # Dummy column corresponding to this observation being false/spurious
        cost[i, nref + i] = UNMATCHED_COST

    rows, cols = linear_sum_assignment(cost)

    matches = []

    for i, j in zip(rows, cols):

        if j < nref and cost[i, j] < UNMATCHED_COST:

            obs = obs_waves[i]
            rest = rest_waves[j]
            pred = predicted[j]

            dv = velocity_matrix[i, j]

            matches.append(
                {
                    "name": rest_names[j],
                    "rest_wave": rest,
                    "observed_wave": obs,
                    "predicted_wave": pred,
                    "dv_kms": dv,
                    "z_line": obs / rest - 1.0,
                }
            )

    return matches


def refine_redshift(
    z,
    rest_waves,
    obs_waves,
    rest_names=None,
    velocity_tolerance=200.0,
    max_iterations=10,
):
    """Iteratively refine a redshift solution using the median redshift of matched lines.

    Used by the redshift finders of this module after the grid search: the redshift is replaced by
    the median of the individual matched-line redshifts until it changes by less than 1e-10 or
    ``max_iterations`` is reached, and the lines are matched again.

    Parameters
    ----------
    z : float
        Dimensionless redshift.
    rest_waves : array-like
        Rest-frame line wavelengths in Å, one per line.
    obs_waves : numpy.ndarray
        Observed peak wavelengths in Å.
    rest_names : sequence of str or None
        Names of the reference lines. Defaults to ``None``.
    velocity_tolerance : float
        Maximum allowed velocity difference in km/s. Defaults to ``200.0``.
    max_iterations : int
        Maximum number of refinement iterations. Defaults to ``10``.

    Returns
    -------
    current_z : float
        Refined redshift.
    final_matches : list of dict
        Line matches at that redshift (see ``match_lines``).
    """

    current_z = z

    for _ in range(max_iterations):

        matches = match_lines(
            current_z,
            rest_waves,
            obs_waves,
            rest_names,
            velocity_tolerance,
        )

        if len(matches) == 0:
            break

        individual_z = np.array(
            [m["z_line"] for m in matches]
        )

        new_z = np.median(individual_z)

        if abs(new_z - current_z) < 1e-10:
            current_z = new_z
            break

        current_z = new_z

    final_matches = match_lines(
        current_z,
        rest_waves,
        obs_waves,
        rest_names,
        velocity_tolerance,
    )

    return current_z, final_matches


def find_redshift_elines(
    rest_waves,
    obs_waves,
    rest_names=None,
    zmin=-0.01,
    zmax=2.0,
    velocity_tolerance=200.0,
    min_matches=2,
    relativistic_velocity=True,
    merge_velocity=50.0,
):
    """Determine the most likely redshift(s).

    Unweighted predecessor of ``find_redshift_weights``: scans the redshift interval, matches peaks
    to reference lines and ranks the solutions by number of matches and velocity scatter. Not called
    within lvmdap.

    Parameters
    ----------
    rest_waves : array
        Rest-frame wavelengths.

    obs_waves : array
        Detected observed-frame wavelengths.
        The list may be incomplete and may contain false detections.

    rest_names : list, optional
        Names of reference lines.
        Defaults to ``None``.

    zmin, zmax : float
        Allowed redshift interval.
        Defaults are ``zmin`` = ``-0.01``, ``zmax`` = ``2.0``.

    velocity_tolerance : float
        Maximum residual velocity for accepting a line match.
        Defaults to ``200.0``.

    min_matches : int
        Minimum number of matched lines required.
        Defaults to ``2``.

    merge_velocity : float
        Solutions closer than this velocity are considered duplicates.
        Defaults to ``50.0``.

    relativistic_velocity : bool
        If True, report velocities with the relativistic Doppler relation
        (``redshift_to_velocity``). Defaults to ``True``.

    Returns
    -------
    solutions : list of RedshiftSolution
        Sorted best-first.
    """

    rest_waves = np.asarray(rest_waves, dtype=float)
    obs_waves = np.asarray(obs_waves, dtype=float)

    if rest_names is None:
        rest_names = [
            f"{w:.2f}" for w in rest_waves
        ]

    # ============================================================
    # STEP 1
    #
    # Every observed/reference pair defines a possible redshift.
    # ============================================================

    candidates = []

    for obs in obs_waves:
        z_values = obs / rest_waves - 1.0

        valid = (z_values >= zmin) & (z_values <= zmax)

        candidates.extend(z_values[valid])

    candidates = np.asarray(candidates)

    # ============================================================
    # STEP 2
    #
    # Evaluate and refine every hypothesis.
    # ============================================================

    raw_solutions = []

    for z0 in candidates:

        z, matches = refine_redshift(
            z0,
            rest_waves,
            obs_waves,
            rest_names,
            velocity_tolerance,
        )

        nmatch = len(matches)

        if nmatch < min_matches:
            continue

        dvs = np.array([m["dv_kms"] for m in matches])

        rms = np.sqrt(np.mean(dvs**2))

        # -----------------------------------------------
        # Ranking score
        #
        # Matching another line is much more important
        # than slightly improving the residual.
        # -----------------------------------------------

        residual_penalty = np.mean(
            (dvs / velocity_tolerance) ** 2
        )

        score = nmatch - 0.25 * residual_penalty

        velocity = redshift_to_velocity(
            z,
            relativistic=relativistic_velocity,
        )

        raw_solutions.append(
            RedshiftSolution(
                z=z,
                velocity_kms=velocity,
                n_matches=nmatch,
                score=score,
                rms_velocity_kms=rms,
                matches=matches,
            )
        )

    # ============================================================
    # STEP 3
    #
    # Sort and eliminate duplicate solutions.
    # ============================================================

    raw_solutions.sort(
        key=lambda x: (
            -x.n_matches,
            x.rms_velocity_kms,
            -x.score,
        )
    )

    unique = []

    for sol in raw_solutions:

        duplicate = False

        for existing in unique:

            # Approximate redshift separation expressed as velocity
            dz = abs(sol.z - existing.z)

            dv = C_KMS * dz / (1.0 + existing.z)

            if dv < merge_velocity:
                duplicate = True
                break

        if not duplicate:
            unique.append(sol)

    return unique


def print_solution(solution, rank=1):

    """Print redshift diagnostics for a ranked solution.

    Called by ``estimate_integrated_redshift`` with ``verbose`` to print the five best gas-redshift
    solutions.

    Parameters
    ----------
    solution : RedshiftSolution
        Solution to print.
    rank : int
        Rank shown in the heading. Defaults to ``1``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """
    print()
    print("=" * 75)
    print(f"SOLUTION {rank}")
    print("=" * 75)

    print(f"z                  = {solution.z:.8f}")
    print(
        f"velocity           = {solution.velocity_kms:.2f} km/s"
    )
    print(f"matched lines      = {solution.n_matches}")
    print(
        f"velocity RMS       = "
        f"{solution.rms_velocity_kms:.2f} km/s"
    )
    print(f"score              = {solution.score:.3f}")

    print()
    print(
        f"{'Line':12s} "
        f"{'Rest':>10s} "
        f"{'Observed':>12s} "
        f"{'Predicted':>12s} "
        f"{'dv km/s':>10s}"
    )

    print("-" * 75)

    for m in solution.matches:

        print(
            f"{m['name']:12s} "
            f"{m['rest_wave']:10.2f} "
            f"{m['observed_wave']:12.2f} "
            f"{m['predicted_wave']:12.2f} "
            f"{m['dv_kms']:10.2f}"
        )



def find_redshift_weights(
    rest_waves,
    obs_waves,
    rest_names=None,
    line_weights=None,
    line_groups=None,
    zmin=-0.01,
    zmax=2.0,
    velocity_tolerance=200.0,
    min_matches=2,
    relativistic_velocity=True,
    merge_velocity=50.0,
    residual_weight=0.5,
    obs_sn=None,
):
    """Determine the most likely redshift(s) from an incomplete and potentially
    contaminated list of observed emission lines.

    This version includes:

      1. Individual weights for each reference emission line.
      2. Extra bonuses when characteristic line complexes are identified.
      3. A penalty based on the velocity residuals of the matched lines.
      4. Missing reference lines are NOT penalized.
      5. Spurious observed lines are allowed and can remain unmatched.
      6. Each observed/reference line can be matched at most once.
      7. Candidate redshifts are refined from the matched lines.
      8. Duplicate redshift solutions are merged.

    Parameters
    ----------
    rest_waves : array-like
        Reference-line rest wavelengths in Å, shape (n_reference,).

    obs_waves : array-like
        Observed wavelengths of detected peaks in Å, shape (n_peaks,). The
        list may be incomplete and may contain false detections.

    rest_names : list of str, optional
        Names corresponding to rest_waves.
        Defaults to ``None``.

    line_weights : dict, optional
        Dictionary assigning a weight to each emission line.
        Example::

            {"Halpha": 3.0, "[OIII]5007": 3.0}

        Lines absent from the dictionary receive weight=1.0.
        Defaults to ``None``.

    line_groups : list, optional
        List of physically meaningful line groups. Each element is a tuple::

            (group_name, [member1, member2, ...], bonus)

        Example::

            ("OIII_doublet",
             ["[OIII]4959", "[OIII]5007"],
             3.0)

        Defaults to ``None``.

    zmin, zmax : float
        Allowed redshift interval.
        Defaults are ``zmin`` = ``-0.01``, ``zmax`` = ``2.0``.

    velocity_tolerance : float
        Maximum allowed velocity residual, in km/s, for considering an
        observed/reference pair a valid match.
        Defaults to ``200.0``.

    min_matches : int
        Minimum number of matched reference lines required for accepting
        a candidate solution.
        Defaults to ``2``.

    relativistic_velocity : bool
        If True, convert z to velocity using the relativistic Doppler
        formula. Otherwise use v = c*z.
        Defaults to ``True``.

    merge_velocity : float
        Solutions separated by less than this velocity, in km/s, are
        considered duplicates.
        Defaults to ``50.0``.

    residual_weight : float
        Strength of the penalty associated with velocity residuals.
        Defaults to ``0.5``.
    obs_sn : array-like or None
        Optional observed-peak significance, aligned with obs_waves. When
        provided, multiply each matched catalog-line weight by that peak's
        significance before ranking. None preserves the previous ranking.
        Defaults to ``None``.

    Returns
    -------
    solutions : list of RedshiftSolution
        Solutions sorted from best to worst.

    Raises
    ------
    ValueError
        Reported for ``obs_sn must be finite, nonnegative and aligned with obs_waves``,
        ``rest_names and rest_waves must have the same length.``.
    """

    rest_waves = np.asarray(rest_waves, dtype=float)
    obs_waves = np.asarray(obs_waves, dtype=float)
    if obs_sn is not None:
        obs_sn = np.asarray(obs_sn, dtype=float)
        if obs_sn.shape != obs_waves.shape or np.any(~np.isfinite(obs_sn)) or np.any(obs_sn < 0):
            raise ValueError('obs_sn must be finite, nonnegative and aligned with obs_waves')

    # ------------------------------------------------------------
    # Line names
    # ------------------------------------------------------------

    if rest_names is None:
        rest_names = [
            f"{w:.2f}" for w in rest_waves
        ]

    if len(rest_names) != len(rest_waves):
        raise ValueError(
            "rest_names and rest_waves must have the same length."
        )

    # ------------------------------------------------------------
    # Default individual weights
    # ------------------------------------------------------------

    if line_weights is None:
        line_weights = {
            name: 1.0
            for name in rest_names
        }

    # ------------------------------------------------------------
    # Default line groups
    # ------------------------------------------------------------

    if line_groups is None:
        line_groups = []

    # ============================================================
    # STEP 1
    #
    # Generate all possible candidate redshifts.
    #
    # Every observed/reference pair defines:
    #
    #     z = lambda_obs/lambda_rest - 1
    #
    # False lines generate random candidates. The correct redshift
    # should generate several mutually consistent matches.
    # ============================================================

    candidates = []

    for obs in obs_waves:

        z_values = obs / rest_waves - 1.0

        valid = (
            (z_values >= zmin)
            & (z_values <= zmax)
        )

        candidates.extend(z_values[valid])

    candidates = np.asarray(candidates, dtype=float)

    if len(candidates) == 0:
        return []

    # ============================================================
    # STEP 2
    #
    # Evaluate every candidate.
    # ============================================================

    raw_solutions = []

    for z0 in candidates:

        # --------------------------------------------------------
        # Refine z iteratively using all lines that match this
        # candidate.
        # --------------------------------------------------------

        z, matches = refine_redshift(
            z0,
            rest_waves,
            obs_waves,
            rest_names,
            velocity_tolerance,
        )

        # Refinement can move an initially valid seed outside the search.
        if not zmin <= z <= zmax:
            continue

        nmatch = len(matches)

        if nmatch < min_matches:
            continue

        # --------------------------------------------------------
        # Names of uniquely matched reference lines
        # --------------------------------------------------------

        matched_names = {
            m["name"]
            for m in matches
        }

        # ========================================================
        # INDIVIDUAL LINE WEIGHTS
        # ========================================================

        if obs_sn is None:
            matched_weight = sum(line_weights.get(name, 1.0)
                                 for name in matched_names)
        else:
            # Match to the *observed* peak, not the predicted wavelength.
            # This leaves catalog weights and group/velocity terms intact.
            matched_weight = sum(
                line_weights.get(m['name'], 1.0) *
                obs_sn[np.argmin(np.abs(obs_waves - m['observed_wave']))]
                for m in matches
            )

        # ========================================================
        # LINE COMPLEX / DOUBLET / TRIPLET BONUSES
        # ========================================================

        group_bonus = 0.0

        detected_groups = []

        for group_name, members, bonus in line_groups:

            if all(
                member in matched_names
                for member in members
            ):
                group_bonus += bonus

                detected_groups.append(
                    group_name
                )

        # ========================================================
        # VELOCITY RESIDUAL PENALTY
        # ========================================================

        dvs = np.array(
            [
                m["dv_kms"]
                for m in matches
            ],
            dtype=float,
        )

        rms = np.sqrt(
            np.mean(dvs**2)
        )

        residual_penalty = np.mean(
            (
                dvs /
                velocity_tolerance
            ) ** 2
        )

        # ========================================================
        # FINAL SCORE
        #
        # Positive contributions:
        #
        #     individual lines
        #     characteristic groups
        #
        # Negative contribution:
        #
        #     wavelength/velocity mismatch
        #
        # Missing expected lines have NO penalty.
        #
        # False observed lines have NO penalty unless they are
        # incorrectly matched.
        # ========================================================

        score = (
            matched_weight
            + group_bonus
            - residual_weight * residual_penalty
        )

        # --------------------------------------------------------
        # Convert z to velocity
        # --------------------------------------------------------

        velocity = redshift_to_velocity(
            z,
            relativistic=relativistic_velocity,
        )

        solution = RedshiftSolution(
            z=z,
            velocity_kms=velocity,
            n_matches=nmatch,
            score=score,
            rms_velocity_kms=rms,
            matches=matches,
        )

        # Optional extra information
        #
        # Dataclasses without slots allow us to attach these
        # attributes dynamically.
        solution.matched_weight = matched_weight
        solution.group_bonus = group_bonus
        solution.detected_groups = detected_groups
        solution.residual_penalty = residual_penalty

        raw_solutions.append(solution)

    # ============================================================
    # STEP 3
    #
    # Sort solutions.
    #
    # The weighted score is now the primary ranking criterion.
    #
    # For equal scores:
    #     - prefer more matched lines
    #     - prefer smaller velocity RMS
    # ============================================================

    raw_solutions.sort(
        key=lambda x: (
            -x.score,
            -x.n_matches,
            x.rms_velocity_kms,
        )
    )

    # ============================================================
    # STEP 4
    #
    # Remove duplicate solutions corresponding to essentially
    # the same redshift.
    # ============================================================

    unique = []

    for sol in raw_solutions:

        duplicate = False

        for existing in unique:

            # Redshift difference converted approximately to
            # rest-frame velocity difference.
            dv = (
                C_KMS
                * abs(sol.z - existing.z)
                / (1.0 + existing.z)
            )

            if dv < merge_velocity:
                duplicate = True
                break

        if not duplicate:
            unique.append(sol)

    return unique



def running_std_spec(wave, flux, width, mode="wavelength", ddof=1):
    """Calculate the running standard deviation of a spectrum.

    Used by ``process_elines_spec`` and ``find_and_subtract_elines_spec`` to estimate the local
    noise of the gas spectrum for peak significance.

    Parameters
    ----------
    wave : array-like
        Wavelength array.

    flux : array-like
        Flux array.

    width : float or int
        Width of the running window.

        If mode="wavelength":
            width is expressed in the same units as wave
            (e.g. Angstrom).

        If mode="pixels":
            width is the number of spectral pixels.

    mode : {"wavelength", "pixels"}
        Defines how the running window is specified.
        Defaults to ``'wavelength'``.

    ddof : int
        Delta degrees of freedom for np.nanstd.
        ddof=1 gives the sample standard deviation.
        ddof=0 gives the population standard deviation.
        Defaults to ``1``.

    Returns
    -------
    std : ndarray
        Running standard deviation evaluated at each wavelength.

    Raises
    ------
    ValueError
        Reported for ``wave and flux must have the same shape``, ``width must be >= 2
        pixels``, ``mode must be 'wavelength' or 'pixels'``.
    """

    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)

    if wave.shape != flux.shape:
        raise ValueError("wave and flux must have the same shape")

    std = np.full_like(flux, np.nan)

    # ----------------------------------------------------------
    # Fixed wavelength interval
    # ----------------------------------------------------------

    if mode == "wavelength":

        half_width = width / 2.0

        for i, w in enumerate(wave):

            mask = (
                (wave >= w - half_width)
                & (wave <= w + half_width)
                & np.isfinite(flux)
            )

            if np.sum(mask) > ddof:
                std[i] = np.nanstd(
                    flux[mask],
                    ddof=ddof
                )

    # ----------------------------------------------------------
    # Fixed number of pixels
    # ----------------------------------------------------------

    elif mode == "pixels":

        width = int(width)

        if width < 2:
            raise ValueError("width must be >= 2 pixels")

        half = width // 2

        for i in range(len(flux)):

            i0 = max(0, i - half)
            i1 = min(len(flux), i + half + 1)

            values = flux[i0:i1]

            if np.sum(np.isfinite(values)) > ddof:
                std[i] = np.nanstd(
                    values,
                    ddof=ddof
                )

    else:
        raise ValueError(
            "mode must be 'wavelength' or 'pixels'"
        )

    return std







def interp2d_scattered_linear(
    X, Y, val,
    X_new, Y_new,
    method="linear"
):
    """Interpolate scattered values val(X,Y) onto new points (X_new,Y_new).

    Simpler variant of ``interp2d_scattered`` (nearest or linear only). Not called within lvmdap.

    Parameters
    ----------
    X, Y : array-like
        Coordinates of the input points.

    val : array-like
        Values at the input points.

    X_new, Y_new : array-like
        Coordinates where the values are required.

    method : {"linear", "nearest"}
        Linear interpolation inside the convex hull and nearest-neighbour extrapolation,
        or nearest-neighbour interpolation and extrapolation everywhere.
        Defaults to ``'linear'``.

    Returns
    -------
    val_new : ndarray
        Interpolated values, with the same shape as X_new/Y_new.

    Raises
    ------
    ValueError
        Reported for ``X, Y and val must have the same shape``, ``X_new and Y_new must have
        the same shape``, ``method must be 'linear' or 'nearest'``.
    """

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    val = np.asarray(val, dtype=float)

    X_new = np.asarray(X_new, dtype=float)
    Y_new = np.asarray(Y_new, dtype=float)

    if not (X.shape == Y.shape == val.shape):
        raise ValueError("X, Y and val must have the same shape")

    if X_new.shape != Y_new.shape:
        raise ValueError("X_new and Y_new must have the same shape")

    # Remove invalid input data
    good = (
        np.isfinite(X)
        & np.isfinite(Y)
        & np.isfinite(val)
    )

    points = np.column_stack((X[good], Y[good]))
    new_points = np.column_stack(
        (X_new.ravel(), Y_new.ravel())
    )

    # ---------------------------------------------------------
    # Nearest neighbour
    # ---------------------------------------------------------

    nearest = NearestNDInterpolator(
        points,
        val[good]
    )

    if method == "nearest":

        result = nearest(new_points)

    # ---------------------------------------------------------
    # Linear interpolation + nearest extrapolation
    # ---------------------------------------------------------

    elif method == "linear":

        linear = LinearNDInterpolator(
            points,
            val[good],
            fill_value=np.nan
        )

        result = linear(new_points)

        # Outside the convex hull LinearNDInterpolator returns NaN.
        # Replace these values with nearest-neighbour extrapolation.
        outside = ~np.isfinite(result)

        if np.any(outside):
            result[outside] = nearest(
                new_points[outside]
            )

    else:
        raise ValueError(
            "method must be 'linear' or 'nearest'"
        )

    return np.asarray(result).reshape(X_new.shape)



def interp2d_scattered_array(
    X, Y, val,
    X_new, Y_new,
    method="linear"
):
    """Interpolate scalar or vector values defined at scattered (X,Y) points.

    Variant of ``interp2d_scattered`` for vector values at each point. Not called within lvmdap.

    Parameters
    ----------
    X, Y : array-like, shape (N,)
        Coordinates of the input points.

    val : array-like, shape (N,) or (N, M) or (N, ...)
        Value(s) associated with each input point.

    X_new, Y_new : array-like
        Coordinates of the target points.

    method : {"linear", "nearest"}
        Defaults to ``'linear'``.

    Returns
    -------
    result : ndarray
        If val.shape == (N,), result.shape == X_new.shape

        If val.shape == (N, M), result.shape == X_new.shape + (M,)

    Raises
    ------
    ValueError
        Reported for ``X and Y must have the same length``, ``The first dimension of val
        must match len(X) and len(Y)``, ``X_new and Y_new must have the same shape``,
        ``method must be 'linear' or 'nearest'``.
    """

    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    val = np.asarray(val)

    X_new = np.asarray(X_new, dtype=float)
    Y_new = np.asarray(Y_new, dtype=float)

    if len(X) != len(Y):
        raise ValueError("X and Y must have the same length")

    if val.shape[0] != len(X):
        raise ValueError(
            "The first dimension of val must match len(X) and len(Y)"
        )

    if X_new.shape != Y_new.shape:
        raise ValueError(
            "X_new and Y_new must have the same shape"
        )

    # Valid spatial coordinates
    good = np.isfinite(X) & np.isfinite(Y)

    X = X[good]
    Y = Y[good]
    val = val[good]

    points = np.column_stack((X, Y))

    new_points = np.column_stack(
        (X_new.ravel(), Y_new.ravel())
    )

    nearest = NearestNDInterpolator(
        points,
        val
    )

    if method == "nearest":

        result = nearest(new_points)

    elif method == "linear":

        linear = LinearNDInterpolator(
            points,
            val,
            fill_value=np.nan
        )

        result = linear(new_points)

        # For vector-valued val, result may have shape (Nnew, M)
        # so determine which TARGET POINTS failed.
        if result.ndim == 1:
            outside = ~np.isfinite(result)
        else:
            outside = ~np.all(np.isfinite(result), axis=tuple(range(1, result.ndim)))

        if np.any(outside):
            result[outside] = nearest(
                new_points[outside]
            )

    else:
        raise ValueError(
            "method must be 'linear' or 'nearest'"
        )

    output_shape = X_new.shape + val.shape[1:]

    return np.asarray(result).reshape(output_shape)





def interp2d_scattered(
    X, Y, val,
    X_new, Y_new,
    method="linear",
    smoothing=0.0,
):
    """Interpolate/extrapolate scattered 2D data.

    Used by ``interpolate_stellar_field`` (thin-plate spline inside the hull of the stellar-fit
    fibers) and by ``interpolate_rsp_coeffs`` to interpolate stellar quantities on the sky.

    Parameters
    ----------
    X, Y : array-like
        Coordinates of original scattered points.

    val : array-like
        Values associated with the original points.

    X_new, Y_new : array-like
        Coordinates of target points.

    method : {"nearest", "linear", "spline", "rbf"}
        Nearest-neighbour interpolation, linear interpolation inside the convex hull with
        nearest-neighbour extrapolation, or smooth RBF interpolation with extrapolation.
        Defaults to ``'linear'``.

    smoothing : float
        RBF smoothing parameter.
        0 gives exact interpolation.
        Defaults to ``0.0``.

    Returns
    -------
    result : ndarray
        Interpolated/extrapolated values with shape X_new.shape.

    Raises
    ------
    ValueError
        Reported for ``X, Y and val must have the same length``, ``X_new and Y_new must
        have the same shape``, ``method must be 'nearest', 'linear', 'spline', or 'rbf'``.
    """

    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    val = np.asarray(val, dtype=float).ravel()

    X_new = np.asarray(X_new, dtype=float)
    Y_new = np.asarray(Y_new, dtype=float)

    if not (len(X) == len(Y) == len(val)):
        raise ValueError("X, Y and val must have the same length")

    if X_new.shape != Y_new.shape:
        raise ValueError(
            "X_new and Y_new must have the same shape"
        )

    # Remove invalid points
    good = (
        np.isfinite(X)
        & np.isfinite(Y)
        & np.isfinite(val)
    )

    points = np.column_stack(
        (X[good], Y[good])
    )

    values = val[good]

    new_points = np.column_stack(
        (
            X_new.ravel(),
            Y_new.ravel()
        )
    )

    # ---------------------------------------------------------
    # Nearest neighbour
    # ---------------------------------------------------------

    if method == "nearest":

        interp = NearestNDInterpolator(
            points,
            values
        )

        result = interp(new_points)

    # ---------------------------------------------------------
    # Linear + nearest extrapolation
    # ---------------------------------------------------------

    elif method == "linear":

        linear = LinearNDInterpolator(
            points,
            values,
            fill_value=np.nan
        )

        result = linear(new_points)

        outside = ~np.isfinite(result)

        if np.any(outside):

            nearest = NearestNDInterpolator(
                points,
                values
            )

            result[outside] = nearest(
                new_points[outside]
            )

    # ---------------------------------------------------------
    # Smooth spline-like interpolation/extrapolation
    # ---------------------------------------------------------

    elif method in ("spline", "rbf"):

        interp = RBFInterpolator(
            points,
            values,
            kernel="thin_plate_spline",
            smoothing=smoothing,
        )

        result = interp(new_points)

    else:

        raise ValueError(
            "method must be "
            "'nearest', 'linear', 'spline', or 'rbf'"
        )

    return np.asarray(result).reshape(
        X_new.shape
    )



####################################################################################

def interpolate_emission_line_regions(wl, spectrum, lsf, tab_el, redshift,
                                      mask_nsigma=3.0, bad_pixel_mask=None,
                                      continuum_mask=None):
    """Replace expected emission-line windows with local linear interpolation.

    Every line in the rest-frame catalogue is masked, detected or not, within +/- mask_nsigma times
    the *fiber-specific* instrumental Gaussian LSF sigma measured at its redshifted wavelength. Only
    unmasked, valid samples anchor the interpolation; the input spectrum is not modified.

    Parameters
    ----------
    wl : array-like
        Observed wavelength grid in Å, shape (n_wave,), shared by the spectra.
    spectrum : numpy.ndarray, shape (n_wave,)
        Spectrum to clean (e.g. observed flux before the stellar fit).
    lsf : array-like
        Instrumental Gaussian sigma in Å on the observed wavelength grid.
    tab_el : astropy.table.Table
        Emission-line catalogue with rest-frame wavelengths in Å.
    redshift : float
        Dimensionless redshift used to relate rest and observed wavelengths.
    mask_nsigma : float
        Half-width of each masked window in units of the local LSF sigma; must be finite and
        non-negative. Defaults to ``3.0``.
    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    continuum_mask : array-like of bool or None
        Exclusions for continuum fitting, aligned with the observed wavelength grid.
        Defaults to ``None``.

    Returns
    -------
    cleaned : numpy.ndarray, shape (n_wave,)
        Copy of ``spectrum`` with the line windows replaced by linear interpolation between
        valid, unmasked pixels.
    line_mask : numpy.ndarray of bool, shape (n_wave,)
        True inside the masked line windows.

    Raises
    ------
    ValueError
        Reported for ``wl, spectrum and lsf must have identical 1D shapes``, ``wl must be
        finite and strictly increasing``, ``redshift must be finite and greater than -1``,
        ``mask_nsigma must be finite and nonnegative``, ``continuum_mask must match the
        wavelength grid``, ``bad_pixel_mask must have the same shape as wl``.
    InsufficientEmissionLineDataError
        Reported for ``Fewer than two valid continuum samples outside emission-line
        masks``.
    """
    wave = np.asarray(wl, dtype=float)
    spec = np.asarray(spectrum, dtype=float)
    inst_lsf = np.asarray(lsf, dtype=float)
    if wave.ndim != 1 or spec.shape != wave.shape or inst_lsf.shape != wave.shape:
        raise ValueError('wl, spectrum and lsf must have identical 1D shapes')
    if not np.all(np.isfinite(wave)) or not np.all(np.diff(wave) > 0):
        raise ValueError('wl must be finite and strictly increasing')
    if not np.isfinite(redshift) or redshift <= -1:
        raise ValueError('redshift must be finite and greater than -1')
    if not np.isfinite(mask_nsigma) or mask_nsigma < 0:
        raise ValueError('mask_nsigma must be finite and nonnegative')

    line_mask = np.zeros(wave.shape, dtype=bool)
    if continuum_mask is not None:
        line_mask = np.asarray(continuum_mask, dtype=bool).copy()
        if line_mask.shape != wave.shape:
            raise ValueError('continuum_mask must match the wavelength grid')
    rest = tab_el['wl']
    for rest_wl in np.asarray(rest, dtype=float):
        center = rest_wl * (1.0 + redshift)
        if not np.isfinite(center) or center < wave[0] or center > wave[-1]:
            continue
        sigma_inst = np.interp(center, wave, inst_lsf)
        if np.isfinite(sigma_inst) and sigma_inst > 0:
            line_mask |= np.abs(wave - center) <= mask_nsigma * sigma_inst

    cleaned = spec.copy()
    if np.any(line_mask):
        anchors = ~line_mask & np.isfinite(spec)
        if bad_pixel_mask is not None:
            bad = np.asarray(bad_pixel_mask, dtype=bool)
            if bad.shape != wave.shape:
                raise ValueError('bad_pixel_mask must have the same shape as wl')
            anchors &= ~bad
        if np.count_nonzero(anchors) < 2:
            raise InsufficientEmissionLineDataError(
                'Fewer than two valid continuum samples outside emission-line masks')
        cleaned[line_mask] = np.interp(wave[line_mask], wave[anchors], spec[anchors])
    return cleaned, line_mask


def process_elines_spec(
    wl,
    flux,
    eflux,
    eline_spec,
    lsf,
    tab_el,
    z_guess=0.0,
    peak_threshold=1.0,
    n_cut_peaks=2.0,
    smooth_size=5,
    velocity_tolerance=150.0,
    do_plot=0,
    verbose=False,
    bad_pixel_mask=None,
    interpolate_stellar=True,
):
    """Identify, model, and subtract emission lines from one spectrum.

    Only peaks associated with the reference wavelengths in tab_el are considered.

    Parameters
    ----------
    wl : ndarray
        Observed wavelength array in Angstrom.
    flux : ndarray
        Original observed spectrum.
    eflux : ndarray
        Flux error spectrum.
    eline_spec : ndarray
        Emission-line component obtained from spectral decomposition.
    lsf : ndarray
        Instrumental Gaussian sigma in Angstrom.
    tab_el : astropy.table.Table
        Reference emission-line table containing 'wl' and 'id'.
    z_guess : float
        Adopted redshift, used to shift reference wavelengths.
        Defaults to ``0.0``.
    peak_threshold : float
        Detection threshold passed to peak_finder.
        Defaults to ``1.0``.
    n_cut_peaks : float
        Minimum peak amplitude in units of local noise.
        Defaults to ``2.0``.
    smooth_size : int
        Smoothing width for estimating the noise.
        Defaults to ``5``.
    velocity_tolerance : float
        Maximum velocity separation (km/s) between a detected
        peak and the expected wavelength of a reference line.
        Defaults to ``150.0``.
    do_plot : int
        Plotting mode.
        Defaults to ``0``.
    verbose : int
        Verbosity level.
        Defaults to ``False``.

    bad_pixel_mask : array-like of bool or None
        Mask aligned with the associated flux samples, with True for excluded pixels.
        Defaults to ``None``.
    interpolate_stellar : bool
        If True, the returned ``stellar_spectrum`` has the catalogue line windows interpolated
        over (``interpolate_emission_line_regions``); if False it is simply flux minus the
        Gaussian peak model, with an empty line mask (the main DAP fits use False and take the
        stellar spectrum from the decomposition). Defaults to ``True``.

    Returns
    -------
    dict
        Keys include:

        * ``emission_model``: modeled line spectrum, shape (n_wave,), in flux-density units.
        * ``stellar_spectrum``: observed minus emission model, shape (n_wave,), in
          flux-density units. If stellar interpolation is enabled, catalogue line regions
          within three LSF sigmas are filled from neighboring continuum samples.
        * ``stellar_line_mask``: Boolean mask of those regions, shape (n_wave,).
          It is all False when stellar interpolation is disabled.
        * ``w_peaks``: observed wavelengths of detected peaks in Å, shape (n_peaks,).
        * ``f_peaks``: peak amplitudes in flux-density units, shape (n_peaks,).
        * ``mask_good_peaks``: Boolean significance mask, shape (n_peaks,).
        * ``mask_matched_peaks``: Boolean reference-match mask, shape (n_peaks,).
        * ``noise``: estimated local noise, shape (n_wave,), in flux-density units.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    eline_spec = np.asarray(eline_spec, dtype=float)
    lsf = np.asarray(lsf, dtype=float)

    # ---------------------------------------------------------
    # 1. Detect peaks in the emission-line spectrum
    # ---------------------------------------------------------
    #     i_peak,peaks,w_peaks,f_peaks=peak_finder(wave[mask_w], spec[mask_w]/nanmax, 1,\
    #    peak_threshold=peak_threshold, dmin=2, plot=do_plot, verbose=0)
    i_peak, peaks, w_peaks, f_peaks = peak_finder(
        wl,
        eline_spec,
        2,
        peak_threshold=peak_threshold,
        dmin=2,
        plot=do_plot,
        verbose=verbose
    )

    w_peaks = np.asarray(w_peaks, dtype=float)
    f_peaks = np.asarray(f_peaks, dtype=float)

    # ---------------------------------------------------------
    # 2. Estimate local noise
    # ---------------------------------------------------------

    std_spec = running_std_spec(
        wl,
        eline_spec,
        width=smooth_size,
        mode="pixels",
        ddof=1
    )

    noise_input = 0.5 * (2.0 * std_spec + eflux)

    abs_noise = median_fit_spectrum(
        wl,
        noise_input,
        smooth_size,
        method="spline",
        degree=11,
        spline_k=3,
        spline_s=0.0,
        min_points_bin=1,
        return_nodes=False
    )

    abs_noise = np.asarray(abs_noise, dtype=float)

    # ---------------------------------------------------------
    # 3. Select significant positive peaks
    # ---------------------------------------------------------

    mask_good_peaks = np.zeros(len(w_peaks), dtype=bool)

    if len(w_peaks) > 0:

        peak_indices = np.array([
            np.argmin(np.abs(wl - w))
            for w in w_peaks
        ], dtype=int)

        mask_good_peaks = (
            np.isfinite(w_peaks) &
            np.isfinite(f_peaks) &
            (f_peaks > 0) &
            (f_peaks > n_cut_peaks * abs_noise[peak_indices])
        )

    # ---------------------------------------------------------
    # 4. Match detected peaks with tab_el
    # ---------------------------------------------------------

    c_kms = 299792.458

    rest_waves = np.asarray(tab_el['wl'], dtype=float)
    observed_reference = rest_waves * (1.0 + z_guess)

    mask_matched_peaks = np.zeros(len(w_peaks), dtype=bool)

    for j, w_peak in enumerate(w_peaks):

        if not mask_good_peaks[j]:
            continue

        for w_ref in observed_reference:

            delta_v = (
                c_kms * abs(w_peak - w_ref) / w_ref
            )

            if delta_v <= velocity_tolerance:
                mask_matched_peaks[j] = True
                break

    # ---------------------------------------------------------
    # 5. Construct the emission-line model
    # ---------------------------------------------------------

    emission_model = np.zeros_like(flux)

    for w_now, f_now in zip(
        w_peaks[mask_matched_peaks],
        f_peaks[mask_matched_peaks]
    ):

        idx = np.argmin(np.abs(wl - w_now))

        sigma_inst = lsf[idx]

        if not np.isfinite(sigma_inst) or sigma_inst <= 0:
            continue

        # Gaussian integrated flux from peak amplitude
        line_flux = (
            np.sqrt(2.0 * np.pi)
            * f_now
            * sigma_inst
        )

        emission_model += eline(
            wl,
            w_now,
            line_flux,
            sigma_inst,
            0.0,
            dap_fwhm=1.0
        )

    # ---------------------------------------------------------
    # 6. Subtract emission-line model
    # ---------------------------------------------------------

    if interpolate_stellar:
        # Backward compatibility for callers outside the main decomposition.
        stellar_spectrum, stellar_line_mask = interpolate_emission_line_regions(
            wl, flux - emission_model, lsf, tab_el, z_guess,
            mask_nsigma=3.0, bad_pixel_mask=bad_pixel_mask,
        )
    else:
        # The main DAP now gets its stellar spectrum from the decomposition;
        # this Gaussian peak model is used only for initial diagnostics.
        stellar_spectrum = flux - emission_model
        stellar_line_mask = np.zeros(wl.shape, dtype=bool)

    # ---------------------------------------------------------
    # 7. Diagnostics
    # ---------------------------------------------------------

    if verbose:

        print(f'# Detected peaks: {len(w_peaks)}')
        print(f'# Significant peaks: {np.count_nonzero(mask_good_peaks)}')
        print(f'# Matched emission lines: {np.count_nonzero(mask_matched_peaks)}')

    # ---------------------------------------------------------
    # 8. Return results
    # ---------------------------------------------------------

    return {
        'emission_model': emission_model,
        'stellar_spectrum': stellar_spectrum,
        'stellar_line_mask': stellar_line_mask,
        'w_peaks': w_peaks,
        'f_peaks': f_peaks,
        'mask_good_peaks': mask_good_peaks,
        'mask_matched_peaks': mask_matched_peaks,
        'noise': abs_noise
    }



def find_and_subtract_elines_spec(
    wl,
    flux,
    eflux,
    eline_spec,
    lsf,
    tab_el,
    z_min,
    z_max,
    peak_threshold=1.0,
    n_cut_peaks=2.0,
    smooth_size=5,
    velocity_tolerance=15.0,
    min_matches=3,
    line_groups=None,
    subtract_mode="matched",
    do_plot=0,
    verbose=0
):
    """Identify and subtract emission lines from one observed spectrum.

    Earlier version of ``process_elines_spec`` that also searches for the redshift between ``z_min``
    and ``z_max``. Not called within lvmdap.

    Parameters
    ----------
    wl : ndarray
        Wavelength array in Angstrom.
    flux : ndarray
        Original observed spectrum.
    eflux : ndarray
        Flux uncertainty spectrum.
    eline_spec : ndarray
        Emission-line component obtained from spectral decomposition.
    lsf : ndarray
        Instrumental Gaussian sigma in Angstrom.
    tab_el : astropy.table.Table
        Emission-line reference table. Required columns:
        'wl', 'id'.

        Optional columns:
        'weight'   : relative weight for redshift determination.
        'use_for_z': whether to use the line for redshift matching.
        'subtract' : whether the line should be subtracted.

    z_min, z_max : float
        Allowed redshift interval.
    peak_threshold : float
        Threshold passed to peak_finder.
        Defaults to ``1.0``.
    n_cut_peaks : float
        Minimum peak amplitude relative to local noise.
        Defaults to ``2.0``.
    smooth_size : int
        Smoothing width for the noise estimate.
        Defaults to ``5``.
    velocity_tolerance : float
        Redshift matching tolerance in km/s.
        Defaults to ``15.0``.
    min_matches : int
        Minimum number of matched emission lines.
        Defaults to ``3``.
    line_groups : list, optional
        Groups and bonuses passed to find_redshift_weights.
        Defaults to ``None``.
    subtract_mode : str
        'matched': subtract only peaks matching tab_el.
        'all'    : subtract all significant positive peaks.
        Defaults to ``'matched'``.
    do_plot : int
        Plotting mode.
        Defaults to ``0``.
    verbose : int
        Verbosity level.
        Defaults to ``0``.

    Returns
    -------
    dict
        Dictionary containing the stellar spectrum, emission-line
        model, kinematic parameters and peak diagnostics.

    Raises
    ------
    ValueError
        Reported for ``All spectral arrays must have the same shape``, ``subtract_mode must
        be 'matched' or 'all'``.

    Notes
    -----
    May print progress, diagnostics, or the result to the terminal.
    """

    wl = np.asarray(wl, dtype=float)
    flux = np.asarray(flux, dtype=float)
    eflux = np.asarray(eflux, dtype=float)
    eline_spec = np.asarray(eline_spec, dtype=float)
    lsf = np.asarray(lsf, dtype=float)

    if not all(
        arr.shape == wl.shape
        for arr in (flux, eflux, eline_spec, lsf)
    ):
        raise ValueError("All spectral arrays must have the same shape")

    if subtract_mode not in ("matched", "all"):
        raise ValueError("subtract_mode must be 'matched' or 'all'")

    # ---------------------------------------------------------
    # 1. Read emission-line configuration
    # ---------------------------------------------------------

    rest_waves = np.asarray(tab_el["wl"], dtype=float)
    rest_names = [str(name) for name in tab_el["id"]]

    if "weight" in tab_el.colnames:
        weights = np.asarray(tab_el["weight"], dtype=float)
    else:
        weights = np.ones(len(tab_el))

    if "use_for_z" in tab_el.colnames:
        use_for_z = np.asarray(tab_el["use_for_z"], dtype=bool)
    else:
        use_for_z = np.ones(len(tab_el), dtype=bool)

    if "subtract" in tab_el.colnames:
        use_for_subtraction = np.asarray(
            tab_el["subtract"], dtype=bool
        )
    else:
        use_for_subtraction = np.ones(len(tab_el), dtype=bool)

    line_weights = {
        name: float(weight)
        for name, weight, use in zip(
            rest_names, weights, use_for_z
        )
        if use
    }

    rest_waves_z = rest_waves[use_for_z]
    rest_names_z = [
        name for name, use in zip(rest_names, use_for_z) if use
    ]

    # Only retain line groups compatible with selected lines
    if line_groups is None:
        line_groups = []

    selected_names = set(rest_names_z)

    active_groups = [
        (group_name, members, bonus)
        for group_name, members, bonus in line_groups
        if set(members).issubset(selected_names)
    ]

    # ---------------------------------------------------------
    # 2. Detect emission-line peaks
    # ---------------------------------------------------------

    i_peak, peaks, w_peaks, f_peaks = peak_finder(
        wl,
        eline_spec,
        2,
        peak_threshold=peak_threshold,
        dmin=0.3,
        plot=do_plot,
        verbose=verbose
    )

    w_peaks = np.asarray(w_peaks, dtype=float)
    f_peaks = np.asarray(f_peaks, dtype=float)

    # ---------------------------------------------------------
    # 3. Estimate local noise
    # ---------------------------------------------------------

    std_spec = running_std_spec(
        wl,
        eline_spec,
        width=smooth_size,
        mode="pixels",
        ddof=1
    )

    noise_input = 0.5 * (2.0 * std_spec + eflux)

    abs_noise = median_fit_spectrum(
        wl,
        noise_input,
        smooth_size,
        method="spline",
        degree=11,
        spline_k=3,
        spline_s=0.0,
        min_points_bin=1,
        return_nodes=False
    )

    abs_noise = np.asarray(abs_noise, dtype=float)

    # ---------------------------------------------------------
    # 4. Select significant positive peaks
    # ---------------------------------------------------------

    if len(w_peaks) > 0:

        peak_indices = np.array([
            np.argmin(np.abs(wl - w))
            for w in w_peaks
        ], dtype=int)

        mask_good_peaks = (
            np.isfinite(w_peaks) &
            np.isfinite(f_peaks) &
            (f_peaks > 0) &
            (f_peaks > abs_noise[peak_indices] * n_cut_peaks)
        )

    else:
        mask_good_peaks = np.zeros(0, dtype=bool)

    good_waves = w_peaks[mask_good_peaks]
    good_fluxes = f_peaks[mask_good_peaks]

    if verbose:
        print(
            f'# Found {len(w_peaks)} peaks, '
            f'{len(good_waves)} significant'
        )

    # ---------------------------------------------------------
    # 5. Determine redshift using selected reference lines
    # ---------------------------------------------------------

    find_z_out = []

    if (len(good_waves) >= min_matches and
            len(rest_waves_z) >= min_matches):

        find_z_out = find_redshift_weights(
            rest_waves=rest_waves_z,
            obs_waves=good_waves,
            rest_names=rest_names_z,
            line_weights=line_weights,
            line_groups=active_groups,
            zmin=z_min,
            zmax=z_max,
            velocity_tolerance=velocity_tolerance,
            min_matches=min_matches
        )

    velocity = np.nan
    velocity_error = np.nan
    velocity_score = 0.0
    velocity_valid = False
    z_best = np.nan

    if len(find_z_out) > 0:

        best = find_z_out[0]

        z_best = float(best.z)
        velocity = float(best.velocity_kms)
        velocity_error = float(best.rms_velocity_kms)
        velocity_score = float(best.score)
        velocity_valid = True

    # ---------------------------------------------------------
    # 6. Select peaks for emission-line subtraction
    # ---------------------------------------------------------

    subtraction_mask = np.zeros(
        len(good_waves), dtype=bool
    )

    if subtract_mode == "all":

        subtraction_mask[:] = True

    else:

        # Use the best measured z when available.
        # Otherwise use the midpoint of the search interval.
        if np.isfinite(z_best):
            z_reference = z_best
        else:
            z_reference = 0.5 * (z_min + z_max)

        for j, w_obs in enumerate(good_waves):

            for w_rest, selected in zip(
                rest_waves, use_for_subtraction
            ):

                if not selected:
                    continue

                w_expected = w_rest * (1.0 + z_reference)

                delta_v = (
                    299792.458 *
                    abs(w_obs - w_expected) / w_expected
                )

                if delta_v <= velocity_tolerance:
                    subtraction_mask[j] = True
                    break

    # ---------------------------------------------------------
    # 7. Construct Gaussian emission-line model
    # ---------------------------------------------------------

    emission_model = np.zeros_like(flux)

    for w_now, f_now in zip(
        good_waves[subtraction_mask],
        good_fluxes[subtraction_mask]
    ):

        idx = np.argmin(np.abs(wl - w_now))

        sigma_inst = lsf[idx]

        if not np.isfinite(sigma_inst) or sigma_inst <= 0:
            continue

        # Convert Gaussian peak amplitude to integrated flux
        line_flux = (
            np.sqrt(2.0 * np.pi)
            * f_now
            * sigma_inst
        )

        emission_model += eline(
            wl,
            w_now,
            line_flux,
            sigma_inst,
            0.0,
            dap_fwhm=1.0
        )

    # ---------------------------------------------------------
    # 8. Subtract emission-line model
    # ---------------------------------------------------------

    stellar_spectrum = flux - emission_model

    # ---------------------------------------------------------
    # 9. Return results
    # ---------------------------------------------------------

    return {
        "stellar_spectrum": stellar_spectrum,
        "emission_model": emission_model,
        "velocity": velocity,
        "velocity_error": velocity_error,
        "velocity_score": velocity_score,
        "velocity_valid": velocity_valid,
        "redshift": z_best,
        "redshift_solutions": find_z_out,
        "w_peaks": w_peaks,
        "f_peaks": f_peaks,
        "mask_good_peaks": mask_good_peaks,
        "subtraction_mask": subtraction_mask,
        "noise": abs_noise
    }


def cluster_emission_lines(
    tab_el,
    max_cluster_span=100.0,
    max_adjacent_distance=30.0,
    wl_col="wl",
):
    """Cluster emission lines by wavelength using two criteria:cluster_emission_lines

    1) Maximum total cluster span:
           wl_current - wl_first <= max_cluster_span

    2) Maximum separation between adjacent lines:
           wl_current - wl_previous <= max_adjacent_distance

    Every line belongs to exactly one cluster.

    Parameters
    ----------
    tab_el : astropy.table.Table
        Input emission-line table.

    max_cluster_span : float
        Maximum wavelength span of a cluster [Angstrom].
        Defaults to ``100.0``.

    max_adjacent_distance : float
        Maximum wavelength separation between adjacent lines in
        the same cluster [Angstrom].
        Defaults to ``30.0``.

    wl_col : str
        Name of wavelength column.
        Defaults to ``'wl'``.

    Returns
    -------
    clusters : list
        List of astropy Tables, one per cluster.

    cluster_id : ndarray
        Cluster ID for every row in the original table.
    """

    wl = np.asarray(tab_el[wl_col], dtype=float)

    # Sort by wavelength
    order = np.argsort(wl)
    tab = tab_el[order]
    wl_sorted = np.asarray(tab[wl_col], dtype=float)

    n = len(tab)

    if n == 0:
        return [], np.array([], dtype=int)

    cid_sorted = np.zeros(n, dtype=int)

    cluster_id = 0
    cluster_start = wl_sorted[0]

    for i in range(1, n):

        dist_from_start = wl_sorted[i] - cluster_start
        dist_from_previous = wl_sorted[i] - wl_sorted[i - 1]

        # Start a new cluster if EITHER criterion fails
        if (
            dist_from_start > max_cluster_span
            or dist_from_previous > max_adjacent_distance
        ):
            cluster_id += 1
            cluster_start = wl_sorted[i]

        cid_sorted[i] = cluster_id

    # Build cluster tables
    clusters = [
        tab[cid_sorted == k]
        for k in range(cluster_id + 1)
    ]

    # Restore cluster IDs to original row order
    ids_original = np.empty(n, dtype=int)
    ids_original[order] = cid_sorted

    return clusters, ids_original

def plot_rss_spectrum_colored(
        wave,
        rss,
        cmap='turbo',
        percentile=(2, 99.5),
        figsize=(14, 7),
        mean_method='median',
        log_image=False,
        ylabel='Spectrum #',
        flux_label=r'$\mathrm{sign}(F)\sqrt{|F|}$',
        z=0.0,
        n_lines=12,
        line_window=5.0,
        label_lines=True,
        line_list=None,
        gamma = 0.5
    ):
    r"""Plot an RSS spectrum with wavelength encoded as colour.

    Upper panel: RSS image. Hue is determined by wavelength and brightness by flux.

    Lower panel: Representative spectrum plotted as

            sign(F) * sqrt(abs(F))

        using exactly the same wavelength -> colour mapping.

    Bright emission lines can optionally be labelled.

    Parameters
    ----------
    wave : ndarray, shape (n_wave,)
        Wavelength array [Angstrom].

    rss : ndarray, shape (n_spec, n_wave)
        RSS array: axis 0 = spectrum, axis 1 = wavelength.

    cmap : str
        Matplotlib colour map.
        Defaults to ``'turbo'``.

    percentile : tuple
        Percentiles used to normalize the RSS image.
        Defaults to ``(2, 99.5)``.

    figsize : tuple
        Figure size.
        Defaults to ``(14, 7)``.

    mean_method : {'mean', 'median'}
        How to combine RSS spectra.
        Defaults to ``'median'``.

    log_image : bool
        Apply an arcsinh stretch to the RSS intensity.
        Defaults to ``False``.

    z : float
        Redshift used for line positions.
        Defaults to ``0.0``.

    n_lines : int
        Maximum number of lines to label.
        Defaults to ``12``.

    line_window : float
        Half-width [Angstrom] around each expected line used
        to estimate its observed strength.
        Defaults to ``5.0``.

    label_lines : bool
        Label emission lines.
        Defaults to ``True``.

    line_list : dict or None
        Dictionary {label: wavelength}.
        If None, a default optical list is used.

    ylabel : str
        Label of the image y axis. Defaults to ``'Spectrum #'``.
    flux_label : str
        Label of the lower panel's flux axis. Defaults to ``'$\mathrm{sign}(F)\sqrt{|F|}$'``.
    gamma : float
        Exponent of the signed power scaling sign(F)·abs(F)**gamma of the plotted mean spectrum.
        Defaults to ``0.5``.

    Returns
    -------
    fig, (ax_img, ax_spec)

    Raises
    ------
    ValueError
        Reported for ``rss must have shape (n_spec, n_wave)``,
        ``f'rss.shape[1]={rss.shape[1]}, wave.size={wave.size}'``, ``mean_method must be
        'mean' or 'median'``.
    """

    wave = np.asarray(wave, dtype=float)
    rss = np.asarray(rss, dtype=float)

    if rss.ndim != 2:
        raise ValueError("rss must have shape (n_spec, n_wave)")

    if rss.shape[1] != wave.size:
        raise ValueError(
            f"rss.shape[1]={rss.shape[1]}, wave.size={wave.size}"
        )

    # ============================================================
    # Default emission-line list
    # ============================================================

    if line_list is None:
        line_list = {
            r'[O II] 3727': 3727.0,
            r'[Ne III] 3869': 3869.0,
            r'H$\delta$': 4101.74,
            r'H$\gamma$': 4340.47,
            r'[O III] 4363': 4363.21,
            r'He II 4686': 4685.68,
            r'H$\beta$': 4861.33,
            r'[O III] 4959': 4958.91,
            r'[O III] 5007': 5006.84,
            r'He I 5876': 5875.62,
            r'[O I] 6300': 6300.30,
            r'[S III] 6312': 6312.06,
            r'[O I] 6364': 6363.78,
            r'[N II] 6548': 6548.05,
            r'H$\alpha$': 6562.80,
            r'[N II] 6583': 6583.45,
            r'He I 6678': 6678.15,
            r'[S II] 6716': 6716.44,
            r'[S II] 6731': 6730.82,
            r'[Ar III] 7136': 7135.79,
            r'[O II] 7320': 7319.99,
            r'[O II] 7330': 7330.73,
            r'[S III] 9069': 9068.6,
            r'[S III] 9531': 9530.6,
        }

    # ============================================================
    # Representative spectrum
    # ============================================================

    if mean_method == 'mean':
        spec = np.nanmean(rss, axis=0)

    elif mean_method == 'median':
        spec = np.nanmedian(rss, axis=0)

    else:
        raise ValueError(
            "mean_method must be 'mean' or 'median'"
        )

    # ============================================================
    # Image intensity normalization
    # ============================================================

    good = np.isfinite(rss)

    vmin, vmax = np.nanpercentile(
        rss[good],
        percentile
    )

    intensity = (rss - vmin) / (vmax - vmin)

    intensity = np.clip(
        intensity,
        0.0,
        1.0
    )

    if log_image:
        intensity = (
            np.arcsinh(5.0 * intensity) /
            np.arcsinh(5.0)
        )

    intensity[~np.isfinite(intensity)] = 0.0

    # ============================================================
    # wavelength -> RGB
    # ============================================================

    wave_norm = Normalize(
        vmin=np.nanmin(wave),
        vmax=np.nanmax(wave)
    )

    cmap_obj = matplotlib.colormaps[matplotlib.rcParams['image.cmap'] if cmap is None else cmap]

    # (n_wave, 3)
    wavelength_rgb = cmap_obj(
        wave_norm(wave)
    )[:, :3]

    # (n_spec, n_wave, 3)
    rgb = (
        intensity[:, :, None] *
        wavelength_rgb[None, :, :]
    )

    # ============================================================
    # Figure
    # ============================================================

    fig, (ax_img, ax_spec) = plt.subplots(
        2, 1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={
            'height_ratios': [2.0, 2.0],
            'hspace': 0.04
        }
    )

    # ============================================================
    # Upper: RSS
    # ============================================================

    extent = [
        wave[0],
        wave[-1],
        0,
        rss.shape[0]
    ]

    ax_img.imshow(
        rgb,
        origin='lower',
        aspect='auto',
        extent=extent,
        interpolation='nearest'
    )

    ax_img.set_ylabel(ylabel, fontsize=14)

    # ============================================================
    # Lower spectrum:
    #
    #       sign(F) sqrt(|F|)
    # ============================================================

    spec_plot = (
        np.sign(spec) *
        (np.abs(spec))**gamma
    )

    # Convert curve into individual segments
    points = np.column_stack(
        [wave, spec_plot]
    )

    segments = np.stack(
        [points[:-1], points[1:]],
        axis=1
    )

    # colour each segment according to wavelength
    lc = LineCollection(
        segments,
        cmap=cmap_obj,
        norm=wave_norm,
        linewidth=1.5
    )

    lc.set_array(
        0.5 * (wave[:-1] + wave[1:])
    )

    ax_spec.add_collection(lc)

    # autoscaling is not automatic for LineCollection
    finite = np.isfinite(spec_plot)

    ymin = np.nanmin(spec_plot[finite])
    ymax = np.nanmax(spec_plot[finite])

    dy = ymax - ymin

    if dy <= 0:
        dy = 1.0

    ax_spec.set_ylim(
        ymin - 0.05 * dy,
        ymax + 0.7 * dy
    )

    ax_spec.set_xlim(
        wave[0],
        wave[-1]
    )

    ax_spec.axhline(
        0,
        color='0.5',
        lw=0.5,
        alpha=0.5
    )

    # ============================================================
    # Identify strongest known emission lines
    # ============================================================

    if label_lines:

        line_strength = []

        for name, wl0 in line_list.items():

            wl_obs = wl0 * (1.0 + z)

            # skip lines outside wavelength range
            if not (wave[0] <= wl_obs <= wave[-1]):
                continue

            mask = (
                (wave >= wl_obs - line_window) &
                (wave <= wl_obs + line_window)
            )

            if not np.any(mask):
                continue

            local_spec = spec[mask]

            if not np.any(np.isfinite(local_spec)):
                continue

            # peak flux around expected wavelength
            peak_index_local = np.nanargmax(local_spec)

            indexes = np.where(mask)[0]
            peak_index = indexes[peak_index_local]

            peak_flux = spec[peak_index]

            line_strength.append(
                (
                    peak_flux,
                    name,
                    wl_obs,
                    wave[peak_index],
                    spec_plot[peak_index]
                )
            )

        # strongest first
        line_strength.sort(
            key=lambda x: x[0],
            reverse=True
        )

        line_strength = line_strength[:n_lines]

        # --------------------------------------------------------
        # labels
        # --------------------------------------------------------

        label_y = ymax + 0.10 * dy

        for (
            strength,
            name,
            wl_expected,
            wl_peak,
            y_peak
        ) in line_strength:

            # use EXACTLY the colour corresponding to wavelength
            color = cmap_obj(
                wave_norm(wl_expected)
            )

            # vertical dotted indicator
            ax_spec.plot(
                [wl_expected, wl_expected],
                [y_peak, label_y - 0.02 * dy],
                color=color,
                lw=0.8,
                alpha=0.75,
                ls=':'
            )

            ax_spec.text(
                wl_expected,
                label_y,
                name,
                rotation=90,
                rotation_mode='anchor',
                ha='left',
                va='center',
                fontsize=12,
                color=color
            )

    # ============================================================
    # Labels
    # ============================================================

    ax_spec.set_xlabel(
        r'Longitud de onda [$\AA$] ~ color', fontsize=14
    )

    ax_spec.set_ylabel(
        flux_label, fontsize=14
    )

    plt.tight_layout()

    return fig, (ax_img, ax_spec)
