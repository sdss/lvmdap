
"""Read and transform stellar template spectra.

Stellar synthesis uses the tabulated spectra and parameters to build
wavelength-shifted, broadened, reddened templates and summarize their populations.
"""

import numpy as np
from astropy.io import fits

from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust
from lvmdap.pyFIT3D.common.stats import shift_convolve

class StellarModels(object):
    """Represent a loaded RSP template library.

    The class retains copied template fluxes, headers and parameters and evaluates the
    synthesis templates on the requested grid.
    """
    def __init__(self, filename):
        """Load a FITS stellar template library and its parameter table.

        Opens the FITS file temporarily, copies the required data, and derives the wavelength
        grid and mass-to-light factors.

        Parameters
        ----------
        filename : str or pathlib.Path
            File path read or written by this routine.
        """
        with fits.open(filename, memmap=False) as rsp:
            self.header = rsp[0].header.copy()
            self.flux_models = np.array(rsp[0].data)
            self.params = rsp[1].data.copy()

        self.n_wave = self.header["NAXIS1"]
        self.n_models = self.header["NAXIS2"]
        self.wavenorm = self.header["WAVENORM"]
        self.wavelength = self.get_wavelength()

        self.teff_models = self.params["TEFF"]
        self.logg_models = self.params["LOGG"]
        self.meta_models = self.params["MET"]
        self.alph_models = self.params["ALPHAM"]
        try:
            self.mass_to_light = 1 / self.params["FNORM"]
        except KeyError:
            self.mass_to_light = 1 / self.params["NORM"]

    def get_wavelength(self, mask=None):
        """Creates wavelength array from FITS header. Applies a mask to
        wavelengths if `mask` is set.

        Loading a template library requires a common spectral grid for the later redshift and
        convolution steps.

        Parameters
        ----------
        mask : array_like, optional
            Masked wavelengths.
            Defaults to ``None``.

        Returns
        -------
        array_like
            Template wavelengths in Å, restricted to the selected samples when masked.
        """
        crval = self.header["CRVAL1"]
        cdelt = self.header["CDELT1"]
        crpix = self.header["CRPIX1"]
        pixels = np.arange(self.n_wave) + 1 - crpix
        w = crval + cdelt*pixels
        if mask is None:
            return w
        return w[mask]

    def moments_from_coeffs(self, coeffs):
        """Compute luminosity- and mass-weighted stellar properties.

        Nonfinite coefficients are set to zero, and an all-zero normalization yields zero
        values by the existing convention.

        Parameters
        ----------
        coeffs : array-like
            Weight per stellar template in library order.

        Returns
        -------
        tuple
            Light- and mass-weighted temperature, surface gravity, metallicity and alpha
            enhancement.
        """
        coeffs = np.array(coeffs)
        coeffs[~np.isfinite(coeffs)] = 0
        if (coeffs == 0).all():
            teff, logg, meta, alph, teff_mass, logg_mass, meta_mass, alph_mass = 0, 0, 0, 0, 0, 0, 0, 0
        else:
            coeffs_normed = coeffs/coeffs.sum()
            teff = np.dot(coeffs_normed, self.teff_models)
            logg = np.dot(coeffs_normed, self.logg_models)
            meta = np.dot(coeffs_normed, self.meta_models)
            alph = np.dot(coeffs_normed, self.alph_models)

            coeffs_normed_mass = coeffs/np.dot(coeffs, self.mass_to_light)
            teff_mass = np.dot(coeffs_normed_mass*self.mass_to_light, self.teff_models)
            logg_mass = np.dot(coeffs_normed_mass*self.mass_to_light, self.logg_models)
            meta_mass = np.dot(coeffs_normed_mass*self.mass_to_light, self.meta_models)
            alph_mass = np.dot(coeffs_normed_mass*self.mass_to_light, self.alph_models)
        return teff, logg, meta, alph, teff_mass, logg_mass, meta_mass, alph_mass

    def get_model_from_coeffs(self, coeffs, wavelength, sigma=None, redshift=None, AV=None, sigma_inst=None, R_V=None, extlaw=None, return_tZ=False):
        """Shift and convolves stellar template model fluxes (i.e. `self.flux_models`) to
        wavelengths `wave_obs` using `sigma` and `sigma_inst`. After this,
        applies dust extinction to the stellar templates following the extinction law
        `extlaw` with `AV` attenuance. At the end, returns the stellar template model
        spectra using `coeffs`.

        Not called within lvmdap.

        Parameters
        ----------
        coeffs : array_like
            Coefficients of each stellar template model. If `fit` is True get coeffs from fit.
        wavelength : array_like
            Wavelenghts at observed frame. if `fit` is True uses the one set by
            `fit_kwargs`.
        sigma : float or None
            Velocity dispersion (i.e. sigma) at observed frame.
            If the sigma is not set None, is used `cf.sigma`.
            Defaults to ``None``.
        redshift : float or None
            Redshift of the Observed frame. If the `redshift` is None, is used `cf.redshift`.
            Defaults to ``None``.
        AV : float or array_like
            Dust extinction in mag.

            TODO: If AV is an array, will create an (n_AV, n_wave) array of dust spectra.
            Defaults to ``None``.
        sigma_inst : float or None
            Sigma instrumental. If the `sigma_inst` is None, is used `self.sigma_inst`.
            Defaults to ``None``.
        R_V : float, optional
            Selective extinction parameter (roughly "slope"). Default value 3.1.
        extlaw : str {"CCM", "CAL"}, optional
            Which extinction function to use.
            CCM will call `Cardelli_extlaw`.
            CAL will call `Calzetti_extlaw`.
            Default value is CCM.
        return_tZ : bool, optional
            Also returns the age and metallicity for the model.
            Defaults to ``False``.

        Returns
        -------
        array_like
            stellar template model spectrum created by coeffs.

        list of floats
            Only returned if `return_tZ` is True.

            The list carries:
            [t_LW, Z_LW, t_MW, Z_MW]
            Age, metallicity light- and mass-weighted.

        Notes
        -----
        May modify ``coeffs`` in place.
        """
        coeffs = np.array(coeffs)
        coeffs[~np.isfinite(coeffs)] = 0
        if (coeffs == 0).all():
            model = np.zeros(wavelength.size)
        else:
            self.to_observed(wavelength, sigma_inst=sigma_inst, sigma=sigma, redshift=redshift, coeffs=coeffs)
            self.apply_dust_to_flux_models_obsframe(wavelength/(1 + redshift), AV, R_V=R_V, extlaw=extlaw)
            model = np.dot(coeffs[coeffs > 0], self.flux_models_obsframe_dust)

        if return_tZ:
            return model, self.moments_from_coeffs(coeffs)
        return model

    def to_observed(self, wavelength, sigma_inst, sigma, redshift, coeffs=None):
        """Shift and convolves `self.flux_models` to wavelengths `wavelength` using `sigma`
        and `sigma_inst`.

        The synthesis fit samples broadened templates on the observed wavelength grid before
        fitting their weights.

        Parameters
        ----------
        wavelength : array_like
            Wavelenghts at observed frame.
        sigma_inst : float
            Sigma instrumental defined by user in the program call.
        sigma : float
            Sigma of the Observed frame.
        redshift : float
            Redshift of the Observed frame.

        coeffs : array-like
            Weight per stellar template in library order. Defaults to ``None``.
        """
        if coeffs is None:

            #
            # SFS: Bug found 21.03.25
            #
            flux_models_obsframe = np.asarray([
#                shift_convolve(wavelength, self.wavelength, self.flux_models[i], redshift, sigma_inst, sigma)
                shift_convolve(wavelength, self.wavelength, self.flux_models[i], redshift, sigma, sigma_inst)
                for i in range(self.n_models)
            ])
        else:
            # generates a dictionary with i_tZ as key and the coeff as the dict[i_tZ] = coeff
            tZcoeff_dict = {i: c for i, c in enumerate(coeffs) if c > 0}
            flux_models_obsframe = np.asarray([
#                shift_convolve(wavelength, self.wavelength, self.flux_models[i], redshift,
#                               sigma_inst, sigma)
                shift_convolve(wavelength, self.wavelength, self.flux_models[i], redshift,
                               sigma, sigma_inst)
                for i in tZcoeff_dict.keys()
            ])
        self.flux_models_obsframe = flux_models_obsframe
        m = flux_models_obsframe[0] > 0
        self._msk_wavelength_obsframe = wavelength[m]

    # POSSIBLE BUG: to apply the *internal* dust extinction in the observed frame is incorrect
    def apply_dust_to_flux_models_obsframe(self, wavelength_rest_frame, AV, R_V=3.1, extlaw="CCM"):
        """Apply dust attenuation to the transformed template array.

        Uses the supplied rest-frame wavelengths in Å and saves the attenuated array on the
        instance.

        Parameters
        ----------
        wavelength_rest_frame : array-like
            Rest-frame wavelength of each template pixel in Å.
        AV : float
            V-band attenuation in magnitudes.
        R_V : float
            Ratio of total to selective extinction. Defaults to ``3.1``.
        extlaw : str
            Attenuation law used to redden the templates. Defaults to ``'CCM'``.
        """
        self.flux_models_obsframe_dust = spec_apply_dust(
            wavelength_rest_frame, self.flux_models_obsframe, AV, R_V=R_V, extlaw=extlaw
        )

    def apply_dust_to_flux_models(self, wavelength_rest_frame, AV, R_V=3.1, extlaw="CCM"):
        """Apply dust attenuation to the native template spectra.

        This variant applies attenuation to the library grid. Not called within lvmdap.

        Uses the configured extinction law and records the attenuated library on the instance.

        Parameters
        ----------
        wavelength_rest_frame : array-like
            Rest-frame wavelength of each template pixel in Å.
        AV : float
            V-band attenuation in magnitudes.
        R_V : float
            Ratio of total to selective extinction. Defaults to ``3.1``.
        extlaw : str
            Attenuation law used to redden the templates. Defaults to ``'CCM'``.
        """
        self.flux_models_dust = spec_apply_dust(
            wavelength_rest_frame, self.flux_models, AV, R_V=R_V, extlaw=extlaw
        )
