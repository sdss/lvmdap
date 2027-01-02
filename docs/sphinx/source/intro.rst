Introduction
============

The **LVM-DAP** (Local Volume Mapper Data Analysis Pipeline) is the data
analysis pipeline of the SDSS-V Local Volume Mapper (LVM). It is based on the
algorithms of pyFIT3D and pyPipe3D, a copy of which is included in the package.
For each fiber of an exposure it measures:

* the stellar continuum, as a combination of resolved stellar population (RSP)
  templates, with its velocity, velocity dispersion and dust attenuation;
* the emission lines, with several estimators: parametric (PM),
  non-parametric (NP), linked Gaussian fits with instrumental broadening (PEK),
  and the best estimate of each line group (BEST);
* optionally, a second kinematic component of the gas along the line of sight.

Outline of the analysis (version 2.1.X)
---------------------------------------

#. **Velocity priors.** ``lvm-dap-yaml-set-z`` writes into the YAML file the
   stellar and gas velocity priors of the pointing, from the Gaia velocity map
   converted to the observed frame with the DRP heliocentric correction.
#. **Integrated spectrum.** The average spectrum of the exposure gives the
   systemic velocity and the starting values of the non-linear parameters.
#. **Stellar component.** Fibers above a S/N threshold are fitted individually;
   the stellar solution of the other fibers is interpolated spatially.
#. **Gas velocity prepass.** A gas velocity is estimated in each fiber from the
   strong lines, anchored on Hα, and regularised spatially. It sets a narrow
   velocity window for the line fits.
#. **Emission lines.** PM, NP and PEK measurements of every line in the
   catalogue, and the BEST selection of each group.
#. **Two components** (optional). The residuals are scanned for a second
   component, which is measured with the same estimators and stored separately.
   A joint refinement of the two components can be selected (off by default).
#. **Gaia foreground** (optional). The light of the Gaia stars in each fiber is
   estimated and written to the products. It does not change the fit.
#. **Products.** A DAP file with the measurements and a MODEL file with the
   model spectra (see :doc:`Products`).

Each step is described in :doc:`PipelineWorkflow`, and the configuration keys in
:doc:`YAMLConfig`.

References
----------

Please cite the following papers when using the LVM-DAP:

* Sánchez, S. F., Mejía-Narváez, A., Egorov, O. V., et al. 2025, AJ, 169, 52
  (Paper I; `doi:10.3847/1538-3881/ad93bb <https://doi.org/10.3847/1538-3881/ad93bb>`_).
* Sánchez, S. F., Méndez-Delgado, J. E., Mejía-Narváez, A., et al. 2026,
  RMxAA, 62, 87 (the Helix paper).

The article on versions 2.1.6 and 2.1.7 is in preparation. The version described here corresponds to the tag ``2.1.7.270101.2``.

The LVM survey is described by Drory, N., Blanc, G. A., Kreckel, K., et al.
2024, arXiv:2405.01637.

* SDSS-V Local Volume Mapper: https://www.sdss.org/sdss5/instruments/lvm/
* SDSS DR20 LVM data: https://www.sdss.org/dr20/lvm/data/
* pyPipe3D: http://ifs.astroscu.unam.mx/pyPipe3D/
