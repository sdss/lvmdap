#!/usr/bin/env python3

"""Generate spectral MODEL products from fitted DAP results.

The script reads measurements and template weights and reconstructs model spectra on
the input wavelength grid.
"""

import sys, os
os.environ["OMP_NUM_THREADS"] = "1" # export OMP_NUM_THREADS=1
os.environ["OPENBLAS_NUM_THREADS"] = "1" # export OPENBLAS_NUM_THREADS=1
os.environ["MKL_NUM_THREADS"] = "1" # export MKL_NUM_THREADS=1
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" # export VECLIB_MAXIMUM_THREADS=1
os.environ["NUMEXPR_NUM_THREADS"] = "1" # export NUMEXPR_NUM_THREADS=1



import time
from astropy.io.fits.column import _parse_tdim
import numpy as np
import argparse
from copy import deepcopy as copy
from pprint import pprint

# pyFIT3D dependencies
from lvmdap.pyFIT3D.common.io import clean_preview_results_files, print_time, read_spectra

# 18.11.2023
# So far we were ysing the auto_ssp_tools from lvmdap.pyFIT3D
# We will attempt to modify them
#from lvmdap.pyFIT3D.common.auto_ssp_tools import auto_ssp_elines_single_main
from lvmdap.modelling.auto_rsp_tools import auto_rsp_elines_single_main

from lvmdap.pyFIT3D.common.auto_ssp_tools import load_rss, dump_rss_output
from lvmdap.pyFIT3D.common.io import clean_preview_results_files, print_time, read_spectra

from lvmdap.pyFIT3D.common.gas_tools import detect_create_ConfigEmissionModel
from lvmdap.pyFIT3D.common.io import create_ConfigAutoSSP_from_lists
from lvmdap.pyFIT3D.common.io import create_emission_lines_file_from_list
from lvmdap.pyFIT3D.common.io import create_emission_lines_mask_file_from_list
#from lvmdap.pyFIT3D.common.tools import read_coeffs_CS

from lvmdap.modelling.synthesis import StellarSynthesis
from lvmdap.modelling.auto_rsp_tools import ConfigAutoSSP

from lvmdap.modelling.auto_rsp_tools import model_rsp_elines_single_main


from lvmdap.dap_tools import load_LVM_rss, read_PT, rsp_print_header, plot_spec, read_rsp
from lvmdap.dap_tools import plot_spectra, read_coeffs_RSP, read_elines_RSP, read_tab_EL
from lvmdap.dap_tools import find_redshift_spec
from lvmdap.flux_elines_tools import flux_elines_RSS_EW

from scipy.ndimage import gaussian_filter1d,median_filter

from astropy.table import Table
from astropy.table import join as tab_join
from astropy.table import vstack as vstack_table
from astropy.io import fits, ascii

import yaml
import re
from collections import Counter

from lvmdap.dap_tools import list_columns,read_DAP_file,map_plot_DAP
from lvmdap.dap_tools import fit_legendre_polynomial
from lvmdap.dap_tools import find_redshift_spec, replace_nan_inf_with_adjacent_avg


from lvmdap._cmdline.dap import auto_rsp_elines_rnd
from lvmdap.pyFIT3D.common.stats import calc_chi_sq, smooth_ratio, shift_convolve, hyperbolic_fit_par
from lvmdap.pyFIT3D.common.constants import __c__, __shift_convolve_lnwl_frac__, __sigma_to_FWHM__
from lvmdap.pyFIT3D.modelling.dust import scale_to_observed_flux, spec_apply_dust
from lvmdap.residual_continuum import stellar_model_for_negative_flux
from lvmdap.pyFIT3D.common.io import array_to_fits, trim_waves, sel_waves, print_verbose, write_img_header


#
# Just for tests
#
# import matplotlib.pyplot as plt


CWD = os.path.abspath(".")
EXT_CHOICES = ["CCM", "CAL"]
EXT_CURVE = EXT_CHOICES[0]
EXT_RV = 3.1
N_MC = 20


def eline(w,W,F,D,V,dap_fwhm=2.354):
  """Evaluate a Gaussian emission line on the requested grid.

  The rest wavelength and velocity set the observed centre of the output profile.

  Parameters
  ----------
  w : array-like
      Wavelength of each spectral pixel in Å.
  W : float
      Rest wavelength of the emission line in Å.
  F : float
      Integrated line flux in flux-density units times Å.
  D : float
      Width parameter of the Gaussian line.
  V : float
      Radial velocity in km/s shifting the rest wavelength.
  dap_fwhm : float
      Width conversion factor for the Gaussian profile. Defaults to ``2.354``.

  Returns
  -------
  array-like
      Gaussian line flux density at each wavelength sample.
  """
  c = 299792.00
  w0 = W*(1+(V/c))
  sigma=D/dap_fwhm
  e1=np.exp(-0.5*((w-w0)/sigma)**2)
  return F*e1/(sigma*((2*3.1416)**0.5))     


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
# MAIN script. Create a simulation using a yaml file
####################################################

def _main(cmd_args=sys.argv[1:]):
  """The model generator synthesizes wavelength-resolved profiles from emission-line
  measurements.

  Parameters
  ----------
  cmd_args : sequence of str or None
      Command-line tokens to parse, in argument order. Defaults to ``sys.argv[1:]``.

  Notes
  -----
  May print progress, diagnostics, or the result to the terminal.
  """
  PLATESCALE = 112.36748321030637

  #    print(f'n_MC = {__n_Monte_Carlo__}')
  #    quit()

  parser = argparse.ArgumentParser(
    description="lvm-dap-gen-out-mod LVM_FILE DAP_table_in label CONFIG.YAML"
  )

    
  parser.add_argument(
    "lvm_file", metavar="lvm_file",
    help="input LVM spectrum that was fitted"
  )
  
  parser.add_argument(
    "DAP_table_in",
    help="DAP file generated by the LVM-DAP fitting"
  )

  parser.add_argument(
    "label",
    help="Label for the output file, e.g.,  LABEL.output.fits.gz"
  )
  
  parser.add_argument(
    "config_yaml",
    help="config_yaml with the fitting parameters"
  )


  
  
  f_scale=1e16
  
  
  parser.add_argument(
    "-d", "--debug",
    help="debugging mode. Defaults to false.",
    action="store_true"
  )


  parser.add_argument(
    "-output_path",
    help="Directory to store the results",
    default='./'
  )

  parser.add_argument(
    "--plot", type=np.int64,
    help="whether to plot (1) or not (0, default) the fitting procedure. If 2, a plot of the result is store in a file without display on screen",
    default=0
  )
  parser.add_argument(
    "--flux-scale", metavar=("min","max"), type=np.float64, nargs=2,
    help="scale of the flux in the input spectrum",
    default=[-1,1]
  )
  
  
  args = parser.parse_args(cmd_args)
  print(cmd_args)
  print(args)
  if not args.debug:
    sys.excepthook = _no_traceback
  else:
    pprint("COMMAND LINE ARGUMENTS")
    pprint(f"{args}\n")

    
  dap_fwhm=1.0

  #
  # Read the YAML file
  #
  print(args.config_yaml)
  with open(args.config_yaml, 'r') as yaml_file:
    dap_config_args = yaml.safe_load(yaml_file)
    #
    # We add the full list of arguments
    #
  dict_param={}
  for k, v in dap_config_args.items():
    if(isinstance(v, str)):
      v=v.replace("..",dap_config_args['lvmdap_dir'])
      dict_param[k]=v
    parser.add_argument(
      '--' + k, default=v
    )


  args = parser.parse_args(cmd_args)
  config_file=args.config_file
  print(f'config_file = {config_file}')


  try:
    smooth_size = args.smooth_size
  except:
    smooth_size = 21

  try:
    n_leg = args.n_leg
  except:
    n_leg = 11

  try:
    ny_range=args.ny_range
  except:
    ny_range=None
        
  lvmCFrame=args.lvm_file
  dap_file=args.DAP_table_in
  out_file_fit = os.path.join(args.output_path, f"{args.label}.output.fits.gz")

  
  print("##############################################")
  print("# Reading input files...")
  hdu_org=fits.open(lvmCFrame)
  tab_DAP=read_DAP_file(dap_file,verbose=False)
  tab_DAP.sort('fiberid')
  print(f"# N.Spec. input: {len(tab_DAP)}")                                
  print("# Done...")
  print("##############################################")
  
  if ((args.flux_scale[0]==-1) and (args.flux_scale[1]==1)):
    args.flux_scale[0]=args.flux_scale_org[0]
    args.flux_scale[1]=args.flux_scale_org[1]
    

  
  tab_PT_org = read_PT(lvmCFrame,'none',ny_range=None)


  if (ny_range is not None) and (ny_range[0] is not None):    
    tab_PT_org_range = tab_PT_org[ny_range[0]:ny_range[1]]
    print(len(tab_PT_org_range))
    hdu_org['FLUX'].data=hdu_org['FLUX'].data[ny_range[0]:ny_range[1],:]
    hdu_org['FLUX'].data=hdu_org['FLUX'].data[tab_PT_org_range['mask']]
  else:
    hdu_org['FLUX'].data=hdu_org['FLUX'].data[tab_PT_org['mask']]
  hdu_org['FLUX'].data = replace_nan_inf_with_adjacent_avg( hdu_org['FLUX'].data)

  
#  hdu_org['FLUX'].data=hdu_org['FLUX'].data[tab_PT_org['mask']]

#  hdu_org['FLUX'].data = replace_nan_inf_with_adjacent_avg( hdu_org['FLUX'].data)

  
  
  wave = hdu_org['WAVE'].data
  crpix1 = 1
  crval1 = wave[0]
  cdelt1 = wave[1]-wave[0]
  (ny,nx)=hdu_org['FLUX'].data.shape
  model_spectra = np.zeros((9,ny,nx), dtype=np.float32)
  model_spectra[0,:,:]=hdu_org['FLUX'].data
  hdr_out = fits.Header()
  hdr_out['CRPIX1'] = crpix1
  hdr_out['CRVAL1'] = crval1
  hdr_out['CDELT1'] = cdelt1

  # Add the NAME fields
  hdr_out['NAME0'] = 'org_spec'
  hdr_out['NAME1'] = 'model_spec'
  hdr_out['NAME2'] = 'mod_joint_spec'
  hdr_out['NAME3'] = 'gas_spec'
  hdr_out['NAME4'] = 'res_joint_spec'
  hdr_out['NAME5'] = 'no_gas_spec'
  hdr_out['NAME6'] = 'np_mod_spec'
  hdr_out['NAME7'] = 'pe_mod_spec'
  hdr_out['NAME8'] = 'pk_mod_spec'

  
  pe_e=[]
  w_e=[]
  for td_col in tab_DAP.columns:
    if ((td_col.find("_pe_")==-1) & (td_col.find("_pek_")==-1) &  (td_col.find("e_flux_")>-1)):
      l_name = td_col.replace('e_flux_','')
      w_name = float(l_name.split("_")[-1])
      pe_e.append(l_name)
      w_e.append(w_name)
  print(f'# Number of emission lines in the model: {len(pe_e)}')
  #
  # Create emission lines!
  #
  print("##############################################")
  print('# Creating NP the emission line models\n')
  spec2D_elines=0.0*hdu_org['FLUX'].data
  for i,spec2D_now in enumerate(spec2D_elines):
    for j,(pe_now,w_now) in enumerate(zip(pe_e,w_e)):        
      F=tab_DAP[f'flux_{pe_now}'][i]
      D=tab_DAP[f'disp_{pe_now}'][i]
      V=tab_DAP[f'vel_{pe_now}'][i]
      spec_eline = eline(wave,w_now,F,D,V,dap_fwhm=dap_fwhm)
      spec2D_now += spec_eline
      
  print("# Done...")
  print("##############################################")
  model_spectra[6,:,:]=np.copy(spec2D_elines/f_scale)


  pe_e=[]
  w_e=[]
  for td_col in tab_DAP.columns:
    if ((td_col.find("_pe_")>-1) & (td_col.find("_pek_")==-1) &  (td_col.find("e_flux_")>-1)):
      l_name = td_col.replace('e_flux_','')
      w_name = float(l_name.split("_")[-1])
      pe_e.append(l_name)
      w_e.append(w_name)
  print(f'# Number of emission lines in the model: {len(pe_e)}')
  #
  # Create emission lines!
  #
  print("##############################################")
  print('# Creating the emission line models\n')
  spec2D_elines=0.0*hdu_org['FLUX'].data
  for i,spec2D_now in enumerate(spec2D_elines):
    for j,(pe_now,w_now) in enumerate(zip(pe_e,w_e)):        
      F=tab_DAP[f'flux_{pe_now}'][i]
      D=tab_DAP[f'disp_{pe_now}'][i]
      V=tab_DAP[f'vel_{pe_now}'][i]
      spec_eline = eline(wave,w_now,F,D,V,dap_fwhm=dap_fwhm)
      spec2D_now += spec_eline
      
  print("# Done...")
  print("##############################################")
  model_spectra[7,:,:]=np.copy(spec2D_elines/f_scale)

  
  seed = print_time(print_seed=False, get_time_only=True)

  #
  a_redshift=np.array(tab_DAP['redshift_st'])
  a_sigma=np.array(tab_DAP['disp_st'])
  a_AV=np.array(tab_DAP['Av_st'])
  a_flux_st=np.array(tab_DAP['med_flux_st'])
  n_coeffs=0
  for cols in tab_DAP.columns:
        if (cols.find('min_W_rsp_')>-1):
          n_coeffs=n_coeffs+1
  print(f'# N.RSP: {n_coeffs}')
  a_coeffs_input = np.zeros((ny,n_coeffs))
  for i in np.arange(n_coeffs):
    w_id = f'W_rsp_{i}'
    a_coeffs_input[:,i]=np.array(tab_DAP[w_id])
  

  ###################################################################################
  # We read the RSP file
  ###################################################################################
  hdu_rsp = fits.open(args.rsp_file)
  rsp_data = hdu_rsp['SPECTRA'].data
  wavenorm = float(hdu_rsp['SPECTRA'].header.get('WAVENORM', 5500.))
  rsp_wave = hdu_rsp['SPECTRA'].header['CRVAL1']+ hdu_rsp['SPECTRA'].header['CDELT1']* (np.arange(0, hdu_rsp['SPECTRA'].header['NAXIS1']))
    #hdu_rsp.info()
    
  for i,model_st in enumerate(model_spectra[1,:,:]):
   # print(f'### {i}/{ny}')
   # print(f'### (AV,redshift,sigma) : {a_AV[i]},{a_redshift[i]},{a_sigma[i]}')
    coeffs_input = a_coeffs_input[i,:]
    org_spec = hdu_org['FLUX'].data[i,:]
    res_spec = 0.1*np.abs(org_spec)
    wl__w, f__w, ef__w = wave, org_spec, res_spec
    out_file = os.path.join(args.output_path, f"junk_{args.label}.fits")
    model_rsp = np.nansum(rsp_data.T*coeffs_input,axis=1)
    model_rsp = shift_convolve(wave, rsp_wave, model_rsp, a_redshift[i], a_sigma[i], float(args.sigma_inst))
    # med_flux is an observed flux, already attenuated: normalize the model after the dust,
    # in the window of the DAP (wavenorm +- 45 A, shifted to the stellar redshift).
    norm_window = np.abs(wave - wavenorm*(1 + a_redshift[i])) <= 45
    # A negative med_flux would invert the absorption features: only the trend is kept then.
    model_spectra[1,i,:] = stellar_model_for_negative_flux(
      args, wave, scale_to_observed_flux(
        spec_apply_dust(wave, model_rsp, a_AV[i], R_V=3.1, extlaw='CCM'), norm_window, a_flux_st[i]/f_scale),
      a_flux_st[i])
    
   # if (i==0):
   #   SPS_master=None
   #
   #_, SPS = model_rsp_elines_single_main(
   #  wl__w, f__w, ef__w, args.rsp_file,  config_file, out_file, ssp_nl_fit_file=args.rsp_file,
   #   w_min=args.w_range[0], w_max=args.w_range[1], nl_w_min=args.w_range_nl[0],
    #  nl_w_max=args.w_range_nl[1], mask_list=args.mask_file,
    #  min=args.flux_scale[0], max=args.flux_scale[1], elines_mask_file=args.emission_lines_file,
    #  fit_gas=not args.ignore_gas, 
    #  input_redshift=a_redshift[i], delta_redshift=0, 
    #  min_redshift=a_redshift[i], max_redshift=a_redshift[i],
    #  input_sigma=a_sigma[i], delta_sigma=0, min_sigma=a_sigma[i], max_sigma=a_sigma[i],
    #  input_AV=a_AV[i], delta_AV=0, min_AV=a_sigma[i], max_AV=a_sigma[i],
     # sigma_inst=args.sigma_inst, plot=args.plot, sps_class=StellarSynthesis,
     # coeffs_input=coeffs_input, SPS_master=SPS_master
    #)
    #SPS_master=SPS
    #print(i)
    #print(SPS.spectra['model_min'].shape)
    #print(SPS.spectra['model_min'])
   # model_st = np.array(SPS.spectra['model_min'])
   # model_spectra[1,i,:] = model_st
#    print(model_st)
    #print(f'model_st stats: {np.median(model_st)} {np.min(model_st)} {np.max(model_st)}')
    #print(model_st.shape)
    #model_spectra[1,i,:]=SPS.spectra['model_min']
    print(f'### **** {i}/{ny} *****')


  res_spectra = model_spectra[0,:,:] - model_spectra[1,:,:] - model_spectra[6,:,:]
  l_smooth_spectra = res_spectra*0.0
  print(smooth_size,n_leg)
  for idx,res in enumerate(res_spectra): 
    smooth = median_filter(res, size=smooth_size)
    l_smooth = fit_legendre_polynomial(wave, smooth, n_leg)
    l_smooth_spectra[idx] = l_smooth
  model_spectra[2,:,:] = model_spectra[1,:,:] + model_spectra[6,:,:] + l_smooth_spectra
  model_spectra[3,:,:] = model_spectra[0,:,:] - (model_spectra[1,:,:] + l_smooth_spectra)
  model_spectra[4,:,:] = model_spectra[0,:,:] - model_spectra[2,:,:]
  model_spectra[5,:,:] = model_spectra[0,:,:] - model_spectra[6,:,:]
  model_spectra[8,:,:] = model_spectra[1,:,:] + model_spectra[7,:,:] + l_smooth_spectra

  #################################################################################
  # Model Patch
  #################################################################################


  res_spec = model_spectra[0,:,:]-(model_spectra[8,:,:])
  s_res_spec = res_spec.copy()
  smooth_spec = res_spec.copy()
  smooth_size = 21
  for idx,res in enumerate(res_spec): 
    smooth = median_filter(res, size=smooth_size)
    smooth_spec[idx] = smooth
    s_res_spec[idx] = res-smooth
  mask_NP_neg = model_spectra[6,:,:]<0
  NP_neg = model_spectra[6,:,:].copy()
  NP_neg[~mask_NP_neg] = 0  
  NP_pos = model_spectra[6,:,:].copy()
  NP_pos[mask_NP_neg] = 0
  model_spectra[1,:,:] = model_spectra[8,:,:]-model_spectra[7,:,:]+smooth_spec+NP_neg
  model_spectra[2,:,:] = model_spectra[8,:,:]+smooth_spec+NP_neg
  model_spectra[3,:,:] = model_spectra[0,:,:]-model_spectra[1,:,:]
  model_spectra[6,:,:] = NP_pos


  ##################################################################################
  # Writting the result
  ##################################################################################
  #dump_rss_output(out_file_fit=out_file_fit, wavelength=wl__w, model_spectra=model_spectra)

  fits_name = out_file_fit if out_file_fit.endswith(".gz") else out_file_fit+".gz"
  # hdr = fits.Header()
  h = {}
  h['CRPIX1'] = 1
  h['CRVAL1'] = wave[0]
  h['CDELT1'] = wave[1] - wave[0]
  h['NAME0'] = 'org_spec'
  h['NAME1'] = 'model_spec'
  h['NAME2'] = 'mod_joint_spec'
  h['NAME3'] = 'gas_spec'
  h['NAME4'] = 'res_joint_spec'
  h['NAME5'] = 'no_gas_spec'
  h['NAME6'] = 'gas_model_NP'
  h['NAME7'] = 'gas_model_PEK'
  h['NAME8'] = 'mod_joint_spec_PEK'
  h["FILENAME"] = fits_name
  array_to_fits(fits_name, model_spectra, overwrite=True)
  write_img_header(fits_name, list(h.keys()), list(h.values()))
  #  hdu_org.writeto(out_file_fit,overwrite=True)
  #sys.stdout = original_stdout
  print("#############################")
  print('# ALL DONE !!! ')
  print("#############################")
  
