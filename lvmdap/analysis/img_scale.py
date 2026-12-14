#
# Written by Min-Su Shin
# Department of Astrophysical Sciences, Princeton University
#
# You can freely use the code.
#

"""Scale image arrays for diagnostic displays.

The routines clip the input range and apply linear, logarithmic, square-root or other
intensity transforms.
"""

import numpy
import math


def sky_median_sig_clip(input_arr, sig_fract, percent_fract, max_iter=100):
	"""Estimating sky value for a given number of iterations

 The estimator uses the median to resist bright image outliers. Not called within lvmdap.

 @type input_arr: numpy array
 @param input_arr: image data array
 @type sig_fract: float
 @param sig_fract: fraction of sigma clipping
 @type percent_fract: float
 @param percent_fract: convergence fraction
 @type max_iter: max. of iterations
 @rtype: tuple
 @return: (sky value, number of iteration)

 Parameters
 ----------
 input_arr : array-like
     Image samples in their original intensity units.
 sig_fract : float
     Rejection threshold in standard deviations.
 percent_fract : float
     Relative change threshold for stopping sky estimation.
 max_iter : int
     Maximum number of rejection passes. Defaults to ``100``.

 Returns
 -------
 tuple
     Clipped sky level in image units and iteration count.
 """
	work_arr = numpy.ravel(input_arr)
	old_sky = numpy.median(work_arr)
	sig = work_arr.std()
	upper_limit = old_sky + sig_fract * sig
	lower_limit = old_sky - sig_fract * sig
	indices = numpy.where((work_arr < upper_limit) & (work_arr > lower_limit))
	work_arr = work_arr[indices]
	new_sky = numpy.median(work_arr)
	iteration = 0
	while ((math.fabs(old_sky - new_sky)/new_sky) > percent_fract) and (iteration < max_iter):
		iteration += 1
		old_sky = new_sky
		sig = work_arr.std()
		upper_limit = old_sky + sig_fract * sig
		lower_limit = old_sky - sig_fract * sig
		indices = numpy.where((work_arr < upper_limit) & (work_arr > lower_limit))
		work_arr = work_arr[indices]
		new_sky = numpy.median(work_arr)
	return (new_sky, iteration)


def sky_mean_sig_clip(input_arr, sig_fract, percent_fract, max_iter=100):
	"""Estimating sky value for a given number of iterations

 The estimator updates the mean after rejecting outlying intensities. Not called within
 lvmdap.

 @type input_arr: numpy array
 @param input_arr: image data array
 @type sig_fract: float
 @param sig_fract: fraction of sigma clipping
 @type percent_fract: float
 @param percent_fract: convergence fraction
 @type max_iter: max. of iterations
 @rtype: tuple
 @return: (sky value, number of iteration)

 Parameters
 ----------
 input_arr : array-like
     Image samples in their original intensity units.
 sig_fract : float
     Rejection threshold in standard deviations.
 percent_fract : float
     Relative change threshold for stopping sky estimation.
 max_iter : int
     Maximum number of rejection passes. Defaults to ``100``.

 Returns
 -------
 tuple
     Clipped sky level in image units and iteration count.
 """
	work_arr = numpy.ravel(input_arr)
	old_sky = numpy.mean(work_arr)
	sig = work_arr.std()
	upper_limit = old_sky + sig_fract * sig
	lower_limit = old_sky - sig_fract * sig
	indices = numpy.where((work_arr < upper_limit) & (work_arr > lower_limit))
	work_arr = work_arr[indices]
	new_sky = numpy.mean(work_arr)
	iteration = 0
	while ((math.fabs(old_sky - new_sky)/new_sky) > percent_fract) and (iteration < max_iter):
		iteration += 1
		old_sky = new_sky
		sig = work_arr.std()
		upper_limit = old_sky + sig_fract * sig
		lower_limit = old_sky - sig_fract * sig
		indices = numpy.where((work_arr < upper_limit) & (work_arr > lower_limit))
		work_arr = work_arr[indices]
		new_sky = numpy.mean(work_arr)
	return (new_sky, iteration)


def linear(inputArray, scale_min=None, scale_max=None):
	"""Performs linear scaling of the input numpy array.

 The linear stretch maps the chosen intensity interval to the display range. Not called
 within lvmdap.

 @type inputArray: numpy array
 @param inputArray: image data array
 @type scale_min: float
 @param scale_min: minimum data value
 @type scale_max: float
 @param scale_max: maximum data value
 @rtype: numpy array
 @return: image data array

 Parameters
 ----------
 inputArray : array-like
     Image samples in their original intensity units.
 scale_min : float
     Intensity mapped to the lower display limit. Defaults to ``None``.
 scale_max : float
     Intensity mapped to the upper display limit. Defaults to ``None``.

 Returns
 -------
 array-like
     Display intensities with the same shape as the input image.
 """
	# print "img_scale : linear"
	imageData = numpy.array(inputArray, copy=True)

	if scale_min == None:
		scale_min = imageData.min()
	if scale_max == None:
		scale_max = imageData.max()

	imageData = imageData.clip(min=scale_min, max=scale_max)
	imageData = (imageData - scale_min) / (scale_max - scale_min)
	indices = numpy.where(imageData < 0)
	imageData[indices] = 0.0
	indices = numpy.where(imageData > 1)
	imageData[indices] = 1.0

	return imageData


def sqrt(inputArray, scale_min=None, scale_max=None):
	"""Performs sqrt scaling of the input numpy array.

 The RGB image builder stretches each color channel independently before assembling the
 image.

 @type inputArray: numpy array
 @param inputArray: image data array
 @type scale_min: float
 @param scale_min: minimum data value
 @type scale_max: float
 @param scale_max: maximum data value
 @rtype: numpy array
 @return: image data array

 Parameters
 ----------
 inputArray : array-like
     Image samples in their original intensity units.
 scale_min : float
     Intensity mapped to the lower display limit. Defaults to ``None``.
 scale_max : float
     Intensity mapped to the upper display limit. Defaults to ``None``.

 Returns
 -------
 array-like
     Display intensities with the same shape as the input image.
 """

	# print "img_scale : sqrt"
	imageData = numpy.array(inputArray, copy=True)

	if scale_min == None:
		scale_min = imageData.min()
	if scale_max == None:
		scale_max = imageData.max()

	imageData = imageData.clip(min=scale_min, max=scale_max)
	imageData = imageData - scale_min
	indices = numpy.where(imageData < 0)
	imageData[indices] = 0.0
	imageData = numpy.sqrt(imageData)
	imageData = imageData / math.sqrt(scale_max - scale_min)

	return imageData


def log(inputArray, scale_min=None, scale_max=None):
	"""Performs log10 scaling of the input numpy array.

 The logarithmic stretch compresses the dynamic range above the lower cutoff. Not called
 within lvmdap.

 @type inputArray: numpy array
 @param inputArray: image data array
 @type scale_min: float
 @param scale_min: minimum data value
 @type scale_max: float
 @param scale_max: maximum data value
 @rtype: numpy array
 @return: image data array

 Parameters
 ----------
 inputArray : array-like
     Image samples in their original intensity units.
 scale_min : float
     Intensity mapped to the lower display limit. Defaults to ``None``.
 scale_max : float
     Intensity mapped to the upper display limit. Defaults to ``None``.

 Returns
 -------
 array-like
     Display intensities with the same shape as the input image.

 Notes
 -----
 May print progress, diagnostics, or the result to the terminal.
 """

	# print "img_scale : log"
	imageData = numpy.array(inputArray, copy=True)

	if scale_min == None:
		scale_min = imageData.min()
	if scale_max == None:
		scale_max = imageData.max()
	factor = math.log10(scale_max - scale_min)
	indices0 = numpy.where(imageData < scale_min)
	indices1 = numpy.where((imageData >= scale_min) & (imageData <= scale_max))
	indices2 = numpy.where(imageData > scale_max)
	imageData[indices0] = 0.0
	imageData[indices2] = 1.0
	try:
		imageData[indices1] = numpy.log10(imageData[indices1])/factor
	except:
		print("Error on math.log10 for ", (imageData[indices1] - scale_min))

	return imageData


def asinh(inputArray, scale_min=None, scale_max=None, non_linear=2.0):
	"""Performs asinh scaling of the input numpy array.

 The inverse hyperbolic sine stretch retains contrast near zero. Not called within lvmdap.

 @type inputArray: numpy array
 @param inputArray: image data array
 @type scale_min: float
 @param scale_min: minimum data value
 @type scale_max: float
 @param scale_max: maximum data value
 @type non_linear: float
 @param non_linear: non-linearity factor
 @rtype: numpy array
 @return: image data array

 Parameters
 ----------
 inputArray : array-like
     Image samples in their original intensity units.
 scale_min : float
     Intensity mapped to the lower display limit. Defaults to ``None``.
 scale_max : float
     Intensity mapped to the upper display limit. Defaults to ``None``.
 non_linear : float
     Intensity scale for the transition to logarithmic stretching. Defaults to ``2.0``.

 Returns
 -------
 array-like
     Display intensities with the same shape as the input image.
 """

	# print "img_scale : asinh"
	imageData = numpy.array(inputArray, copy=True)

	if scale_min == None:
		scale_min = imageData.min()
	if scale_max == None:
		scale_max = imageData.max()
	factor = numpy.arcsinh((scale_max - scale_min)/non_linear)
	indices0 = numpy.where(imageData < scale_min)
	indices1 = numpy.where((imageData >= scale_min) & (imageData <= scale_max))
	indices2 = numpy.where(imageData > scale_max)
	imageData[indices0] = 0.0
	imageData[indices2] = 1.0
	imageData[indices1] = numpy.arcsinh((imageData[indices1] -
                                      scale_min)/non_linear)/factor

	return imageData
