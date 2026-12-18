..
  # SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  # SPDX-License-Identifier: Apache-2.0
  #
  # Licensed under the Apache License, Version 2.0 (the "License");
  # you may not use this file except in compliance with the License.
  # You may obtain a copy of the License at
  #
  # http://www.apache.org/licenses/LICENSE-2.0
  #
  # Unless required by applicable law or agreed to in writing, software
  # distributed under the License is distributed on an "AS IS" BASIS,
  # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  # See the License for the specific language governing permissions and
  # limitations under the License.

Operators
=========

.. cvcuda-autofunction:: cvcuda.adaptivethreshold

.. cvcuda-autofunction:: cvcuda.adaptivethreshold_into

.. cvcuda-autofunction:: cvcuda.adjust_hue

.. cvcuda-autofunction:: cvcuda.adjust_hue_into

.. cvcuda-autofunction:: cvcuda.adjust_saturation

.. cvcuda-autofunction:: cvcuda.adjust_saturation_into

.. cvcuda-autofunction:: cvcuda.adjust_sharpness

.. cvcuda-autofunction:: cvcuda.adjust_sharpness_into

.. cvcuda-autofunction:: cvcuda.adjust_contrast

.. cvcuda-autofunction:: cvcuda.adjust_contrast_into

.. cvcuda-autofunction:: cvcuda.advcvtcolor

.. cvcuda-autofunction:: cvcuda.advcvtcolor_into

.. cvcuda-autofunction:: cvcuda.alpha_composite

.. cvcuda-autofunction:: cvcuda.alpha_composite_into

.. cvcuda-autofunction:: cvcuda.autocontrast

.. cvcuda-autofunction:: cvcuda.autocontrast_into

.. cvcuda-autofunction:: cvcuda.averageblur

.. cvcuda-autofunction:: cvcuda.averageblur_into

.. cvcuda-autofunction:: cvcuda.bilateral_filter

.. cvcuda-autofunction:: cvcuda.bilateral_filter_into

.. cvcuda-autofunction:: cvcuda.bndbox

.. cvcuda-autofunction:: cvcuda.bndbox_into

.. cvcuda-autofunction:: cvcuda.boxblur

.. cvcuda-autofunction:: cvcuda.boxblur_into

.. cvcuda-autofunction:: cvcuda.brightness_contrast

.. cvcuda-autofunction:: cvcuda.brightness_contrast_into

.. cvcuda-autofunction:: cvcuda.center_crop

.. cvcuda-autofunction:: cvcuda.center_crop_into

.. cvcuda-autofunction:: cvcuda.channelreorder

.. cvcuda-autofunction:: cvcuda.channelreorder_into

.. cvcuda-autofunction:: cvcuda.clahe

.. cvcuda-autofunction:: cvcuda.clahe_into

.. cvcuda-autofunction:: cvcuda.color_twist

.. cvcuda-autofunction:: cvcuda.color_twist_into

.. cvcuda-autofunction:: cvcuda.composite

.. cvcuda-autofunction:: cvcuda.composite_into

.. cvcuda-autofunction:: cvcuda.conv2d

.. cvcuda-autofunction:: cvcuda.conv2d_into

.. cvcuda-autofunction:: cvcuda.convertto

.. cvcuda-autofunction:: cvcuda.convertto_into

.. cvcuda-autofunction:: cvcuda.copymakeborder

.. cvcuda-autofunction:: cvcuda.copymakeborder_into

.. cvcuda-autofunction:: cvcuda.copymakeborderstack

.. cvcuda-autofunction:: cvcuda.copymakeborderstack_into

.. cvcuda-autofunction:: cvcuda.crop_flip_normalize_reformat

.. cvcuda-autofunction:: cvcuda.crop_flip_normalize_reformat_into

.. cvcuda-autofunction:: cvcuda.customcrop

.. cvcuda-autofunction:: cvcuda.customcrop_into

.. cvcuda-autofunction:: cvcuda.cvtcolor

.. cvcuda-autofunction:: cvcuda.cvtcolor_into

.. cvcuda-autofunction:: cvcuda.debayer

.. cvcuda-autofunction:: cvcuda.debayer_into

.. cvcuda-autofunction:: cvcuda.elastic

.. cvcuda-autofunction:: cvcuda.elastic_into

.. cvcuda-autofunction:: cvcuda.erase

.. cvcuda-autofunction:: cvcuda.erase_into

.. cvcuda-autofunction:: cvcuda.findhomography

.. cvcuda-autofunction:: cvcuda.findhomography_into

.. cvcuda-autofunction:: cvcuda.findhomography_into_with_op

.. cvcuda-autofunction:: cvcuda.get_findhomography_operator

.. cvcuda-autofunction:: cvcuda.flip

.. cvcuda-autofunction:: cvcuda.flip_into

.. cvcuda-autofunction:: cvcuda.gamma_contrast

.. cvcuda-autofunction:: cvcuda.gamma_contrast_into

.. cvcuda-autofunction:: cvcuda.gaussian

.. cvcuda-autofunction:: cvcuda.gaussian_into

.. cvcuda-autofunction:: cvcuda.gaussiannoise

.. cvcuda-autofunction:: cvcuda.gaussiannoise_into

.. cvcuda-autofunction:: cvcuda.histogram

.. cvcuda-autofunction:: cvcuda.histogram_into

.. cvcuda-autofunction:: cvcuda.histogrameq

.. cvcuda-autofunction:: cvcuda.histogrameq_into

.. cvcuda-autofunction:: cvcuda.hq_resize

.. cvcuda-autofunction:: cvcuda.hq_resize_into

.. cvcuda-autofunction:: cvcuda.inpaint

.. cvcuda-autofunction:: cvcuda.inpaint_into

.. cvcuda-autofunction:: cvcuda.invert

.. cvcuda-autofunction:: cvcuda.invert_into

.. cvcuda-autofunction:: cvcuda.joint_bilateral_filter

.. cvcuda-autofunction:: cvcuda.joint_bilateral_filter_into

.. cvcuda-autofunction:: cvcuda.jpeg_compression_distortion

.. cvcuda-autofunction:: cvcuda.jpeg_compression_distortion_into

.. cvcuda-autofunction:: cvcuda.label

.. cvcuda-autofunction:: cvcuda.label_into

.. cvcuda-autofunction:: cvcuda.laplacian

.. cvcuda-autofunction:: cvcuda.laplacian_into

.. cvcuda-autofunction:: cvcuda.lut

.. cvcuda-autofunction:: cvcuda.lut_into

.. cvcuda-autofunction:: cvcuda.match

.. cvcuda-autofunction:: cvcuda.match_into

.. cvcuda-autofunction:: cvcuda.max_loc

.. cvcuda-autofunction:: cvcuda.max_loc_into

.. cvcuda-autofunction:: cvcuda.median_blur

.. cvcuda-autofunction:: cvcuda.median_blur_into

``merge`` and ``merge_into`` accept either sequences of single-channel tensors or
sequences of single-channel ``ImageBatchVarShape`` objects. The tensor overload
retains its optional ``layout`` argument. Allocating an image batch instead
requires an explicit keyword-only ``format`` (for example,
``cvcuda.merge(bands, format=cvcuda.Format.RGB8)``); the format specifies
interleaved or full-resolution planar storage, not a color conversion.
``merge_into`` uses the preallocated destination's format.

.. cvcuda-autofunction:: cvcuda.merge

.. cvcuda-autofunction:: cvcuda.merge_into

.. cvcuda-autofunction:: cvcuda.minarearect

.. cvcuda-autofunction:: cvcuda.minarearect_into

.. cvcuda-autofunction:: cvcuda.min_loc

.. cvcuda-autofunction:: cvcuda.min_loc_into

.. cvcuda-autofunction:: cvcuda.min_max_loc

.. cvcuda-autofunction:: cvcuda.min_max_loc_into

.. cvcuda-autofunction:: cvcuda.morphology

.. cvcuda-autofunction:: cvcuda.morphology_into

.. cvcuda-autofunction:: cvcuda.nms

.. cvcuda-autofunction:: cvcuda.nms_into

.. cvcuda-autofunction:: cvcuda.normalize

.. cvcuda-autofunction:: cvcuda.normalize_into

.. cvcuda-autofunction:: cvcuda.osd

.. cvcuda-autofunction:: cvcuda.osd_into

.. cvcuda-autofunction:: cvcuda.padandstack

.. cvcuda-autofunction:: cvcuda.padandstack_into

.. cvcuda-autofunction:: cvcuda.paste

.. cvcuda-autofunction:: cvcuda.paste_into

.. cvcuda-autofunction:: cvcuda.pillowresize

.. cvcuda-autofunction:: cvcuda.pillowresize_into

.. cvcuda-autofunction:: cvcuda.posterize

.. cvcuda-autofunction:: cvcuda.posterize_into

.. cvcuda-autofunction:: cvcuda.random_resized_crop

.. cvcuda-autofunction:: cvcuda.random_resized_crop_into

.. cvcuda-autofunction:: cvcuda.reformat

.. cvcuda-autofunction:: cvcuda.reformat_into

.. cvcuda-autofunction:: cvcuda.remap

.. cvcuda-autofunction:: cvcuda.remap_into

.. cvcuda-autofunction:: cvcuda.resize

.. cvcuda-autofunction:: cvcuda.resize_into

.. cvcuda-autofunction:: cvcuda.resize_crop_convert_reformat

.. cvcuda-autofunction:: cvcuda.resize_crop_convert_reformat_into

.. cvcuda-autofunction:: cvcuda.rotate

.. cvcuda-autofunction:: cvcuda.rotate_into

.. cvcuda-autofunction:: cvcuda.sift

.. cvcuda-autofunction:: cvcuda.sift_into

.. cvcuda-autofunction:: cvcuda.solarize

.. cvcuda-autofunction:: cvcuda.solarize_into

.. cvcuda-autofunction:: cvcuda.split

.. cvcuda-autofunction:: cvcuda.split_into

.. cvcuda-autofunction:: cvcuda.stack

.. cvcuda-autofunction:: cvcuda.stack_into

.. cvcuda-autofunction:: cvcuda.threshold

.. cvcuda-autofunction:: cvcuda.threshold_into

.. cvcuda-autofunction:: cvcuda.tvresize

.. cvcuda-autofunction:: cvcuda.tvresize_into

.. cvcuda-autofunction:: cvcuda.warp_affine

.. cvcuda-autofunction:: cvcuda.warp_affine_into

.. cvcuda-autofunction:: cvcuda.warp_perspective

.. cvcuda-autofunction:: cvcuda.warp_perspective_into
