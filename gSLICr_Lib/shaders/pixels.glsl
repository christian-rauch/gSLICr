// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// Access to the pixels in the color space of the segmentation. The conversion to
// RGB and XYZ is cheaper than reading converted pixels, which are four times larger.

// RGBA with 8 bit per channel, red is in the lowest byte
layout(std430, binding = 0) readonly buffer SourceImg { uint source_img[]; };
// result of cvt_img_space.comp, bound instead for CIELAB
layout(std430, binding = 0) readonly buffer CvtImg { vec4 cvt_img[]; };

vec3 convert_rgb(vec3 rgb) { return color_space == XYZ ? rgb2xyz(rgb) : rgb; }
