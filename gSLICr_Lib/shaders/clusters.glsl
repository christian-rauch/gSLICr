// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// Sums of the pixels of every superpixel. Integers are used, so that the result is
// exact and does not depend on the order in which the GPU adds the pixels.

// colors of RGB and XYZ are summed up as 8 bit RGB, CIELAB as fixed point numbers
// with an offset, because a and b can be negative
const float lab_scale = 65536.0f;
const int lab_offset = 128;

// indices of the sums, 'high' are the upper 16 bit of sums that may exceed 32 bit
const int SUM_COLOR = 0;
const int SUM_COUNT = 3;
const int SUM_POS = 4;
const int SUM_POS_HIGH = 6;
const int SUM_COLOR_HIGH = 8;
const int NO_SUMS = 11;	// 'no_sums' in engines/gSLICr_seg_engine_Vulkan.cpp

layout(std430, binding = 2) buffer ClusterSums { uint cluster_sums[]; };

// positions are relative to the 3x3 superpixel search window
ivec2 window_origin(ivec2 spixel) { return (spixel - 1) * spixel_size; }
