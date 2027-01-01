// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// Declarations shared by all compute shaders. The shaders implement the same
// algorithm as the host functions in engines/gSLICr_seg_engine_shared.h, which
// serve as the reference in the unit tests. Keep both in sync.

// Results that depend on products and sums are declared 'precise'. Otherwise,
// drivers may fuse multiplications and additions, which changes the rounding
// and thereby the labels of some pixels between GPUs.

// work group size, has to match BLOCK_DIM in gSLICr_defines.h
#define BLOCK_DIM 16
layout(local_size_x = BLOCK_DIM, local_size_y = BLOCK_DIM, local_size_z = 1) in;

// COLOR_SPACE in gSLICr_defines.h
#define CIELAB 0
#define XYZ 1
#define RGB 2

// 'shader_params' in engines/gSLICr_seg_engine_Vulkan.cpp
layout(push_constant) uniform Params
{
	ivec2 img_size;
	ivec2 map_size;
	int spixel_size;
	int no_blocks_per_line;
	int no_blocks_per_spixel;
	int color_space;
	float weight;
	float max_xy_dist;
	float max_color_dist;
};

// 'spixel_info' in objects/gSLICr_spixel_info.h. The vectors are stored as
// scalar arrays because std430 would align a vec4 to 16 bytes.
struct spixel_info
{
	float center[2];
	float color_info[4];
	int id;
	int no_pixels;
};

vec2 get_center(spixel_info s) { return vec2(s.center[0], s.center[1]); }
vec4 get_color(spixel_info s) { return vec4(s.color_info[0], s.color_info[1], s.color_info[2], s.color_info[3]); }

// Vulkan allows small errors in divisions and square roots, which differ between
// GPUs. div_exact and sqrt_exact correct the result by the exact remainder.

// x - a * b for a * b close to x. Uses Dekker's product, because only additions,
// subtractions and multiplications are correctly rounded. fma() may not be fused.
float product_remainder(float x, float a, float b)
{
	precise float ca = 4097.0f * a;
	precise float a_hi = ca - (ca - a);
	precise float a_lo = a - a_hi;
	precise float cb = 4097.0f * b;
	precise float b_hi = cb - (cb - b);
	precise float b_lo = b - b_hi;
	precise float product = a * b;
	precise float error = ((a_hi * b_hi - product) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
	precise float remainder = (x - product) - error;
	return remainder;
}

float div_exact(float a, float b)
{
	const float q = a / b;
	precise float result = q + product_remainder(a, q, b) / b;
	return result;
}

float sqrt_exact(float x)
{
	if (x <= 0.0f) return 0.0f;
	const float s = sqrt(x);
	precise float result = s + product_remainder(x, s, s) / (2.0f * s);
	return result;
}

float[2] to_array(vec2 v) { return float[2](v.x, v.y); }
float[4] to_array(vec4 v) { return float[4](v.x, v.y, v.z, v.w); }
