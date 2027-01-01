// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// tests of the functions shared between the CPU and the CUDA kernels

#include <vector>

#include <gtest/gtest.h>

#include "gSLICr_Lib/engines/gSLICr_seg_engine_shared.h"

using namespace gSLICr;
using gSLICr::objects::spixel_info;

// the colour conversions read the channels in order x: red, y: green, z: blue
static Vector4u rgb(uchar r, uchar g, uchar b) { return Vector4u(r, g, b, 0); }

TEST(ColourConversion, XYZBlackAndWhite)
{
	Vector4f out;
	rgb2xyz(rgb(0, 0, 0), out);
	EXPECT_FLOAT_EQ(out.x, 0.0f);
	EXPECT_FLOAT_EQ(out.y, 0.0f);
	EXPECT_FLOAT_EQ(out.z, 0.0f);

	// D65 reference white
	rgb2xyz(rgb(255, 255, 255), out);
	EXPECT_NEAR(out.x, 0.950456f, 1e-3f);
	EXPECT_NEAR(out.y, 1.0f, 1e-3f);
	EXPECT_NEAR(out.z, 1.088754f, 1e-3f);
}

TEST(ColourConversion, XYZChannelOrder)
{
	Vector4f red, blue;
	rgb2xyz(rgb(255, 0, 0), red);
	rgb2xyz(rgb(0, 0, 255), blue);
	EXPECT_NEAR(red.x, 0.412453f, 1e-3f);
	EXPECT_NEAR(red.y, 0.212671f, 1e-3f);
	EXPECT_NEAR(red.z, 0.019334f, 1e-3f);
	EXPECT_NEAR(blue.x, 0.180423f, 1e-3f);
	EXPECT_NEAR(blue.y, 0.072169f, 1e-3f);
	EXPECT_NEAR(blue.z, 0.950227f, 1e-3f);
}

TEST(ColourConversion, CIELab)
{
	Vector4f out;

	rgb2CIELab(rgb(0, 0, 0), out);
	EXPECT_NEAR(out.x, 0.0f, 1e-3f);
	EXPECT_NEAR(out.y, 0.0f, 1e-3f);
	EXPECT_NEAR(out.z, 0.0f, 1e-3f);

	rgb2CIELab(rgb(255, 255, 255), out);
	EXPECT_NEAR(out.x, 100.0f, 0.1f);
	EXPECT_NEAR(out.y, 0.0f, 0.1f);
	EXPECT_NEAR(out.z, 0.0f, 0.1f);

	rgb2CIELab(rgb(255, 0, 0), out);
	EXPECT_NEAR(out.x, 53.24f, 0.1f);
	EXPECT_NEAR(out.y, 80.09f, 0.1f);
	EXPECT_NEAR(out.z, 67.20f, 0.1f);

	// dark grey uses the linear part of the conversion
	rgb2CIELab(rgb(2, 2, 2), out);
	EXPECT_NEAR(out.x, 903.3f * (2 * 0.0039216f), 0.01f);
	EXPECT_NEAR(out.y, 0.0f, 0.01f);
	EXPECT_NEAR(out.z, 0.0f, 0.01f);
}

// the compiler may round differently in each inlined copy of a function
static void expect_near(const Vector4f& a, const Vector4f& b, float tolerance)
{
	EXPECT_NEAR(a.x, b.x, tolerance);
	EXPECT_NEAR(a.y, b.y, tolerance);
	EXPECT_NEAR(a.z, b.z, tolerance);
}

TEST(ColourConversion, ConvertImageSpace)
{
	const Vector2i size(2, 1);
	const Vector4u in[2] = { rgb(10, 20, 30), rgb(255, 255, 255) };
	Vector4f out[2];

	for (int x = 0; x < 2; x++) cvt_img_space_shared(in, out, size, x, 0, RGB);
	EXPECT_FLOAT_EQ(out[0].x, 10.0f);
	EXPECT_FLOAT_EQ(out[0].y, 20.0f);
	EXPECT_FLOAT_EQ(out[0].z, 30.0f);

	Vector4f expected;
	for (int x = 0; x < 2; x++) cvt_img_space_shared(in, out, size, x, 0, XYZ);
	rgb2xyz(in[1], expected);
	expect_near(out[1], expected, 1e-6f);

	for (int x = 0; x < 2; x++) cvt_img_space_shared(in, out, size, x, 0, CIELAB);
	rgb2CIELab(in[1], expected);
	expect_near(out[1], expected, 1e-3f);
}

TEST(Clustering, InitClusterCenters)
{
	// 10x6 image with superpixel size 4: centres of the last row and column are clamped
	const Vector2i img_size(10, 6);
	const Vector2i map_size(3, 2);
	const int spixel_size = 4;

	std::vector<Vector4f> img(img_size.x * img_size.y);
	for (size_t i = 0; i < img.size(); i++) img[i] = Vector4f((float)i);

	std::vector<spixel_info> spixels(map_size.x * map_size.y);
	for (int y = 0; y < map_size.y; y++)
		for (int x = 0; x < map_size.x; x++)
			init_cluster_centers_shared(img.data(), spixels.data(), map_size, img_size, spixel_size, x, y);

	EXPECT_EQ(spixels[0].id, 0);
	EXPECT_EQ(spixels[0].center, Vector2f(2, 2));
	EXPECT_EQ(spixels[0].color_info, img[2 * img_size.x + 2]);
	EXPECT_EQ(spixels[0].no_pixels, 0);

	EXPECT_EQ(spixels[2].id, 2);
	EXPECT_EQ(spixels[2].center, Vector2f(9, 2));  // (2*4 + 10) / 2

	EXPECT_EQ(spixels[4].id, 4);
	EXPECT_EQ(spixels[4].center, Vector2f(6, 5));  // (1*4 + 6) / 2
	EXPECT_EQ(spixels[4].color_info, img[5 * img_size.x + 6]);
}

TEST(Clustering, SearchWindowBlocks)
{
	for (int spixel_size = 6; spixel_size <= 64; spixel_size++)
	{
		const int no_blocks = search_window_blocks_per_line(spixel_size);
		// the blocks cover the window of 3x3 superpixels without a spare block
		EXPECT_GE(no_blocks * BLOCK_DIM, 3 * spixel_size) << "superpixel size " << spixel_size;
		EXPECT_LT((no_blocks - 1) * BLOCK_DIM, 3 * spixel_size) << "superpixel size " << spixel_size;
	}
	EXPECT_EQ(search_window_blocks_per_line(16), 3);
	EXPECT_EQ(search_window_blocks_per_line(20), 4);
}

TEST(Clustering, SlicDistance)
{
	spixel_info center;
	center.center = Vector2f(3, 4);
	center.color_info = Vector4f(1, 2, 3, 0);

	EXPECT_FLOAT_EQ(compute_slic_distance(Vector4f(1, 2, 3, 0), 3, 4, center, 0.6f, 1.0f, 1.0f), 0.0f);

	// colour distance 1^2 + 2^2 + 2^2 = 9, spatial distance 3^2 + 4^2 = 25
	const float d = compute_slic_distance(Vector4f(2, 4, 5, 0), 0, 0, center, 0.5f, 2.0f, 3.0f);
	EXPECT_FLOAT_EQ(d, sqrtf(9 * 3.0f + 0.5f * 25 * 2.0f));
}

TEST(Clustering, FindCenterAssociation)
{
	// two superpixels of size 4 side by side, the left one dark, the right one bright
	const Vector2i img_size(8, 4);
	const Vector2i map_size(2, 1);
	const int spixel_size = 4;

	std::vector<Vector4f> img(img_size.x * img_size.y);
	for (int y = 0; y < img_size.y; y++)
		for (int x = 0; x < img_size.x; x++)
			// the bright region reaches one column into the left superpixel
			img[y * img_size.x + x] = Vector4f(x >= 3 ? 1.0f : 0.0f);

	std::vector<spixel_info> spixels(2);
	spixels[0].id = 0; spixels[0].center = Vector2f(1.5f, 1.5f); spixels[0].color_info = Vector4f(0.0f);
	spixels[1].id = 1; spixels[1].center = Vector2f(5.5f, 1.5f); spixels[1].color_info = Vector4f(1.0f);

	std::vector<int> labels(img.size(), -1);
	for (int y = 0; y < img_size.y; y++)
		for (int x = 0; x < img_size.x; x++)
			find_center_association_shared(img.data(), spixels.data(), labels.data(), map_size, img_size, spixel_size, 0.6f, x, y, 0.01f, 1.0f);

	for (int y = 0; y < img_size.y; y++)
		for (int x = 0; x < img_size.x; x++)
			EXPECT_EQ(labels[y * img_size.x + x], x >= 3 ? 1 : 0) << "at " << x << "," << y;
}

TEST(Clustering, FinalizeReduction)
{
	const Vector2i map_size(2, 1);
	const int no_blocks = 2;

	std::vector<spixel_info> accum(map_size.x * no_blocks);
	accum[0].center = Vector2f(2, 4); accum[0].color_info = Vector4f(1, 2, 3, 0); accum[0].no_pixels = 1;
	accum[1].center = Vector2f(4, 8); accum[1].color_info = Vector4f(5, 6, 7, 0); accum[1].no_pixels = 3;
	for (int i = 2; i < 4; i++) { accum[i].center = Vector2f(0, 0); accum[i].color_info = Vector4f(0.0f); accum[i].no_pixels = 0; }

	std::vector<spixel_info> spixels(2);
	spixels[1].center = Vector2f(9, 9);
	for (int x = 0; x < map_size.x; x++) finalize_reduction_result_shared(accum.data(), spixels.data(), map_size, no_blocks, x, 0);

	EXPECT_EQ(spixels[0].no_pixels, 4);
	EXPECT_EQ(spixels[0].center, Vector2f(1.5f, 3.0f));
	EXPECT_EQ(spixels[0].color_info, Vector4f(1.5f, 2.0f, 2.5f, 0.0f));

	// empty superpixels are reset without dividing by zero
	EXPECT_EQ(spixels[1].no_pixels, 0);
	EXPECT_EQ(spixels[1].center, Vector2f(0, 0));
	EXPECT_EQ(spixels[1].color_info, Vector4f(0.0f));
}

TEST(Connectivity, SuppressIsolatedLabel)
{
	const Vector2i img_size(7, 7);
	std::vector<int> in(img_size.x * img_size.y, 1);
	in[3 * img_size.x + 3] = 2;  // isolated pixel in the interior
	in[0] = 3;                   // isolated pixel at the boundary

	std::vector<int> out(in.size(), -1);
	for (int y = 0; y < img_size.y; y++)
		for (int x = 0; x < img_size.x; x++)
			supress_local_lable(in.data(), out.data(), img_size, x, y);

	EXPECT_EQ(out[3 * img_size.x + 3], 1);
	EXPECT_EQ(out[0], 3);
	for (size_t i = 1; i < out.size(); i++) EXPECT_EQ(out[i], 1);
}

TEST(Connectivity, KeepLargeRegion)
{
	// a 4x4 region of label 2 has fewer than 16 differing neighbours in its interior
	const Vector2i img_size(9, 9);
	std::vector<int> in(img_size.x * img_size.y, 1);
	for (int y = 3; y <= 6; y++) for (int x = 3; x <= 6; x++) in[y * img_size.x + x] = 2;

	std::vector<int> out(in.size(), -1);
	supress_local_lable(in.data(), out.data(), img_size, 4, 4);
	EXPECT_EQ(out[4 * img_size.x + 4], 2);
	// the corner of the region is dominated by label 1
	supress_local_lable(in.data(), out.data(), img_size, 3, 3);
	EXPECT_EQ(out[3 * img_size.x + 3], 1);
}

TEST(Drawing, SuperpixelBoundary)
{
	const Vector2i img_size(6, 3);
	const int labels[] = {
		0, 0, 0, 1, 1, 1,
		0, 0, 0, 1, 1, 1,
		0, 0, 0, 1, 1, 1,
	};
	std::vector<Vector4u> src(img_size.x * img_size.y, Vector4u(10, 20, 30, 40));
	std::vector<Vector4u> out(src.size(), Vector4u(0, 0, 0, 0));

	for (int x = 1; x < img_size.x - 1; x++)
		draw_superpixel_boundry_shared(labels, src.data(), out.data(), img_size, x, 1);

	EXPECT_EQ(out[1 * 6 + 1], src[1 * 6 + 1]);
	EXPECT_EQ(out[1 * 6 + 2], Vector4u(255, 0, 0, 0));
	EXPECT_EQ(out[1 * 6 + 3], Vector4u(255, 0, 0, 0));
	EXPECT_EQ(out[1 * 6 + 4], src[1 * 6 + 4]);
}
