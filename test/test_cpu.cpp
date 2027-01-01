// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// segmentation of the test images by the CPU implementation of the GPU pipeline

#include <set>

#include <gtest/gtest.h>

#include "cpu_slic.h"
#include "test_utils.h"

using namespace gslicr_test;

// fraction of pixels that may differ from the reference masks, e.g. due to
// different floating point contraction on other CPUs and compilers
static const double max_mismatch_ratio = 0.01;

class CPUSegmentation : public ::testing::TestWithParam<segmentation_param>
{
protected:
	void SetUp() override
	{
		const std::string image_path = test_images().at(std::get<0>(GetParam())).path;
		image = cv::imread(image_path, cv::IMREAD_COLOR);
		ASSERT_FALSE(image.empty()) << "cannot read " << image_path;
		pixels = to_uchar4(image);
	}

	cv::Mat image;
	std::vector<gSLICr::Vector4u> pixels;
};

TEST_P(CPUSegmentation, MatchesReference)
{
	const named_settings config = test_configurations(image.cols, image.rows).at(std::get<1>(GetParam()));

	cpu_slic slic(config.settings);
	slic.perform_segmentation(pixels.data());

	const cv::Mat labels = labels_to_mat(slic.idx_img.data(), image.cols, image.rows);

	// every superpixel label is valid and most superpixels are used
	std::set<int> used(slic.idx_img.begin(), slic.idx_img.end());
	const int no_spixels = slic.map_size.x * slic.map_size.y;
	EXPECT_GE(*used.begin(), 0);
	EXPECT_LT(*used.rbegin(), no_spixels);
	EXPECT_GT(used.size(), 0.9 * no_spixels);

	const std::string reference_path = reference_mask_path(GetParam());
	if (update_reference())
	{
		ASSERT_TRUE(cv::imwrite(reference_path, labels));
		GTEST_SKIP() << "updated " << reference_path;
	}

	const cv::Mat reference = cv::imread(reference_path, cv::IMREAD_UNCHANGED);
	ASSERT_FALSE(reference.empty()) << "cannot read " << reference_path;
	ASSERT_EQ(reference.type(), CV_16UC1);
	ASSERT_EQ(reference.size(), labels.size());

	const int mismatches = count_mismatches(labels, reference);
	RecordProperty("mismatches", mismatches);
	std::cout << param_name(GetParam()) << ": " << mismatches << " pixels differ from reference" << std::endl;
	EXPECT_LE(mismatches, max_mismatch_ratio * labels.total());
}

TEST_P(CPUSegmentation, DrawBoundaries)
{
	const named_settings config = test_configurations(image.cols, image.rows).at(std::get<1>(GetParam()));

	cpu_slic slic(config.settings);
	slic.perform_segmentation(pixels.data());

	std::vector<gSLICr::Vector4u> drawn(pixels.size(), gSLICr::Vector4u(0, 0, 0, 0));
	slic.draw_segmentation_result(pixels.data(), drawn.data());

	const int w = image.cols;
	for (int y = 1; y < image.rows - 1; y++)
		for (int x = 1; x < w - 1; x++)
		{
			const int i = y * w + x;
			const int l = slic.idx_img[i];
			const bool boundary = l != slic.idx_img[i - 1] || l != slic.idx_img[i + 1] || l != slic.idx_img[i - w] || l != slic.idx_img[i + w];
			ASSERT_EQ(drawn[i], boundary ? gSLICr::Vector4u(255, 0, 0, 0) : pixels[i]) << "at " << x << "," << y;
		}
}

TEST(ImageLoading, ChannelOrder)
{
	// pure red in OpenCV's BGR order
	const cv::Mat red(1, 1, CV_8UC3, cv::Scalar(0, 0, 255));
	const std::vector<gSLICr::Vector4u> pixels = to_uchar4(red);

	gSLICr::Vector4f lab;
	cvt_img_space_shared(pixels.data(), &lab, gSLICr::Vector2i(1, 1), 0, 0, gSLICr::CIELAB);
	EXPECT_NEAR(lab.x, 53.24f, 0.1f);
	EXPECT_NEAR(lab.y, 80.09f, 0.1f);
	EXPECT_NEAR(lab.z, 67.20f, 0.1f);
}

// the cluster update accumulates every pixel that is assigned to a superpixel
TEST(ClusterUpdate, CoversSearchWindow)
{
	const cv::Mat image = cv::imread(sample_image_path(), cv::IMREAD_COLOR);
	ASSERT_FALSE(image.empty()) << "cannot read " << sample_image_path();
	const std::vector<gSLICr::Vector4u> pixels = to_uchar4(image);

	for (int spixel_size : { 8, 16, 20, 24, 32, 40 })
	{
		gSLICr::objects::settings settings = make_settings(image.cols, image.rows, gSLICr::XYZ, gSLICr::GIVEN_SIZE, 0, spixel_size, false);
		settings.no_iters = 0;
		cpu_slic slic(settings);
		slic.perform_segmentation(pixels.data());
		slic.update_cluster_center();

		std::vector<int> no_pixels(slic.spixel_map.size(), 0);
		for (int label : slic.idx_img) no_pixels[label]++;

		int incomplete = 0;
		for (size_t i = 0; i < no_pixels.size(); i++)
			if (slic.spixel_map[i].no_pixels != no_pixels[i]) incomplete++;
		EXPECT_EQ(incomplete, 0) << "superpixels with missing pixels for superpixel size " << spixel_size;
	}
}

INSTANTIATE_TEST_SUITE_P(Images, CPUSegmentation,
	::testing::Combine(::testing::Range<size_t>(0, test_images().size()), ::testing::Range<size_t>(0, test_configurations(0, 0).size())),
	[](const ::testing::TestParamInfo<segmentation_param>& info) { return param_name(info.param); });
