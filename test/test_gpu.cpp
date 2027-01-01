// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// segmentation of the test images on the GPU, skipped without a Vulkan device

#include <algorithm>
#include <cstdio>
#include <memory>
#include <set>

#include <gtest/gtest.h>

#include "gSLICr_Lib/gSLICr.h"
#include "cpu_slic.h"
#include "test_utils.h"

using namespace gslicr_test;

// the GPU sums up floats in a different order and may use different
// floating point contraction than the host compiler
static const double max_mismatch_ratio = 0.03;

class GPUSegmentation : public ::testing::TestWithParam<segmentation_param>
{
protected:
	void SetUp() override
	{
		if (!ORUtils::VulkanDeviceAvailable()) GTEST_SKIP() << "no GPU available";

		const std::string image_path = test_images().at(std::get<0>(GetParam())).path;
		image = cv::imread(image_path, cv::IMREAD_COLOR);
		ASSERT_FALSE(image.empty()) << "cannot read " << image_path;
		pixels = to_uchar4(image);

		config = test_configurations(image.cols, image.rows).at(std::get<1>(GetParam()));
		engine.reset(new gSLICr::engines::core_engine(config.settings));
		in_img.reset(new gSLICr::UChar4Image(config.settings.img_size, true, true));
		std::copy(pixels.begin(), pixels.end(), in_img->GetData(MEMORYDEVICE_CPU));
	}

	cv::Mat segment()
	{
		engine->Process_Frame(in_img.get());
		const gSLICr::IntImage* mask = engine->Get_Seg_Res();
		return labels_to_mat(mask->GetData(MEMORYDEVICE_CPU), mask->noDims.x, mask->noDims.y);
	}

	cv::Mat image;
	std::vector<gSLICr::Vector4u> pixels;
	named_settings config;
	std::unique_ptr<gSLICr::engines::core_engine> engine;
	std::unique_ptr<gSLICr::UChar4Image> in_img;
};

TEST(GPUMemory, Transfer)
{
	if (!ORUtils::VulkanDeviceAvailable()) GTEST_SKIP() << "no GPU available";
	typedef ORUtils::MemoryBlock<int> Block;

	Block host(5, true, false), a(5, true, true), b(5, true, true), device(5, false, true);
	int* h = host.GetData(MEMORYDEVICE_CPU);
	int* pa = a.GetData(MEMORYDEVICE_CPU);
	int* pb = b.GetData(MEMORYDEVICE_CPU);
	for (int i = 0; i < 5; i++) { h[i] = i + 1; pa[i] = 10 * i; pb[i] = -1; }

	// the host copy of the destination is not changed by a transfer to the GPU
	a.SetFrom(&host, Block::CPU_TO_GPU);
	for (int i = 0; i < 5; i++) EXPECT_EQ(pa[i], 10 * i);

	device.SetFrom(&a, Block::GPU_TO_GPU);
	b.SetFrom(&device, Block::GPU_TO_CPU);
	for (int i = 0; i < 5; i++) EXPECT_EQ(pb[i], i + 1);

	a.UpdateHostFromDevice();
	for (int i = 0; i < 5; i++) EXPECT_EQ(pa[i], i + 1);

	EXPECT_THROW(a.GetData(MEMORYDEVICE_GPU), std::runtime_error);

	a.Clear(1);
	pa[0] = 0;
	a.UpdateHostFromDevice();
	for (int i = 0; i < 5; i++) EXPECT_EQ(pa[i], 0x01010101);
}

// images without GPU memory can be segmented as well
TEST_P(GPUSegmentation, InputOnHost)
{
	const cv::Mat expected = segment();
	in_img.reset(new gSLICr::UChar4Image(config.settings.img_size, true, false));
	std::copy(pixels.begin(), pixels.end(), in_img->GetData(MEMORYDEVICE_CPU));
	EXPECT_EQ(count_mismatches(segment(), expected), 0);
}

// the labels are downloaded with the segmentation if they were requested before
TEST_P(GPUSegmentation, RepeatedFrames)
{
	const cv::Mat expected = segment();
	const gSLICr::UChar4Image black(config.settings.img_size, true, true);

	EXPECT_EQ(count_mismatches(segment(), expected), 0);
	engine->Process_Frame(const_cast<gSLICr::UChar4Image*>(&black));
	engine->Process_Frame(const_cast<gSLICr::UChar4Image*>(&black));
	EXPECT_EQ(count_mismatches(segment(), expected), 0);
}

TEST_P(GPUSegmentation, MatchesCPU)
{
	const cv::Mat labels = segment();

	cpu_slic cpu(config.settings);
	cpu.perform_segmentation(pixels.data());
	const cv::Mat expected = labels_to_mat(cpu.idx_img.data(), image.cols, image.rows);

	double min_label, max_label;
	cv::minMaxLoc(labels, &min_label, &max_label);
	EXPECT_GE(min_label, 0);
	EXPECT_LT(max_label, cpu.map_size.x * cpu.map_size.y);

	const int mismatches = count_mismatches(labels, expected);
	RecordProperty("mismatches", mismatches);
	std::cout << param_name(GetParam()) << ": " << mismatches << " pixels differ from CPU implementation" << std::endl;
	EXPECT_LE(mismatches, max_mismatch_ratio * labels.total());
}

TEST_P(GPUSegmentation, MatchesReference)
{
	const cv::Mat labels = segment();

	const std::string reference_path = reference_mask_path(GetParam());
	const cv::Mat reference = cv::imread(reference_path, cv::IMREAD_UNCHANGED);
	ASSERT_FALSE(reference.empty()) << "cannot read " << reference_path;

	const int mismatches = count_mismatches(labels, reference);
	RecordProperty("mismatches", mismatches);
	std::cout << param_name(GetParam()) << ": " << mismatches << " pixels differ from reference" << std::endl;
	EXPECT_LE(mismatches, max_mismatch_ratio * labels.total());
}

TEST_P(GPUSegmentation, Deterministic)
{
	const cv::Mat first = segment();
	const cv::Mat second = segment();
	EXPECT_EQ(count_mismatches(first, second), 0);
}

TEST_P(GPUSegmentation, DrawBoundaries)
{
	const cv::Mat labels = segment();

	gSLICr::UChar4Image out_img(config.settings.img_size, true, true);
	engine->Draw_Segmentation_Result(&out_img);
	const gSLICr::Vector4u* drawn = out_img.GetData(MEMORYDEVICE_CPU);

	for (int y = 1; y < image.rows - 1; y++)
		for (int x = 1; x < image.cols - 1; x++)
		{
			const ushort l = labels.at<ushort>(y, x);
			const bool boundary = l != labels.at<ushort>(y, x - 1) || l != labels.at<ushort>(y, x + 1)
			                   || l != labels.at<ushort>(y - 1, x) || l != labels.at<ushort>(y + 1, x);
			const int i = y * image.cols + x;
			ASSERT_EQ(drawn[i], boundary ? gSLICr::Vector4u(255, 0, 0, 0) : pixels[i]) << "at " << x << "," << y;
		}
}

TEST_P(GPUSegmentation, WritePGM)
{
	const cv::Mat labels = segment();

	const std::string path = testing::TempDir() + "gslicr_" + param_name(GetParam()) + ".pgm";
	engine->Write_Seg_Res_To_PGM(path.c_str());
	const cv::Mat pgm = cv::imread(path, cv::IMREAD_UNCHANGED);
	std::remove(path.c_str());

	ASSERT_FALSE(pgm.empty());
	ASSERT_EQ(pgm.type(), CV_16UC1);
	EXPECT_EQ(count_mismatches(pgm, labels), 0);
}

INSTANTIATE_TEST_SUITE_P(Images, GPUSegmentation,
	::testing::Combine(::testing::Range<size_t>(0, test_images().size()), ::testing::Range<size_t>(0, test_configurations(0, 0).size())),
	[](const ::testing::TestParamInfo<segmentation_param>& info) { return param_name(info.param); });
