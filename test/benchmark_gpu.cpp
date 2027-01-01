// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

// Measures the run time of the segmentation for the configurations of the unit
// tests at several image sizes on the GPU and with the CPU implementation of
// the unit tests, which is single-threaded and not optimised for speed.
// Pass a directory to write the label images of all sizes, e.g. to compare GPUs
// and implementations.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>

#include <opencv2/imgproc.hpp>

#include "gSLICr_Lib/gSLICr.h"
#include "cpu_slic.h"
#include "test_utils.h"

using namespace gslicr_test;

struct timing { double median, p95; };

static timing measure(int no_warmup, int no_runs, const std::function<void()>& run)
{
	std::vector<double> times;
	for (int i = 0; i < no_warmup + no_runs; i++)
	{
		const auto start = std::chrono::steady_clock::now();
		run();
		const auto end = std::chrono::steady_clock::now();
		if (i >= no_warmup) times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
	}
	std::sort(times.begin(), times.end());
	return { times[no_runs / 2], times[no_runs * 95 / 100] };
}

int main(int argc, char** argv)
{
#ifdef COMPILE_WITH_VULKAN
	std::printf("Vulkan: %s\n", ORUtils::VulkanDeviceName().c_str());
#else
	std::printf("CUDA\n");
#endif
	std::printf("%-20s %10s %12s %12s %12s %12s\n", "configuration", "size", "GPU median", "GPU p95", "CPU median", "mismatches");

	const cv::Mat sample = cv::imread(sample_image_path(), cv::IMREAD_COLOR);
	if (sample.empty())
	{
		std::fprintf(stderr, "cannot read %s\n", sample_image_path().c_str());
		return 1;
	}

	for (const cv::Size size : { sample.size(), cv::Size(1280, 960), cv::Size(1920, 1080) })
	{
		cv::Mat image;
		cv::resize(sample, image, size);
		const std::vector<gSLICr::Vector4u> pixels = to_uchar4(image);

		for (const named_settings& config : test_configurations(size.width, size.height))
		{
			gSLICr::engines::core_engine engine(config.settings);
			gSLICr::UChar4Image in_img(config.settings.img_size, true, true);
			std::copy(pixels.begin(), pixels.end(), in_img.GetData(MEMORYDEVICE_CPU));

			// upload of the image, segmentation and download of the labels
			const gSLICr::IntImage* labels = nullptr;
			const timing gpu = measure(20, 200, [&] { engine.Process_Frame(&in_img); labels = engine.Get_Seg_Res(); });

			cpu_slic slic(config.settings);
			const timing cpu = measure(1, 5, [&] { slic.perform_segmentation(pixels.data()); });

			const int* gpu_labels = labels->GetData(MEMORYDEVICE_CPU);
			int mismatches = 0;
			for (size_t i = 0; i < pixels.size(); i++) mismatches += gpu_labels[i] != slic.idx_img[i];

			std::printf("%-20s %5dx%-4d %9.3f ms %9.3f ms %9.1f ms %12d\n", config.name.c_str(), size.width, size.height, gpu.median, gpu.p95, cpu.median, mismatches);
			std::fflush(stdout);

			if (argc > 1)
				engine.Write_Seg_Res_To_PGM((std::string(argv[1]) + "/" + config.name + "_" + std::to_string(size.width) + ".pgm").c_str());
		}
	}
	return 0;
}
