// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#pragma once

#include <string>
#include <tuple>
#include <vector>
#include <cstdlib>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "gSLICr_Lib/gSLICr_defines.h"
#include "gSLICr_Lib/objects/gSLICr_settings.h"

namespace gslicr_test
{
	inline std::string data_path(const std::string& name)
	{
		return std::string(GSLICR_TEST_DATA_DIR) + "/" + name;
	}

	inline std::string sample_image_path()
	{
		return std::string(GSLICR_SAMPLE_IMAGE);
	}

	struct named_image
	{
		std::string name;
		std::string path;
	};

	// images with reference segmentation masks, see data/README.md
	inline std::vector<named_image> test_images()
	{
		return {
			{"sample", sample_image_path()},
			// the sizes are not divisible by the block and superpixel sizes
			{"chelsea", data_path("chelsea.png")},
			{"coffee", data_path("coffee.png")},
			{"rocket", data_path("rocket.png")},
		};
	}

	// load a BGR image into gSLICr's RGBA layout, identical to 'load_image' in demo.cpp
	inline std::vector<gSLICr::Vector4u> to_uchar4(const cv::Mat& bgr)
	{
		std::vector<gSLICr::Vector4u> out(bgr.rows * bgr.cols);
		for (int y = 0; y < bgr.rows; y++)
			for (int x = 0; x < bgr.cols; x++)
			{
				gSLICr::Vector4u& pix = out[x + y * bgr.cols];
				pix.b = bgr.at<cv::Vec3b>(y, x)[0];
				pix.g = bgr.at<cv::Vec3b>(y, x)[1];
				pix.r = bgr.at<cv::Vec3b>(y, x)[2];
				pix.a = 0;
			}
		return out;
	}

	struct named_settings
	{
		std::string name;
		gSLICr::objects::settings settings;
	};

	inline gSLICr::objects::settings make_settings(int width, int height, gSLICr::COLOR_SPACE color_space, gSLICr::SEG_METHOD seg_method, int no_segs, int spixel_size, bool enforce_connectivity)
	{
		gSLICr::objects::settings s;
		s.img_size.x = width;
		s.img_size.y = height;
		s.no_segs = no_segs;
		s.spixel_size = spixel_size;
		s.coh_weight = 0.6f;
		s.no_iters = 5;
		s.color_space = color_space;
		s.seg_method = seg_method;
		s.do_enforce_connectivity = enforce_connectivity;
		return s;
	}

	// configurations covered by the reference segmentation masks of the sample image
	inline std::vector<named_settings> test_configurations(int width, int height)
	{
		return {
			// settings from demo.cpp
			{"xyz_size16", make_settings(width, height, gSLICr::XYZ, gSLICr::GIVEN_SIZE, 2000, 16, true)},
			{"cielab_num1200", make_settings(width, height, gSLICr::CIELAB, gSLICr::GIVEN_NUM, 1200, 16, true)},
			{"rgb_size32_noconn", make_settings(width, height, gSLICr::RGB, gSLICr::GIVEN_SIZE, 0, 32, false)},
			// search window not divisible by the block size
			{"xyz_size20", make_settings(width, height, gSLICr::XYZ, gSLICr::GIVEN_SIZE, 0, 20, true)},
		};
	}

	// indices of the image and the configuration
	typedef std::tuple<size_t, size_t> segmentation_param;

	inline std::string param_name(const segmentation_param& param)
	{
		return test_images().at(std::get<0>(param)).name + "_" + test_configurations(0, 0).at(std::get<1>(param)).name;
	}

	inline std::string reference_mask_path(const segmentation_param& param)
	{
		return data_path("reference_" + param_name(param) + ".png");
	}

	inline cv::Mat labels_to_mat(const int* labels, int width, int height)
	{
		cv::Mat m(height, width, CV_16UC1);
		for (int y = 0; y < height; y++)
			for (int x = 0; x < width; x++)
				m.at<ushort>(y, x) = (ushort)labels[y * width + x];
		return m;
	}

	inline int count_mismatches(const cv::Mat& a, const cv::Mat& b)
	{
		return cv::countNonZero(a != b);
	}

	// set GSLICR_UPDATE_REFERENCE=1 to regenerate the reference masks
	inline bool update_reference()
	{
		const char* env = std::getenv("GSLICR_UPDATE_REFERENCE");
		return env != nullptr && std::string(env) == "1";
	}
}
