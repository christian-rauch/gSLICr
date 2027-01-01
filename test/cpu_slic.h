// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#pragma once

// CPU implementation of the GPU segmentation pipeline in gSLICr_Lib/shaders.
// It uses the functions in gSLICr_seg_engine_shared.h and replicates the
// block structure of the original GPU implementation. The shaders add the pixels
// in a different order, which changes the rounding of the cluster centers.

#include <cmath>
#include <vector>

#include "gSLICr_Lib/engines/gSLICr_seg_engine_shared.h"
#include "gSLICr_Lib/objects/gSLICr_settings.h"

namespace gslicr_test
{
	class cpu_slic
	{
	public:
		gSLICr::objects::settings settings;
		gSLICr::Vector2i img_size;
		gSLICr::Vector2i map_size;
		int spixel_size;
		int no_grid_per_center;
		float max_color_dist;
		float max_xy_dist;

		std::vector<gSLICr::Vector4f> cvt_img;
		std::vector<gSLICr::objects::spixel_info> spixel_map;
		std::vector<gSLICr::objects::spixel_info> accum_map;
		std::vector<int> idx_img;
		std::vector<int> tmp_idx_img;

		explicit cpu_slic(const gSLICr::objects::settings& in_settings) : settings(in_settings)
		{
			using namespace gSLICr;

			img_size = in_settings.img_size;

			if (in_settings.seg_method == GIVEN_NUM)
			{
				float cluster_size = (float)(in_settings.img_size.x * in_settings.img_size.y) / (float)in_settings.no_segs;
				spixel_size = (int)ceil(sqrtf(cluster_size));
			}
			else
			{
				spixel_size = in_settings.spixel_size;
			}

			map_size = Vector2i(in_settings.img_size.x / spixel_size, in_settings.img_size.y / spixel_size);

			const int no_blocks_per_line = search_window_blocks_per_line(spixel_size);
			no_grid_per_center = no_blocks_per_line * no_blocks_per_line;

			max_xy_dist = 1.0f / (1.4242f * spixel_size);
			max_color_dist = 0.0f;
			switch (in_settings.color_space)
			{
			case RGB:
				max_color_dist = 5.0f / (1.7321f * 255);
				break;
			case XYZ:
				max_color_dist = 5.0f / 1.7321f;
				break;
			case CIELAB:
				max_color_dist = 15.0f / (1.7321f * 128);
				break;
			}

			max_color_dist *= max_color_dist;
			max_xy_dist *= max_xy_dist;

			const size_t no_pixels = img_size.x * img_size.y;
			cvt_img.assign(no_pixels, Vector4f(0.0f));
			idx_img.assign(no_pixels, 0);
			tmp_idx_img.assign(no_pixels, 0);
			spixel_map.resize(map_size.x * map_size.y);
			accum_map.resize(map_size.x * map_size.y * no_grid_per_center);
		}

		void perform_segmentation(const gSLICr::Vector4u* in_img)
		{
			for (int y = 0; y < img_size.y; y++)
				for (int x = 0; x < img_size.x; x++)
					cvt_img_space_shared(in_img, cvt_img.data(), img_size, x, y, settings.color_space);

			for (int y = 0; y < map_size.y; y++)
				for (int x = 0; x < map_size.x; x++)
					init_cluster_centers_shared(cvt_img.data(), spixel_map.data(), map_size, img_size, spixel_size, x, y);

			find_center_association();

			for (int i = 0; i < settings.no_iters; i++)
			{
				update_cluster_center();
				find_center_association();
			}

			if (settings.do_enforce_connectivity)
			{
				enforce_connectivity(idx_img, tmp_idx_img);
				enforce_connectivity(tmp_idx_img, idx_img);
			}
		}

		void draw_segmentation_result(const gSLICr::Vector4u* source_img, gSLICr::Vector4u* out_img) const
		{
			for (int y = 1; y < img_size.y - 1; y++)
				for (int x = 1; x < img_size.x - 1; x++)
					draw_superpixel_boundry_shared(idx_img.data(), const_cast<gSLICr::Vector4u*>(source_img), out_img, img_size, x, y);
		}

		void find_center_association()
		{
			for (int y = 0; y < img_size.y; y++)
				for (int x = 0; x < img_size.x; x++)
					find_center_association_shared(cvt_img.data(), spixel_map.data(), idx_img.data(), map_size, img_size, spixel_size, settings.coh_weight, x, y, max_xy_dist, max_color_dist);
		}

		template<typename T>
		static void warp_reduce(T* data)
		{
			// lock-step execution of the warp: every lane reads before any lane writes
			const int offsets[] = { 32, 16, 8, 4, 2, 1 };
			for (int offset : offsets)
			{
				T old[64];
				for (int i = 0; i < 64; i++) old[i] = data[i];
				for (int i = 0; i < 32; i++) data[i] = old[i] + old[i + offset];
			}
		}

		void update_cluster_center()
		{
			using namespace gSLICr;

			const int block_size = BLOCK_DIM * BLOCK_DIM;
			const int no_blocks_per_line = search_window_blocks_per_line(spixel_size);

			for (int block_idx_y = 0; block_idx_y < map_size.y; block_idx_y++)
			for (int block_idx_x = 0; block_idx_x < map_size.x; block_idx_x++)
			for (int block_idx_z = 0; block_idx_z < no_grid_per_center; block_idx_z++)
			{
				Vector4f color_shared[block_size];
				Vector2f xy_shared[block_size];
				int count_shared[block_size];
				bool should_add = false;

				for (int i = 0; i < block_size; i++)
				{
					color_shared[i] = Vector4f(0, 0, 0, 0);
					xy_shared[i] = Vector2f(0, 0);
					count_shared[i] = 0;
				}

				const int spixel_id = block_idx_y * map_size.x + block_idx_x;
				const int block_x = block_idx_z % no_blocks_per_line;
				const int block_y = block_idx_z / no_blocks_per_line;

				for (int thread_y = 0; thread_y < BLOCK_DIM; thread_y++)
				for (int thread_x = 0; thread_x < BLOCK_DIM; thread_x++)
				{
					const int local_id = thread_y * BLOCK_DIM + thread_x;
					const int x_offset = block_x * BLOCK_DIM + thread_x;
					const int y_offset = block_y * BLOCK_DIM + thread_y;

					if (x_offset < spixel_size * 3 && y_offset < spixel_size * 3)
					{
						const int x_img = block_idx_x * spixel_size - spixel_size + x_offset;
						const int y_img = block_idx_y * spixel_size - spixel_size + y_offset;

						if (x_img >= 0 && x_img < img_size.x && y_img >= 0 && y_img < img_size.y)
						{
							const int img_idx = y_img * img_size.x + x_img;
							if (idx_img[img_idx] == spixel_id)
							{
								color_shared[local_id] = cvt_img[img_idx];
								xy_shared[local_id] = Vector2f(x_img, y_img);
								count_shared[local_id] = 1;
								should_add = true;
							}
						}
					}
				}

				if (should_add)
				{
					for (int stride = 128; stride >= 64; stride /= 2)
						for (int i = 0; i < stride; i++)
						{
							color_shared[i] += color_shared[i + stride];
							xy_shared[i] += xy_shared[i + stride];
							count_shared[i] += count_shared[i + stride];
						}

					warp_reduce(color_shared);
					warp_reduce(xy_shared);
					warp_reduce(count_shared);
				}

				objects::spixel_info& accum = accum_map[spixel_id * no_grid_per_center + block_idx_z];
				accum.center = xy_shared[0];
				accum.color_info = color_shared[0];
				accum.no_pixels = count_shared[0];
			}

			for (int y = 0; y < map_size.y; y++)
				for (int x = 0; x < map_size.x; x++)
					finalize_reduction_result_shared(accum_map.data(), spixel_map.data(), map_size, no_grid_per_center, x, y);
		}

		void enforce_connectivity(const std::vector<int>& in_idx, std::vector<int>& out_idx) const
		{
			for (int y = 0; y < img_size.y; y++)
				for (int x = 0; x < img_size.x; x++)
					supress_local_lable(in_idx.data(), out_idx.data(), img_size, x, y);
		}
	};
}
