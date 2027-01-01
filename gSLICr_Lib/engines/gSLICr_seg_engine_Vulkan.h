// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#pragma once
#include <memory>

#include "gSLICr_seg_engine.h"

namespace gSLICr
{
	namespace engines
	{
		/** Segmentation with Vulkan compute shaders, see gSLICr_Lib/shaders. */
		class seg_engine_Vulkan : public seg_engine
		{
		private:

			struct pipelines;

			int no_blocks_per_line;
			int no_blocks_per_spixel;
			std::unique_ptr<ORUtils::Image<objects::spixel_info>> accum_map;
			std::unique_ptr<IntImage> tmp_idx_img;
			std::unique_ptr<pipelines> shaders;

			// the labels are downloaded together with the segmentation if they were requested last time
			bool labels_requested;
			bool labels_on_host;

		protected:
			// these functions record commands, which are executed by Synchronize()
			void Upload_Image(UChar4Image* in_img);
			void Cvt_Img_Space(UChar4Image* inimg, Float4Image* outimg, COLOR_SPACE color_space);
			void Init_Cluster_Centers();
			void Find_Center_Association();
			void Update_Cluster_Center();
			void Enforce_Connectivity();
			void Download_Labels();
			void Synchronize();

		public:

			seg_engine_Vulkan(const objects::settings& in_settings);
			~seg_engine_Vulkan();

			const IntImage* Get_Seg_Mask();
			void Draw_Segmentation_Result(UChar4Image* out_img);
		};
	}
}
