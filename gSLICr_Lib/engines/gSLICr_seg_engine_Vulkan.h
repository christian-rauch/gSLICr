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

			std::unique_ptr<ORUtils::MemoryBlock<unsigned int>> cluster_sums;
			std::unique_ptr<IntImage> tmp_idx_img;
			std::unique_ptr<pipelines> shaders;

			// the labels are downloaded together with the segmentation if they were requested last time
			bool labels_requested;
			bool labels_on_host;

			// these functions record commands, which are executed by pipelines::submit()
			void Upload_Image(UChar4Image* in_img);
			void Record_Iterations();

		public:

			seg_engine_Vulkan(const objects::settings& in_settings);
			~seg_engine_Vulkan();

			const IntImage* Get_Seg_Mask();
			void Perform_Segmentation(UChar4Image* in_img);
			void Draw_Segmentation_Result(UChar4Image* out_img);
		};
	}
}
