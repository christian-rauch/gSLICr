// Copyright 2014-2015 Isis Innovation Limited and the authors of InfiniTAM

#pragma once

#include "PlatformIndependence.h"


#include <memory>
#include "VulkanBuffer.h"

#ifndef __METALC__

#ifdef COMPILE_WITH_METAL
#include "MetalContext.h"
#endif

#include <stdlib.h>
#include <string.h>

#endif

#ifndef MEMORY_DEVICE_TYPE
#define MEMORY_DEVICE_TYPE
enum MemoryDeviceType { MEMORYDEVICE_CPU, MEMORYDEVICE_GPU };
#endif 

namespace ORUtils
{
	/** \brief
	Represents memory blocks, templated on the data type
	*/
	template <typename T>
	class MemoryBlock
	{
	protected:
#ifndef __METALC__
		bool isAllocated_CPU, isAllocated_GPU, isMetalCompatible;
#endif
		/** Pointer to memory on CPU host. */
		DEVICEPTR(T)* data_cpu;

#ifndef __METALC__

#ifdef COMPILE_WITH_METAL
		void *data_metalBuffer;
#endif

		/** Memory on the GPU. Shaders access it via descriptors. */
		std::unique_ptr<VulkanBuffer> data_vulkan;

#endif
	public:
		enum MemoryCopyDirection { CPU_TO_CPU, CPU_TO_GPU, GPU_TO_CPU, GPU_TO_GPU };

		/** Total number of allocated entries in the data array. */
		size_t dataSize;

		/** Get the data pointer on the CPU. Throws for the GPU, use GetVulkanBuffer() instead. */
		inline DEVICEPTR(T)* GetData(MemoryDeviceType memoryType)
		{
			switch (memoryType)
			{
			case MEMORYDEVICE_CPU: return data_cpu;
			case MEMORYDEVICE_GPU: DIEWITHEXCEPTION("GPU memory has no host pointer, use GetVulkanBuffer()");
			}

			return 0;
		}

		/** Get the data pointer on the CPU. Throws for the GPU, use GetVulkanBuffer() instead. */
		inline const DEVICEPTR(T)* GetData(MemoryDeviceType memoryType) const
		{
			switch (memoryType)
			{
			case MEMORYDEVICE_CPU: return data_cpu;
			case MEMORYDEVICE_GPU: DIEWITHEXCEPTION("GPU memory has no host pointer, use GetVulkanBuffer()");
			}

			return 0;
		}

#ifndef __METALC__

#ifdef COMPILE_WITH_METAL
		inline const void *GetMetalBuffer() const { return data_metalBuffer; }
#endif

		/** Get the GPU buffer or a null pointer if there is none. */
		inline const VulkanBuffer* GetVulkanBuffer() const { return data_vulkan.get(); }

		/** Initialize an empty memory block of the given size,
		on CPU only or GPU only or on both. CPU might also use the
		Metal compatible allocator (i.e. with 16384 alignment).
		*/
		MemoryBlock(size_t dataSize, bool allocate_CPU, bool allocate_GPU, bool metalCompatible = true)
		{
			this->isAllocated_CPU = false;
			this->isAllocated_GPU = false;
			this->isMetalCompatible = false;
			this->data_cpu = NULL;

			Allocate(dataSize, allocate_CPU, allocate_GPU, metalCompatible);
			Clear();
		}

		/** Initialize an empty memory block of the given size, either
		on CPU only or on GPU only. CPU will be Metal compatible if Metal
		is enabled.
		*/
		MemoryBlock(size_t dataSize, MemoryDeviceType memoryType)
		{
			this->isAllocated_CPU = false;
			this->isAllocated_GPU = false;
			this->isMetalCompatible = false;
			this->data_cpu = NULL;

			switch (memoryType)
			{
			case MEMORYDEVICE_CPU: Allocate(dataSize, true, false, true); break;
			case MEMORYDEVICE_GPU: Allocate(dataSize, false, true, true); break;
			}

			Clear();
		}

		/** Set all image data to the given @p defaultValue. */
		void Clear(unsigned char defaultValue = 0)
		{
			if (isAllocated_CPU) memset(data_cpu, defaultValue, dataSize * sizeof(T));
			if (data_vulkan) data_vulkan->Fill(defaultValue);
		}

		/** Transfer data from CPU to GPU, if possible. */
		void UpdateDeviceFromHost() {
			if (data_vulkan && isAllocated_CPU) data_vulkan->UpdateDeviceFromHost();
		}
		/** Transfer data from GPU to CPU, if possible. */
		void UpdateHostFromDevice() {
			if (data_vulkan && isAllocated_CPU) data_vulkan->UpdateHostFromDevice();
		}

		/** Copy data */
		void SetFrom(const MemoryBlock<T> *source, MemoryCopyDirection memoryCopyDirection)
		{
			switch (memoryCopyDirection)
			{
			case CPU_TO_CPU:
				memcpy(this->data_cpu, source->data_cpu, source->dataSize * sizeof(T));
				break;
			case CPU_TO_GPU:
				RequireGPU(*this).CopyFromHost(source->data_cpu, source->dataSize * sizeof(T));
				break;
			case GPU_TO_CPU:
				RequireGPU(*source).CopyToHost(this->data_cpu, source->dataSize * sizeof(T));
				break;
			case GPU_TO_GPU:
				RequireGPU(*this).CopyFrom(RequireGPU(*source), source->dataSize * sizeof(T));
				break;
			default: break;
			}
		}

		virtual ~MemoryBlock() { this->Free(); }

		/** Allocate image data of the specified size. If the
		data has been allocated before, the data is freed.
		*/
		void Allocate(size_t dataSize, bool allocate_CPU, bool allocate_GPU, bool metalCompatible)
		{
			Free();

			this->dataSize = dataSize;

			if (allocate_CPU)
			{
				int allocType = 0;

#ifdef COMPILE_WITH_METAL
				if (metalCompatible) allocType = 2;
#endif
				if (allocate_GPU) allocType = 1;
				switch (allocType)
				{
				case 0:
					data_cpu = new T[dataSize];
					break;
				case 1:
					// host memory that the GPU can access
					data_vulkan.reset(new VulkanBuffer(dataSize * sizeof(T)));
					data_cpu = static_cast<T*>(data_vulkan->HostData());
					break;
				case 2:
#ifdef COMPILE_WITH_METAL
					allocateMetalData((void**)&data_cpu, (void**)&data_metalBuffer, dataSize * sizeof(T), true);
#endif
					break;
				}

				this->isAllocated_CPU = allocate_CPU;
				this->isMetalCompatible = metalCompatible;
			}

			if (allocate_GPU)
			{
				if (!data_vulkan) data_vulkan.reset(new VulkanBuffer(dataSize * sizeof(T)));
				this->isAllocated_GPU = allocate_GPU;
			}
		}

		void Free()
		{
			if (isAllocated_CPU)
			{
				int allocType = 0;

#ifdef COMPILE_WITH_METAL
				if (isMetalCompatible) allocType = 2;
#endif
				if (isAllocated_GPU) allocType = 1;	// freed with data_vulkan
				switch (allocType)
				{
				case 0:
					delete[] data_cpu;
					break;
				case 2:
#ifdef COMPILE_WITH_METAL
					freeMetalData((void**)&data_cpu, (void**)&data_metalBuffer, dataSize * sizeof(T), true);
#endif
					break;
				}

				isMetalCompatible = false;
				isAllocated_CPU = false;
			}

			if (isAllocated_GPU)
			{
				data_vulkan.reset();
				isAllocated_GPU = false;
			}
		}

	private:
		static VulkanBuffer& RequireGPU(const MemoryBlock<T>& block)
		{
			if (!block.data_vulkan) DIEWITHEXCEPTION("memory block is not allocated on the GPU");
			return *block.data_vulkan;
		}

	public:
		// Suppress the default copy constructor and assignment operator
		MemoryBlock(const MemoryBlock&);
		MemoryBlock& operator=(const MemoryBlock&);
#endif
	};
}
