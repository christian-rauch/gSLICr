// Copyright 2014-2015 Isis Innovation Limited and the authors of InfiniTAM

#pragma once

#include "PlatformIndependence.h"

#ifndef COMPILE_WITHOUT_CUDA
#include "CUDADefines.h"
#endif

#ifdef COMPILE_WITH_VULKAN
#include <memory>
#include "VulkanBuffer.h"
#endif

#ifndef __METALC__

#ifdef COMPILE_WITH_METAL
#include "MetalContext.h"
#endif

#include <stdlib.h>
#include <string.h>

#endif

#ifndef MEMORY_DEVICE_TYPE
#define MEMORY_DEVICE_TYPE
enum MemoryDeviceType { MEMORYDEVICE_CPU, MEMORYDEVICE_CUDA };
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
		bool isAllocated_CPU, isAllocated_CUDA, isMetalCompatible;
#endif
		/** Pointer to memory on CPU host. */
		DEVICEPTR(T)* data_cpu;

		/** Pointer to memory on GPU, if available. */
		DEVICEPTR(T)* data_cuda;

#ifndef __METALC__

#ifdef COMPILE_WITH_METAL
		void *data_metalBuffer;
#endif

#ifdef COMPILE_WITH_VULKAN
		/** Memory on the GPU. Shaders access it via descriptors, data_cuda is not used. */
		std::unique_ptr<VulkanBuffer> data_vulkan;
#endif

#endif
	public:
		enum MemoryCopyDirection { CPU_TO_CPU, CPU_TO_CUDA, CUDA_TO_CPU, CUDA_TO_CUDA };

		/** Total number of allocated entries in the data array. */
		size_t dataSize;

		/** Get the data pointer on CPU or GPU. */
		inline DEVICEPTR(T)* GetData(MemoryDeviceType memoryType)
		{
			switch (memoryType)
			{
			case MEMORYDEVICE_CPU: return data_cpu;
			case MEMORYDEVICE_CUDA: return data_cuda;
			}

			return 0;
		}

		/** Get the data pointer on CPU or GPU. */
		inline const DEVICEPTR(T)* GetData(MemoryDeviceType memoryType) const
		{
			switch (memoryType)
			{
			case MEMORYDEVICE_CPU: return data_cpu;
			case MEMORYDEVICE_CUDA: return data_cuda;
			}

			return 0;
		}

#ifndef __METALC__

#ifdef COMPILE_WITH_METAL
		inline const void *GetMetalBuffer() const { return data_metalBuffer; }
#endif

#ifdef COMPILE_WITH_VULKAN
		/** Get the GPU buffer or a null pointer if there is none. */
		inline const VulkanBuffer* GetVulkanBuffer() const { return data_vulkan.get(); }
#endif

		/** Initialize an empty memory block of the given size,
		on CPU only or GPU only or on both. CPU might also use the
		Metal compatible allocator (i.e. with 16384 alignment).
		*/
		MemoryBlock(size_t dataSize, bool allocate_CPU, bool allocate_CUDA, bool metalCompatible = true)
		{
			this->isAllocated_CPU = false;
			this->isAllocated_CUDA = false;
			this->isMetalCompatible = false;
			this->data_cpu = NULL;
			this->data_cuda = NULL;

			Allocate(dataSize, allocate_CPU, allocate_CUDA, metalCompatible);
			Clear();
		}

		/** Initialize an empty memory block of the given size, either
		on CPU only or on GPU only. CPU will be Metal compatible if Metal
		is enabled.
		*/
		MemoryBlock(size_t dataSize, MemoryDeviceType memoryType)
		{
			this->isAllocated_CPU = false;
			this->isAllocated_CUDA = false;
			this->isMetalCompatible = false;
			this->data_cpu = NULL;
			this->data_cuda = NULL;

			switch (memoryType)
			{
			case MEMORYDEVICE_CPU: Allocate(dataSize, true, false, true); break;
			case MEMORYDEVICE_CUDA: Allocate(dataSize, false, true, true); break;
			}

			Clear();
		}

		/** Set all image data to the given @p defaultValue. */
		void Clear(unsigned char defaultValue = 0)
		{
			if (isAllocated_CPU) memset(data_cpu, defaultValue, dataSize * sizeof(T));
#ifndef COMPILE_WITHOUT_CUDA
			if (isAllocated_CUDA) ORcudaSafeCall(cudaMemset(data_cuda, defaultValue, dataSize * sizeof(T)));
#endif
#ifdef COMPILE_WITH_VULKAN
			if (data_vulkan) data_vulkan->Fill(defaultValue);
#endif
		}

		/** Transfer data from CPU to GPU, if possible. */
		void UpdateDeviceFromHost() {
#ifndef COMPILE_WITHOUT_CUDA
			if (isAllocated_CUDA && isAllocated_CPU)
				ORcudaSafeCall(cudaMemcpy(data_cuda, data_cpu, dataSize * sizeof(T), cudaMemcpyHostToDevice));
#endif
#ifdef COMPILE_WITH_VULKAN
			if (data_vulkan && isAllocated_CPU) data_vulkan->UpdateDeviceFromHost();
#endif
		}
		/** Transfer data from GPU to CPU, if possible. */
		void UpdateHostFromDevice() {
#ifndef COMPILE_WITHOUT_CUDA
			if (isAllocated_CUDA && isAllocated_CPU)
				ORcudaSafeCall(cudaMemcpy(data_cpu, data_cuda, dataSize * sizeof(T), cudaMemcpyDeviceToHost));
#endif
#ifdef COMPILE_WITH_VULKAN
			if (data_vulkan && isAllocated_CPU) data_vulkan->UpdateHostFromDevice();
#endif
		}

		/** Copy data */
		void SetFrom(const MemoryBlock<T> *source, MemoryCopyDirection memoryCopyDirection)
		{
			switch (memoryCopyDirection)
			{
			case CPU_TO_CPU:
				memcpy(this->data_cpu, source->data_cpu, source->dataSize * sizeof(T));
				break;
#ifndef COMPILE_WITHOUT_CUDA
			case CPU_TO_CUDA:
				ORcudaSafeCall(cudaMemcpyAsync(this->data_cuda, source->data_cpu, source->dataSize * sizeof(T), cudaMemcpyHostToDevice));
				break;
			case CUDA_TO_CPU:
				ORcudaSafeCall(cudaMemcpy(this->data_cpu, source->data_cuda, source->dataSize * sizeof(T), cudaMemcpyDeviceToHost));
				break;
			case CUDA_TO_CUDA:
				ORcudaSafeCall(cudaMemcpyAsync(this->data_cuda, source->data_cuda, source->dataSize * sizeof(T), cudaMemcpyDeviceToDevice));
				break;
#endif
#ifdef COMPILE_WITH_VULKAN
			case CPU_TO_CUDA:
				RequireGPU(*this).CopyFromHost(source->data_cpu, source->dataSize * sizeof(T));
				break;
			case CUDA_TO_CPU:
				RequireGPU(*source).CopyToHost(this->data_cpu, source->dataSize * sizeof(T));
				break;
			case CUDA_TO_CUDA:
				RequireGPU(*this).CopyFrom(RequireGPU(*source), source->dataSize * sizeof(T));
				break;
#endif
			default: break;
			}
		}

		virtual ~MemoryBlock() { this->Free(); }

		/** Allocate image data of the specified size. If the
		data has been allocated before, the data is freed.
		*/
		void Allocate(size_t dataSize, bool allocate_CPU, bool allocate_CUDA, bool metalCompatible)
		{
			Free();

			this->dataSize = dataSize;

			if (allocate_CPU)
			{
				int allocType = 0;

#ifndef COMPILE_WITHOUT_CUDA
				if (allocate_CUDA) allocType = 1;
#endif
#ifdef COMPILE_WITH_METAL
				if (metalCompatible) allocType = 2;
#endif
#ifdef COMPILE_WITH_VULKAN
				if (allocate_CUDA) allocType = 3;
#endif
				switch (allocType)
				{
				case 0:
					data_cpu = new T[dataSize];
					break;
				case 3:
#ifdef COMPILE_WITH_VULKAN
					// host memory that the GPU can access
					data_vulkan.reset(new VulkanBuffer(dataSize * sizeof(T)));
					data_cpu = static_cast<T*>(data_vulkan->HostData());
#endif
					break;
				case 1:
#ifndef COMPILE_WITHOUT_CUDA
					ORcudaSafeCall(cudaMallocHost((void**)&data_cpu, dataSize * sizeof(T)));
#endif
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

			if (allocate_CUDA)
			{
#ifndef COMPILE_WITHOUT_CUDA
				ORcudaSafeCall(cudaMalloc((void**)&data_cuda, dataSize * sizeof(T)));
				this->isAllocated_CUDA = allocate_CUDA;
#endif
#ifdef COMPILE_WITH_VULKAN
				if (!data_vulkan) data_vulkan.reset(new VulkanBuffer(dataSize * sizeof(T)));
				this->isAllocated_CUDA = allocate_CUDA;
#endif
			}
		}

		void Free()
		{
			if (isAllocated_CPU)
			{
				int allocType = 0;

#ifndef COMPILE_WITHOUT_CUDA
				if (isAllocated_CUDA) allocType = 1;
#endif
#ifdef COMPILE_WITH_METAL
				if (isMetalCompatible) allocType = 2;
#endif
#ifdef COMPILE_WITH_VULKAN
				if (isAllocated_CUDA) allocType = 3;	// freed with data_vulkan
#endif
				switch (allocType)
				{
				case 0:
					delete[] data_cpu;
					break;
				case 1:
#ifndef COMPILE_WITHOUT_CUDA
					ORcudaSafeCall(cudaFreeHost(data_cpu));
#endif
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

			if (isAllocated_CUDA)
			{
#ifndef COMPILE_WITHOUT_CUDA
				ORcudaSafeCall(cudaFree(data_cuda));
#endif
#ifdef COMPILE_WITH_VULKAN
				data_vulkan.reset();
#endif
				isAllocated_CUDA = false;
			}
		}

#ifdef COMPILE_WITH_VULKAN
	private:
		static VulkanBuffer& RequireGPU(const MemoryBlock<T>& block)
		{
			if (!block.data_vulkan) DIEWITHEXCEPTION("memory block is not allocated on the GPU");
			return *block.data_vulkan;
		}

	public:
#endif
		// Suppress the default copy constructor and assignment operator
		MemoryBlock(const MemoryBlock&);
		MemoryBlock& operator=(const MemoryBlock&);
#endif
	};
}
