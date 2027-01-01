// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#pragma once

#include <cstddef>
#include <memory>
#include <string>

// This header is part of the public interface and does not depend on the Vulkan headers.

namespace ORUtils
{
	/** True if there is a Vulkan device that can run the compute shaders. */
	bool VulkanDeviceAvailable();

	/** Name of the Vulkan device in use. Throws std::runtime_error if there is none. */
	std::string VulkanDeviceName();

	/** \brief
	Zero-initialised storage buffer in device memory with an optional copy in host
	memory. All functions block until the operation is finished and throw
	std::runtime_error on failure.
	*/
	class VulkanBuffer
	{
	public:
		struct Impl;

		explicit VulkanBuffer(size_t size);
		~VulkanBuffer();

		VulkanBuffer(const VulkanBuffer&) = delete;
		VulkanBuffer& operator=(const VulkanBuffer&) = delete;

		/** Set every byte to @p value. */
		void Fill(unsigned char value);

		void CopyFromHost(const void* source, size_t size);
		void CopyToHost(void* destination, size_t size) const;
		void CopyFrom(const VulkanBuffer& source, size_t size);

		/** Host memory of the size of the buffer. It can be transferred without an
		intermediate copy. It is allocated with the first call and not initialised.
		*/
		void* HostData();
		void UpdateDeviceFromHost();
		void UpdateHostFromDevice();

		/** Access to the Vulkan handles for the compute engine. */
		const Impl& GetImpl() const { return *impl; }

	private:
		std::unique_ptr<Impl> impl;
	};
}
