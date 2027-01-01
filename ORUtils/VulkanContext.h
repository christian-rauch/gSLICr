// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#pragma once

// internal header, not installed

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "VulkanBuffer.h"

namespace ORUtils
{
	/** Throws std::runtime_error if @p result is an error. */
	void VulkanCheck(VkResult result, const char* what);

	/** \brief
	Vulkan instance, device and compute queue. The context is shared by all
	buffers and engines and destroyed together with the last one of them.
	*/
	class VulkanContext
	{
	public:
		/** Get the current context or create one. The device is the first suitable
		one in the order discrete, integrated, virtual GPU and CPU, unless the
		environment variable GSLICR_VULKAN_DEVICE is set to a device index.
		*/
		static std::shared_ptr<VulkanContext> Get();

		~VulkanContext();
		VulkanContext(const VulkanContext&) = delete;
		VulkanContext& operator=(const VulkanContext&) = delete;

		VkDevice Device() const { return device; }
		const std::string& DeviceName() const { return device_name; }
		const VkPhysicalDeviceLimits& Limits() const { return limits; }

		/** Index of a memory type with the required and, if possible, the preferred properties. */
		uint32_t FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const;

		/** Command pools must not be used by several threads at the same time, so every user has its own. */
		VkCommandPool CreateCommandPool() const;
		VkCommandBuffer AllocateCommandBuffer(VkCommandPool pool) const;

		/** Submit an ended command buffer and wait until it is executed. */
		void SubmitAndWait(VkCommandBuffer commands);

		/** Make the results of previous shaders and transfers visible to following ones. */
		static void RecordBarrier(VkCommandBuffer commands);

	private:
		VulkanContext();
		void Init();
		void Destroy();

		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physical_device = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		VkQueue queue = VK_NULL_HANDLE;
		uint32_t queue_family = 0;
		std::string device_name;
		VkPhysicalDeviceLimits limits = {};
		VkPhysicalDeviceMemoryProperties memory_properties = {};
		std::mutex queue_mutex;
		std::vector<VkFence> fences;	// unused, creating a fence takes longer than a submission
	};

	struct VulkanBuffer::Impl
	{
		struct Allocation
		{
			VkBuffer buffer = VK_NULL_HANDLE;
			VkDeviceMemory memory = VK_NULL_HANDLE;
		};

		explicit Impl(size_t size);
		~Impl();

		Allocation Allocate(VkBufferUsageFlags usage, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const;
		void Free(Allocation& allocation) const;
		void* Staging();
		void Destroy();

		VkCommandBuffer Begin();
		void EndSubmitAndWait();

		std::shared_ptr<VulkanContext> context;
		VkDeviceSize size;
		Allocation storage;
		Allocation staging;	// allocated with the first transfer
		void* staging_data = nullptr;
		VkCommandPool command_pool = VK_NULL_HANDLE;
		VkCommandBuffer commands = VK_NULL_HANDLE;
	};
}
