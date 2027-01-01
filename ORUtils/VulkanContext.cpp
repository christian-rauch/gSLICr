// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#include "VulkanContext.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace ORUtils;

// the cluster update uses work groups of 16 x 16 invocations
static const uint32_t min_work_group_invocations = 256;

void ORUtils::VulkanCheck(VkResult result, const char* what)
{
	if (result < 0)
		throw std::runtime_error(std::string("Vulkan: ") + what + " failed with VkResult " + std::to_string(result));
}

// ----------------------------------------------------
//
//	context
//
// ----------------------------------------------------

static bool has_extension(const std::vector<VkExtensionProperties>& extensions, const char* name)
{
	return std::any_of(extensions.begin(), extensions.end(),
		[name](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

static bool find_compute_queue(VkPhysicalDevice device, uint32_t& family)
{
	uint32_t count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());

	for (uint32_t i = 0; i < count; i++)
		if (families[i].queueCount > 0 && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
		{
			family = i;
			return true;
		}
	return false;
}

static bool is_suitable(VkPhysicalDevice device)
{
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(device, &properties);
	uint32_t family;
	return properties.apiVersion >= VK_API_VERSION_1_1
	    && properties.limits.maxComputeWorkGroupInvocations >= min_work_group_invocations
	    && find_compute_queue(device, family);
}

static int type_rank(VkPhysicalDevice device)
{
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(device, &properties);
	switch (properties.deviceType)
	{
	case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 0;
	case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
	case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
	case VK_PHYSICAL_DEVICE_TYPE_CPU: return 3;
	default: return 4;
	}
}

static VkPhysicalDevice select_device(VkInstance instance)
{
	uint32_t count = 0;
	VulkanCheck(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
	std::vector<VkPhysicalDevice> devices(count);
	VulkanCheck(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
	devices.resize(count);

	const char* env = std::getenv("GSLICR_VULKAN_DEVICE");
	if (env != nullptr && *env != '\0')
	{
		char* end = nullptr;
		const unsigned long index = std::strtoul(env, &end, 10);
		if (*end != '\0' || index >= devices.size())
			throw std::runtime_error(std::string("Vulkan: invalid device index GSLICR_VULKAN_DEVICE=") + env);
		if (!is_suitable(devices[index]))
			throw std::runtime_error(std::string("Vulkan: unsuitable device GSLICR_VULKAN_DEVICE=") + env);
		return devices[index];
	}

	VkPhysicalDevice selected = VK_NULL_HANDLE;
	for (VkPhysicalDevice device : devices)
		if (is_suitable(device) && (selected == VK_NULL_HANDLE || type_rank(device) < type_rank(selected)))
			selected = device;

	if (selected == VK_NULL_HANDLE) throw std::runtime_error("Vulkan: no suitable device available");
	return selected;
}

std::shared_ptr<VulkanContext> VulkanContext::Get()
{
	static std::mutex mutex;
	static std::weak_ptr<VulkanContext> current;

	std::lock_guard<std::mutex> lock(mutex);
	std::shared_ptr<VulkanContext> context = current.lock();
	if (!context)
	{
		context.reset(new VulkanContext());
		current = context;
	}
	return context;
}

VulkanContext::VulkanContext()
{
	try { Init(); }
	catch (...) { Destroy(); throw; }
}

VulkanContext::~VulkanContext() { Destroy(); }

void VulkanContext::Init()
{
	uint32_t count = 0;
	VulkanCheck(vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr), "vkEnumerateInstanceExtensionProperties");
	std::vector<VkExtensionProperties> extensions(count);
	VulkanCheck(vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data()), "vkEnumerateInstanceExtensionProperties");

	VkApplicationInfo app_info = {};
	app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app_info.pApplicationName = "gSLICr";
	app_info.apiVersion = VK_API_VERSION_1_1;

	VkInstanceCreateInfo instance_info = {};
	instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	instance_info.pApplicationInfo = &app_info;

	// implementations on top of other APIs, e.g. MoltenVK, are only listed on request
	std::vector<const char*> instance_extensions;
#ifdef VK_KHR_portability_enumeration
	if (has_extension(extensions, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME))
	{
		instance_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
		instance_info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
	}
#endif
	instance_info.enabledExtensionCount = (uint32_t)instance_extensions.size();
	instance_info.ppEnabledExtensionNames = instance_extensions.data();
	VulkanCheck(vkCreateInstance(&instance_info, nullptr, &instance), "vkCreateInstance");

	physical_device = select_device(instance);
	find_compute_queue(physical_device, queue_family);

	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(physical_device, &properties);
	device_name = properties.deviceName;
	limits = properties.limits;
	vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);

	VulkanCheck(vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, nullptr), "vkEnumerateDeviceExtensionProperties");
	extensions.resize(count);
	VulkanCheck(vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, extensions.data()), "vkEnumerateDeviceExtensionProperties");

	// has to be enabled if it is supported
	std::vector<const char*> device_extensions;
	if (has_extension(extensions, "VK_KHR_portability_subset")) device_extensions.push_back("VK_KHR_portability_subset");

	const float priority = 1.0f;
	VkDeviceQueueCreateInfo queue_info = {};
	queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	queue_info.queueFamilyIndex = queue_family;
	queue_info.queueCount = 1;
	queue_info.pQueuePriorities = &priority;

	VkDeviceCreateInfo device_info = {};
	device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	device_info.queueCreateInfoCount = 1;
	device_info.pQueueCreateInfos = &queue_info;
	device_info.enabledExtensionCount = (uint32_t)device_extensions.size();
	device_info.ppEnabledExtensionNames = device_extensions.data();
	VulkanCheck(vkCreateDevice(physical_device, &device_info, nullptr, &device), "vkCreateDevice");

	vkGetDeviceQueue(device, queue_family, 0, &queue);
}

void VulkanContext::Destroy()
{
	for (VkFence fence : fences) vkDestroyFence(device, fence, nullptr);
	fences.clear();
	if (device != VK_NULL_HANDLE) vkDestroyDevice(device, nullptr);
	if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
	device = VK_NULL_HANDLE;
	instance = VK_NULL_HANDLE;
}

uint32_t VulkanContext::FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const
{
	for (VkMemoryPropertyFlags flags : { required | preferred, required })
		for (uint32_t i = 0; i < memory_properties.memoryTypeCount; i++)
			if ((type_bits & (1u << i)) && (memory_properties.memoryTypes[i].propertyFlags & flags) == flags)
				return i;
	throw std::runtime_error("Vulkan: no suitable memory type");
}

VkCommandPool VulkanContext::CreateCommandPool() const
{
	VkCommandPoolCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	info.queueFamilyIndex = queue_family;
	VkCommandPool pool = VK_NULL_HANDLE;
	VulkanCheck(vkCreateCommandPool(device, &info, nullptr, &pool), "vkCreateCommandPool");
	return pool;
}

VkCommandBuffer VulkanContext::AllocateCommandBuffer(VkCommandPool pool) const
{
	VkCommandBufferAllocateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	info.commandPool = pool;
	info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	info.commandBufferCount = 1;
	VkCommandBuffer commands = VK_NULL_HANDLE;
	VulkanCheck(vkAllocateCommandBuffers(device, &info, &commands), "vkAllocateCommandBuffers");
	return commands;
}

void VulkanContext::SubmitAndWait(VkCommandBuffer commands)
{
	VkFence fence = VK_NULL_HANDLE;
	{
		std::lock_guard<std::mutex> lock(queue_mutex);
		if (!fences.empty())
		{
			fence = fences.back();
			fences.pop_back();
		}
	}
	if (fence == VK_NULL_HANDLE)
	{
		VkFenceCreateInfo fence_info = {};
		fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		VulkanCheck(vkCreateFence(device, &fence_info, nullptr, &fence), "vkCreateFence");
	}

	VkSubmitInfo submit = {};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &commands;

	VkResult result;
	{
		std::lock_guard<std::mutex> lock(queue_mutex);
		result = vkQueueSubmit(queue, 1, &submit, fence);
	}
	if (result == VK_SUCCESS)
	{
		// blocking takes much longer to return than most commands to execute, so poll first
		const auto timeout = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
		while ((result = vkGetFenceStatus(device, fence)) == VK_NOT_READY && std::chrono::steady_clock::now() < timeout)
			std::this_thread::yield();
		if (result == VK_NOT_READY) result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
	}
	if (result == VK_SUCCESS && vkResetFences(device, 1, &fence) == VK_SUCCESS)
	{
		std::lock_guard<std::mutex> lock(queue_mutex);
		fences.push_back(fence);
	}
	else vkDestroyFence(device, fence, nullptr);
	VulkanCheck(result, "command submission");
}

void VulkanContext::RecordBarrier(VkCommandBuffer commands)
{
	VkMemoryBarrier barrier = {};
	barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
	barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
	                      | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
	const VkPipelineStageFlags device_stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
	vkCmdPipelineBarrier(commands, device_stages, device_stages | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// ----------------------------------------------------
//
//	buffer
//
// ----------------------------------------------------

// vkCmdFillBuffer works on multiples of 4 bytes, empty buffers are not allowed
VulkanBuffer::Impl::Impl(size_t in_size)
	: context(VulkanContext::Get()), size(std::max<VkDeviceSize>(4, (VkDeviceSize(in_size) + 3) / 4 * 4))
{
	if (size > context->Limits().maxStorageBufferRange)
		throw std::runtime_error("Vulkan: buffer exceeds the maximum size of the device");

	try
	{
		command_pool = context->CreateCommandPool();
		commands = context->AllocateCommandBuffer(command_pool);
		storage = Allocate(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
	}
	catch (...) { Destroy(); throw; }
}

VulkanBuffer::Impl::~Impl() { Destroy(); }

void VulkanBuffer::Impl::Destroy()
{
	Free(staging);
	Free(storage);
	if (command_pool != VK_NULL_HANDLE) vkDestroyCommandPool(context->Device(), command_pool, nullptr);
	command_pool = VK_NULL_HANDLE;
}

VulkanBuffer::Impl::Allocation VulkanBuffer::Impl::Allocate(VkBufferUsageFlags usage, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const
{
	const VkDevice device = context->Device();
	Allocation allocation;

	VkBufferCreateInfo buffer_info = {};
	buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buffer_info.size = size;
	buffer_info.usage = usage;
	buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VulkanCheck(vkCreateBuffer(device, &buffer_info, nullptr, &allocation.buffer), "vkCreateBuffer");

	try
	{
		VkMemoryRequirements requirements;
		vkGetBufferMemoryRequirements(device, allocation.buffer, &requirements);

		VkMemoryAllocateInfo memory_info = {};
		memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		memory_info.allocationSize = requirements.size;
		memory_info.memoryTypeIndex = context->FindMemoryType(requirements.memoryTypeBits, required, preferred);
		VulkanCheck(vkAllocateMemory(device, &memory_info, nullptr, &allocation.memory), "vkAllocateMemory");
		VulkanCheck(vkBindBufferMemory(device, allocation.buffer, allocation.memory, 0), "vkBindBufferMemory");
	}
	catch (...) { Free(allocation); throw; }

	return allocation;
}

void VulkanBuffer::Impl::Free(Allocation& allocation) const
{
	if (allocation.buffer != VK_NULL_HANDLE) vkDestroyBuffer(context->Device(), allocation.buffer, nullptr);
	if (allocation.memory != VK_NULL_HANDLE) vkFreeMemory(context->Device(), allocation.memory, nullptr);	// implies unmap
	allocation = Allocation();
}

void* VulkanBuffer::Impl::Staging()
{
	if (staging_data == nullptr)
	{
		// host memory that is not cached is slow to read
		if (staging.buffer == VK_NULL_HANDLE)
			staging = Allocate(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
		VulkanCheck(vkMapMemory(context->Device(), staging.memory, 0, VK_WHOLE_SIZE, 0, &staging_data), "vkMapMemory");
	}
	return staging_data;
}

VkCommandBuffer VulkanBuffer::Impl::Begin()
{
	VkCommandBufferBeginInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VulkanCheck(vkBeginCommandBuffer(commands, &info), "vkBeginCommandBuffer");
	return commands;
}

void VulkanBuffer::Impl::EndSubmitAndWait()
{
	VulkanContext::RecordBarrier(commands);
	VulkanCheck(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
	context->SubmitAndWait(commands);
}

static void check_size(size_t size, VkDeviceSize available)
{
	if (size > available) throw std::runtime_error("Vulkan: copy exceeds the size of the buffer");
}

VulkanBuffer::VulkanBuffer(size_t size) : impl(new Impl(size)) { Fill(0); }

VulkanBuffer::~VulkanBuffer() = default;

void VulkanBuffer::Fill(unsigned char value)
{
	vkCmdFillBuffer(impl->Begin(), impl->storage.buffer, 0, VK_WHOLE_SIZE, value * 0x01010101u);
	impl->EndSubmitAndWait();
}

void VulkanBuffer::CopyFromHost(const void* source, size_t size)
{
	if (size == 0) return;
	check_size(size, impl->size);

	// do not change the host data of this buffer
	VulkanBuffer temporary(size);
	std::memcpy(temporary.HostData(), source, size);
	temporary.UpdateDeviceFromHost();
	CopyFrom(temporary, size);
}

void* VulkanBuffer::HostData() { return impl->Staging(); }

void VulkanBuffer::UpdateDeviceFromHost()
{
	impl->Staging();
	VkBufferCopy region = {};
	region.size = impl->size;
	vkCmdCopyBuffer(impl->Begin(), impl->staging.buffer, impl->storage.buffer, 1, &region);
	impl->EndSubmitAndWait();
}

void VulkanBuffer::UpdateHostFromDevice()
{
	impl->Staging();
	VkBufferCopy region = {};
	region.size = impl->size;
	vkCmdCopyBuffer(impl->Begin(), impl->storage.buffer, impl->staging.buffer, 1, &region);
	impl->EndSubmitAndWait();
}

void VulkanBuffer::CopyToHost(void* destination, size_t size) const
{
	if (size == 0) return;
	check_size(size, impl->size);

	// do not change the host data of this buffer
	VulkanBuffer temporary(size);
	temporary.CopyFrom(*this, size);
	temporary.UpdateHostFromDevice();
	std::memcpy(destination, temporary.HostData(), size);
}

void VulkanBuffer::CopyFrom(const VulkanBuffer& source, size_t size)
{
	if (size == 0 || &source == this) return;
	check_size(size, std::min(impl->size, source.impl->size));

	VkBufferCopy region = {};
	region.size = size;
	vkCmdCopyBuffer(impl->Begin(), source.impl->storage.buffer, impl->storage.buffer, 1, &region);
	impl->EndSubmitAndWait();
}

bool ORUtils::VulkanDeviceAvailable()
{
	try { VulkanContext::Get(); return true; }
	catch (const std::runtime_error&) { return false; }
}

std::string ORUtils::VulkanDeviceName() { return VulkanContext::Get()->DeviceName(); }
