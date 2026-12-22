// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

// Frame pacing of the Vulkan presents through Android Frame Pacing (Swappy, androidx.games:games-frame-pacing,
// linked as a prefab package). With MAILBOX a frame that finishes in the same display refresh as the one before
// replaces it unseen: at ~50 emulated frames a second on a 60 Hz panel some 10% of them never reached the screen.
// Swappy presents FIFO and gives each frame a target refresh (VK_GOOGLE_display_timing where the platform has it,
// else Choreographer plus fences), so each finished frame is shown once. The presents run on the present thread
// where a driver blocks in them, so the GS thread does not wait for the display, with 5 swap chain images.
//
// Off: setprop debug.armsx2.swappy 0 (or env DEBUG_ARMSX2_SWAPPY=0).

#include "GS/Renderers/Vulkan/VKLoader.h"

#if defined(__ANDROID__) && defined(ARMSX2_HAVE_SWAPPY)
#include <android/native_window.h>
#include <jni.h>
#include <sys/system_properties.h>
#include <swappy/swappyVk.h>
// Weak: the app links Swappy (emucore); tools that link the core without it (eerunner) see null and pace nothing.
#pragma weak SwappyVk_destroySwapchain
#pragma weak SwappyVk_initAndGetRefreshCycleDuration
#pragma weak SwappyVk_setWindow
#pragma weak SwappyVk_setAutoSwapInterval
#pragma weak SwappyVk_setSwapIntervalNS
#pragma weak SwappyVk_setFunctionProvider
#pragma weak SwappyVk_setQueueFamilyIndex
#pragma weak SwappyVk_queuePresent
#include "common/Console.h"
#include <cstdlib>
#include <cstring>

// Defined by the app (native-lib.cpp); weak so tools that link the core without the app (eerunner) still link.
__attribute__((weak)) JavaVM* ArmsxGetJavaVM();
__attribute__((weak)) jobject ArmsxGetPacingActivity();

namespace VKPacing
{
	inline VkInstance s_instance = VK_NULL_HANDLE;
	inline VkDevice s_device = VK_NULL_HANDLE;
	inline VkSwapchainKHR s_chain = VK_NULL_HANDLE; // the swap chain Swappy paces, null when none
	inline bool s_display_timing = false;

	inline bool Wanted()
	{
		static const bool on = [] {
			if (const char* e = std::getenv("DEBUG_ARMSX2_SWAPPY"))
				return std::strcmp(e, "0") != 0;
			char v[PROP_VALUE_MAX] = {};
			__system_property_get("debug.armsx2.swappy", v);
			return std::strcmp(v, "0") != 0;
		}();
		return on && SwappyVk_queuePresent && ArmsxGetPacingActivity && ArmsxGetJavaVM && ArmsxGetPacingActivity() != nullptr;
	}

	inline void* GetProc(const char* name)
	{
		if (s_device)
			if (PFN_vkVoidFunction f = vkGetDeviceProcAddr(s_device, name))
				return reinterpret_cast<void*>(f);
		return reinterpret_cast<void*>(vkGetInstanceProcAddr(s_instance, name));
	}

	// Before vkCreateDevice: the extension Swappy times presents with, when the device has it.
	inline void NoteDeviceExtensions(VkPhysicalDevice phys, const VkExtensionProperties* avail, u32 count)
	{
		(void)phys;
		s_display_timing = false;
		for (u32 i = 0; i < count; i++)
			if (!std::strcmp(avail[i].extensionName, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME))
				s_display_timing = true;
		Console.WriteLn("VK pacing: VK_GOOGLE_display_timing %s", s_display_timing ? "available" : "missing");
	}

	inline void DeviceCreated(VkInstance instance, VkDevice device, VkQueue present_queue, u32 present_family)
	{
		if (!Wanted())
			return;
		s_instance = instance;
		s_device = device;
		static const SwappyVkFunctionProvider provider = {
			[]() { return true; }, [](const char* name) { return GetProc(name); }, []() {}};
		SwappyVk_setFunctionProvider(&provider);
		SwappyVk_setQueueFamilyIndex(device, present_queue, present_family);
	}

	inline void ChainDestroying(VkSwapchainKHR chain)
	{
		if (chain != VK_NULL_HANDLE && chain == s_chain)
		{
			SwappyVk_destroySwapchain(s_device, chain);
			s_chain = VK_NULL_HANDLE;
		}
	}

	inline void ChainCreated(VkPhysicalDevice phys, VkSwapchainKHR chain, void* native_window)
	{
		if (!Wanted() || !s_device || chain == VK_NULL_HANDLE)
			return;
		JavaVM* vm = ArmsxGetJavaVM();
		JNIEnv* env = nullptr;
		if (!vm || vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK)
		{
			if (!vm || vm->AttachCurrentThread(&env, nullptr) != JNI_OK)
				return;
		}
		u64 refresh_ns = 0;
		if (!SwappyVk_initAndGetRefreshCycleDuration(env, ArmsxGetPacingActivity(), phys, s_device, chain, &refresh_ns))
		{
			Console.Warning("VK pacing: Swappy init failed; presenting without it.");
			return;
		}
		SwappyVk_setWindow(s_device, chain, static_cast<ANativeWindow*>(native_window));
		// Each emulated frame stays at least one refresh; a slower game frame is held for the refreshes it took.
		SwappyVk_setAutoSwapInterval(false);
		SwappyVk_setSwapIntervalNS(s_device, chain, refresh_ns);
		s_chain = chain;
		Console.WriteLn("VK pacing: Swappy on, refresh %.3f ms, display timing %s", refresh_ns / 1e6,
			s_display_timing ? "yes" : "no");
	}

	// Whether the present mode must be FIFO (Swappy paces FIFO presents).
	inline bool ForceFifo() { return Wanted(); }

	// Whether Swappy paces the swap chain now.
	inline bool Active() { return s_chain != VK_NULL_HANDLE; }

	// Swap chain images with pacing: with 3 the next acquire waits for a refresh while one image is on the screen and
	// one queued, and the GS thread waits for it (Anbernic RG405M, GoW2, 3 rounds: 5 images 54.4 screen fps,
	// 4 images 51.1, Mailbox 45.4).
	inline constexpr u32 kImages = 5;

	inline VkResult Present(VkQueue queue, const VkPresentInfoKHR* info)
	{
		if (s_chain != VK_NULL_HANDLE && info->swapchainCount == 1 && info->pSwapchains[0] == s_chain)
			return SwappyVk_queuePresent(queue, info);
		return vkQueuePresentKHR(queue, info);
	}
} // namespace VKPacing

#else

namespace VKPacing
{
	inline void NoteDeviceExtensions(VkPhysicalDevice, const VkExtensionProperties*, u32) {}
	inline void DeviceCreated(VkInstance, VkDevice, VkQueue, u32) {}
	inline void ChainDestroying(VkSwapchainKHR) {}
	inline void ChainCreated(VkPhysicalDevice, VkSwapchainKHR, void*) {}
	inline bool ForceFifo() { return false; }
	inline bool Active() { return false; }
	inline constexpr u32 kImages = 3;
	inline VkResult Present(VkQueue queue, const VkPresentInfoKHR* info) { return vkQueuePresentKHR(queue, info); }
} // namespace VKPacing

#endif
