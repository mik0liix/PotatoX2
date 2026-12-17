// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Vulkan/VKLoader.h"

#include "common/Pcsx2Types.h"

/// Garland 2, the record link: the driver's command recording leaves the GS back thread.
///
/// The GS back thread (the producer) keeps all of its work but the calls into the Vulkan driver that record and
/// submit command buffers. While the link is installed, the global entry points vkCmd*, vkBegin/EndCommandBuffer,
/// vkUpdateDescriptorSets and vkQueueSubmit point at writers that copy the call and its arguments into a ring; the
/// link's own thread, on a little core of the garland, makes the real calls in the same order. The driver sees the
/// same calls in the same sequence, so nothing the game can observe changes.
///
/// Every call the writers do not take (object creation, fence waits, pool resets, semaphores, anything with an
/// unknown pNext) first waits until the link has made every call before it, then runs where it is: the slow path is
/// always right. Calls from any other thread do the same.
///
/// Modes (debug.armsx2.g2rec / DEBUG_ARMSX2_G2REC): 0 off (default), 1 the link thread, 2 written and replayed at once
/// on the producer (checks the writers alone, no second thread).
namespace VKRec
{
	/// The mode read once from the property/environment.
	int Mode();

	/// After the device's entry points are loaded: saves the driver's functions and puts the writers in their place.
	/// device is used for the link thread's own calls; set_index_range is malisx2's vkCmdSetIndexRangeMALISX2 (may be
	/// null), returned wrapped.
	void Install(VkDevice device);
	/// Before the device is destroyed: makes every waiting call, stops the thread, puts the driver's functions back.
	void Uninstall();
	bool Installed();

	/// Marks the calling thread as the one whose calls go through the ring (the GS back thread).
	void SetProducerThread(bool producer);
	/// Whether the calling thread is the one marked by SetProducerThread.
	bool IsProducerThread();

	/// Waits until the link has made every call written so far (no-op when not installed or nothing waits).
	void Drain();

	/// The producer publishes what it wrote since the last call that ends something. Called before it goes idle, so
	/// that a call another thread makes while it waits cannot overtake a written one.
	void Flush();

	/// malisx2's index range entry, wrapped so that it keeps its place among the recorded calls.
	using PFN_SetIndexRange = void(VKAPI_PTR*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t);
	PFN_SetIndexRange WrapSetIndexRange(PFN_SetIndexRange real);
} // namespace VKRec
