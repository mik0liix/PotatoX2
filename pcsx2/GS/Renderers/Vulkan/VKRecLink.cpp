// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/Vulkan/VKRecLink.h"
#include "common/WaitMap.h"
#include "GS/Renderers/Vulkan/VKEntryPoints.h"
#include "GS/GSLittleStage.h"

#include "common/Assertions.h"
#include "common/Console.h"
#include "common/Threading.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#if defined(__linux__)
#include <sched.h>
#include <pthread.h>
#endif

// The ring holds whole calls: a header, the call's arguments, and copies of everything they point to, so that a
// recorded call's pointers point into the ring itself and stay valid until the link has made the call. A call that
// does not fit the writers (an unknown pNext, a submit with semaphores, an inheritance info) is not recorded: the
// producer waits for the link to catch up and makes the call itself.

namespace VKRec
{
namespace
{
	// The ring is small on purpose: the link follows close behind the producer, so a small ring is written again
	// while its lines are still in the cache, where a big one would have every record written into cold memory.
	// ~1300 calls of ~70 bytes a frame: the default 256 KB holds about three frames. debug.armsx2.g2recring /
	// DEBUG_ARMSX2_G2RECRING: its size in KB (a power of two, 64 to 8192).
	u64 kRingBytes = 256u << 10;
	u64 kRingMask = kRingBytes - 1;
	u32 kMaxCall = 64u << 10; // a quarter of the ring: a bigger call is made the slow way

	enum Op : u32
	{
		OP_WRAP = 1,
		OP_BeginCommandBuffer,
		OP_EndCommandBuffer,
		OP_BindPipeline,
		OP_SetViewport,
		OP_SetScissor,
		OP_SetLineWidth,
		OP_SetDepthBias,
		OP_SetBlendConstants,
		OP_SetStencilCompareMask,
		OP_SetStencilWriteMask,
		OP_SetStencilReference,
		OP_BindDescriptorSets,
		OP_BindIndexBuffer,
		OP_BindVertexBuffers,
		OP_Draw,
		OP_DrawIndexed,
		OP_Dispatch,
		OP_CopyBuffer,
		OP_CopyImage,
		OP_BlitImage,
		OP_CopyBufferToImage,
		OP_CopyImageToBuffer,
		OP_UpdateBuffer,
		OP_FillBuffer,
		OP_ClearColorImage,
		OP_ClearDepthStencilImage,
		OP_ClearAttachments,
		OP_PipelineBarrier,
		OP_BeginQuery,
		OP_EndQuery,
		OP_ResetQueryPool,
		OP_WriteTimestamp,
		OP_PushConstants,
		OP_BeginRenderPass,
		OP_NextSubpass,
		OP_EndRenderPass,
		OP_PushDescriptorSet,
		OP_UpdateDescriptorSets,
		OP_FeedbackLoopEnable,
		OP_QueueSubmit,
		OP_BeginLabel,
		OP_EndLabel,
		OP_InsertLabel,
		OP_SetIndexRange,
		OP_COUNT
	};

	struct Hdr
	{
		u32 op;
		u32 size; // whole record, header included, a multiple of 8
	};

	constexpr u32 A8(size_t n) { return static_cast<u32>((n + 7) & ~size_t{7}); }

	// The driver's functions, saved at Install. The link thread calls these; the writers stand in the globals.
	struct Real
	{
#define REC_FN(name) PFN_##name name = nullptr;
		REC_FN(vkBeginCommandBuffer)
		REC_FN(vkEndCommandBuffer)
		REC_FN(vkCmdBindPipeline)
		REC_FN(vkCmdSetViewport)
		REC_FN(vkCmdSetScissor)
		REC_FN(vkCmdSetLineWidth)
		REC_FN(vkCmdSetDepthBias)
		REC_FN(vkCmdSetBlendConstants)
		REC_FN(vkCmdSetStencilCompareMask)
		REC_FN(vkCmdSetStencilWriteMask)
		REC_FN(vkCmdSetStencilReference)
		REC_FN(vkCmdBindDescriptorSets)
		REC_FN(vkCmdBindIndexBuffer)
		REC_FN(vkCmdBindVertexBuffers)
		REC_FN(vkCmdDraw)
		REC_FN(vkCmdDrawIndexed)
		REC_FN(vkCmdDispatch)
		REC_FN(vkCmdCopyBuffer)
		REC_FN(vkCmdCopyImage)
		REC_FN(vkCmdBlitImage)
		REC_FN(vkCmdCopyBufferToImage)
		REC_FN(vkCmdCopyImageToBuffer)
		REC_FN(vkCmdUpdateBuffer)
		REC_FN(vkCmdFillBuffer)
		REC_FN(vkCmdClearColorImage)
		REC_FN(vkCmdClearDepthStencilImage)
		REC_FN(vkCmdClearAttachments)
		REC_FN(vkCmdPipelineBarrier)
		REC_FN(vkCmdBeginQuery)
		REC_FN(vkCmdEndQuery)
		REC_FN(vkCmdResetQueryPool)
		REC_FN(vkCmdWriteTimestamp)
		REC_FN(vkCmdPushConstants)
		REC_FN(vkCmdBeginRenderPass)
		REC_FN(vkCmdNextSubpass)
		REC_FN(vkCmdEndRenderPass)
		REC_FN(vkCmdPushDescriptorSetKHR)
		REC_FN(vkUpdateDescriptorSets)
		REC_FN(vkCmdSetAttachmentFeedbackLoopEnableEXT)
		REC_FN(vkQueueSubmit)
		REC_FN(vkCmdBeginDebugUtilsLabelEXT)
		REC_FN(vkCmdEndDebugUtilsLabelEXT)
		REC_FN(vkCmdInsertDebugUtilsLabelEXT)
		// Not recorded: they wait for the link, then run where they are.
		REC_FN(vkWaitForFences)
		REC_FN(vkGetFenceStatus)
		REC_FN(vkResetFences)
		REC_FN(vkQueueWaitIdle)
		REC_FN(vkDeviceWaitIdle)
		REC_FN(vkResetCommandPool)
		REC_FN(vkResetCommandBuffer)
		REC_FN(vkResetDescriptorPool)
		REC_FN(vkFreeDescriptorSets)
		REC_FN(vkFreeCommandBuffers)
		REC_FN(vkGetQueryPoolResults)
		REC_FN(vkDestroyPipeline)
		REC_FN(vkDestroyFramebuffer)
		REC_FN(vkDestroyImageView)
		REC_FN(vkDestroyImage)
		REC_FN(vkDestroyBuffer)
		REC_FN(vkDestroyBufferView)
		REC_FN(vkDestroySampler)
		REC_FN(vkFreeMemory)
		REC_FN(vkDestroyRenderPass)
		REC_FN(vkDestroyDescriptorPool)
		REC_FN(vkDestroyPipelineLayout)
		REC_FN(vkDestroyDescriptorSetLayout)
		REC_FN(vkDestroyQueryPool)
#undef REC_FN
		PFN_SetIndexRange SetIndexRange = nullptr;
	};
	Real R;

	int s_mode = -1;
	bool s_installed = false;

	// The producer is told apart by its thread pointer (tpidr_el0 on arm64): one register read and a compare, where a
	// thread_local in a shared library is a call.
#if defined(__aarch64__)
	void* s_producer_tp = nullptr;
	__fi void* ThreadPointer() { return __builtin_thread_pointer(); }
#else
	thread_local bool t_producer = false;
#endif

	/// Whether a call from this thread may be written (and not made the slow way).
#if defined(__aarch64__)
	__fi bool Writable() { return ThreadPointer() == s_producer_tp; }
#else
	__fi bool Writable() { return t_producer; }
#endif

	u8* s_ring = nullptr;
	// The producer's own state, on its own line: the write position, and how far it may write before it has to look
	// at the link's position again (the ring's end or a whole ring past the link, whichever is nearer).
	struct alignas(64) ProducerState
	{
		u64 wpos = 0;
		u64 limit = 0;
		u64 published = 0;
	};
	ProducerState P;
	alignas(64) std::atomic<u64> s_write{0}; // published by the producer at the points that end something
	alignas(64) std::atomic<u64> s_read{0};  // published by the link as it goes
	alignas(64) std::atomic<u32> s_sleeping{0}; // the link sleeps in the kernel (it watches the ring otherwise)
	Threading::KernelSemaphore s_wake;
	std::thread s_thread;
	std::atomic<bool> s_exit{false};

	// Statistics (DEBUG_ARMSX2_G2RECSTAT / debug.armsx2.g2recstat), counted by the link (calls) and by the slow paths
	// (rare): the producer's fast path pays nothing for them.
	bool s_stat = false;
	u64 s_n_op[OP_COUNT] = {};
	u64 s_bytes = 0;
	std::atomic<u64> s_n_slow{0}, s_n_slow_foreign{0}, s_n_drain{0}, s_drain_ns{0}, s_n_full{0}, s_full_ns{0}, s_n_wake{0}, s_n_nowake{0};
	const char* s_slow_last = "";
	const char* s_foreign_last = "";
	char s_foreign_thread[16] = "";
	// The first failure of a recorded call that returns one (a submit, the end of a command buffer). The calls that
	// wait on the GPU return it instead of waiting for work that never reached it.
	std::atomic<int> s_link_error{0};
	// No watching by default (debug.armsx2.g2recwatch): RG405M GoW2, the 20 ms watcher cost 3.4 screen fps
	// (41.8 vs 45.2 with nobody watching), holding a little core the GS back stage waits to run on.
	u32 s_watch_us = 0;
	// A sleeping link is woken by a draw, a copy or a clear only when at least this many bytes of calls wait unread
	// (debug.armsx2.g2recwake / DEBUG_ARMSX2_G2RECWAKE, bytes; 0 = at every such call, the old way). A wake is a
	// futex system call on the GS back (try_to_wake_up was 9% of GS back on the RG405M in GoW2) plus a context switch
	// on a little core, for a link that then makes one draw and sleeps again. The end of a pass or command buffer, a
	// submit, the GS back going idle and every wait on the link still wake it at once.
	u32 s_wake_bytes = 4096;

	void NoteLinkError(VkResult res, const char* what)
	{
		if (res == VK_SUCCESS)
			return;
		int expected = 0;
		if (s_link_error.compare_exchange_strong(expected, static_cast<int>(res)))
			Console.Error("VK record link: %s failed (%d)", what, static_cast<int>(res));
	}
	u64 s_stat_last = 0;

	u64 NowNs()
	{
		return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now().time_since_epoch()).count());
	}

	int ReadMode()
	{
		const char* e = std::getenv("DEBUG_ARMSX2_G2REC");
		int m = (e && *e) ? std::atoi(e) : 1; // on by default; 0 switches it off
#if defined(__ANDROID__)
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2rec", v) > 0)
			m = std::atoi(v);
		char s[PROP_VALUE_MAX] = {};
		s_stat = __system_property_get("debug.armsx2.g2recstat", s) > 0 && s[0] == '1';
#endif
		if (const char* st = std::getenv("DEBUG_ARMSX2_G2RECSTAT"); st && *st == '1')
			s_stat = true;
		return (m == 1 || m == 2) ? m : 0;
	}

	void StatTick();

	// ---- the link: makes the recorded calls ----

	void Exec(const Hdr* h);

	/// Makes every recorded call published so far. On the link thread, or on the producer in mode 2.
	void ProcessAvailable()
	{
		u64 r = s_read.load(std::memory_order_relaxed);
		for (;;)
		{
			const u64 w = s_write.load(std::memory_order_acquire);
			if (r == w)
				return;
			while (r != w)
			{
				const Hdr* h = reinterpret_cast<const Hdr*>(s_ring + (r & kRingMask));
				if (h->op != OP_WRAP)
					Exec(h);
				r += h->size;
			}
			// The producer looks at this only when it reaches its limit or waits for the link: once per batch.
			s_read.store(r, std::memory_order_release);
		}
	}

#if defined(__aarch64__)
	__fi u64 Ticks()
	{
		u64 t;
		__asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
		return t;
	}
	__fi u64 TickHz()
	{
		u64 f;
		__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
		return f;
	}
	/// Sleeps in WFE until the word may have changed from `seen` (its line written by another core, or the timer's
	/// event stream): the watching core draws next to nothing and needs no store from the producer to wake.
	__fi void WatchWord(const std::atomic<u64>& word, u64 seen)
	{
		u64 now;
		__asm__ volatile(
			"sevl\n"
			"wfe\n"
			"ldaxr %0, [%1]\n"
			"cmp   %0, %2\n"
			"b.ne  1f\n"
			"wfe\n"
			"1:\n"
			: "=&r"(now)
			: "r"(&word), "r"(seen)
			: "cc", "memory");
		(void)now;
	}
#else
	__fi u64 Ticks() { return NowNs(); }
	__fi u64 TickHz() { return 1000000000ull; }
	__fi void WatchWord(const std::atomic<u64>&, u64) { std::this_thread::yield(); }
#endif

	void LinkThread()
	{
		Threading::SetNameOfCurrentThread("GS Record");
#if defined(__linux__)
		// A wagon of the garland: the little cores, like GS back (debug.armsx2.g2recmask overrides; 0 = unpinned).
		if (const u64 mask = GSLittleStage::StageMaskFromProp("debug.armsx2.g2recmask"); mask != 0)
		{
			cpu_set_t set;
			CPU_ZERO(&set);
			for (int i = 0; i < 64; i++)
				if (mask & (u64{1} << i))
					CPU_SET(i, &set);
			sched_setaffinity(0, sizeof(set), &set);
		}
#endif
		// Watch the ring 20 ms after the last call, like the GS back stage, then sleep in the kernel.
		const u64 watch = TickHz() * s_watch_us / 1000000;
		while (!s_exit.load(std::memory_order_acquire))
		{
			ProcessAvailable();
			const u64 r = s_read.load(std::memory_order_relaxed);
			const u64 t0 = Ticks();
			while (s_write.load(std::memory_order_acquire) == r && !s_exit.load(std::memory_order_relaxed))
			{
				if (Ticks() - t0 < watch)
				{
					WatchWord(s_write, r);
					continue;
				}
				// Sleep, unless a publication slipped in: the store-fence-load on both sides means one of us sees the
				// other (the producer publishes, fences, then reads s_sleeping).
				s_sleeping.store(1, std::memory_order_seq_cst);
				if (s_write.load(std::memory_order_seq_cst) == r && !s_exit.load(std::memory_order_seq_cst))
					s_wake.Wait();
				s_sleeping.store(0, std::memory_order_relaxed);
				break;
			}
		}
		ProcessAvailable();
	}

	// ---- the producer's side ----

	/// Publishes what was written: the link (watching) sees it, or is woken if it sleeps (`lazy`: only once enough
	/// waits unread, see s_wake_bytes).
	__fi void Publish(bool lazy = false)
	{
		if (P.published == P.wpos)
			return;
		P.published = P.wpos;
		s_write.store(P.wpos, std::memory_order_release);
		if (s_mode == 2)
		{
			ProcessAvailable();
			return;
		}
		std::atomic_thread_fence(std::memory_order_seq_cst);
		if (s_sleeping.load(std::memory_order_relaxed)) [[unlikely]]
		{
			if (lazy && P.wpos - s_read.load(std::memory_order_relaxed) < s_wake_bytes)
			{
				if (s_stat)
					s_n_nowake.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			s_sleeping.store(0, std::memory_order_relaxed);
			s_wake.Post();
			if (s_stat)
				s_n_wake.fetch_add(1, std::memory_order_relaxed);
		}
	}

	/// The producer's limit was reached: wrap, or wait for room, and work out the new limit.
	__attribute__((noinline)) void Refill(u32 need)
	{
		// Every writer bounds its record by kMaxCall (a quarter of the ring) or by the API's own small limits.
		if (need > kRingBytes / 2) [[unlikely]]
			pxFailRel("VK record link: a record bigger than half the ring");
		for (;;)
		{
			const u64 boundary = (P.wpos | kRingMask) + 1; // the ring's end, as a position
			if (P.wpos + need > boundary)
			{
				Hdr* wrap = reinterpret_cast<Hdr*>(s_ring + (P.wpos & kRingMask));
				wrap->op = OP_WRAP;
				wrap->size = static_cast<u32>(boundary - P.wpos);
				P.wpos = boundary;
				continue;
			}
			u64 room = s_read.load(std::memory_order_acquire) + kRingBytes;
			if (P.wpos + need > room)
			{
				WAITMAP_SCOPE();
				const u64 t0 = s_stat ? NowNs() : 0;
				Publish();
				while (P.wpos + need > (room = s_read.load(std::memory_order_acquire) + kRingBytes))
					std::this_thread::yield();
				if (s_stat)
					s_n_full.fetch_add(1, std::memory_order_relaxed), s_full_ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
			}
			P.limit = std::min(boundary, room);
			return;
		}
	}

	/// Waits until the link has made every call written so far.
	void WaitLink()
	{
		if (!s_installed)
			return;
		if (Writable())
			Publish();
		const u64 target = s_write.load(std::memory_order_acquire);
		if (s_read.load(std::memory_order_acquire) == target)
			return;
		WAITMAP_SCOPE();
		const u64 t0 = s_stat ? NowNs() : 0;
		if (s_sleeping.load(std::memory_order_relaxed))
		{
			s_sleeping.store(0, std::memory_order_relaxed);
			s_wake.Post();
		}
		u32 spins = 0;
		while (s_read.load(std::memory_order_acquire) != target)
		{
			if (++spins < 2000)
			{
#if defined(__aarch64__)
				__asm__ volatile("yield");
#endif
			}
			else
			{
				std::this_thread::yield();
			}
		}
		if (s_stat)
			s_n_drain.fetch_add(1, std::memory_order_relaxed), s_drain_ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
	}

	/// The calls the writers do not take: the link catches up first.
	__fi void Slow(const char* why)
	{
		if (s_stat)
		{
			if (Writable())
				s_n_slow.fetch_add(1, std::memory_order_relaxed), s_slow_last = why;
			else
			{
				s_n_slow_foreign.fetch_add(1, std::memory_order_relaxed), s_foreign_last = why;
#if defined(__linux__)
				pthread_getname_np(pthread_self(), s_foreign_thread, sizeof(s_foreign_thread));
#endif
			}
		}
		WaitLink();
	}

	// A record under construction: the header, then the arguments and their copies.
	struct Rec
	{
		Hdr* h;
		u8* p;
		template <typename T>
		T* Obj()
		{
			T* o = reinterpret_cast<T*>(p);
			p += A8(sizeof(T));
			return o;
		}
		template <typename T>
		T* Arr(const T* src, u32 n)
		{
			if (n == 0 || !src)
				return nullptr;
			T* o = reinterpret_cast<T*>(p);
			std::memcpy(o, src, sizeof(T) * n);
			p += A8(sizeof(T) * n);
			return o;
		}
		void* Bytes(const void* src, size_t n)
		{
			if (n == 0 || !src)
				return nullptr;
			void* o = p;
			std::memcpy(o, src, n);
			p += A8(n);
			return o;
		}
	};

	__fi Rec Begin(Op op, size_t payload)
	{
		const u32 need = A8(sizeof(Hdr)) + A8(payload);
		if (P.wpos + need > P.limit) [[unlikely]]
			Refill(need);
		u8* at = s_ring + (P.wpos & kRingMask);
		Hdr* h = reinterpret_cast<Hdr*>(at);
		h->op = op;
		h->size = need;
		return Rec{h, at + A8(sizeof(Hdr))};
	}

	/// The record is complete; `publish` for the calls that end something (a draw, a pass, a submit), where the link
	/// should start on what was written.
	__fi void Commit(Hdr* h, bool publish, bool lazy = false)
	{
		P.wpos += h->size;
		if (publish)
			Publish(lazy);
	}

	// ---- payloads ----

	struct PCb { VkCommandBuffer cb; };
	struct PBeginCb { VkCommandBuffer cb; VkCommandBufferBeginInfo info; };
	struct PBindPipeline { VkCommandBuffer cb; VkPipelineBindPoint bp; VkPipeline pipe; };
	struct PViewport { VkCommandBuffer cb; u32 first, count; const VkViewport* v; };
	struct PScissor { VkCommandBuffer cb; u32 first, count; const VkRect2D* r; };
	struct PF1 { VkCommandBuffer cb; float a; };
	struct PF3 { VkCommandBuffer cb; float a, b, c; };
	struct PF4 { VkCommandBuffer cb; float v[4]; };
	struct PStencil { VkCommandBuffer cb; VkStencilFaceFlags face; u32 value; };
	struct PBindSets { VkCommandBuffer cb; VkPipelineBindPoint bp; VkPipelineLayout layout; u32 first, count; const VkDescriptorSet* sets; u32 ndyn; const u32* dyn; };
	struct PIndexBuf { VkCommandBuffer cb; VkBuffer buf; VkDeviceSize off; VkIndexType type; };
	struct PVertexBufs { VkCommandBuffer cb; u32 first, count; const VkBuffer* bufs; const VkDeviceSize* offs; };
	struct PDraw { VkCommandBuffer cb; u32 vc, ic, fv, fi; };
	struct PDrawIndexed { VkCommandBuffer cb; u32 ic, inst, fi; s32 vo; u32 finst; };
	struct PDispatch { VkCommandBuffer cb; u32 x, y, z; };
	struct PCopyBuffer { VkCommandBuffer cb; VkBuffer src, dst; u32 n; const VkBufferCopy* r; };
	struct PCopyImage { VkCommandBuffer cb; VkImage src; VkImageLayout sl; VkImage dst; VkImageLayout dl; u32 n; const VkImageCopy* r; };
	struct PBlitImage { VkCommandBuffer cb; VkImage src; VkImageLayout sl; VkImage dst; VkImageLayout dl; u32 n; const VkImageBlit* r; VkFilter f; };
	struct PBufToImg { VkCommandBuffer cb; VkBuffer buf; VkImage img; VkImageLayout l; u32 n; const VkBufferImageCopy* r; };
	struct PImgToBuf { VkCommandBuffer cb; VkImage img; VkImageLayout l; VkBuffer buf; u32 n; const VkBufferImageCopy* r; };
	struct PUpdateBuf { VkCommandBuffer cb; VkBuffer buf; VkDeviceSize off, size; const void* data; };
	struct PFillBuf { VkCommandBuffer cb; VkBuffer buf; VkDeviceSize off, size; u32 data; };
	struct PClearColor { VkCommandBuffer cb; VkImage img; VkImageLayout l; VkClearColorValue c; u32 n; const VkImageSubresourceRange* r; };
	struct PClearDS { VkCommandBuffer cb; VkImage img; VkImageLayout l; VkClearDepthStencilValue c; u32 n; const VkImageSubresourceRange* r; };
	struct PClearAtt { VkCommandBuffer cb; u32 na; const VkClearAttachment* a; u32 nr; const VkClearRect* r; };
	struct PBarrier
	{
		VkCommandBuffer cb; VkPipelineStageFlags src, dst; VkDependencyFlags dep;
		u32 nm; const VkMemoryBarrier* m; u32 nb; const VkBufferMemoryBarrier* b; u32 ni; const VkImageMemoryBarrier* i;
	};
	struct PQuery { VkCommandBuffer cb; VkQueryPool pool; u32 q; VkQueryControlFlags flags; };
	struct PResetQuery { VkCommandBuffer cb; VkQueryPool pool; u32 first, count; };
	struct PTimestamp { VkCommandBuffer cb; VkPipelineStageFlagBits stage; VkQueryPool pool; u32 q; };
	struct PPushConst { VkCommandBuffer cb; VkPipelineLayout layout; VkShaderStageFlags stages; u32 off, size; const void* v; };
	struct PBeginRP { VkCommandBuffer cb; VkRenderPassBeginInfo info; VkSubpassContents contents; };
	struct PNextSubpass { VkCommandBuffer cb; VkSubpassContents contents; };
	struct PPushSet { VkCommandBuffer cb; VkPipelineBindPoint bp; VkPipelineLayout layout; u32 set, n; const VkWriteDescriptorSet* w; };
	struct PUpdateSets { VkDevice dev; u32 nw; const VkWriteDescriptorSet* w; u32 nc; const VkCopyDescriptorSet* c; };
	struct PFeedback { VkCommandBuffer cb; VkImageAspectFlags aspect; };
	struct PSubmit { VkQueue q; VkSubmitInfo info; VkFence fence; };
	struct PLabel { VkCommandBuffer cb; VkDebugUtilsLabelEXT label; };
	struct PIndexRange { VkCommandBuffer cb; u32 first, count, min, max; };

	// Descriptor writes: the size of a deep copy, and the copy itself (into the record). False for a pNext.
	bool WritesSize(u32 n, const VkWriteDescriptorSet* w, size_t& sz)
	{
		sz += A8(sizeof(VkWriteDescriptorSet) * n);
		for (u32 i = 0; i < n; i++)
		{
			if (w[i].pNext)
				return false;
			if (w[i].pImageInfo)
				sz += A8(sizeof(VkDescriptorImageInfo) * w[i].descriptorCount);
			if (w[i].pBufferInfo)
				sz += A8(sizeof(VkDescriptorBufferInfo) * w[i].descriptorCount);
			if (w[i].pTexelBufferView)
				sz += A8(sizeof(VkBufferView) * w[i].descriptorCount);
		}
		return true;
	}
	const VkWriteDescriptorSet* WritesCopy(Rec& r, u32 n, const VkWriteDescriptorSet* w)
	{
		VkWriteDescriptorSet* o = r.Arr(w, n);
		for (u32 i = 0; i < n; i++)
		{
			o[i].pImageInfo = r.Arr(w[i].pImageInfo, w[i].descriptorCount);
			o[i].pBufferInfo = r.Arr(w[i].pBufferInfo, w[i].descriptorCount);
			o[i].pTexelBufferView = r.Arr(w[i].pTexelBufferView, w[i].descriptorCount);
		}
		return o;
	}

	template <typename T>
	bool NoNext(const T* p, u32 n)
	{
		for (u32 i = 0; i < n; i++)
			if (p[i].pNext)
				return false;
		return true;
	}

	// ---- writers: one per recorded entry point ----

	VKAPI_ATTR VkResult VKAPI_CALL W_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* info)
	{
		if (!Writable() || info->pNext || info->pInheritanceInfo)
		{
			Slow("BeginCommandBuffer");
			return R.vkBeginCommandBuffer(cb, info);
		}
		Rec r = Begin(OP_BeginCommandBuffer, sizeof(PBeginCb));
		PBeginCb* p = r.Obj<PBeginCb>();
		p->cb = cb;
		p->info = *info;
		Commit(r.h, false);
		return VK_SUCCESS;
	}
	VKAPI_ATTR VkResult VKAPI_CALL W_EndCommandBuffer(VkCommandBuffer cb)
	{
		if (!Writable())
		{
			Slow("EndCommandBuffer");
			return R.vkEndCommandBuffer(cb);
		}
		Rec r = Begin(OP_EndCommandBuffer, sizeof(PCb));
		r.Obj<PCb>()->cb = cb;
		Commit(r.h, true);
		return VK_SUCCESS;
	}
	VKAPI_ATTR void VKAPI_CALL W_BindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline pipe)
	{
		if (!Writable())
		{
			Slow("BindPipeline");
			return R.vkCmdBindPipeline(cb, bp, pipe);
		}
		Rec r = Begin(OP_BindPipeline, sizeof(PBindPipeline));
		*r.Obj<PBindPipeline>() = {cb, bp, pipe};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_SetViewport(VkCommandBuffer cb, u32 first, u32 count, const VkViewport* v)
	{
		if (!Writable())
		{
			Slow("SetViewport");
			return R.vkCmdSetViewport(cb, first, count, v);
		}
		Rec r = Begin(OP_SetViewport, sizeof(PViewport) + A8(sizeof(VkViewport) * count));
		PViewport* p = r.Obj<PViewport>();
		*p = {cb, first, count, nullptr};
		p->v = r.Arr(v, count);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_SetScissor(VkCommandBuffer cb, u32 first, u32 count, const VkRect2D* s)
	{
		if (!Writable())
		{
			Slow("SetScissor");
			return R.vkCmdSetScissor(cb, first, count, s);
		}
		Rec r = Begin(OP_SetScissor, sizeof(PScissor) + A8(sizeof(VkRect2D) * count));
		PScissor* p = r.Obj<PScissor>();
		*p = {cb, first, count, nullptr};
		p->r = r.Arr(s, count);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_SetLineWidth(VkCommandBuffer cb, float w)
	{
		if (!Writable())
		{
			Slow("SetLineWidth");
			return R.vkCmdSetLineWidth(cb, w);
		}
		Rec r = Begin(OP_SetLineWidth, sizeof(PF1));
		*r.Obj<PF1>() = {cb, w};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_SetDepthBias(VkCommandBuffer cb, float a, float b, float c)
	{
		if (!Writable())
		{
			Slow("SetDepthBias");
			return R.vkCmdSetDepthBias(cb, a, b, c);
		}
		Rec r = Begin(OP_SetDepthBias, sizeof(PF3));
		*r.Obj<PF3>() = {cb, a, b, c};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_SetBlendConstants(VkCommandBuffer cb, const float v[4])
	{
		if (!Writable())
		{
			Slow("SetBlendConstants");
			return R.vkCmdSetBlendConstants(cb, v);
		}
		Rec r = Begin(OP_SetBlendConstants, sizeof(PF4));
		PF4* p = r.Obj<PF4>();
		p->cb = cb;
		std::memcpy(p->v, v, sizeof(p->v));
		Commit(r.h, false);
	}
#define REC_STENCIL(NAME, FN)                                                                      \
	VKAPI_ATTR void VKAPI_CALL W_##NAME(VkCommandBuffer cb, VkStencilFaceFlags face, u32 value)   \
	{                                                                                              \
		if (!Writable())                                                                           \
		{                                                                                          \
			Slow(#NAME);                                                                           \
			return R.FN(cb, face, value);                                                          \
		}                                                                                          \
		Rec r = Begin(OP_##NAME, sizeof(PStencil));                                                \
		*r.Obj<PStencil>() = {cb, face, value};                                                    \
		Commit(r.h, false);                                                                        \
	}
	REC_STENCIL(SetStencilCompareMask, vkCmdSetStencilCompareMask)
	REC_STENCIL(SetStencilWriteMask, vkCmdSetStencilWriteMask)
	REC_STENCIL(SetStencilReference, vkCmdSetStencilReference)
#undef REC_STENCIL
	VKAPI_ATTR void VKAPI_CALL W_BindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout,
		u32 first, u32 count, const VkDescriptorSet* sets, u32 ndyn, const u32* dyn)
	{
		if (!Writable())
		{
			Slow("BindDescriptorSets");
			return R.vkCmdBindDescriptorSets(cb, bp, layout, first, count, sets, ndyn, dyn);
		}
		Rec r = Begin(OP_BindDescriptorSets, sizeof(PBindSets) + A8(sizeof(VkDescriptorSet) * count) + A8(sizeof(u32) * ndyn));
		PBindSets* p = r.Obj<PBindSets>();
		*p = {cb, bp, layout, first, count, nullptr, ndyn, nullptr};
		p->sets = r.Arr(sets, count);
		p->dyn = r.Arr(dyn, ndyn);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_BindIndexBuffer(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkIndexType type)
	{
		if (!Writable())
		{
			Slow("BindIndexBuffer");
			return R.vkCmdBindIndexBuffer(cb, buf, off, type);
		}
		Rec r = Begin(OP_BindIndexBuffer, sizeof(PIndexBuf));
		*r.Obj<PIndexBuf>() = {cb, buf, off, type};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_BindVertexBuffers(VkCommandBuffer cb, u32 first, u32 count, const VkBuffer* bufs, const VkDeviceSize* offs)
	{
		if (!Writable())
		{
			Slow("BindVertexBuffers");
			return R.vkCmdBindVertexBuffers(cb, first, count, bufs, offs);
		}
		Rec r = Begin(OP_BindVertexBuffers, sizeof(PVertexBufs) + A8(sizeof(VkBuffer) * count) + A8(sizeof(VkDeviceSize) * count));
		PVertexBufs* p = r.Obj<PVertexBufs>();
		*p = {cb, first, count, nullptr, nullptr};
		p->bufs = r.Arr(bufs, count);
		p->offs = r.Arr(offs, count);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_Draw(VkCommandBuffer cb, u32 vc, u32 ic, u32 fv, u32 fi)
	{
		if (!Writable())
		{
			Slow("Draw");
			return R.vkCmdDraw(cb, vc, ic, fv, fi);
		}
		Rec r = Begin(OP_Draw, sizeof(PDraw));
		*r.Obj<PDraw>() = {cb, vc, ic, fv, fi};
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_DrawIndexed(VkCommandBuffer cb, u32 ic, u32 inst, u32 fi, s32 vo, u32 finst)
	{
		if (!Writable())
		{
			Slow("DrawIndexed");
			return R.vkCmdDrawIndexed(cb, ic, inst, fi, vo, finst);
		}
		Rec r = Begin(OP_DrawIndexed, sizeof(PDrawIndexed));
		*r.Obj<PDrawIndexed>() = {cb, ic, inst, fi, vo, finst};
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_Dispatch(VkCommandBuffer cb, u32 x, u32 y, u32 z)
	{
		if (!Writable())
		{
			Slow("Dispatch");
			return R.vkCmdDispatch(cb, x, y, z);
		}
		Rec r = Begin(OP_Dispatch, sizeof(PDispatch));
		*r.Obj<PDispatch>() = {cb, x, y, z};
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_CopyBuffer(VkCommandBuffer cb, VkBuffer src, VkBuffer dst, u32 n, const VkBufferCopy* reg)
	{
		if (!Writable())
		{
			Slow("CopyBuffer");
			return R.vkCmdCopyBuffer(cb, src, dst, n, reg);
		}
		Rec r = Begin(OP_CopyBuffer, sizeof(PCopyBuffer) + A8(sizeof(VkBufferCopy) * n));
		PCopyBuffer* p = r.Obj<PCopyBuffer>();
		*p = {cb, src, dst, n, nullptr};
		p->r = r.Arr(reg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_CopyImage(VkCommandBuffer cb, VkImage src, VkImageLayout sl, VkImage dst, VkImageLayout dl, u32 n, const VkImageCopy* reg)
	{
		if (!Writable())
		{
			Slow("CopyImage");
			return R.vkCmdCopyImage(cb, src, sl, dst, dl, n, reg);
		}
		Rec r = Begin(OP_CopyImage, sizeof(PCopyImage) + A8(sizeof(VkImageCopy) * n));
		PCopyImage* p = r.Obj<PCopyImage>();
		*p = {cb, src, sl, dst, dl, n, nullptr};
		p->r = r.Arr(reg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_BlitImage(VkCommandBuffer cb, VkImage src, VkImageLayout sl, VkImage dst, VkImageLayout dl, u32 n, const VkImageBlit* reg, VkFilter f)
	{
		if (!Writable())
		{
			Slow("BlitImage");
			return R.vkCmdBlitImage(cb, src, sl, dst, dl, n, reg, f);
		}
		Rec r = Begin(OP_BlitImage, sizeof(PBlitImage) + A8(sizeof(VkImageBlit) * n));
		PBlitImage* p = r.Obj<PBlitImage>();
		*p = {cb, src, sl, dst, dl, n, nullptr, f};
		p->r = r.Arr(reg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_CopyBufferToImage(VkCommandBuffer cb, VkBuffer buf, VkImage img, VkImageLayout l, u32 n, const VkBufferImageCopy* reg)
	{
		if (!Writable())
		{
			Slow("CopyBufferToImage");
			return R.vkCmdCopyBufferToImage(cb, buf, img, l, n, reg);
		}
		Rec r = Begin(OP_CopyBufferToImage, sizeof(PBufToImg) + A8(sizeof(VkBufferImageCopy) * n));
		PBufToImg* p = r.Obj<PBufToImg>();
		*p = {cb, buf, img, l, n, nullptr};
		p->r = r.Arr(reg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_CopyImageToBuffer(VkCommandBuffer cb, VkImage img, VkImageLayout l, VkBuffer buf, u32 n, const VkBufferImageCopy* reg)
	{
		if (!Writable())
		{
			Slow("CopyImageToBuffer");
			return R.vkCmdCopyImageToBuffer(cb, img, l, buf, n, reg);
		}
		Rec r = Begin(OP_CopyImageToBuffer, sizeof(PImgToBuf) + A8(sizeof(VkBufferImageCopy) * n));
		PImgToBuf* p = r.Obj<PImgToBuf>();
		*p = {cb, img, l, buf, n, nullptr};
		p->r = r.Arr(reg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_UpdateBuffer(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkDeviceSize size, const void* data)
	{
		if (!Writable() || size > kMaxCall)
		{
			Slow("UpdateBuffer");
			return R.vkCmdUpdateBuffer(cb, buf, off, size, data);
		}
		Rec r = Begin(OP_UpdateBuffer, sizeof(PUpdateBuf) + A8(static_cast<size_t>(size)));
		PUpdateBuf* p = r.Obj<PUpdateBuf>();
		*p = {cb, buf, off, size, nullptr};
		p->data = r.Bytes(data, static_cast<size_t>(size));
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_FillBuffer(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkDeviceSize size, u32 data)
	{
		if (!Writable())
		{
			Slow("FillBuffer");
			return R.vkCmdFillBuffer(cb, buf, off, size, data);
		}
		Rec r = Begin(OP_FillBuffer, sizeof(PFillBuf));
		*r.Obj<PFillBuf>() = {cb, buf, off, size, data};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_ClearColorImage(VkCommandBuffer cb, VkImage img, VkImageLayout l, const VkClearColorValue* c, u32 n, const VkImageSubresourceRange* rg)
	{
		if (!Writable())
		{
			Slow("ClearColorImage");
			return R.vkCmdClearColorImage(cb, img, l, c, n, rg);
		}
		Rec r = Begin(OP_ClearColorImage, sizeof(PClearColor) + A8(sizeof(VkImageSubresourceRange) * n));
		PClearColor* p = r.Obj<PClearColor>();
		p->cb = cb, p->img = img, p->l = l, p->c = *c, p->n = n;
		p->r = r.Arr(rg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_ClearDepthStencilImage(VkCommandBuffer cb, VkImage img, VkImageLayout l, const VkClearDepthStencilValue* c, u32 n, const VkImageSubresourceRange* rg)
	{
		if (!Writable())
		{
			Slow("ClearDepthStencilImage");
			return R.vkCmdClearDepthStencilImage(cb, img, l, c, n, rg);
		}
		Rec r = Begin(OP_ClearDepthStencilImage, sizeof(PClearDS) + A8(sizeof(VkImageSubresourceRange) * n));
		PClearDS* p = r.Obj<PClearDS>();
		p->cb = cb, p->img = img, p->l = l, p->c = *c, p->n = n;
		p->r = r.Arr(rg, n);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_ClearAttachments(VkCommandBuffer cb, u32 na, const VkClearAttachment* a, u32 nr, const VkClearRect* rc)
	{
		if (!Writable())
		{
			Slow("ClearAttachments");
			return R.vkCmdClearAttachments(cb, na, a, nr, rc);
		}
		Rec r = Begin(OP_ClearAttachments, sizeof(PClearAtt) + A8(sizeof(VkClearAttachment) * na) + A8(sizeof(VkClearRect) * nr));
		PClearAtt* p = r.Obj<PClearAtt>();
		*p = {cb, na, nullptr, nr, nullptr};
		p->a = r.Arr(a, na);
		p->r = r.Arr(rc, nr);
		Commit(r.h, true, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_PipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags dep,
		u32 nm, const VkMemoryBarrier* m, u32 nb, const VkBufferMemoryBarrier* b, u32 ni, const VkImageMemoryBarrier* i)
	{
		if (!Writable() || !NoNext(m, nm) || !NoNext(b, nb) || !NoNext(i, ni))
		{
			Slow("PipelineBarrier");
			return R.vkCmdPipelineBarrier(cb, src, dst, dep, nm, m, nb, b, ni, i);
		}
		Rec r = Begin(OP_PipelineBarrier, sizeof(PBarrier) + A8(sizeof(VkMemoryBarrier) * nm) +
			A8(sizeof(VkBufferMemoryBarrier) * nb) + A8(sizeof(VkImageMemoryBarrier) * ni));
		PBarrier* p = r.Obj<PBarrier>();
		*p = {cb, src, dst, dep, nm, nullptr, nb, nullptr, ni, nullptr};
		p->m = r.Arr(m, nm);
		p->b = r.Arr(b, nb);
		p->i = r.Arr(i, ni);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_BeginQuery(VkCommandBuffer cb, VkQueryPool pool, u32 q, VkQueryControlFlags flags)
	{
		if (!Writable())
		{
			Slow("BeginQuery");
			return R.vkCmdBeginQuery(cb, pool, q, flags);
		}
		Rec r = Begin(OP_BeginQuery, sizeof(PQuery));
		*r.Obj<PQuery>() = {cb, pool, q, flags};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_EndQuery(VkCommandBuffer cb, VkQueryPool pool, u32 q)
	{
		if (!Writable())
		{
			Slow("EndQuery");
			return R.vkCmdEndQuery(cb, pool, q);
		}
		Rec r = Begin(OP_EndQuery, sizeof(PQuery));
		*r.Obj<PQuery>() = {cb, pool, q, 0};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_ResetQueryPool(VkCommandBuffer cb, VkQueryPool pool, u32 first, u32 count)
	{
		if (!Writable())
		{
			Slow("ResetQueryPool");
			return R.vkCmdResetQueryPool(cb, pool, first, count);
		}
		Rec r = Begin(OP_ResetQueryPool, sizeof(PResetQuery));
		*r.Obj<PResetQuery>() = {cb, pool, first, count};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_WriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool pool, u32 q)
	{
		if (!Writable())
		{
			Slow("WriteTimestamp");
			return R.vkCmdWriteTimestamp(cb, stage, pool, q);
		}
		Rec r = Begin(OP_WriteTimestamp, sizeof(PTimestamp));
		*r.Obj<PTimestamp>() = {cb, stage, pool, q};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_PushConstants(VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages, u32 off, u32 size, const void* v)
	{
		if (!Writable())
		{
			Slow("PushConstants");
			return R.vkCmdPushConstants(cb, layout, stages, off, size, v);
		}
		Rec r = Begin(OP_PushConstants, sizeof(PPushConst) + A8(size));
		PPushConst* p = r.Obj<PPushConst>();
		*p = {cb, layout, stages, off, size, nullptr};
		p->v = r.Bytes(v, size);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_BeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* info, VkSubpassContents contents)
	{
		if (!Writable() || info->pNext)
		{
			Slow("BeginRenderPass");
			return R.vkCmdBeginRenderPass(cb, info, contents);
		}
		Rec r = Begin(OP_BeginRenderPass, sizeof(PBeginRP) + A8(sizeof(VkClearValue) * info->clearValueCount));
		PBeginRP* p = r.Obj<PBeginRP>();
		p->cb = cb;
		p->info = *info;
		p->contents = contents;
		p->info.pClearValues = r.Arr(info->pClearValues, info->clearValueCount);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_NextSubpass(VkCommandBuffer cb, VkSubpassContents contents)
	{
		if (!Writable())
		{
			Slow("NextSubpass");
			return R.vkCmdNextSubpass(cb, contents);
		}
		Rec r = Begin(OP_NextSubpass, sizeof(PNextSubpass));
		*r.Obj<PNextSubpass>() = {cb, contents};
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_EndRenderPass(VkCommandBuffer cb)
	{
		if (!Writable())
		{
			Slow("EndRenderPass");
			return R.vkCmdEndRenderPass(cb);
		}
		Rec r = Begin(OP_EndRenderPass, sizeof(PCb));
		r.Obj<PCb>()->cb = cb;
		Commit(r.h, true);
	}
	VKAPI_ATTR void VKAPI_CALL W_PushDescriptorSet(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, u32 set, u32 n, const VkWriteDescriptorSet* w)
	{
		size_t sz = sizeof(PPushSet);
		if (!Writable() || !WritesSize(n, w, sz) || sz > kMaxCall)
		{
			Slow("PushDescriptorSet");
			return R.vkCmdPushDescriptorSetKHR(cb, bp, layout, set, n, w);
		}
		Rec r = Begin(OP_PushDescriptorSet, sz);
		PPushSet* p = r.Obj<PPushSet>();
		*p = {cb, bp, layout, set, n, nullptr};
		p->w = WritesCopy(r, n, w);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_UpdateDescriptorSets(VkDevice dev, u32 nw, const VkWriteDescriptorSet* w, u32 nc, const VkCopyDescriptorSet* c)
	{
		size_t sz = sizeof(PUpdateSets) + A8(sizeof(VkCopyDescriptorSet) * nc);
		if (!Writable() || !WritesSize(nw, w, sz) || !NoNext(c, nc) || sz > kMaxCall)
		{
			Slow("UpdateDescriptorSets");
			return R.vkUpdateDescriptorSets(dev, nw, w, nc, c);
		}
		Rec r = Begin(OP_UpdateDescriptorSets, sz);
		PUpdateSets* p = r.Obj<PUpdateSets>();
		*p = {dev, nw, nullptr, nc, nullptr};
		p->w = WritesCopy(r, nw, w);
		p->c = r.Arr(c, nc);
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_FeedbackLoopEnable(VkCommandBuffer cb, VkImageAspectFlags aspect)
	{
		if (!Writable())
		{
			Slow("FeedbackLoopEnable");
			return R.vkCmdSetAttachmentFeedbackLoopEnableEXT(cb, aspect);
		}
		Rec r = Begin(OP_FeedbackLoopEnable, sizeof(PFeedback));
		*r.Obj<PFeedback>() = {cb, aspect};
		Commit(r.h, false);
	}
	VKAPI_ATTR VkResult VKAPI_CALL W_QueueSubmit(VkQueue q, u32 n, const VkSubmitInfo* s, VkFence fence)
	{
		// Only a plain submit is recorded: a semaphore orders work against the swap chain or another queue, whose
		// other half (an acquire, a present) runs elsewhere and must not overtake this submit.
		if (!Writable() || n != 1 || s->pNext || s->waitSemaphoreCount || s->signalSemaphoreCount)
		{
			Slow("QueueSubmit");
			return R.vkQueueSubmit(q, n, s, fence);
		}
		Rec r = Begin(OP_QueueSubmit, sizeof(PSubmit) + A8(sizeof(VkCommandBuffer) * s->commandBufferCount));
		PSubmit* p = r.Obj<PSubmit>();
		p->q = q;
		p->info = *s;
		p->fence = fence;
		p->info.pCommandBuffers = r.Arr(s->pCommandBuffers, s->commandBufferCount);
		Commit(r.h, true);
		return VK_SUCCESS;
	}
	VKAPI_ATTR void VKAPI_CALL W_BeginLabel(VkCommandBuffer cb, const VkDebugUtilsLabelEXT* l)
	{
		const size_t len = (l->pLabelName ? std::strlen(l->pLabelName) : 0) + 1;
		if (!Writable() || l->pNext || len > 4096)
		{
			Slow("BeginLabel");
			return R.vkCmdBeginDebugUtilsLabelEXT(cb, l);
		}
		Rec r = Begin(OP_BeginLabel, sizeof(PLabel) + A8(len));
		PLabel* p = r.Obj<PLabel>();
		p->cb = cb;
		p->label = *l;
		p->label.pLabelName = static_cast<const char*>(r.Bytes(l->pLabelName ? l->pLabelName : "", len));
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_EndLabel(VkCommandBuffer cb)
	{
		if (!Writable())
		{
			Slow("EndLabel");
			return R.vkCmdEndDebugUtilsLabelEXT(cb);
		}
		Rec r = Begin(OP_EndLabel, sizeof(PCb));
		r.Obj<PCb>()->cb = cb;
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_InsertLabel(VkCommandBuffer cb, const VkDebugUtilsLabelEXT* l)
	{
		const size_t len = (l->pLabelName ? std::strlen(l->pLabelName) : 0) + 1;
		if (!Writable() || l->pNext || len > 4096)
		{
			Slow("InsertLabel");
			return R.vkCmdInsertDebugUtilsLabelEXT(cb, l);
		}
		Rec r = Begin(OP_InsertLabel, sizeof(PLabel) + A8(len));
		PLabel* p = r.Obj<PLabel>();
		p->cb = cb;
		p->label = *l;
		p->label.pLabelName = static_cast<const char*>(r.Bytes(l->pLabelName ? l->pLabelName : "", len));
		Commit(r.h, false);
	}
	VKAPI_ATTR void VKAPI_CALL W_SetIndexRange(VkCommandBuffer cb, u32 first, u32 count, u32 mn, u32 mx)
	{
		if (!Writable())
		{
			Slow("SetIndexRange");
			return R.SetIndexRange(cb, first, count, mn, mx);
		}
		Rec r = Begin(OP_SetIndexRange, sizeof(PIndexRange));
		*r.Obj<PIndexRange>() = {cb, first, count, mn, mx};
		Commit(r.h, false);
	}

	// ---- the calls that wait for the link and run where they are ----

	VKAPI_ATTR VkResult VKAPI_CALL S_WaitForFences(VkDevice d, u32 n, const VkFence* f, VkBool32 all, u64 t)
	{
		Slow("WaitForFences");
		if (const int e = s_link_error.load(std::memory_order_acquire)) [[unlikely]]
			return static_cast<VkResult>(e);
		return R.vkWaitForFences(d, n, f, all, t);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_GetFenceStatus(VkDevice d, VkFence f)
	{
		Slow("GetFenceStatus");
		if (const int e = s_link_error.load(std::memory_order_acquire)) [[unlikely]]
			return static_cast<VkResult>(e);
		return R.vkGetFenceStatus(d, f);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_ResetFences(VkDevice d, u32 n, const VkFence* f)
	{
		Slow("ResetFences");
		return R.vkResetFences(d, n, f);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_QueueWaitIdle(VkQueue q)
	{
		Slow("QueueWaitIdle");
		if (const int e = s_link_error.load(std::memory_order_acquire)) [[unlikely]]
			return static_cast<VkResult>(e);
		return R.vkQueueWaitIdle(q);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_DeviceWaitIdle(VkDevice d)
	{
		Slow("DeviceWaitIdle");
		if (const int e = s_link_error.load(std::memory_order_acquire)) [[unlikely]]
			return static_cast<VkResult>(e);
		return R.vkDeviceWaitIdle(d);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_ResetCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f)
	{
		Slow("ResetCommandPool");
		return R.vkResetCommandPool(d, p, f);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f)
	{
		Slow("ResetCommandBuffer");
		return R.vkResetCommandBuffer(cb, f);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_ResetDescriptorPool(VkDevice d, VkDescriptorPool p, VkDescriptorPoolResetFlags f)
	{
		Slow("ResetDescriptorPool");
		return R.vkResetDescriptorPool(d, p, f);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_FreeDescriptorSets(VkDevice d, VkDescriptorPool p, u32 n, const VkDescriptorSet* s)
	{
		Slow("FreeDescriptorSets");
		return R.vkFreeDescriptorSets(d, p, n, s);
	}
	VKAPI_ATTR void VKAPI_CALL S_FreeCommandBuffers(VkDevice d, VkCommandPool p, u32 n, const VkCommandBuffer* c)
	{
		Slow("FreeCommandBuffers");
		R.vkFreeCommandBuffers(d, p, n, c);
	}
	VKAPI_ATTR VkResult VKAPI_CALL S_GetQueryPoolResults(VkDevice d, VkQueryPool p, u32 first, u32 count, size_t size, void* data, VkDeviceSize stride, VkQueryResultFlags f)
	{
		Slow("GetQueryPoolResults");
		return R.vkGetQueryPoolResults(d, p, first, count, size, data, stride, f);
	}
#define REC_DESTROY(FN, T)                                                                    \
	VKAPI_ATTR void VKAPI_CALL S_##FN(VkDevice d, T o, const VkAllocationCallbacks* a)        \
	{                                                                                         \
		Slow(#FN);                                                                            \
		R.FN(d, o, a);                                                                        \
	}
	REC_DESTROY(vkDestroyPipeline, VkPipeline)
	REC_DESTROY(vkDestroyFramebuffer, VkFramebuffer)
	REC_DESTROY(vkDestroyImageView, VkImageView)
	REC_DESTROY(vkDestroyImage, VkImage)
	REC_DESTROY(vkDestroyBuffer, VkBuffer)
	REC_DESTROY(vkDestroyBufferView, VkBufferView)
	REC_DESTROY(vkDestroySampler, VkSampler)
	REC_DESTROY(vkFreeMemory, VkDeviceMemory)
	REC_DESTROY(vkDestroyRenderPass, VkRenderPass)
	REC_DESTROY(vkDestroyDescriptorPool, VkDescriptorPool)
	REC_DESTROY(vkDestroyPipelineLayout, VkPipelineLayout)
	REC_DESTROY(vkDestroyDescriptorSetLayout, VkDescriptorSetLayout)
	REC_DESTROY(vkDestroyQueryPool, VkQueryPool)
#undef REC_DESTROY

	// ---- the link's side: one call per record ----

	void Exec(const Hdr* h)
	{
		const void* a = reinterpret_cast<const u8*>(h) + A8(sizeof(Hdr));
#define P(T) const T* p = static_cast<const T*>(a)
		switch (h->op)
		{
			case OP_BeginCommandBuffer: { P(PBeginCb); NoteLinkError(R.vkBeginCommandBuffer(p->cb, &p->info), "vkBeginCommandBuffer"); break; }
			case OP_EndCommandBuffer: { P(PCb); NoteLinkError(R.vkEndCommandBuffer(p->cb), "vkEndCommandBuffer"); break; }
			case OP_BindPipeline: { P(PBindPipeline); R.vkCmdBindPipeline(p->cb, p->bp, p->pipe); break; }
			case OP_SetViewport: { P(PViewport); R.vkCmdSetViewport(p->cb, p->first, p->count, p->v); break; }
			case OP_SetScissor: { P(PScissor); R.vkCmdSetScissor(p->cb, p->first, p->count, p->r); break; }
			case OP_SetLineWidth: { P(PF1); R.vkCmdSetLineWidth(p->cb, p->a); break; }
			case OP_SetDepthBias: { P(PF3); R.vkCmdSetDepthBias(p->cb, p->a, p->b, p->c); break; }
			case OP_SetBlendConstants: { P(PF4); R.vkCmdSetBlendConstants(p->cb, p->v); break; }
			case OP_SetStencilCompareMask: { P(PStencil); R.vkCmdSetStencilCompareMask(p->cb, p->face, p->value); break; }
			case OP_SetStencilWriteMask: { P(PStencil); R.vkCmdSetStencilWriteMask(p->cb, p->face, p->value); break; }
			case OP_SetStencilReference: { P(PStencil); R.vkCmdSetStencilReference(p->cb, p->face, p->value); break; }
			case OP_BindDescriptorSets: { P(PBindSets); R.vkCmdBindDescriptorSets(p->cb, p->bp, p->layout, p->first, p->count, p->sets, p->ndyn, p->dyn); break; }
			case OP_BindIndexBuffer: { P(PIndexBuf); R.vkCmdBindIndexBuffer(p->cb, p->buf, p->off, p->type); break; }
			case OP_BindVertexBuffers: { P(PVertexBufs); R.vkCmdBindVertexBuffers(p->cb, p->first, p->count, p->bufs, p->offs); break; }
			case OP_Draw: { P(PDraw); R.vkCmdDraw(p->cb, p->vc, p->ic, p->fv, p->fi); break; }
			case OP_DrawIndexed: { P(PDrawIndexed); R.vkCmdDrawIndexed(p->cb, p->ic, p->inst, p->fi, p->vo, p->finst); break; }
			case OP_Dispatch: { P(PDispatch); R.vkCmdDispatch(p->cb, p->x, p->y, p->z); break; }
			case OP_CopyBuffer: { P(PCopyBuffer); R.vkCmdCopyBuffer(p->cb, p->src, p->dst, p->n, p->r); break; }
			case OP_CopyImage: { P(PCopyImage); R.vkCmdCopyImage(p->cb, p->src, p->sl, p->dst, p->dl, p->n, p->r); break; }
			case OP_BlitImage: { P(PBlitImage); R.vkCmdBlitImage(p->cb, p->src, p->sl, p->dst, p->dl, p->n, p->r, p->f); break; }
			case OP_CopyBufferToImage: { P(PBufToImg); R.vkCmdCopyBufferToImage(p->cb, p->buf, p->img, p->l, p->n, p->r); break; }
			case OP_CopyImageToBuffer: { P(PImgToBuf); R.vkCmdCopyImageToBuffer(p->cb, p->img, p->l, p->buf, p->n, p->r); break; }
			case OP_UpdateBuffer: { P(PUpdateBuf); R.vkCmdUpdateBuffer(p->cb, p->buf, p->off, p->size, p->data); break; }
			case OP_FillBuffer: { P(PFillBuf); R.vkCmdFillBuffer(p->cb, p->buf, p->off, p->size, p->data); break; }
			case OP_ClearColorImage: { P(PClearColor); R.vkCmdClearColorImage(p->cb, p->img, p->l, &p->c, p->n, p->r); break; }
			case OP_ClearDepthStencilImage: { P(PClearDS); R.vkCmdClearDepthStencilImage(p->cb, p->img, p->l, &p->c, p->n, p->r); break; }
			case OP_ClearAttachments: { P(PClearAtt); R.vkCmdClearAttachments(p->cb, p->na, p->a, p->nr, p->r); break; }
			case OP_PipelineBarrier: { P(PBarrier); R.vkCmdPipelineBarrier(p->cb, p->src, p->dst, p->dep, p->nm, p->m, p->nb, p->b, p->ni, p->i); break; }
			case OP_BeginQuery: { P(PQuery); R.vkCmdBeginQuery(p->cb, p->pool, p->q, p->flags); break; }
			case OP_EndQuery: { P(PQuery); R.vkCmdEndQuery(p->cb, p->pool, p->q); break; }
			case OP_ResetQueryPool: { P(PResetQuery); R.vkCmdResetQueryPool(p->cb, p->pool, p->first, p->count); break; }
			case OP_WriteTimestamp: { P(PTimestamp); R.vkCmdWriteTimestamp(p->cb, p->stage, p->pool, p->q); break; }
			case OP_PushConstants: { P(PPushConst); R.vkCmdPushConstants(p->cb, p->layout, p->stages, p->off, p->size, p->v); break; }
			case OP_BeginRenderPass: { P(PBeginRP); R.vkCmdBeginRenderPass(p->cb, &p->info, p->contents); break; }
			case OP_NextSubpass: { P(PNextSubpass); R.vkCmdNextSubpass(p->cb, p->contents); break; }
			case OP_EndRenderPass: { P(PCb); R.vkCmdEndRenderPass(p->cb); break; }
			case OP_PushDescriptorSet: { P(PPushSet); R.vkCmdPushDescriptorSetKHR(p->cb, p->bp, p->layout, p->set, p->n, p->w); break; }
			case OP_UpdateDescriptorSets: { P(PUpdateSets); R.vkUpdateDescriptorSets(p->dev, p->nw, p->w, p->nc, p->c); break; }
			case OP_FeedbackLoopEnable: { P(PFeedback); R.vkCmdSetAttachmentFeedbackLoopEnableEXT(p->cb, p->aspect); break; }
			case OP_QueueSubmit:
			{
				P(PSubmit);
				NoteLinkError(R.vkQueueSubmit(p->q, 1, &p->info, p->fence), "vkQueueSubmit");
				break;
			}
			case OP_BeginLabel: { P(PLabel); R.vkCmdBeginDebugUtilsLabelEXT(p->cb, &p->label); break; }
			case OP_EndLabel: { P(PCb); R.vkCmdEndDebugUtilsLabelEXT(p->cb); break; }
			case OP_InsertLabel: { P(PLabel); R.vkCmdInsertDebugUtilsLabelEXT(p->cb, &p->label); break; }
			case OP_SetIndexRange: { P(PIndexRange); R.SetIndexRange(p->cb, p->first, p->count, p->min, p->max); break; }
			default:
				Console.Error("VK record link: unknown record %u", h->op);
				break;
		}
#undef P
		if (s_stat)
		{
			s_n_op[h->op]++;
			s_bytes += h->size;
			StatTick();
		}
	}

	void StatTick()
	{
		static u32 n = 0;
		if ((++n & 1023) != 0)
			return;
		const u64 now = NowNs();
		if (s_stat_last == 0)
			s_stat_last = now;
		if (now - s_stat_last < 2000000000ull)
			return;
		const double s = double(now - s_stat_last) / 1e9;
		u64 total = 0;
		for (u64 c : s_n_op)
			total += c;
		auto take = [](std::atomic<u64>& c) { return static_cast<double>(c.exchange(0, std::memory_order_relaxed)); };
		const double slow = take(s_n_slow), foreign = take(s_n_slow_foreign), drains = take(s_n_drain), drain_ns = take(s_drain_ns);
		const double full = take(s_n_full), full_ns = take(s_full_ns), wakes = take(s_n_wake), nowakes = take(s_n_nowake);
		Console.WriteLn("G2REC per s: calls %.0f (%.0f KB) | draws %.0f | slow %.0f (last %s) foreign %.0f (last %s on %s) | waits %.0f %.2f ms | ring full %.0f %.2f ms | wakes %.0f | wakes skipped %.0f (min %u B)",
			total / s, s_bytes / 1024.0 / s, (s_n_op[OP_Draw] + s_n_op[OP_DrawIndexed]) / s, slow / s, s_slow_last,
			foreign / s, s_foreign_last, s_foreign_thread, drains / s, drain_ns / 1e6 / s, full / s, full_ns / 1e6 / s, wakes / s, nowakes / s, s_wake_bytes);
		std::memset(s_n_op, 0, sizeof(s_n_op));
		s_bytes = 0;
		s_stat_last = now;
	}
} // namespace

int Mode()
{
	if (s_mode < 0)
		s_mode = ReadMode();
	return s_mode;
}

bool Installed()
{
	return s_installed;
}

bool IsProducerThread()
{
	return Writable();
}

void SetProducerThread(bool producer)
{
	if (!producer)
		Flush();
#if defined(__aarch64__)
	if (producer)
		s_producer_tp = ThreadPointer();
	else if (s_producer_tp == ThreadPointer())
		s_producer_tp = nullptr;
#else
	t_producer = producer;
#endif
}

void Drain()
{
	if (s_installed)
		WaitLink();
}

void Flush()
{
	if (s_installed && Writable())
		Publish();
}

PFN_SetIndexRange WrapSetIndexRange(PFN_SetIndexRange real)
{
	if (!s_installed || !real)
		return real;
	R.SetIndexRange = real;
	return &W_SetIndexRange;
}

void Install(VkDevice device)
{
	if (s_installed || Mode() == 0)
		return;
	(void)device;

	// The ring's size and the link's watch, from the props.
	{
		u32 ring_kb = 256;
		if (const char* e = std::getenv("DEBUG_ARMSX2_G2RECRING"); e && *e)
			ring_kb = static_cast<u32>(std::atoi(e));
		if (const char* e = std::getenv("DEBUG_ARMSX2_G2RECWATCH"); e && *e)
			s_watch_us = static_cast<u32>(std::atoi(e));
		if (const char* e = std::getenv("DEBUG_ARMSX2_G2RECWAKE"); e && *e)
			s_wake_bytes = static_cast<u32>(std::atoi(e));
#if defined(__ANDROID__)
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2recring", v) > 0)
			ring_kb = static_cast<u32>(std::atoi(v));
		char w[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2recwatch", w) > 0)
			s_watch_us = static_cast<u32>(std::atoi(w));
		char wk[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2recwake", wk) > 0)
			s_wake_bytes = static_cast<u32>(std::atoi(wk));
#endif
		ring_kb = std::clamp<u32>(ring_kb, 64, 8192);
		while (ring_kb & (ring_kb - 1))
			ring_kb &= ring_kb - 1; // down to a power of two
		kRingBytes = u64{ring_kb} << 10;
		kRingMask = kRingBytes - 1;
		kMaxCall = static_cast<u32>(kRingBytes / 4);
		s_link_error.store(0);
	}
	s_ring = static_cast<u8*>(std::aligned_alloc(64, kRingBytes));
	if (!s_ring)
	{
		Console.Error("VK record link: no memory for the ring, staying off");
		return;
	}
	s_write.store(0);
	s_read.store(0);
	P = ProducerState{};
	P.limit = kRingBytes;
	s_sleeping.store(0);

	// Save each driver function and put the writer in its place; a function the driver lacks stays null.
#define REC_SWAP(name, writer)            \
	R.name = name;                        \
	if (name)                             \
		name = &writer;
	REC_SWAP(vkBeginCommandBuffer, W_BeginCommandBuffer)
	REC_SWAP(vkEndCommandBuffer, W_EndCommandBuffer)
	REC_SWAP(vkCmdBindPipeline, W_BindPipeline)
	REC_SWAP(vkCmdSetViewport, W_SetViewport)
	REC_SWAP(vkCmdSetScissor, W_SetScissor)
	REC_SWAP(vkCmdSetLineWidth, W_SetLineWidth)
	REC_SWAP(vkCmdSetDepthBias, W_SetDepthBias)
	REC_SWAP(vkCmdSetBlendConstants, W_SetBlendConstants)
	REC_SWAP(vkCmdSetStencilCompareMask, W_SetStencilCompareMask)
	REC_SWAP(vkCmdSetStencilWriteMask, W_SetStencilWriteMask)
	REC_SWAP(vkCmdSetStencilReference, W_SetStencilReference)
	REC_SWAP(vkCmdBindDescriptorSets, W_BindDescriptorSets)
	REC_SWAP(vkCmdBindIndexBuffer, W_BindIndexBuffer)
	REC_SWAP(vkCmdBindVertexBuffers, W_BindVertexBuffers)
	REC_SWAP(vkCmdDraw, W_Draw)
	REC_SWAP(vkCmdDrawIndexed, W_DrawIndexed)
	REC_SWAP(vkCmdDispatch, W_Dispatch)
	REC_SWAP(vkCmdCopyBuffer, W_CopyBuffer)
	REC_SWAP(vkCmdCopyImage, W_CopyImage)
	REC_SWAP(vkCmdBlitImage, W_BlitImage)
	REC_SWAP(vkCmdCopyBufferToImage, W_CopyBufferToImage)
	REC_SWAP(vkCmdCopyImageToBuffer, W_CopyImageToBuffer)
	REC_SWAP(vkCmdUpdateBuffer, W_UpdateBuffer)
	REC_SWAP(vkCmdFillBuffer, W_FillBuffer)
	REC_SWAP(vkCmdClearColorImage, W_ClearColorImage)
	REC_SWAP(vkCmdClearDepthStencilImage, W_ClearDepthStencilImage)
	REC_SWAP(vkCmdClearAttachments, W_ClearAttachments)
	REC_SWAP(vkCmdPipelineBarrier, W_PipelineBarrier)
	REC_SWAP(vkCmdBeginQuery, W_BeginQuery)
	REC_SWAP(vkCmdEndQuery, W_EndQuery)
	REC_SWAP(vkCmdResetQueryPool, W_ResetQueryPool)
	REC_SWAP(vkCmdWriteTimestamp, W_WriteTimestamp)
	REC_SWAP(vkCmdPushConstants, W_PushConstants)
	REC_SWAP(vkCmdBeginRenderPass, W_BeginRenderPass)
	REC_SWAP(vkCmdNextSubpass, W_NextSubpass)
	REC_SWAP(vkCmdEndRenderPass, W_EndRenderPass)
	REC_SWAP(vkCmdPushDescriptorSetKHR, W_PushDescriptorSet)
	REC_SWAP(vkUpdateDescriptorSets, W_UpdateDescriptorSets)
	REC_SWAP(vkCmdSetAttachmentFeedbackLoopEnableEXT, W_FeedbackLoopEnable)
	REC_SWAP(vkQueueSubmit, W_QueueSubmit)
	REC_SWAP(vkCmdBeginDebugUtilsLabelEXT, W_BeginLabel)
	REC_SWAP(vkCmdEndDebugUtilsLabelEXT, W_EndLabel)
	REC_SWAP(vkCmdInsertDebugUtilsLabelEXT, W_InsertLabel)
	REC_SWAP(vkWaitForFences, S_WaitForFences)
	REC_SWAP(vkGetFenceStatus, S_GetFenceStatus)
	REC_SWAP(vkResetFences, S_ResetFences)
	REC_SWAP(vkQueueWaitIdle, S_QueueWaitIdle)
	REC_SWAP(vkDeviceWaitIdle, S_DeviceWaitIdle)
	REC_SWAP(vkResetCommandPool, S_ResetCommandPool)
	REC_SWAP(vkResetCommandBuffer, S_ResetCommandBuffer)
	REC_SWAP(vkResetDescriptorPool, S_ResetDescriptorPool)
	REC_SWAP(vkFreeDescriptorSets, S_FreeDescriptorSets)
	REC_SWAP(vkFreeCommandBuffers, S_FreeCommandBuffers)
	REC_SWAP(vkGetQueryPoolResults, S_GetQueryPoolResults)
	REC_SWAP(vkDestroyPipeline, S_vkDestroyPipeline)
	REC_SWAP(vkDestroyFramebuffer, S_vkDestroyFramebuffer)
	REC_SWAP(vkDestroyImageView, S_vkDestroyImageView)
	REC_SWAP(vkDestroyImage, S_vkDestroyImage)
	REC_SWAP(vkDestroyBuffer, S_vkDestroyBuffer)
	REC_SWAP(vkDestroyBufferView, S_vkDestroyBufferView)
	REC_SWAP(vkDestroySampler, S_vkDestroySampler)
	REC_SWAP(vkFreeMemory, S_vkFreeMemory)
	REC_SWAP(vkDestroyRenderPass, S_vkDestroyRenderPass)
	REC_SWAP(vkDestroyDescriptorPool, S_vkDestroyDescriptorPool)
	REC_SWAP(vkDestroyPipelineLayout, S_vkDestroyPipelineLayout)
	REC_SWAP(vkDestroyDescriptorSetLayout, S_vkDestroyDescriptorSetLayout)
	REC_SWAP(vkDestroyQueryPool, S_vkDestroyQueryPool)
#undef REC_SWAP

	s_installed = true;
	if (s_mode == 1)
	{
		s_exit.store(false);
		s_thread = std::thread(LinkThread);
		if (GSLittleStage::Mask() != 0)
			GSLittleStage::g_extra_stages.fetch_add(1, std::memory_order_relaxed);
	}
	Console.WriteLn("VK: record link installed (mode %d: %s)", s_mode, s_mode == 1 ? "own thread on the garland" : "inline check");
}

void Uninstall()
{
	if (!s_installed)
		return;
	WaitLink();
	if (s_thread.joinable())
	{
		s_exit.store(true, std::memory_order_seq_cst);
		s_wake.Post();
		s_thread.join();
		if (GSLittleStage::Mask() != 0)
			GSLittleStage::g_extra_stages.fetch_sub(1, std::memory_order_relaxed);
	}
#define REC_BACK(name) name = R.name;
	REC_BACK(vkBeginCommandBuffer)
	REC_BACK(vkEndCommandBuffer)
	REC_BACK(vkCmdBindPipeline)
	REC_BACK(vkCmdSetViewport)
	REC_BACK(vkCmdSetScissor)
	REC_BACK(vkCmdSetLineWidth)
	REC_BACK(vkCmdSetDepthBias)
	REC_BACK(vkCmdSetBlendConstants)
	REC_BACK(vkCmdSetStencilCompareMask)
	REC_BACK(vkCmdSetStencilWriteMask)
	REC_BACK(vkCmdSetStencilReference)
	REC_BACK(vkCmdBindDescriptorSets)
	REC_BACK(vkCmdBindIndexBuffer)
	REC_BACK(vkCmdBindVertexBuffers)
	REC_BACK(vkCmdDraw)
	REC_BACK(vkCmdDrawIndexed)
	REC_BACK(vkCmdDispatch)
	REC_BACK(vkCmdCopyBuffer)
	REC_BACK(vkCmdCopyImage)
	REC_BACK(vkCmdBlitImage)
	REC_BACK(vkCmdCopyBufferToImage)
	REC_BACK(vkCmdCopyImageToBuffer)
	REC_BACK(vkCmdUpdateBuffer)
	REC_BACK(vkCmdFillBuffer)
	REC_BACK(vkCmdClearColorImage)
	REC_BACK(vkCmdClearDepthStencilImage)
	REC_BACK(vkCmdClearAttachments)
	REC_BACK(vkCmdPipelineBarrier)
	REC_BACK(vkCmdBeginQuery)
	REC_BACK(vkCmdEndQuery)
	REC_BACK(vkCmdResetQueryPool)
	REC_BACK(vkCmdWriteTimestamp)
	REC_BACK(vkCmdPushConstants)
	REC_BACK(vkCmdBeginRenderPass)
	REC_BACK(vkCmdNextSubpass)
	REC_BACK(vkCmdEndRenderPass)
	REC_BACK(vkCmdPushDescriptorSetKHR)
	REC_BACK(vkUpdateDescriptorSets)
	REC_BACK(vkCmdSetAttachmentFeedbackLoopEnableEXT)
	REC_BACK(vkQueueSubmit)
	REC_BACK(vkCmdBeginDebugUtilsLabelEXT)
	REC_BACK(vkCmdEndDebugUtilsLabelEXT)
	REC_BACK(vkCmdInsertDebugUtilsLabelEXT)
	REC_BACK(vkWaitForFences)
	REC_BACK(vkGetFenceStatus)
	REC_BACK(vkResetFences)
	REC_BACK(vkQueueWaitIdle)
	REC_BACK(vkDeviceWaitIdle)
	REC_BACK(vkResetCommandPool)
	REC_BACK(vkResetCommandBuffer)
	REC_BACK(vkResetDescriptorPool)
	REC_BACK(vkFreeDescriptorSets)
	REC_BACK(vkFreeCommandBuffers)
	REC_BACK(vkGetQueryPoolResults)
	REC_BACK(vkDestroyPipeline)
	REC_BACK(vkDestroyFramebuffer)
	REC_BACK(vkDestroyImageView)
	REC_BACK(vkDestroyImage)
	REC_BACK(vkDestroyBuffer)
	REC_BACK(vkDestroyBufferView)
	REC_BACK(vkDestroySampler)
	REC_BACK(vkFreeMemory)
	REC_BACK(vkDestroyRenderPass)
	REC_BACK(vkDestroyDescriptorPool)
	REC_BACK(vkDestroyPipelineLayout)
	REC_BACK(vkDestroyDescriptorSetLayout)
	REC_BACK(vkDestroyQueryPool)
#undef REC_BACK
	std::free(s_ring);
	s_ring = nullptr;
	s_installed = false;
}
} // namespace VKRec
