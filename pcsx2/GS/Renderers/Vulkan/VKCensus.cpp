// SPDX-License-Identifier: GPL-3.0+
// Bench only (debug.armsx2.vkcensus=1): counts the command-buffer calls the renderer makes, how many of them ask
// for what is already set in that command buffer, and the time spent inside the driver for each kind. Logged once a
// second under the tag "armsx2-vkc". Installed by wrapping the loaded device entry points.

#include "common/Pcsx2Types.h"
#include "GS/Renderers/Vulkan/VKLoader.h"
#include <cstdio>

#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#include <cstring>
#include <ctime>

namespace
{
enum Kind
{
	K_PIPE, K_DESC, K_PUSH, K_VIEWPORT, K_SCISSOR, K_BLEND, K_LINEW, K_IDX, K_VTX, K_DRAW, K_DRAWIDX, K_BARRIER,
	K_BEGINRP, K_ENDRP, K_CLEARATT, K_COPYIMG, K_BLIT, K_CLEARCOL, K_B2I, K_I2B, K_PUSHDESC, K_DISPATCH, K_FEEDBACK,
	K_TIMESTAMP, K_COUNT
};
const char* const kNames[K_COUNT] = {"BindPipeline", "BindDescSets", "PushConst", "SetViewport", "SetScissor",
	"SetBlendConst", "SetLineWidth", "BindIndex", "BindVertex", "Draw", "DrawIndexed", "Barrier", "BeginRP", "EndRP",
	"ClearAttach", "CopyImage", "Blit", "ClearColorImg", "BufToImg", "ImgToBuf", "PushDescSet", "Dispatch",
	"FeedbackLoop", "Timestamp"};

struct CmdState
{
	VkCommandBuffer cb = VK_NULL_HANDLE;
	VkPipeline pipe[2] = {};
	VkDescriptorSet sets[2][8] = {};
	u32 dyn_hash[2][8] = {};
	VkPipelineLayout set_layout[2][8] = {};
	u8 push[256] = {};
	bool push_valid[256] = {};
	VkViewport vp = {};
	bool vp_valid = false;
	VkRect2D sc = {};
	bool sc_valid = false;
	float blend[4] = {};
	bool blend_valid = false;
	float lw = -1.0f;
	VkBuffer ib = VK_NULL_HANDLE;
	VkDeviceSize ib_off = ~0ull;
	VkIndexType ib_type = VK_INDEX_TYPE_MAX_ENUM;
	VkBuffer vb = VK_NULL_HANDLE;
	VkDeviceSize vb_off = ~0ull;
	u32 fb_loop = ~0u;
	// Render pass bookkeeping.
	bool in_rp = false;
	u32 rp_work = 0;            // draws + clears inside the open pass
	bool last_end_valid = false;
	VkRenderPass last_rp = VK_NULL_HANDLE;
	VkFramebuffer last_fb = VK_NULL_HANDLE;
	u32 since_end = 0;          // calls of any kind since the last EndRP
};

struct Stats
{
	u64 n[K_COUNT] = {};
	u64 same[K_COUNT] = {};
	u64 ns[K_COUNT] = {};
	u64 empty_rp = 0, reopen_rp = 0, reopen_rp_barrier = 0, cbs = 0;
	u64 next_ns = 0;
};

Stats s;
CmdState slots[8];
u32 slot_rr = 0;
u32 barrier_since_end = 0;

u64 Now()
{
	timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return static_cast<u64>(t.tv_sec) * 1000000000ull + static_cast<u64>(t.tv_nsec);
}

CmdState& St(VkCommandBuffer cb)
{
	for (CmdState& c : slots)
		if (c.cb == cb)
			return c;
	CmdState& c = slots[slot_rr++ & 7];
	c = CmdState();
	c.cb = cb;
	return c;
}

void Flush()
{
	const u64 now = Now();
	if (now < s.next_ns)
		return;
	if (s.next_ns)
	{
		char line[2048];
		int len = snprintf(line, sizeof(line), "cbs %llu | empty passes %llu, reopen same pass %llu (with barrier between %llu)",
			(unsigned long long)s.cbs, (unsigned long long)s.empty_rp, (unsigned long long)s.reopen_rp,
			(unsigned long long)s.reopen_rp_barrier);
		__android_log_print(ANDROID_LOG_INFO, "armsx2-vkc", "%s", line);
		for (int k = 0; k < K_COUNT; k++)
			if (s.n[k])
				__android_log_print(ANDROID_LOG_INFO, "armsx2-vkc", "  %-14s %7llu/s  same %7llu/s  %7.2f ms/s", kNames[k],
					(unsigned long long)s.n[k], (unsigned long long)s.same[k], s.ns[k] / 1e6);
		(void)len;
	}
	const u64 keep = s.next_ns ? now + 1000000000ull : now + 1000000000ull;
	s = Stats();
	s.next_ns = keep;
}

struct Timer
{
	Kind k;
	u64 t0;
	explicit Timer(Kind k_) : k(k_), t0(Now()) {}
	~Timer()
	{
		s.ns[k] += Now() - t0;
		s.n[k]++;
		Flush();
	}
};

void Work(CmdState& c, Kind k)
{
	c.since_end++;
	if (k == K_BARRIER)
		barrier_since_end++;
	if (c.in_rp && (k == K_DRAW || k == K_DRAWIDX || k == K_CLEARATT))
		c.rp_work++;
}

u32 Hash32(const void* p, size_t n)
{
	const u8* b = static_cast<const u8*>(p);
	u32 h = 2166136261u;
	for (size_t i = 0; i < n; i++)
		h = (h ^ b[i]) * 16777619u;
	return h;
}

// The real entry points.
PFN_vkBeginCommandBuffer r_Begin;
PFN_vkCmdBindPipeline r_Pipe;
PFN_vkCmdBindDescriptorSets r_Desc;
PFN_vkCmdPushConstants r_Push;
PFN_vkCmdSetViewport r_Vp;
PFN_vkCmdSetScissor r_Sc;
PFN_vkCmdSetBlendConstants r_Blend;
PFN_vkCmdSetLineWidth r_Lw;
PFN_vkCmdBindIndexBuffer r_Ib;
PFN_vkCmdBindVertexBuffers r_Vb;
PFN_vkCmdDraw r_Draw;
PFN_vkCmdDrawIndexed r_DrawIdx;
PFN_vkCmdPipelineBarrier r_Bar;
PFN_vkCmdBeginRenderPass r_BeginRP;
PFN_vkCmdEndRenderPass r_EndRP;
PFN_vkCmdClearAttachments r_ClearAtt;
PFN_vkCmdCopyImage r_CopyImg;
PFN_vkCmdBlitImage r_Blit;
PFN_vkCmdClearColorImage r_ClearCol;
PFN_vkCmdCopyBufferToImage r_B2I;
PFN_vkCmdCopyImageToBuffer r_I2B;
PFN_vkCmdPushDescriptorSetKHR r_PushDesc;
PFN_vkCmdDispatch r_Dispatch;
PFN_vkCmdSetAttachmentFeedbackLoopEnableEXT r_Fb;
PFN_vkCmdWriteTimestamp r_Ts;

VKAPI_ATTR VkResult VKAPI_CALL W_Begin(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi)
{
	CmdState& c = St(cb);
	c = CmdState();
	c.cb = cb;
	s.cbs++;
	return r_Begin(cb, bi);
}

VKAPI_ATTR void VKAPI_CALL W_Pipe(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p)
{
	CmdState& c = St(cb);
	const u32 i = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
	if (c.pipe[i] == p)
		s.same[K_PIPE]++;
	c.pipe[i] = p;
	Work(c, K_PIPE);
	Timer t(K_PIPE);
	r_Pipe(cb, bp, p);
}

VKAPI_ATTR void VKAPI_CALL W_Desc(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, u32 first,
	u32 count, const VkDescriptorSet* sets, u32 ndyn, const u32* dyn)
{
	CmdState& c = St(cb);
	const u32 i = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
	const u32 dh = ndyn ? Hash32(dyn, ndyn * 4) : 0;
	bool same = first + count <= 8;
	for (u32 k = 0; same && k < count; k++)
		same = c.sets[i][first + k] == sets[k] && c.set_layout[i][first + k] == layout;
	same = same && (count != 1 || c.dyn_hash[i][first] == dh) && (count == 1 || ndyn == 0);
	if (same)
		s.same[K_DESC]++;
	for (u32 k = 0; k < count && first + k < 8; k++)
	{
		c.sets[i][first + k] = sets[k];
		c.set_layout[i][first + k] = layout;
		c.dyn_hash[i][first + k] = count == 1 ? dh : 0xffffffffu;
	}
	Work(c, K_DESC);
	Timer t(K_DESC);
	r_Desc(cb, bp, layout, first, count, sets, ndyn, dyn);
}

VKAPI_ATTR void VKAPI_CALL W_Push(VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags st, u32 off, u32 size,
	const void* v)
{
	CmdState& c = St(cb);
	if (off + size <= 256)
	{
		bool same = true;
		for (u32 k = 0; same && k < size; k++)
			same = c.push_valid[off + k] && c.push[off + k] == static_cast<const u8*>(v)[k];
		if (same)
			s.same[K_PUSH]++;
		std::memcpy(c.push + off, v, size);
		std::memset(c.push_valid + off, 1, size);
	}
	Work(c, K_PUSH);
	Timer t(K_PUSH);
	r_Push(cb, layout, st, off, size, v);
}

VKAPI_ATTR void VKAPI_CALL W_Vp(VkCommandBuffer cb, u32 first, u32 n, const VkViewport* vp)
{
	CmdState& c = St(cb);
	if (first == 0 && n == 1)
	{
		if (c.vp_valid && std::memcmp(&c.vp, vp, sizeof(*vp)) == 0)
			s.same[K_VIEWPORT]++;
		c.vp = *vp;
		c.vp_valid = true;
	}
	Work(c, K_VIEWPORT);
	Timer t(K_VIEWPORT);
	r_Vp(cb, first, n, vp);
}

VKAPI_ATTR void VKAPI_CALL W_Sc(VkCommandBuffer cb, u32 first, u32 n, const VkRect2D* r)
{
	CmdState& c = St(cb);
	if (first == 0 && n == 1)
	{
		if (c.sc_valid && std::memcmp(&c.sc, r, sizeof(*r)) == 0)
			s.same[K_SCISSOR]++;
		c.sc = *r;
		c.sc_valid = true;
	}
	Work(c, K_SCISSOR);
	Timer t(K_SCISSOR);
	r_Sc(cb, first, n, r);
}

VKAPI_ATTR void VKAPI_CALL W_Blend(VkCommandBuffer cb, const float b[4])
{
	CmdState& c = St(cb);
	if (c.blend_valid && std::memcmp(c.blend, b, 16) == 0)
		s.same[K_BLEND]++;
	std::memcpy(c.blend, b, 16);
	c.blend_valid = true;
	Work(c, K_BLEND);
	Timer t(K_BLEND);
	r_Blend(cb, b);
}

VKAPI_ATTR void VKAPI_CALL W_Lw(VkCommandBuffer cb, float w)
{
	CmdState& c = St(cb);
	if (c.lw == w)
		s.same[K_LINEW]++;
	c.lw = w;
	Work(c, K_LINEW);
	Timer t(K_LINEW);
	r_Lw(cb, w);
}

VKAPI_ATTR void VKAPI_CALL W_Ib(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType type)
{
	CmdState& c = St(cb);
	if (c.ib == b && c.ib_off == off && c.ib_type == type)
		s.same[K_IDX]++;
	c.ib = b;
	c.ib_off = off;
	c.ib_type = type;
	Work(c, K_IDX);
	Timer t(K_IDX);
	r_Ib(cb, b, off, type);
}

VKAPI_ATTR void VKAPI_CALL W_Vb(VkCommandBuffer cb, u32 first, u32 n, const VkBuffer* b, const VkDeviceSize* off)
{
	CmdState& c = St(cb);
	if (first == 0 && n == 1)
	{
		if (c.vb == b[0] && c.vb_off == off[0])
			s.same[K_VTX]++;
		c.vb = b[0];
		c.vb_off = off[0];
	}
	Work(c, K_VTX);
	Timer t(K_VTX);
	r_Vb(cb, first, n, b, off);
}

VKAPI_ATTR void VKAPI_CALL W_Draw(VkCommandBuffer cb, u32 vc, u32 ic, u32 fv, u32 fi)
{
	Work(St(cb), K_DRAW);
	Timer t(K_DRAW);
	r_Draw(cb, vc, ic, fv, fi);
}

VKAPI_ATTR void VKAPI_CALL W_DrawIdx(VkCommandBuffer cb, u32 n, u32 ic, u32 fi, int32_t vo, u32 fin)
{
	Work(St(cb), K_DRAWIDX);
	Timer t(K_DRAWIDX);
	r_DrawIdx(cb, n, ic, fi, vo, fin);
}

VKAPI_ATTR void VKAPI_CALL W_Bar(VkCommandBuffer cb, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags d,
	u32 nm, const VkMemoryBarrier* m, u32 nb, const VkBufferMemoryBarrier* bb, u32 ni, const VkImageMemoryBarrier* ib)
{
	Work(St(cb), K_BARRIER);
	Timer t(K_BARRIER);
	r_Bar(cb, a, b, d, nm, m, nb, bb, ni, ib);
}

VKAPI_ATTR void VKAPI_CALL W_BeginRP(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, VkSubpassContents sc)
{
	CmdState& c = St(cb);
	if (c.last_end_valid && c.last_rp == bi->renderPass && c.last_fb == bi->framebuffer)
	{
		if (c.since_end == barrier_since_end)
			s.reopen_rp++;
		if (barrier_since_end)
			s.reopen_rp_barrier++;
	}
	c.in_rp = true;
	c.rp_work = 0;
	c.last_rp = bi->renderPass;
	c.last_fb = bi->framebuffer;
	Timer t(K_BEGINRP);
	r_BeginRP(cb, bi, sc);
}

VKAPI_ATTR void VKAPI_CALL W_EndRP(VkCommandBuffer cb)
{
	CmdState& c = St(cb);
	if (c.in_rp && !c.rp_work)
		s.empty_rp++;
	c.in_rp = false;
	c.last_end_valid = true;
	c.since_end = 0;
	barrier_since_end = 0;
	Timer t(K_ENDRP);
	r_EndRP(cb);
}

VKAPI_ATTR void VKAPI_CALL W_ClearAtt(VkCommandBuffer cb, u32 na, const VkClearAttachment* a, u32 nr, const VkClearRect* r)
{
	Work(St(cb), K_CLEARATT);
	Timer t(K_CLEARATT);
	r_ClearAtt(cb, na, a, nr, r);
}

VKAPI_ATTR void VKAPI_CALL W_CopyImg(VkCommandBuffer cb, VkImage a, VkImageLayout la, VkImage b, VkImageLayout lb, u32 n,
	const VkImageCopy* r)
{
	Work(St(cb), K_COPYIMG);
	Timer t(K_COPYIMG);
	r_CopyImg(cb, a, la, b, lb, n, r);
}

VKAPI_ATTR void VKAPI_CALL W_Blit(VkCommandBuffer cb, VkImage a, VkImageLayout la, VkImage b, VkImageLayout lb, u32 n,
	const VkImageBlit* r, VkFilter f)
{
	Work(St(cb), K_BLIT);
	Timer t(K_BLIT);
	r_Blit(cb, a, la, b, lb, n, r, f);
}

VKAPI_ATTR void VKAPI_CALL W_ClearCol(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue* v, u32 n,
	const VkImageSubresourceRange* r)
{
	Work(St(cb), K_CLEARCOL);
	Timer t(K_CLEARCOL);
	r_ClearCol(cb, i, l, v, n, r);
}

VKAPI_ATTR void VKAPI_CALL W_B2I(VkCommandBuffer cb, VkBuffer b, VkImage i, VkImageLayout l, u32 n, const VkBufferImageCopy* r)
{
	Work(St(cb), K_B2I);
	Timer t(K_B2I);
	r_B2I(cb, b, i, l, n, r);
}

VKAPI_ATTR void VKAPI_CALL W_I2B(VkCommandBuffer cb, VkImage i, VkImageLayout l, VkBuffer b, u32 n, const VkBufferImageCopy* r)
{
	Work(St(cb), K_I2B);
	Timer t(K_I2B);
	r_I2B(cb, i, l, b, n, r);
}

VKAPI_ATTR void VKAPI_CALL W_PushDesc(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout l, u32 set, u32 n,
	const VkWriteDescriptorSet* w)
{
	Work(St(cb), K_PUSHDESC);
	Timer t(K_PUSHDESC);
	r_PushDesc(cb, bp, l, set, n, w);
}

VKAPI_ATTR void VKAPI_CALL W_Dispatch(VkCommandBuffer cb, u32 x, u32 y, u32 z)
{
	Work(St(cb), K_DISPATCH);
	Timer t(K_DISPATCH);
	r_Dispatch(cb, x, y, z);
}

VKAPI_ATTR void VKAPI_CALL W_Fb(VkCommandBuffer cb, VkImageAspectFlags m)
{
	CmdState& c = St(cb);
	if (c.fb_loop == m)
		s.same[K_FEEDBACK]++;
	c.fb_loop = m;
	Work(c, K_FEEDBACK);
	Timer t(K_FEEDBACK);
	r_Fb(cb, m);
}

VKAPI_ATTR void VKAPI_CALL W_Ts(VkCommandBuffer cb, VkPipelineStageFlagBits st, VkQueryPool p, u32 q)
{
	Work(St(cb), K_TIMESTAMP);
	Timer t(K_TIMESTAMP);
	r_Ts(cb, st, p, q);
}
} // namespace

void VKCensusInstall()
{
	char v[PROP_VALUE_MAX] = {};
	if (!(__system_property_get("debug.armsx2.vkcensus", v) > 0 && v[0] == '1'))
		return;
#define HOOK(real, wrap, fn) \
	if (fn) { real = fn; fn = wrap; }
	HOOK(r_Begin, W_Begin, vkBeginCommandBuffer)
	HOOK(r_Pipe, W_Pipe, vkCmdBindPipeline)
	HOOK(r_Desc, W_Desc, vkCmdBindDescriptorSets)
	HOOK(r_Push, W_Push, vkCmdPushConstants)
	HOOK(r_Vp, W_Vp, vkCmdSetViewport)
	HOOK(r_Sc, W_Sc, vkCmdSetScissor)
	HOOK(r_Blend, W_Blend, vkCmdSetBlendConstants)
	HOOK(r_Lw, W_Lw, vkCmdSetLineWidth)
	HOOK(r_Ib, W_Ib, vkCmdBindIndexBuffer)
	HOOK(r_Vb, W_Vb, vkCmdBindVertexBuffers)
	HOOK(r_Draw, W_Draw, vkCmdDraw)
	HOOK(r_DrawIdx, W_DrawIdx, vkCmdDrawIndexed)
	HOOK(r_Bar, W_Bar, vkCmdPipelineBarrier)
	HOOK(r_BeginRP, W_BeginRP, vkCmdBeginRenderPass)
	HOOK(r_EndRP, W_EndRP, vkCmdEndRenderPass)
	HOOK(r_ClearAtt, W_ClearAtt, vkCmdClearAttachments)
	HOOK(r_CopyImg, W_CopyImg, vkCmdCopyImage)
	HOOK(r_Blit, W_Blit, vkCmdBlitImage)
	HOOK(r_ClearCol, W_ClearCol, vkCmdClearColorImage)
	HOOK(r_B2I, W_B2I, vkCmdCopyBufferToImage)
	HOOK(r_I2B, W_I2B, vkCmdCopyImageToBuffer)
	HOOK(r_PushDesc, W_PushDesc, vkCmdPushDescriptorSetKHR)
	HOOK(r_Dispatch, W_Dispatch, vkCmdDispatch)
	HOOK(r_Fb, W_Fb, vkCmdSetAttachmentFeedbackLoopEnableEXT)
	HOOK(r_Ts, W_Ts, vkCmdWriteTimestamp)
#undef HOOK
	__android_log_print(ANDROID_LOG_INFO, "armsx2-vkc", "vk census installed");
}
#else
void VKCensusInstall() {}
#endif
