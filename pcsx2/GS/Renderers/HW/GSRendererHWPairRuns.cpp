// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Pair runs: the later pieces of a two-texture surface, taken without Draw().
//
// The device joins a draw and its second texture into one draw, and the like pairs after it into the same one
// (GSPairDraw.cpp). Deciding each of those draws still costs what any draw costs: Draw() finds the targets, the
// textures and the state again, and arrives at what it had for the piece before. The first pair of a run goes through
// Draw() in full. When the device took both of its draws, the registers and the palettes they were decided under are
// the run's keys, and each later draw that comes in turn under the same key only hands the device its vertices.
//
// Why a continuing draw is the draw Draw() would make. What Draw() decides reads
//   - the registers: the key holds every one a draw reads;
//   - the palette: compared entry by entry, after the load that preceded the draw;
//   - memory and targets: they change in an upload, a move, a readback, a purge, a vsync, a reset or a full draw, and
//     each of those ends the run (PairRunDisarm), as does anything that makes the device give the held draws out;
//   - the vertices. The run is armed only where the registers settle what they can decide (PairRunNote), and what is
//     left is evaluated here: one flat colour of 0x80 (the modulation the shader leaves out), a depth that varies
//     (a flat draw has its texture coordinates rounded) and fits the format, the rectangle inside what the targets
//     already hold.
// What Draw() leaves behind a draw, ApplyDrawEffect() does here with the arguments of the run's first draw and this
// one's rectangle; the invalidation part of it is left out for a rectangle one of the run's draws invalidated already,
// since nothing new was put under it.

#include "GS/Renderers/HW/GSRendererHW.h"
#include "GS/Renderers/HW/GSDrawLog.h"
#include "GS/Renderers/HW/GSHwHack.h"
#include "GS/Renderers/HW/GSTextureCache.h"
#include "GS/GSPerfMon.h"
#include "GS/GSUtil.h"

#include "common/Console.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iterator>

// Draws taken here, and draws of an armed run that went to Draw() after all, for the perf log ("skip=").
std::atomic<u64> g_pair_run_draws[2];

static bool PairCheckMode()
{
	static const bool s_check = std::getenv("DEBUG_ARMSX2_PAIRCHECK") != nullptr; // the polygon
	return s_check;
}

void GSRendererHW::PairRunNote(GSTextureCache::Target* rt, GSTextureCache::Target* ds, const DrawEffect& effect)
{
	PairRunState& p = m_pair_run;
	const GSDevice::PairStatus dev = g_gs_device->GetPairStatus();
	const bool first = dev.open && dev.waiting && dev.pairs == 0;
	const bool second = dev.open && !dev.waiting && dev.pairs == 1 && p.stage == 1 && p.serial == dev.serial;
	if (!first && !second)
	{
		// A draw of the armed run that took the full road leaves it armed if the device joined it.
		if (p.stage != 2 || !dev.open || dev.serial != p.serial)
			p.stage = 0;
		return;
	}
	p.stage = 0;

	const GSDrawingContext& ctx = *m_context;
	const GIFRegPRIM& prim = *PRIM;
	if (!rt || !ds || !m_row_run.open || rt != m_row_run.rt || ds != m_row_run.ds || !rt->m_dirty.empty() || !ds->m_dirty.empty() ||
		effect.old_rt || effect.old_ds || effect.skip_draw || effect.no_rt || effect.no_ds || !effect.can_update_size)
		return;
	const bool linear = ctx.TEX1.MMAG == 1 && (ctx.TEX1.MMIN & 1) == 1;
	const bool nearest = ctx.TEX1.MMAG == 0 && ctx.TEX1.MMIN == 0;
	if (!prim.TME || prim.FST || prim.AA1 || prim.FGE || GSUtil::GetPrimClass(prim.PRIM) != GS_TRIANGLE_CLASS || ctx.TEST.ATE ||
		ctx.TEST.DATE || !ctx.TEST.ZTE || ctx.TEST.ZTST != ZTST_GEQUAL || ctx.ZBUF.ZMSK || ctx.TEX1.MXL != 0 || !(linear || nearest) ||
		ctx.CLAMP.WMS > CLAMP_CLAMP || ctx.CLAMP.WMT > CLAMP_CLAMP || m_draw_env->SCANMSK.MSK != 0)
		return;
	if (m_gsc || m_skip != 0 || GSConfig.SkipDrawEnd != 0 || GSConfig.DumpGSData || GSConfig.DebugLabels || GSDrawLog::IsActive() ||
		GSConfig.UserHacks_RewriteLargeSTCoords || GSConfig.UserHacks_GPUTargetCLUTMode != GSGPUTargetCLUTMode::Disabled ||
		GSConfig.UserHacks_CPUCLUTRender != 0 || GSConfig.UserHacks_NativeScaling != GSNativeScaling::Off ||
		m_mem.m_clut.GetGPUTexture() || g_gs_device->GetColorClipTexture() || m_channel_shuffle || m_texture_shuffle ||
		m_split_texture_shuffle_pages || m_using_temp_z || m_in_target_draw || g_texture_cache->GetTemporaryZ() ||
		(m_burst_memo_enabled && (!m_burst_memo.resting || m_burst_memo.candidate)))
		return;
	const GSLocalMemory::psm_t& zpsm = GSLocalMemory::m_psm[ctx.ZBUF.PSM];
	const GSLocalMemory::psm_t& tpsm = GSLocalMemory::m_psm[ctx.TEX0.PSM];
	if (zpsm.trbpp < 24 || tpsm.depth || tpsm.pal > 256)
		return;
	// The shader leaves the modulation out, as it did for this draw's colour.
	for (u32 i = 0; i < m_index->tail; i++)
		if (m_vertex->buff[m_index->buff[i]].RGBAQ.U32[0] != 0x80808080u)
			return;

	PairRunHalf& h = p.half[second ? 1 : 0];
	MakeCopyRunKey(h.key, *m_draw_env, ctx);
	h.tex0 = ctx.TEX0.U64 & PAIR_TEX0_MASK;
	h.colours = tpsm.pal;
	if (h.colours)
	{
		m_mem.m_clut.Read32(ctx.TEX0, m_draw_env->TEXA);
		std::memcpy(h.palette, static_cast<const u32*>(m_mem.m_clut), h.colours * sizeof(u32));
	}
	h.effect = effect;
	h.cached = m_cached_ctx;
	p.serial = dev.serial;
	if (first)
	{
		p.rt = rt;
		p.ds = ds;
		p.rt_tex = rt->m_texture;
		p.ds_tex = ds->m_texture;
		p.max_z = zpsm.trbpp == 24 ? 0x00FFFFFFu : 0xFFFFFFFFu;
		// What CalculateAlphaRange() records of the draw's alpha.
		const GSVertexTrace::VertexAlpha& a = GetAlphaMinMax();
		p.alpha_lo = static_cast<u8>(a.min);
		p.alpha_hi = static_cast<u8>(a.max);
		p.alpha_plain = ctx.FBA.FBA == 0 && (ctx.FRAME.FBMSK >> 24) == 0 && GSLocalMemory::m_psm[ctx.FRAME.PSM].trbpp == 32;
		p.invalidated[0] = effect.real_rect;
		p.invalidated_count = 1;
		if (p.alpha_plain)
			p.stage = 1;
		return;
	}
	if (rt == p.rt && ds == p.ds)
		p.stage = 2;
}

bool GSRendererHW::ContinuePairRun()
{
	PairRunState& p = m_pair_run;
	const GSDevice::PairStatus dev = g_gs_device->GetPairStatus();
	if (!dev.open || dev.serial != p.serial)
	{
		p.stage = 0;
		return false;
	}
	const auto refuse = []() {
		g_pair_run_draws[1].fetch_add(1, std::memory_order_relaxed);
		return false;
	};
	PairRunHalf& h = p.half[dev.waiting ? 1 : 0];
	const GSDrawingContext& ctx = *m_context;
	if ((ctx.TEX0.U64 & PAIR_TEX0_MASK) != h.tex0)
		return false; // the run's textures end here: an ordinary end
	CopyRunKey key;
	MakeCopyRunKey(key, *m_draw_env, ctx);
	u64 differ = 0;
	for (size_t i = 0; i < std::size(key.regs); i++)
		differ |= key.regs[i] ^ h.key.regs[i];
	if (differ)
		return refuse();
	if (h.colours)
	{
		m_mem.m_clut.Read32(ctx.TEX0, m_draw_env->TEXA);
		if (std::memcmp(h.palette, static_cast<const u32*>(m_mem.m_clut), h.colours * sizeof(u32)) != 0)
			return refuse();
	}

	const GSVertex* const v = m_vertex->buff;
	const u16* const idx = m_index->buff;
	const u32 nverts = m_vertex->next, nindices = m_index->tail;
	const bool check = PairCheckMode();
	if (dev.waiting)
	{
		if (check)
		{
			p.checked = true;
			return false;
		}
		if (!g_gs_device->PairJoinSecond(v, nverts, idx, nindices))
			return refuse();
		// The first draw of the pair left the same rectangle.
		p.rt->m_last_draw = p.ds->m_last_draw = s_n;
		PairRunTail();
		return true;
	}

	// The bounds, the colour and the depth, over the vertices the triangles use.
	u32 x0 = 0xFFFF, x1 = 0, y0 = 0xFFFF, y1 = 0, z0 = 0xFFFFFFFF, z1 = 0, colour = 0;
	for (u32 i = 0; i < nindices; i++)
	{
		const GSVertex& q = v[idx[i]];
		const u32 x = q.XYZ.X, y = q.XYZ.Y, z = q.XYZ.Z;
		x0 = std::min(x0, x); x1 = std::max(x1, x);
		y0 = std::min(y0, y); y1 = std::max(y1, y);
		z0 = std::min(z0, z); z1 = std::max(z1, z);
		colour |= q.RGBAQ.U32[0] ^ 0x80808080u;
	}
	if (colour || z0 == z1 || z1 > p.max_z)
		return refuse();
	if (p.rt->m_texture != p.rt_tex || p.ds->m_texture != p.ds_tex || !p.rt->m_dirty.empty() || !p.ds->m_dirty.empty())
		return refuse();
	const float ox = static_cast<float>(ctx.XYOFFSET.OFX), oy = static_cast<float>(ctx.XYOFFSET.OFY);
	constexpr float s = 1.0f / 16.0f;
	m_vt.m_min.p.x = (static_cast<float>(x0) - ox) * s;
	m_vt.m_min.p.y = (static_cast<float>(y0) - oy) * s;
	m_vt.m_max.p.x = (static_cast<float>(x1) - ox) * s;
	m_vt.m_max.p.y = (static_cast<float>(y1) - oy) * s;
	m_vt.m_primclass = GS_TRIANGLE_CLASS;
	if (!SetDrawRect() || !m_r.rintersect(p.rt->m_valid).eq(m_r) || !m_r.rintersect(p.rt->m_drawn_since_read).eq(m_r) ||
		!m_r.rintersect(p.ds->m_valid).eq(m_r) || !m_r.rintersect(p.ds->m_drawn_since_read).eq(m_r) ||
		!GSHwHack::LeavesDrawAlone(m_oi, m_r))
		return refuse();
	if (check)
	{
		p.checked = true;
		return false;
	}

	const float rtscale = p.rt->GetScale();
	const GSVector2i rtsize = p.rt_tex->GetSize();
	const GSVector4i scissor(GSVector4i(GSVector4(rtscale) * GSVector4(ctx.scissor.in)).rintersect(GSVector4i::loadh(rtsize)));
	const GSVector4i area = scissor.rintersect(ComputeBoundingBoxRT(rtsize, rtscale));
	const GSVector4i tight = area.rempty() ? scissor : scissor.rintersect(area.ralign<Align_Outside>(GSVector2i(16, 16)));
	if (!g_gs_device->PairJoinFirst(v, nverts, idx, nindices, tight, area))
		return refuse();

	// What the draw writes to alpha and depth, as CalculateAlphaRange() records it.
	p.rt->m_alpha_rects.AfterWrite(p.rt->AlphaRectsKey(),
		{m_r, GSAlphaKnownRects::Reach(m_r, rtscale > 1.0f), 0xFF, p.alpha_lo, p.alpha_hi, false}, p.rt->GetUnscaledRect());
	p.ds->m_alpha_max = std::max(static_cast<u32>(p.ds->m_alpha_max), z1 >> 24);
	p.ds->m_alpha_min = std::min(static_cast<u32>(p.ds->m_alpha_min), z0 >> 24);

	bool done = false;
	for (u32 i = 0; i < p.invalidated_count && !done; i++)
		done = p.invalidated[i].rcontains(m_r);
	if (done)
	{
		p.rt->m_last_draw = p.ds->m_last_draw = s_n;
	}
	else
	{
		p.invalidated[p.invalidated_count < std::size(p.invalidated) ? p.invalidated_count++ : (s_n % std::size(p.invalidated))] = m_r;
		const HWCachedCtx cached = m_cached_ctx;
		m_cached_ctx = h.cached;
		DrawEffect effect = h.effect;
		effect.real_rect = m_r;
		effect.context = m_context;
		ApplyDrawEffect(p.rt, p.ds, effect);
		m_cached_ctx = cached;
	}
	PairRunTail();
	return true;
}

// The draw executor's tail around Draw().
void GSRendererHW::PairRunTail()
{
	CopyRunDisarm();
	m_draw_color_dispatch_accepted = true;
	m_quad_check_valid = false;
	m_quad_check_valid_shuffle = false;
	m_drawlist.clear();
	m_drawlist_bbox.clear();
	g_perfmon.Put(GSPerfMon::Draw, 1);
	g_perfmon.Put(GSPerfMon::Prim, m_index->tail / 3);
	g_pair_run_draws[0].fetch_add(1, std::memory_order_relaxed);
}

// Check mode (the polygon, DEBUG_ARMSX2_PAIRCHECK): every draw the run would have taken went through Draw() instead;
// the device must have joined it to the same run, or the two disagree.
void GSRendererHW::PairRunCheck(bool was_waiting)
{
	PairRunState& p = m_pair_run;
	if (!p.checked)
		return;
	p.checked = false;
	static u64 s_checked = 0, s_wrong = 0;
	const GSDevice::PairStatus dev = g_gs_device->GetPairStatus();
	s_checked++;
	if (!dev.open || dev.serial != p.serial || dev.waiting == was_waiting)
	{
		if (s_wrong++ < 20)
			std::fprintf(stderr, "PAIRCHECK wrong: draw %d open %d waiting %d\n", static_cast<int>(s_n), dev.open, dev.waiting);
	}
	if (s_checked % 20000 == 0)
		std::fprintf(stderr, "PAIRCHECK checked %llu wrong %llu\n", static_cast<unsigned long long>(s_checked), static_cast<unsigned long long>(s_wrong));
}
