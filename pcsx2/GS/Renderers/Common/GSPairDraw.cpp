// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Two-texture draws. The GS reads one texture per draw, so a surface with two of them (cel shading: the skin, then a
// shade texture taken from it; a light map or a gloss added on top) is drawn twice, piece by piece:
//
//   A  Cd <- Ta           opaque, depth tested GEQUAL and written
//   B  Cd <- Cd -+ Tb     the same vertices again, colour only
//
// (Dragon Ball Z Sparking Meteor: 711 pieces a frame, 1422 of the frame's 1581 draws, every one a state change.)
// A GPU reads both at once: one draw writes Ta -+ Tb with A's alpha, without blending. A's of one run share their state,
// so the pieces of a run become one draw as well.
//
// Exact because
//   - B has A's vertices (positions, depth, Q), indices, scissor and depth state: after A, B passes exactly at the
//     pixels where A's depth is still there, the ones A's last write won, and the fused draw's last write is that one;
//   - both colours are whole 0..255 numbers in the shader (ps.half_int), so Ta -+ Tb clamped once is what the store of
//     Ta and the blend unit's Cd -+ Tb leave;
//   - B leaves alpha alone.
// A depth floored in the shader (ps.zfloor, every GPU but Mali and Apple) is the same in A and B: they share that bit.
// Two triangles of one draw at the same depth on the same pixel would blend B twice: a draw flat in depth with room
// for an overlap is left alone.
//
// Nothing says in advance that a B follows, so the device learns it: once a pair went by, draws with its A's shader wait
// for a second one (PairExpected), until several in a row waited for nothing. Whatever does not fit, and anything that looks at a held texture (FlushDeferredDraws), emits what is held: the fused run, then an A
// still without its B, as it came.

#include "GS/Renderers/Common/GSDevice.h"
#include "GS/Renderers/Common/GSRowEmitter.h"

#include "common/Console.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

// Pairs drawn fused, runs they made, and A's that went out alone, for the perf log ("pair=").
std::atomic<u64> g_pair_draws[3];

namespace
{
	constexpr u32 MAX_RUN_VERTICES = 60000;
	constexpr u32 MAX_MISSES = 8;

	/// 1: Cd - Cs, 2: Cd + Cs, 0: anything else.
	u32 BlendOf(const GSHWDrawConfig& c)
	{
		const GSHWDrawConfig::BlendState& b = c.blend;
		if (!b.enable || b.constant_enable || b.src_factor != GSDevice::CONST_ONE || b.dst_factor != GSDevice::CONST_ONE)
			return 0;
		return b.op == GSDevice::OP_REV_SUBTRACT ? 1 : b.op == GSDevice::OP_ADD ? 2 : 0;
	}

	/// One plain pass over the targets, a perspective-correct texture shown as it is.
	bool Plain(const GSHWDrawConfig& c)
	{
		const GSHWDrawConfig::PSSelector& ps = c.ps;
		return c.rt && c.ds && c.tex && !c.pal && c.tex != c.rt && c.tex != c.ds && c.topology == GSHWDrawConfig::Topology::Triangle &&
			   c.nverts != 0 && c.nindices != 0 && c.indices && c.vs.expand == GSHWDrawConfig::VSExpand::None && !c.vs.fst && c.vs.tme &&
			   c.depth.ztst == ZTST_GEQUAL && c.depth.zwe && !c.depth.date && !c.depth.date_one && !c.depth.alpha_bit_stencil &&
			   !c.require_one_barrier && !c.require_full_barrier && !c.alpha_second_pass.enable && !c.blend_multi_pass.enable &&
			   c.alpha_test == GSHWDrawConfig::AlphaTestMode::NONE && !c.stencil_counter.enable && !c.fused_id && !c.line_expand &&
			   c.destination_alpha == GSHWDrawConfig::DestinationAlphaMode::Off && c.date_copy == GSAlphaBitLogicOp::NoDateCopy &&
			   c.colormask.logic_op == GSAlphaBitLogicOp::Off && c.colclip_mode == GSHWDrawConfig::ColClipMode::NoModify &&
			   c.colclip_native_scale <= 1.0f && c.tex_hazard == GSHWDrawConfig::TEX_HAZARD_NONE && !c.ds_scratch &&
			   !c.raster_order && !c.road.clone_rt && !c.road.rt_loop && !c.road.depth_loop && !c.road.depth_read &&
			   ps.half_int && ps.tfx == 1 && ps.tcc && !ps.fog && !ps.fst && ps.atst == GSShader::PS_ATST::NONE && !ps.date &&
			   !ps.pal_fmt && !ps.depth_fmt && !ps.channel && !ps.shuffle && !ps.region_rect && !ps.adjs && !ps.adjt &&
			   ps.wms < 2 && ps.wmt < 2 && !ps.tex_is_fb && !ps.automatic_lod && !ps.manual_lod && ps.sw_aniso <= 1 &&
			   !ps.dither && !ps.fbmask && !ps.quantize_color && !ps.substitute_alpha && !ps.colclip && !ps.colclip_hw &&
			   !ps.no_color && !ps.pabe && !ps.scanmsk && ps.aa1 == GSShader::PS_AA1::NONE && !ps.fixed_one_a &&
			   !ps.tcoffsethack && !ps.native_texel_grid && !ps.sprite_edge_clamp && !ps.sprite_ramp && !ps.zclamp &&
			   !ps.urban_chaos_hle && !ps.tales_of_abyss_hle && !ps.rta_correction && !ps.rta_source_correction &&
			   !ps.replacement_alpha_snap && !ps.stencil_counter && !ps.fba && ps.dst_fmt == 0 && !ps.HasColorROV() &&
			   !ps.HasDepthROV() && !ps.IsFeedbackLoopRT() && !ps.IsFeedbackLoopDepth();
	}

	/// The selector without what only the blend stage reads.
	GSHWDrawConfig::PSSelector WithoutBlend(GSHWDrawConfig::PSSelector ps)
	{
		ps.blend_a = ps.blend_b = ps.blend_c = ps.blend_d = 0;
		ps.blend_hw = 0;
		ps.blend_mix = 0;
		ps.round_inv = 0;
		ps.a_masked = 0;
		ps.no_color1 = 0;
		ps.abe = 0;
		ps.half_out_nb = 0;
		return ps;
	}

	/// The shader hands the blend unit the texture's colour itself: no blend stage, or Cs * Af with Af one.
	bool SourceIsColour(const GSHWDrawConfig& c)
	{
		const GSHWDrawConfig::PSSelector& ps = c.ps;
		const bool none = !ps.blend_a && !ps.blend_b && !ps.blend_d;
		const bool af_one = ps.blend_a == 0 && ps.blend_b == 2 && ps.blend_c == 2 && ps.blend_d == 2 && c.cb_ps.TA_MaxDepth_Af.w == 1.0f;
		return !ps.blend_hw && !ps.blend_mix && !ps.af_in_src1 && !ps.blend_factor_in_alpha && (none || af_one);
	}

	bool CanBeFirst(const GSHWDrawConfig& c)
	{
		return Plain(c) && !c.blend.enable && !c.ps.blend_a && !c.ps.blend_b && !c.ps.blend_d && !c.ps.blend_hw &&
			   !c.ps.blend_mix && c.colormask.wrgba == 0xF;
	}

	/// A flat draw's triangles may cover a pixel twice at one depth.
	bool MayTieInDepth(const GSVertex* v, u32 n, u32 indices)
	{
		if (indices <= 3)
			return false;
		for (u32 i = 1; i < n; i++)
			if (v[i].XYZ.Z != v[0].XYZ.Z)
				return false;
		return true;
	}

	bool SameState(const GSHWDrawConfig& a, const GSHWDrawConfig& b)
	{
		return a.rt == b.rt && a.ds == b.ds && a.vs.key == b.vs.key && a.depth.key == b.depth.key &&
			   std::memcmp(&a.cb_vs.vertex_scale, &b.cb_vs.vertex_scale, sizeof(GSVector2)) == 0 &&
			   std::memcmp(&a.cb_vs.vertex_offset, &b.cb_vs.vertex_offset, sizeof(GSVector2)) == 0 &&
			   std::memcmp(&a.cb_vs.texture_offset, &b.cb_vs.texture_offset, sizeof(GSVector2)) == 0 &&
			   a.cb_vs.max_depth == b.cb_vs.max_depth;
	}
} // namespace

bool GSDevice::PairReferences(const GSTexture* tex) const
{
	const PairRun& r = m_pair;
	return r.open && tex && (tex == r.a.rt || tex == r.a.ds || tex == r.a.tex || (r.pairs != 0 && tex == r.b.tex));
}

GSDevice::PairShape* GSDevice::PairShapeOf(const GSHWDrawConfig::PSSelector& ps)
{
	for (PairShape& s : m_pair_shapes)
		if (s.used && s.ps == ps)
			return &s;
	return nullptr;
}

bool GSDevice::PairExpected(const GSHWDrawConfig& config)
{
	const u32 last_nverts = m_pair_last_nverts;
	m_pair_last_nverts = 0;
	if (config.blend.enable)
	{
		// A second whose first was drawn just before it: the next such first waits.
		if (last_nverts != 0 && config.nverts == last_nverts && config.nindices == m_pair_last_nindices && BlendOf(config) &&
			config.colormask.wrgba == 0x7 && Plain(config) && WithoutBlend(config.ps) == WithoutBlend(m_pair_last_ps) &&
			!PairShapeOf(m_pair_last_ps))
		{
			PairShape& s = m_pair_shapes[m_pair_shape_next++ % m_pair_shapes.size()];
			s.ps = m_pair_last_ps;
			s.misses = 0;
			s.used = true;
		}
		return false;
	}
	if (!CanBeFirst(config))
		return false;
	if (PairShapeOf(config.ps) && !MayTieInDepth(config.verts, config.nverts, config.nindices))
		return true;
	m_pair_last_ps = config.ps;
	m_pair_last_nverts = config.nverts;
	m_pair_last_nindices = config.nindices;
	return false;
}

bool GSDevice::PairTake(GSHWDrawConfig& config)
{
	if (m_pair_on < 0)
	{
		m_pair_on = 1; // on by default; debug.armsx2.pairdraw / DEBUG_ARMSX2_PAIRDRAW = 0 switches it off
		if (const char* e = std::getenv("DEBUG_ARMSX2_PAIRDRAW"); e && *e == '0')
			m_pair_on = 0;
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.pairdraw", v) > 0 && v[0] == '0')
			m_pair_on = 0;
#endif
	}
	PairRun& r = m_pair;
	if (!m_pair_on || m_flushing || IsDSInRTActive() || GetColorClipTexture() || !CanDrawPairs())
		return false;

	if (r.open && r.waiting)
	{
		if (PairTakeSecond(config))
			return true;
		FlushDeferredDraws();
	}
	else if (r.open)
	{
		if (PairTakeNext(config))
			return true;
		FlushDeferredDraws();
	}

	if (!PairExpected(config))
		return false;

	// A run starts on an empty queue, so what it holds comes after everything held elsewhere.
	FlushDeferredDraws();
	r.open = true;
	r.waiting = true;
	r.pairs = 0;
	r.a = config;
	r.scissor = config.scissor;
	r.drawarea = config.drawarea;
	r.verts.clear();
	r.indices.clear();
	r.serial++;
	PairAppend(config.verts, config.nverts, config.indices, config.nindices, config.scissor, config.drawarea);
	m_rows->ForgetBase();
	UpdateDeferredCount();
	return true;
}

void GSDevice::PairAppend(const GSVertex* verts, u32 nverts, const u16* indices, u32 nindices, const GSVector4i& scissor, const GSVector4i& drawarea)
{
	PairRun& r = m_pair;
	const u32 base = static_cast<u32>(r.verts.size());
	r.wait_vertex = base;
	r.wait_index = static_cast<u32>(r.indices.size());
	r.wait_scissor = scissor;
	r.wait_drawarea = drawarea;
	r.verts.insert(r.verts.end(), verts, verts + nverts);
	r.indices.resize(r.wait_index + nindices);
	u16* out = r.indices.data() + r.wait_index;
	for (u32 i = 0; i < nindices; i++)
		out[i] = static_cast<u16>(indices[i] + base);
	r.waiting = true;
}

bool GSDevice::PairTakeNext(const GSHWDrawConfig& c)
{
	PairRun& r = m_pair;
	const GSHWDrawConfig& a = r.a;
	if (r.verts.size() + c.nverts > MAX_RUN_VERTICES || !CanBeFirst(c) || !SameState(a, c) || c.tex != a.tex ||
		c.ps != a.ps || c.sampler.key != a.sampler.key || std::memcmp(&c.cb_ps, &a.cb_ps, sizeof(a.cb_ps)) != 0 ||
		MayTieInDepth(c.verts, c.nverts, c.nindices))
		return false;
	PairAppend(c.verts, c.nverts, c.indices, c.nindices, c.scissor, c.drawarea);
	return true;
}

bool GSDevice::PairJoinFirst(const GSVertex* verts, u32 nverts, const u16* indices, u32 nindices, const GSVector4i& scissor, const GSVector4i& drawarea)
{
	const PairRun& r = m_pair;
	if (!r.open || r.waiting || nverts == 0 || nindices == 0 || r.verts.size() + nverts > MAX_RUN_VERTICES || MayTieInDepth(verts, nverts, nindices))
		return false;
	PairAppend(verts, nverts, indices, nindices, scissor, drawarea);
	return true;
}

bool GSDevice::PairTakeSecond(const GSHWDrawConfig& c)
{
	PairRun& r = m_pair;
	const GSHWDrawConfig& a = r.a;
	const u32 op = BlendOf(c);
	if (!op || !Plain(c) || !SourceIsColour(c) || c.colormask.wrgba != 0x7 ||
		!SameState(a, c) || WithoutBlend(c.ps) != WithoutBlend(a.ps) || !c.scissor.eq(r.wait_scissor))
		return false;
	if (r.pairs != 0 && (op != r.op || c.tex != r.b.tex || c.sampler.key != r.b.sampler.key ||
							std::memcmp(&c.cb_ps, &r.b.cb_ps, sizeof(c.cb_ps)) != 0))
	{
		// The first draw joined the run on its own state; its second belongs to another one.
		return false;
	}
	if (!PairJoinSecond(c.verts, c.nverts, c.indices, c.nindices))
		return false;
	if (r.pairs == 1)
	{
		r.b = c;
		r.op = op;
	}
	return true;
}

bool GSDevice::PairJoinSecond(const GSVertex* verts, u32 in_nverts, const u16* indices, u32 in_nindices)
{
	PairRun& r = m_pair;
	const u32 nverts = static_cast<u32>(r.verts.size()) - r.wait_vertex;
	const u32 nindices = static_cast<u32>(r.indices.size()) - r.wait_index;
	if (!r.open || !r.waiting || in_nverts != nverts || in_nindices != nindices)
		return false;
	GSVertex* const v = r.verts.data() + r.wait_vertex;
	const u16* const idx = r.indices.data() + r.wait_index;
	u32 differ = 0;
	for (u32 i = 0; i < nindices; i++)
		differ |= static_cast<u16>(indices[i] + r.wait_vertex) ^ idx[i];
	if (differ)
		return false;
	u64 differ_v = 0;
	for (u32 i = 0; i < nverts; i++)
		differ_v |= (v[i].XYZ.U64 ^ verts[i].XYZ.U64) | (v[i].RGBAQ.U32[1] ^ verts[i].RGBAQ.U32[1]);
	if (differ_v)
		return false;

	// The second coordinate travels in the vertex colour and the integer UV, which neither shader reads.
	for (u32 i = 0; i < nverts; i++)
	{
		std::memcpy(&v[i].RGBAQ.U32[0], &verts[i].ST.S, sizeof(u32));
		std::memcpy(&v[i].UV, &verts[i].ST.T, sizeof(u32));
	}
	r.scissor = r.pairs ? r.scissor.runion(r.wait_scissor) : r.wait_scissor;
	r.drawarea = r.pairs ? r.drawarea.runion(r.wait_drawarea) : r.wait_drawarea;
	r.pairs++;
	r.waiting = false;
	if (PairShape* s = PairShapeOf(r.a.ps))
		s->misses = 0;
	UpdateDeferredCount();
	return true;
}

void GSDevice::PairEmit()
{
	PairRun& r = m_pair;
	if (!r.open)
		return;
	r.open = false;
	const bool alone = r.waiting;
	r.waiting = false;
	const GSVector4i wait_scissor = r.wait_scissor, wait_drawarea = r.wait_drawarea;
	const GSHWDrawConfig a = r.a;

	if (r.pairs != 0)
	{
		GSHWDrawConfig c = a;
		c.verts = r.verts.data();
		c.nverts = alone ? r.wait_vertex : static_cast<u32>(r.verts.size());
		c.indices = r.indices.data();
		c.nindices = alone ? r.wait_index : static_cast<u32>(r.indices.size());
		c.drawlist = nullptr;
		c.drawlist_bbox = nullptr;
		c.scissor = r.scissor;
		c.drawarea = r.drawarea;
		c.samplearea = GSVector4i::loadh(a.tex->GetSize());
		c.pal = r.b.tex;
		c.pair_sampler = r.b.sampler;
		c.ps.pair = r.op;
		c.vs.pair = 1;
		FillPairConstants(c.cb_ps, r.b.cb_ps);
		DoRenderHW(c);
		g_pair_draws[0].fetch_add(r.pairs, std::memory_order_relaxed);
		g_pair_draws[1].fetch_add(1, std::memory_order_relaxed);
		static const bool s_print = std::getenv("DEBUG_ARMSX2_PAIRSTAT") != nullptr; // the polygon
		if (s_print && g_pair_draws[1].load(std::memory_order_relaxed) % 1000 == 0)
			std::fprintf(stderr, "PAIRSTAT pairs %llu runs %llu alone %llu\n", static_cast<unsigned long long>(g_pair_draws[0].load()),
				static_cast<unsigned long long>(g_pair_draws[1].load()), static_cast<unsigned long long>(g_pair_draws[2].load()));
	}
	if (alone)
	{
		GSHWDrawConfig c = a;
		c.verts = r.verts.data() + r.wait_vertex;
		c.nverts = static_cast<u32>(r.verts.size()) - r.wait_vertex;
		u16* const idx = r.indices.data() + r.wait_index;
		c.nindices = static_cast<u32>(r.indices.size()) - r.wait_index;
		for (u32 i = 0; i < c.nindices; i++)
			idx[i] = static_cast<u16>(idx[i] - r.wait_vertex);
		c.indices = idx;
		c.drawlist = nullptr;
		c.drawlist_bbox = nullptr;
		c.scissor = wait_scissor;
		c.drawarea = wait_drawarea;
		c.samplearea = GSVector4i::loadh(a.tex->GetSize());
		DoRenderHW(c);
		g_pair_draws[2].fetch_add(1, std::memory_order_relaxed);
		if (PairShape* s = PairShapeOf(a.ps); s && ++s->misses >= MAX_MISSES)
			s->used = false;
	}
}
