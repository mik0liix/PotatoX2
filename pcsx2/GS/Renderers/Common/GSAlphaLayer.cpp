// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/Common/GSAlphaLayer.h"
#include "GS/Renderers/Common/GSAlphaBitLogicOp.h"
#include "GS/Renderers/Common/GSRowEmitter.h"

#include <cstdlib>
#include <cstring>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

std::atomic<u64> g_alpha_layers[2];

namespace
{
	/// One pass over a colour and a depth target, whose fragments are not dropped after the depth test.
	bool Simple(const GSHWDrawConfig& c)
	{
		const GSHWDrawConfig::PSSelector& ps = c.ps;
		return c.rt && c.ds && c.rt != c.ds && c.tex != c.rt && c.tex != c.ds && c.pal != c.rt && c.pal != c.ds && c.verts && c.indices &&
			   c.nverts != 0 && c.nindices != 0 && c.topology == GSHWDrawConfig::Topology::Triangle &&
			   c.vs.expand == GSHWDrawConfig::VSExpand::None && c.depth.ztst == ZTST_GEQUAL && !c.depth.date && !c.depth.date_one &&
			   !c.depth.alpha_bit_stencil && !c.require_one_barrier && !c.require_full_barrier && !c.alpha_second_pass.enable &&
			   !c.blend_multi_pass.enable && c.alpha_test == GSHWDrawConfig::AlphaTestMode::NONE && !c.stencil_counter.enable && !c.fused_id &&
			   !c.line_expand && c.destination_alpha == GSHWDrawConfig::DestinationAlphaMode::Off && c.date_copy == GSAlphaBitLogicOp::NoDateCopy &&
			   c.colormask.logic_op == GSAlphaBitLogicOp::Off && c.colclip_mode == GSHWDrawConfig::ColClipMode::NoModify &&
			   c.colclip_native_scale <= 1.0f && !c.ds_scratch && !c.raster_order && !c.IsFeedbackLoopRT(ps) && !c.IsFeedbackLoopDepth(ps) &&
			   !c.road.clone_rt && !c.road.rt_loop && !c.road.depth_loop && !c.road.depth_read && ps.atst == GSShader::PS_ATST::NONE &&
			   !ps.pair && !ps.date && !ps.shuffle && !ps.channel && !ps.colclip && !ps.colclip_hw && !ps.dither && !ps.scanmsk && !ps.pabe &&
			   !ps.fba && ps.dst_fmt == 0 && !ps.no_color && !ps.quantize_color && !ps.substitute_alpha && !ps.fixed_one_a &&
			   ps.aa1 == GSShader::PS_AA1::NONE && !ps.stencil_counter && !ps.blend_factor_in_alpha && !ps.HasColorROV() && !ps.HasDepthROV();
	}

	bool ReadsAlpha(u8 factor)
	{
		return factor == GSDevice::SRC_ALPHA || factor == GSDevice::INV_SRC_ALPHA || factor == GSDevice::DST_ALPHA ||
			   factor == GSDevice::INV_DST_ALPHA;
	}
} // namespace

bool GSAlphaLayer::CanBeFirst(const GSHWDrawConfig& c)
{
	return (c.colormask.wrgba & 0x7) && Simple(c) &&
		   (!c.blend.enable || (!ReadsAlpha(c.blend.src_factor) && !ReadsAlpha(c.blend.dst_factor)));
}

bool GSAlphaLayer::IsAlphaOnly(const GSHWDrawConfig& c)
{
	return c.colormask.wrgba == 0x8 && !c.tex && c.ps.tfx == 4 && !c.blend.enable && Simple(c);
}

bool GSAlphaLayer::SameSurface(const GSHWDrawConfig& x, const GSHWDrawConfig& c)
{
	return x.rt == c.rt && x.ds == c.ds && x.nverts == c.nverts && x.nindices == c.nindices && x.depth.key == c.depth.key &&
		   x.ps.zfloor == c.ps.zfloor && x.ps.zclamp == c.ps.zclamp && x.ps.rta_correction == c.ps.rta_correction && x.scissor.eq(c.scissor) &&
		   std::memcmp(&x.cb_vs.vertex_scale, &c.cb_vs.vertex_scale, sizeof(GSVector2)) == 0 &&
		   std::memcmp(&x.cb_vs.vertex_offset, &c.cb_vs.vertex_offset, sizeof(GSVector2)) == 0 && x.cb_vs.max_depth == c.cb_vs.max_depth;
}

GSAlphaLayer::Shape* GSAlphaLayer::ShapeOf(const GSHWDrawConfig::PSSelector& ps)
{
	for (Shape& s : m_shapes)
		if (s.used && s.ps == ps)
			return &s;
	return nullptr;
}

void GSAlphaLayer::Point()
{
	m_x.verts = m_verts.data();
	m_x.indices = m_indices.data();
	m_x.drawlist = nullptr;
	m_x.drawlist_bbox = nullptr;
	Shape* const s = m_joined ? nullptr : ShapeOf(m_x.ps);
	if (!m_joined)
		g_alpha_layers[1].fetch_add(1, std::memory_order_relaxed);
	if (s && ++s->misses >= MAX_MISSES)
		s->used = false;
}

bool GSAlphaLayer::Join(const GSHWDrawConfig& c)
{
	if (!m_open || !IsAlphaOnly(c) || !SameSurface(m_x, c) || std::memcmp(c.indices, m_indices.data(), m_indices.size() * sizeof(u16)) != 0)
		return false;
	const u32 alpha = c.verts[0].RGBAQ.U32[0] >> 24;
	u64 differ = 0;
	for (u32 i = 0; i < c.nverts; i++)
		differ |= (c.verts[i].XYZ.U64 ^ m_verts[i].XYZ.U64) | ((c.verts[i].RGBAQ.U32[0] >> 24) ^ alpha);
	if (differ)
		return false;

	if (Shape* s = ShapeOf(m_x.ps))
		s->misses = 0;
	m_x.ps.layer_alpha = 1;
	m_x.colormask.wa = 1;
	// The dither matrix's room (such a draw is not dithered).
	m_x.cb_ps.DitherMatrix[0] = GSVector4(static_cast<float>(alpha) / (m_x.ps.rta_correction ? 128.0f : 255.0f), 0.0f, 0.0f, 0.0f);
	m_joined = true;
	g_alpha_layers[0].fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool GSAlphaLayer::Expects(const GSHWDrawConfig& c)
{
	const u32 last_nverts = m_last_nverts;
	m_last_nverts = 0;
	if (last_nverts != 0 && c.nverts == last_nverts && c.nindices == m_last_nindices && IsAlphaOnly(c) &&
		c.verts[0].XYZ.U64 == m_last_first && c.verts[c.nverts - 1].XYZ.U64 == m_last_end)
	{
		if (!ShapeOf(m_last_ps))
			m_shapes[m_shape_next++ % m_shapes.size()] = {m_last_ps, 0, true};
		return false;
	}
	if (!CanBeFirst(c))
		return false;
	if (ShapeOf(c.ps))
		return true;
	m_last_ps = c.ps;
	m_last_first = c.verts[0].XYZ.U64;
	m_last_end = c.verts[c.nverts - 1].XYZ.U64;
	m_last_nverts = c.nverts;
	m_last_nindices = c.nindices;
	return false;
}

void GSAlphaLayer::Hold(const GSHWDrawConfig& c)
{
	m_x = c;
	m_verts.assign(c.verts, c.verts + c.nverts);
	m_indices.assign(c.indices, c.indices + c.nindices);
	m_open = true;
	m_joined = false;
}

bool GSDevice::AlphaLayerJoin(const GSHWDrawConfig& config)
{
	if (!m_alpha_layer->IsHolding() || m_flushing)
		return false;
	const bool joined = !IsDSInRTActive() && !GetColorClipTexture() && m_alpha_layer->Join(config);
	FlushDeferredDraws(); // the held draw, as both layers or alone
	return joined;
}

bool GSDevice::AlphaLayerHold(const GSHWDrawConfig& config)
{
	if (m_alpha_layer_on < 0)
	{
		m_alpha_layer_on = 1; // on by default; debug.armsx2.alphalayer / DEBUG_ARMSX2_ALPHALAYER = 0 switches it off
		if (const char* e = std::getenv("DEBUG_ARMSX2_ALPHALAYER"); e && *e == '0')
			m_alpha_layer_on = 0;
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.alphalayer", v) > 0 && v[0] == '0')
			m_alpha_layer_on = 0;
#endif
	}
	if (!m_alpha_layer_on || m_flushing || IsDSInRTActive() || GetColorClipTexture() || !CanDrawPairs() || !m_alpha_layer->Expects(config))
		return false;
	// Held on an empty queue, so it comes after everything held elsewhere.
	FlushDeferredDraws();
	m_alpha_layer->Hold(config);
	m_rows->ForgetBase(); // a held draw is not a base a later row may pair with
	UpdateDeferredCount();
	return true;
}
