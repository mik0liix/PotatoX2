// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Twin targets: see GSTwinTargets.h for the pattern and why the order may change.

#include "GS/Renderers/Common/GSTwinTargets.h"
#include "GS/Renderers/Common/GSPassScheduler.h"
#include "GS/Renderers/Common/GSRowEmitter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

std::atomic<u64> g_twin_draws[3];

/// One ordinary pass over a colour target and a depth buffer: it reads neither, and drops no pixel in the shader.
bool GSTwinTargets::Plain(const GSHWDrawConfig& c)
{
	const GSHWDrawConfig::PSSelector& ps = c.ps;
	return c.rt && c.ds && c.rt != c.ds && c.topology == GSHWDrawConfig::Topology::Triangle && c.verts && c.indices &&
		   c.nverts != 0 && c.nindices != 0 && c.vs.expand == GSHWDrawConfig::VSExpand::None && !c.vs.point_size &&
		   GSPassScheduler::IsDeferrable(c) && !GSRowEmitter::ReadsTargets(c) &&
		   c.tex != c.rt && c.tex != c.ds && c.pal != c.rt && c.pal != c.ds &&
		   c.alpha_test == GSHWDrawConfig::AlphaTestMode::NONE && !c.alpha_second_pass.enable &&
		   !c.depth.date && !c.depth.date_one && !c.depth.alpha_bit_stencil && !c.stencil_counter.enable && !c.fused_id &&
		   !c.logic_op_split && !c.line_expand && !c.ds_scratch && !c.raster_order && !c.offset_read_hits_write &&
		   c.colclip_native_scale <= 1.0f && !ps.colclip_hw && !ps.pair && ps.atst == GSShader::PS_ATST::NONE && !ps.date &&
		   !ps.scanmsk && ps.aa1 == GSShader::PS_AA1::NONE && !ps.stencil_counter && !ps.shuffle && !ps.channel &&
		   !ps.urban_chaos_hle && !ps.tales_of_abyss_hle && !ps.tex_is_ds;
}

bool GSTwinTargets::CanBeFirst(const GSHWDrawConfig& c)
{
	return c.depth.zwe && (c.depth.ztst == ZTST_GEQUAL || c.depth.ztst == ZTST_GREATER) && Plain(c);
}

bool GSTwinTargets::CanBeSecond(const GSHWDrawConfig& c)
{
	return c.depth.ztst == ZTST_GEQUAL && !c.blend.enable && c.colormask.wrgba != 0 && Plain(c) && !c.ps.IsSWBlending() &&
		   !c.ps.blend_mix;
}

/// The vertex shader's key without what only its colour and texture outputs depend on. A piece of one colour is drawn
/// flat and its twin of several shaded (GSVertexTrace), or one of the two has a texture: the position comes from the same
/// lines of tfx.glsl either way, and the game's second draw relies on it as much as this does.
static u16 PositionKey(GSHWDrawConfig::VSSelector vs)
{
	vs.iip = 0;
	vs.tme = 0;
	vs.fst = 0;
	return vs.key;
}

bool GSTwinTargets::SameSurface(const GSHWDrawConfig& a, const GSHWDrawConfig& b)
{
	return a.ds == b.ds && a.rt != b.rt && a.rt->GetSize() == b.rt->GetSize() && a.nverts == b.nverts &&
		   a.nindices == b.nindices && PositionKey(a.vs) == PositionKey(b.vs) && a.scissor.eq(b.scissor) && a.ps.zclamp == b.ps.zclamp &&
		   a.ps.zfloor == b.ps.zfloor && a.cb_vs.max_depth == b.cb_vs.max_depth &&
		   std::memcmp(&a.cb_vs.vertex_scale, &b.cb_vs.vertex_scale, sizeof(GSVector2)) == 0 &&
		   std::memcmp(&a.cb_vs.vertex_offset, &b.cb_vs.vertex_offset, sizeof(GSVector2)) == 0 &&
		   (!a.ps.zclamp || a.cb_ps.TA_MaxDepth_Af.z == b.cb_ps.TA_MaxDepth_Af.z);
}

bool GSTwinTargets::SameState(const GSHWDrawConfig& a, const GSHWDrawConfig& b)
{
	return a.rt == b.rt && a.ds == b.ds && a.tex == b.tex && a.pal == b.pal && a.topology == b.topology &&
		   a.indices_per_prim == b.indices_per_prim && a.ps == b.ps && a.vs.key == b.vs.key && a.blend.key == b.blend.key &&
		   a.sampler.key == b.sampler.key && a.colormask.key == b.colormask.key && a.depth.key == b.depth.key &&
		   a.cb_vs == b.cb_vs && std::memcmp(&a.cb_ps, &b.cb_ps, sizeof(a.cb_ps)) == 0;
}

bool GSTwinTargets::ScissorIsIdle(const GSHWDrawConfig& c)
{
	u32 x0 = 0xFFFF, x1 = 0, y0 = 0xFFFF, y1 = 0;
	for (u32 i = 0; i < c.nindices; i++)
	{
		const GSVertex& v = c.verts[c.indices[i]];
		x0 = std::min<u32>(x0, v.XYZ.X);
		x1 = std::max<u32>(x1, v.XYZ.X);
		y0 = std::min<u32>(y0, v.XYZ.Y);
		y1 = std::max<u32>(y1, v.XYZ.Y);
	}
	// The vertex shader's transform. A pixel is lit where its centre is inside, so a quarter of a pixel is slack enough
	// for the shader's small shift and for rounding.
	const float w = static_cast<float>(c.rt->GetWidth()), h = static_cast<float>(c.rt->GetHeight());
	const auto px = [](u32 v, float scale, float offset, float size) {
		return std::clamp((static_cast<float>(v) * scale - offset + 1.0f) * 0.5f * size, 0.0f, size);
	};
	const GSVector2 s = c.cb_vs.vertex_scale, o = c.cb_vs.vertex_offset;
	return std::floor(px(x0, s.x, o.x, w) + 0.25f) >= static_cast<float>(c.scissor.x) &&
		   std::floor(px(y0, s.y, o.y, h) + 0.25f) >= static_cast<float>(c.scissor.y) &&
		   std::ceil(px(x1, s.x, o.x, w) - 0.25f) <= static_cast<float>(c.scissor.z) &&
		   std::ceil(px(y1, s.y, o.y, h) - 0.25f) <= static_cast<float>(c.scissor.w);
}

GSTwinTargets::Place* GSTwinTargets::Find(const GSHWDrawConfig& c)
{
	for (Place& p : m_places)
		if (p.rt && p.rt == c.rt && p.ds == c.ds)
			return &p;
	return nullptr;
}

void GSTwinTargets::Missed()
{
	if (Place* p = Find(m_last); p && ++p->misses >= MAX_MISSES)
		*p = {};
}

bool GSTwinTargets::References(const GSTexture* tex) const
{
	if (!m_open || !tex)
		return false;
	if (tex == m_last.rt || tex == m_last.ds || tex == m_last.tex || tex == m_last.pal || tex == m_rt2)
		return true;
	for (const Side& side : m_sides)
		for (const Record& r : side.records)
			if (tex == r.config.tex || tex == r.config.pal)
				return true;
	return false;
}

GSTwinTargets::Why GSTwinTargets::Against(const GSHWDrawConfig& c) const
{
	if (m_waiting)
	{
		// The first pair names the second target; a texture of a held draw cannot be it. Every second of the run
		// writes the channels the others do: the last one to pass has to replace all of the ones before.
		if (!CanBeSecond(c))
			return SecondState;
		if (m_rt2 ? c.rt != m_rt2 : References(c.rt))
			return SecondTarget;
		if (c.tex == m_last.rt || c.pal == m_last.rt)
			return SecondReads;
		if (m_pairs != 0 && c.colormask.key != m_sides[1].records.front().config.colormask.key)
			return SecondMask;
		if (c.rt->GetState() != GSTexture::State::Dirty)
			return SecondPending;
		if (!SameSurface(m_last, c))
			return SecondSurface;
		return MatchesWaiting(c) ? WhyCount : SecondVertices;
	}
	if (c.rt != m_last.rt || c.ds != m_last.ds)
		return FirstTarget;
	if (!CanBeFirst(c))
		return FirstState;
	if (m_rt2 && (c.tex == m_rt2 || c.pal == m_rt2))
		return FirstReads;
	return HasRoom(c) ? WhyCount : Full;
}

/// DEBUG_ARMSX2_TWINSTAT: how the runs ended, all of them since the start, on every 100th.
void GSTwinTargets::CountEnd()
{
	static const bool s_print = std::getenv("DEBUG_ARMSX2_TWINSTAT") != nullptr;
	const Why why = m_why;
	m_why = Outside;
	if (!s_print)
		return;
	static const char* const s_names[WhyCount] = {"outside", "second-state", "second-target", "second-reads", "second-mask",
		"second-pending", "second-surface", "second-vertices", "first-target", "first-state", "first-reads", "full"};
	static u64 s_ends[WhyCount] = {}, s_runs = 0, s_held = 0, s_records = 0;
	s_ends[why]++;
	s_held += m_pairs;
	s_records += m_sides[0].records.size() + m_sides[1].records.size();
	if (++s_runs % 100 != 0)
		return;
	std::fprintf(stderr, "TWINSTAT runs %llu pairs %llu draws %llu |", static_cast<unsigned long long>(s_runs),
		static_cast<unsigned long long>(s_held), static_cast<unsigned long long>(s_records));
	for (u32 i = 0; i < WhyCount; i++)
		if (s_ends[i])
			std::fprintf(stderr, " %s %llu", s_names[i], static_cast<unsigned long long>(s_ends[i]));
	std::fprintf(stderr, "\n");
}

GSTwinTargets::Answer GSTwinTargets::Offer(const GSHWDrawConfig& c)
{
	if (m_open)
	{
		if (const Why why = Against(c); why != WhyCount)
		{
			m_why = why;
			return Answer::EndsRun;
		}
		if (m_waiting)
		{
			m_rt2 = c.rt;
			Append(m_sides[1], c);
			m_pairs++;
			m_waiting = false;
			if (Place* p = Find(m_last))
				p->misses = 0;
			return Answer::Held;
		}
		AddFirst(c);
		return Answer::Held;
	}

	// Nothing is held. Is this the second of a pair that just went by?
	if (m_prev_rt && c.ds == m_prev_ds && c.rt != m_prev_rt && c.nverts == m_prev_nverts && c.nindices == m_prev_nindices &&
		CanBeSecond(c))
	{
		Place seen;
		seen.rt = m_prev_rt;
		seen.ds = m_prev_ds;
		m_prev_rt = nullptr;
		bool known = false;
		for (const Place& p : m_places)
			known |= p.rt == seen.rt && p.ds == seen.ds;
		if (!known)
			m_places[m_place_next++ % m_places.size()] = seen;
		return Answer::NotMine;
	}
	m_prev_rt = nullptr;
	if (!CanBeFirst(c))
		return Answer::NotMine;
	// The state of a held texture stays what it is until the run is drawn, so only plain ones are held: a pending clear
	// is the first draw's to carry out.
	if (Find(c) && c.rt->GetState() == GSTexture::State::Dirty && c.ds->GetState() == GSTexture::State::Dirty && HasRoom(c))
		return Answer::Opens;
	m_prev_rt = c.rt;
	m_prev_ds = c.ds;
	m_prev_nverts = c.nverts;
	m_prev_nindices = c.nindices;
	return Answer::NotMine;
}

void GSTwinTargets::Open(const GSHWDrawConfig& c)
{
	Drop();
	m_open = true;
	AddFirst(c);
}

bool GSTwinTargets::HasRoom(const GSHWDrawConfig& c) const
{
	return c.nverts <= MAX_RECORD_VERTICES && m_sides[0].records.size() < MAX_RECORDS &&
		   m_sides[0].verts.size() + c.nverts <= MAX_VERTICES;
}

/// Adds the draw to the side's last record, or in one of its own. True: it joined.
bool GSTwinTargets::Append(Side& side, const GSHWDrawConfig& c)
{
	const bool idle = ScissorIsIdle(c);
	Record* r = side.records.empty() ? nullptr : &side.records.back();
	const bool join = r && r->nverts + c.nverts <= MAX_RECORD_VERTICES && SameState(r->config, c) &&
					  (r->config.scissor.eq(c.scissor) || (r->idle_scissor && idle));
	if (!join)
	{
		r = &side.records.emplace_back();
		r->config = c;
		r->config.drawlist = nullptr;
		r->config.drawlist_bbox = nullptr;
		r->vertex = static_cast<u32>(side.verts.size());
		r->index = static_cast<u32>(side.indices.size());
		r->nverts = r->nindices = 0;
		r->idle_scissor = idle;
	}
	else
	{
		r->config.scissor = r->config.scissor.runion(c.scissor);
		r->config.drawarea = r->config.drawarea.runion(c.drawarea);
		r->config.samplearea = r->config.samplearea.runion(c.samplearea);
		r->idle_scissor &= idle;
	}
	side.verts.insert(side.verts.end(), c.verts, c.verts + c.nverts);
	const size_t at = side.indices.size();
	side.indices.resize(at + c.nindices);
	for (u32 i = 0; i < c.nindices; i++)
		side.indices[at + i] = static_cast<u16>(c.indices[i] + r->nverts);
	r->nverts += c.nverts;
	r->nindices += c.nindices;
	return join;
}

void GSTwinTargets::AddFirst(const GSHWDrawConfig& c)
{
	Side& side = m_sides[0];
	m_undo = {};
	if (!side.records.empty())
	{
		const Record& r = side.records.back();
		m_undo.nverts = r.nverts;
		m_undo.nindices = r.nindices;
		m_undo.scissor = r.config.scissor;
		m_undo.drawarea = r.config.drawarea;
		m_undo.idle_scissor = r.idle_scissor;
	}
	m_undo.joined = Append(side, c);
	m_last = c;
	m_last.drawlist = nullptr;
	m_last.drawlist_bbox = nullptr;
	m_last_verts.assign(c.verts, c.verts + c.nverts);
	m_last_indices.assign(c.indices, c.indices + c.nindices);
	m_waiting = true;
}

/// Takes the last first draw out of the first side again.
void GSTwinTargets::SplitLast()
{
	Side& side = m_sides[0];
	if (!m_undo.joined)
	{
		side.records.pop_back();
		return;
	}
	Record& r = side.records.back();
	r.nverts = m_undo.nverts;
	r.nindices = m_undo.nindices;
	r.config.scissor = m_undo.scissor;
	r.config.drawarea = m_undo.drawarea;
	r.idle_scissor = m_undo.idle_scissor;
}

bool GSTwinTargets::MatchesWaiting(const GSHWDrawConfig& c) const
{
	if (std::memcmp(c.indices, m_last_indices.data(), c.nindices * sizeof(u16)) != 0)
		return false;
	u64 differ = 0;
	for (u32 i = 0; i < c.nverts; i++)
		differ |= c.verts[i].XYZ.U64 ^ m_last_verts[i].XYZ.U64;
	return differ == 0;
}

void GSTwinTargets::Drop()
{
	m_open = m_waiting = false;
	m_pairs = 0;
	m_rt2 = nullptr;
	m_prev_rt = nullptr;
	for (Side& side : m_sides)
	{
		side.records.clear();
		side.verts.clear();
		side.indices.clear();
	}
}

bool GSDevice::TwinTargetsTake(const GSHWDrawConfig& config)
{
	if (m_twin_targets_on < 0)
	{
		m_twin_targets_on = 1; // on by default; debug.armsx2.twintargets / DEBUG_ARMSX2_TWINTARGETS = 0 switches it off
		if (const char* e = std::getenv("DEBUG_ARMSX2_TWINTARGETS"); e && *e == '0')
			m_twin_targets_on = 0;
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.twintargets", v) > 0 && v[0] == '0')
			m_twin_targets_on = 0;
#endif
	}
	if (!m_twin_targets_on || m_flushing)
		return false;
	if (IsDSInRTActive() || GetColorClipTexture())
	{
		if (m_twin_targets->IsOpen())
			FlushDeferredDraws();
		return false;
	}

	GSTwinTargets::Answer answer = m_twin_targets->Offer(config);
	if (answer == GSTwinTargets::Answer::EndsRun)
	{
		FlushDeferredDraws();
		answer = m_twin_targets->Offer(config);
	}
	if (answer == GSTwinTargets::Answer::Opens)
	{
		// A run starts on an empty queue, so what it holds comes after everything held elsewhere.
		FlushDeferredDraws();
		m_twin_targets->Open(config);
	}
	else if (answer != GSTwinTargets::Answer::Held)
	{
		return false;
	}
	// A held row is not a base a later row may pair with.
	m_rows->ForgetBase();
	UpdateDeferredCount();
	return true;
}
