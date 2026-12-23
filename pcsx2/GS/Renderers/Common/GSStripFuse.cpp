// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Strip shuffle fusion. Some games run a channel shuffle over a whole target X one strip at a time
// through a small target S (God of War II: 8 strips of 64 columns), as three draws per strip:
//
//   A  S  <- f(X, the strip's columns)      writes S
//   B  X  <- g(X) in place, the strip        reads and writes X
//   C  X  <- h(S)                            writes X, reads S
//
// S is one target, so the strips alternate S, X, S, X ... and every strip costs two render passes.
// Held whole, the same draws can be emitted with each strip's S going to its own block of a wide
// temporary T: all A draws then share one pass on T and all B and C draws one pass on X. Each draw
// keeps its shader and constants; only where it writes (A) or reads (C) moves, which changes no
// result as long as
//   - no A reads what an earlier strip's B or C wrote (each A then still sees X as it was),
//   - every C reads inside what its own A wrote, with the channels A leaves alone the same in every
//     block (T's blocks start as copies of S, and every A writes the same channels),
//   - S ends as the last strip left it (the last block is copied back).
// Anything else - a draw that does not fit, a check that fails, any observation of a held texture
// (FlushDeferredDraws) - emits the held draws in their own order, exactly as they came.

#include "GS/Renderers/Common/GSDevice.h"
#include "GS/Renderers/Common/GSPassScheduler.h"
#include "GS/Renderers/Common/GSRowEmitter.h"

#include "common/Console.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

// Runs drawn fused and runs that fell back to their own order, for the perf log ("fuse="): the fallback keeps the picture
// right, so without a count a fusion that stopped working does not show (2026-12-21 to 23 it was off unnoticed).
std::atomic<u64> g_strip_fuse_runs[2];

namespace
{
	enum class Role
	{
		None,
		A,
		B,
		C,
	};

	// What every held draw must be: one shuffle, nothing that carries state between draws or reads
	// anything but its own source.
	bool PlainShuffle(const GSHWDrawConfig& c)
	{
		const GSHWDrawConfig::PSSelector& ps = c.ps;
		return ps.shuffle && c.rt && !c.ds && !c.pal && !c.blend.enable && !c.blend_multi_pass.enable &&
			   !c.alpha_second_pass.enable && ps.date == 0 && ps.fbmask == 0 && ps.dither == 0 && !ps.colclip_hw &&
			   c.colclip_mode == GSHWDrawConfig::ColClipMode::NoModify && !c.require_full_barrier &&
			   !c.line_expand && c.destination_alpha == GSHWDrawConfig::DestinationAlphaMode::Off &&
			   c.nverts != 0 && c.nverts <= 64 && c.nindices <= 96 && c.vs.fst;
	}

	// The source read of an A or C draw: point-sampled, unwrapped, straight from the texture.
	bool PlainRead(const GSHWDrawConfig& c)
	{
		const GSHWDrawConfig::PSSelector& ps = c.ps;
		return c.tex && !ps.tex_is_fb && ps.ltf == 0 && ps.aem_fmt == 0 && ps.pal_fmt == 0 && ps.region_rect == 0 &&
			   ps.wms < 2 && ps.wmt < 2 && !ps.automatic_lod && !ps.manual_lod && !ps.adjs && !ps.adjt &&
			   !ps.tcoffsethack && c.cb_ps.STScale.x > 0.0f && c.cb_ps.STScale.y > 0.0f;
	}

	struct Span
	{
		int x0, x1, y0, y1; // [x0, x1) x [y0, y1), pixels or texels
		bool ok;
		bool Overlaps(const Span& o) const { return x0 < o.x1 && o.x0 < x1 && y0 < o.y1 && o.y0 < y1; }
		bool Inside(const Span& o) const { return x0 >= o.x0 && x1 <= o.x1 && y0 >= o.y0 && y1 <= o.y1; }
	};

	// The pixels a draw writes: its vertices through the vertex transform, pixel centres inside.
	Span WriteSpan(const GSHWDrawConfig& c, const GSVertex* v, u32 n)
	{
		const float w = static_cast<float>(c.rt->GetWidth()), h = static_cast<float>(c.rt->GetHeight());
		float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
		for (u32 i = 0; i < n; i++)
		{
			const float nx = static_cast<float>(v[i].XYZ.X) * c.cb_vs.vertex_scale.x - c.cb_vs.vertex_offset.x;
			const float ny = static_cast<float>(v[i].XYZ.Y) * c.cb_vs.vertex_scale.y - c.cb_vs.vertex_offset.y;
			const float px = (nx + 1.0f) * 0.5f * w, py = (ny + 1.0f) * 0.5f * h;
			x0 = std::min(x0, px); x1 = std::max(x1, px); y0 = std::min(y0, py); y1 = std::max(y1, py);
		}
		// Pixel p is covered when its centre p + 0.5 lies in [x0, x1).
		Span s;
		s.x0 = static_cast<int>(std::ceil(x0 - 0.5f));
		s.x1 = static_cast<int>(std::ceil(x1 - 0.5f));
		s.y0 = static_cast<int>(std::ceil(y0 - 0.5f));
		s.y1 = static_cast<int>(std::ceil(y1 - 0.5f));
		s.ok = s.x0 < s.x1 && s.y0 < s.y1;
		return s;
	}

	// The texels a draw can read, conservatively: every texel the coordinate range touches.
	Span ReadSpan(const GSHWDrawConfig& c, const GSVertex* v, u32 n)
	{
		const float w = static_cast<float>(c.tex->GetWidth()), h = static_cast<float>(c.tex->GetHeight());
		float u0 = 1e30f, u1 = -1e30f, v0 = 1e30f, v1 = -1e30f;
		for (u32 i = 0; i < n; i++)
		{
			// The vertex shader's coordinate, then sample_c()'s STScale, then texels.
			const float u = (static_cast<float>(v[i].U) - c.cb_vs.texture_offset.x) * c.cb_vs.texture_scale.x * c.cb_ps.STScale.x * w;
			const float t = (static_cast<float>(v[i].V) - c.cb_vs.texture_offset.y) * c.cb_vs.texture_scale.y * c.cb_ps.STScale.y * h;
			u0 = std::min(u0, u); u1 = std::max(u1, u); v0 = std::min(v0, t); v1 = std::max(v1, t);
		}
		Span s;
		s.x0 = static_cast<int>(std::floor(u0));
		s.x1 = static_cast<int>(std::ceil(u1));
		s.y0 = static_cast<int>(std::floor(v0));
		s.y1 = static_cast<int>(std::ceil(v1));
		s.ok = s.x0 < s.x1 && s.y0 < s.y1;
		return s;
	}
} // namespace

bool GSDevice::StripFuseReferences(const GSTexture* tex) const
{
	for (const StripFuseDraw& d : m_strip_fuse)
	{
		const GSHWDrawConfig& c = d.config;
		if (c.rt == tex || c.tex == tex)
			return true;
	}
	return false;
}

bool GSDevice::StripFuseTake(GSHWDrawConfig& config)
{
	if (m_strip_fuse_on < 0)
	{
		m_strip_fuse_on = 2; // on by default; DEBUG_ARMSX2_STRIPFUSE / debug.armsx2.stripfuse=0 switches it off
		// The polygon (eerunner under qemu) has no property service: DEBUG_ARMSX2_STRIPFUSE=1|2 there.
		if (const char* e = std::getenv("DEBUG_ARMSX2_STRIPFUSE"); e && (*e == '0' || *e == '1' || *e == '2'))
			m_strip_fuse_on = *e - '0';
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.stripfuse", v) > 0)
			m_strip_fuse_on = v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
#endif
	}
	if (!m_strip_fuse_on)
		return false;
	if (m_flushing || IsDSInRTActive())
	{
		if (!m_strip_fuse.empty() && !m_flushing)
			FlushDeferredDraws();
		return false;
	}

	// The role this draw would take next, and whether it fits that role.
	const size_t n = m_strip_fuse.size();
	const Role want = (n % 3 == 0) ? Role::A : (n % 3 == 1) ? Role::B : Role::C;
	auto fits = [&](Role role) {
		const GSHWDrawConfig* a0 = m_strip_fuse.empty() ? nullptr : &m_strip_fuse[0].config;
		if (!PlainShuffle(config))
			return false;
		switch (role)
		{
			case Role::A:
				if (!PlainRead(config) || config.tex == config.rt)
					return false;
				// Every strip's A: same S, same X, same shader and the same channels.
				return !a0 || (config.rt == a0->rt && config.tex == a0->tex && config.ps.key_lo == a0->ps.key_lo &&
								  config.ps.key_hi == a0->ps.key_hi && config.colormask.wrgba == a0->colormask.wrgba);
			case Role::B:
				return a0 && config.ps.tex_is_fb && config.rt == a0->tex && (!config.tex || config.tex == a0->tex);
			case Role::C:
				return a0 && PlainRead(config) && config.rt == a0->tex && config.tex == a0->rt;
			default:
				return false;
		}
	};

	if (!fits(want))
	{
		if (config.ps.shuffle)
		{
			static u32 s_diag = 0;
			if (s_diag++ < 40)
			{
				const GSHWDrawConfig& c = config;
				const GSHWDrawConfig::PSSelector& ps = c.ps;
				Console.WriteLn("GS: strip fusion miss n=%zu want=%d plain=%d read=%d | rt=%p tex=%p ds=%p pal=%p blend=%d bmp=%d asp=%d "
								"date=%d fbm=%d dith=%d cchw=%d ccm=%d fullbar=%d lexp=%d datm=%d nv=%u ni=%u fst=%d | texfb=%d ltf=%d "
								"aemf=%d palf=%d rr=%d wms=%d wmt=%d alod=%d mlod=%d adj=%d%d tco=%d sts=%g,%g",
					n, static_cast<int>(want), PlainShuffle(c), c.tex ? PlainRead(c) : -1, c.rt, c.tex, c.ds, c.pal,
					c.blend.enable, c.blend_multi_pass.enable, c.alpha_second_pass.enable, ps.date, ps.fbmask, ps.dither,
					ps.colclip_hw, static_cast<int>(c.colclip_mode), c.require_full_barrier, c.line_expand,
					static_cast<int>(c.destination_alpha), c.nverts, c.nindices, c.vs.fst, ps.tex_is_fb, ps.ltf, ps.aem_fmt,
					ps.pal_fmt, ps.region_rect, ps.wms, ps.wmt, ps.automatic_lod, ps.manual_lod, ps.adjs, ps.adjt,
					ps.tcoffsethack, c.cb_ps.STScale.x, c.cb_ps.STScale.y);
			}
		}
		// The run ended (emitted here, fused or in order); this draw may start the next one.
		if (n != 0)
			FlushDeferredDraws();
		if (!fits(Role::A))
			return false;
	}

	if (m_strip_fuse.empty())
	{
		// A run starts on an empty queue, so held draws come after everything held elsewhere.
		FlushDeferredDraws();
		// The first A only starts a run if the strip target is narrower than what it reads.
		if (!config.tex || config.rt->GetWidth() >= config.tex->GetWidth())
			return false;
	}

	StripFuseDraw& d = m_strip_fuse.emplace_back();
	d.config = config;
	d.verts.assign(config.verts, config.verts + config.nverts);
	if (config.indices)
		d.indices.assign(config.indices, config.indices + config.nindices);
	if (config.drawlist)
		d.drawlist = *config.drawlist;
	if (config.drawlist_bbox)
		d.drawlist_bbox = *config.drawlist_bbox;
	// A held row is not a base a later row may pair with.
	m_rows->ForgetBase();
	UpdateDeferredCount();
	return true;
}

void GSDevice::StripFuseEmitInOrder(size_t first)
{
	for (size_t i = first; i < m_strip_fuse.size(); i++)
	{
		StripFuseDraw& d = m_strip_fuse[i];
		GSHWDrawConfig& c = d.config;
		c.verts = d.verts.data();
		c.indices = d.indices.empty() ? nullptr : d.indices.data();
		c.drawlist = d.drawlist.empty() ? nullptr : &d.drawlist;
		c.drawlist_bbox = d.drawlist_bbox.empty() ? nullptr : &d.drawlist_bbox;
		DoRenderHW(c);
	}
}

void GSDevice::StripFuseEmit()
{
	if (m_strip_fuse.empty())
		return;

	const size_t strips = m_strip_fuse.size() / 3;
	bool fuse = strips >= 2;
	GSTexture* const S = m_strip_fuse[0].config.rt;
	GSTexture* const X = m_strip_fuse[0].config.tex;
	const int sw = S->GetWidth(), sh = S->GetHeight();
	const int tw = sw * static_cast<int>(strips);
	if (tw > 4096)
		fuse = false;

	// The checks that make the reorder exact (see the top of the file).
	for (size_t k = 0; fuse && k < strips; k++)
	{
		const StripFuseDraw& a = m_strip_fuse[k * 3];
		const StripFuseDraw& c = m_strip_fuse[k * 3 + 2];
		const Span aw = WriteSpan(a.config, a.verts.data(), a.config.nverts);
		const Span ar = ReadSpan(a.config, a.verts.data(), a.config.nverts);
		const Span cr = ReadSpan(c.config, c.verts.data(), c.config.nverts);
		const Span sbox = {0, sw, 0, sh, true};
		if (!aw.ok || !ar.ok || !cr.ok || !aw.Inside(sbox) || !cr.Inside(aw))
			fuse = false;
		for (size_t j = 0; fuse && j < k; j++)
		{
			for (size_t r = 1; r <= 2; r++)
			{
				const StripFuseDraw& w = m_strip_fuse[j * 3 + r];
				const Span ws = WriteSpan(w.config, w.verts.data(), w.config.nverts);
				if (!ws.ok || ws.Overlaps(ar))
					fuse = false;
			}
		}
	}

	if (!fuse)
	{
		m_strip_fuse_fallback++;
		g_strip_fuse_runs[1].fetch_add(1, std::memory_order_relaxed);
		StripFuseEmitInOrder(0);
		m_strip_fuse.clear();
		return;
	}

	if (m_strip_fuse_on == 2)
	{
		StripFuseEmitShader(strips);
		return;
	}

	GSTexture* T = CreateRenderTarget(tw, sh, S->GetFormat(), false);
	if (!T)
	{
		m_strip_fuse_fallback++;
		g_strip_fuse_runs[1].fetch_add(1, std::memory_order_relaxed);
		StripFuseEmitInOrder(0);
		m_strip_fuse.clear();
		return;
	}

	// T's blocks start as S, for the channels the A draws leave alone.
	for (size_t k = 0; k < strips; k++)
		CopyRect(S, T, GSVector4i(0, 0, sw, sh), static_cast<u32>(k * sw), 0);

	const float r = static_cast<float>(sw) / static_cast<float>(tw);

	// Every A into its own block of T: one pass.
	for (size_t k = 0; k < strips; k++)
	{
		StripFuseDraw& d = m_strip_fuse[k * 3];
		GSHWDrawConfig c = d.config;
		c.verts = d.verts.data();
		c.indices = d.indices.empty() ? nullptr : d.indices.data();
		c.drawlist = d.drawlist.empty() ? nullptr : &d.drawlist;
		c.drawlist_bbox = d.drawlist_bbox.empty() ? nullptr : &d.drawlist_bbox;
		c.rt = T;
		// ndc' = (ndc + 1) * r + 2 k r - 1, with ndc = x * scale - offset.
		const float kr = static_cast<float>(k) * r;
		c.cb_vs.vertex_scale.x = d.config.cb_vs.vertex_scale.x * r;
		c.cb_vs.vertex_offset.x = d.config.cb_vs.vertex_offset.x * r - r - 2.0f * kr + 1.0f;
		const GSVector4i shift(static_cast<int>(k) * sw, 0, static_cast<int>(k) * sw, 0);
		c.drawarea = d.config.drawarea.add32(shift);
		c.scissor = d.config.scissor.add32(shift);
		DoRenderHW(c);
	}

	// Every B and C on X, in their order, each C reading its block: one pass.
	for (size_t k = 0; k < strips; k++)
	{
		for (size_t q = 1; q <= 2; q++)
		{
			StripFuseDraw& d = m_strip_fuse[k * 3 + q];
			GSHWDrawConfig c = d.config;
			c.verts = d.verts.data();
			c.indices = d.indices.empty() ? nullptr : d.indices.data();
			c.drawlist = d.drawlist.empty() ? nullptr : &d.drawlist;
			c.drawlist_bbox = d.drawlist_bbox.empty() ? nullptr : &d.drawlist_bbox;
			if (q == 2)
			{
				c.tex = T;
				// The sampled coordinate is (u - offset) * scale * STScale. In T it must be that times r plus k r:
				// scale' = scale r, offset' = offset - k / (scale STScale).
				c.cb_vs.texture_scale.x = d.config.cb_vs.texture_scale.x * r;
				c.cb_vs.texture_offset.x = d.config.cb_vs.texture_offset.x -
										   static_cast<float>(k) / (d.config.cb_vs.texture_scale.x * d.config.cb_ps.STScale.x);
				c.samplearea = d.config.samplearea.add32(GSVector4i(static_cast<int>(k) * sw, 0, static_cast<int>(k) * sw, 0));
			}
			DoRenderHW(c);
		}
	}

	// S as the last strip left it.
	CopyRect(T, S, GSVector4i(static_cast<int>(strips - 1) * sw, 0, static_cast<int>(strips) * sw, sh), 0, 0);
	Recycle(T);

	// A strip that had not finished when the run ended goes in order after the fused ones.
	StripFuseEmitInOrder(strips * 3);
	m_strip_fuse.clear();
	m_strip_fuse_fused++;
	g_strip_fuse_runs[0].fetch_add(1, std::memory_order_relaxed);

	if (((m_strip_fuse_fused + m_strip_fuse_fallback) % 600) == 1)
		Console.WriteLn("GS: strip fusion %u fused, %u in order (X %dx%d, %zu strips)", m_strip_fuse_fused,
			m_strip_fuse_fallback, X->GetWidth(), X->GetHeight(), strips);
}

// Mode 2 (debug.armsx2.stripfuse=2): the whole run as ONE draw with a generated shader. Per X pixel of strip k:
// S = S's old texel at the pixel's strip position, X = X's texel; A: S <- f(X); B: X <- g(X); C: X <- h(S); write X.
// Exact when, for every strip, A reads exactly the X pixels B and C write and C reads exactly the S pixels A wrote,
// pixel for pixel (1:1, point-sampled), and each role's shader, constants, mask and colour are the same in every
// strip. S must end as the last strip left it: that strip's A is drawn first, on its own (it reads X pixels no
// earlier draw of the run wrote, and the fused draw reads only S channels no A writes).
void GSDevice::StripFuseEmitShader(size_t strips)
{
	auto in_order = [&]() {
		m_strip_fuse_fallback++;
		g_strip_fuse_runs[1].fetch_add(1, std::memory_order_relaxed);
		StripFuseEmitInOrder(0);
		m_strip_fuse.clear();
	};
	auto same_role = [&](size_t r) {
		const GSHWDrawConfig& c0 = m_strip_fuse[r].config;
		for (size_t k = 0; k < strips; k++)
		{
			const StripFuseDraw& d = m_strip_fuse[k * 3 + r];
			const GSHWDrawConfig& c = d.config;
			if (c.ps.key_lo != c0.ps.key_lo || c.ps.key_hi != c0.ps.key_hi || c.colormask.wrgba != c0.colormask.wrgba ||
				std::memcmp(&c.cb_ps, &c0.cb_ps, sizeof(c.cb_ps)) != 0 || c.blend.enable)
				return false;
			for (const GSVertex& v : d.verts)
				if (v.RGBAQ.U32[0] != m_strip_fuse[r].verts[0].RGBAQ.U32[0])
					return false;
		}
		return true;
	};
	if (!same_role(0) || !same_role(1) || !same_role(2))
		return in_order();

	FuseProgram prog;
	for (size_t k = 0; k < strips; k++)
	{
		const StripFuseDraw& a = m_strip_fuse[k * 3];
		const StripFuseDraw& b = m_strip_fuse[k * 3 + 1];
		const StripFuseDraw& c = m_strip_fuse[k * 3 + 2];
		const Span aw = WriteSpan(a.config, a.verts.data(), a.config.nverts);
		const Span ar = ReadSpan(a.config, a.verts.data(), a.config.nverts);
		const Span bw = WriteSpan(b.config, b.verts.data(), b.config.nverts);
		const Span cw = WriteSpan(c.config, c.verts.data(), c.config.nverts);
		const Span cr = ReadSpan(c.config, c.verts.data(), c.config.nverts);
		const int ox = ar.x0 - aw.x0, oy = ar.y0 - aw.y0;
		auto eq = [](const Span& p, const Span& q, int dx, int dy) {
			return p.x0 == q.x0 + dx && p.x1 == q.x1 + dx && p.y0 == q.y0 + dy && p.y1 == q.y1 + dy;
		};
		// 1:1 everywhere: A's read is its write moved by (ox, oy); B and C write exactly that; C reads A's write.
		if (!eq(ar, aw, ox, oy) || !eq(bw, ar, 0, 0) || !eq(cw, ar, 0, 0) || !eq(cr, aw, 0, 0))
			return in_order();
		// Instances are told apart by column: their X columns must not overlap.
		for (const GSVector4i& p : prog.inst)
			if (ar.x0 < p.y && p.x < ar.x1)
				return in_order();
		prog.inst.emplace_back(ar.x0, ar.x1, ox, oy);
	}

	for (size_t r = 0; r < 3; r++)
	{
		const StripFuseDraw& d = m_strip_fuse[r];
		FuseStep& st = prog.steps.emplace_back();
		st.ps = d.config.ps;
		st.cb = d.config.cb_ps;
		st.wrgba = static_cast<u8>(d.config.colormask.wrgba);
		st.color = d.verts[0].RGBAQ.U32[0];
		st.dst = (r == 0) ? 1 : 0;
		st.src = (r == 2) ? 1 : 0;
	}
	prog.base = m_strip_fuse[1].config.ps;

	const u8 id = CreateFusedShader(prog);
	if (!id)
		return in_order();

	// S as the last strip leaves it.
	{
		StripFuseDraw& d = m_strip_fuse[(strips - 1) * 3];
		GSHWDrawConfig c = d.config;
		c.verts = d.verts.data();
		c.indices = d.indices.empty() ? nullptr : d.indices.data();
		c.drawlist = d.drawlist.empty() ? nullptr : &d.drawlist;
		c.drawlist_bbox = d.drawlist_bbox.empty() ? nullptr : &d.drawlist_bbox;
		DoRenderHW(c);
	}

	// One draw: every strip's B sprite, the fused shader, X's masks of B and C.
	std::vector<GSVertex> verts;
	std::vector<u16> indices;
	GSVector4i area = m_strip_fuse[1].config.drawarea, sc = m_strip_fuse[1].config.scissor;
	for (size_t k = 0; k < strips; k++)
	{
		const StripFuseDraw& b = m_strip_fuse[k * 3 + 1];
		const u16 base = static_cast<u16>(verts.size());
		if (b.indices.empty())
			for (u32 i = 0; i < b.config.nverts; i++)
				indices.push_back(static_cast<u16>(base + i));
		else
			for (u16 i : b.indices)
				indices.push_back(static_cast<u16>(base + i));
		verts.insert(verts.end(), b.verts.begin(), b.verts.end());
		area = area.runion(b.config.drawarea);
		sc = sc.runion(b.config.scissor);
	}
	GSHWDrawConfig c = m_strip_fuse[1].config;
	GSTexture* const S = m_strip_fuse[0].config.rt;
	c.verts = verts.data();
	c.nverts = static_cast<u32>(verts.size());
	c.indices = indices.data();
	c.nindices = static_cast<u32>(indices.size());
	c.drawlist = nullptr;
	c.drawlist_bbox = nullptr;
	c.tex = S;
	c.samplearea = GSVector4i(0, 0, S->GetWidth(), S->GetHeight());
	c.colormask.wrgba = m_strip_fuse[1].config.colormask.wrgba | m_strip_fuse[2].config.colormask.wrgba;
	c.drawarea = area;
	c.scissor = sc;
	c.fused_id = id;
	DoRenderHW(c);

	StripFuseEmitInOrder(strips * 3);
	m_strip_fuse.clear();
	m_strip_fuse_fused++;
	g_strip_fuse_runs[0].fetch_add(1, std::memory_order_relaxed);
	if (((m_strip_fuse_fused + m_strip_fuse_fallback) % 600) == 1)
		Console.WriteLn("GS: fused shader %u runs, %u in order (%zu strips, shader %u)", m_strip_fuse_fused,
			m_strip_fuse_fallback, strips, id);
}
