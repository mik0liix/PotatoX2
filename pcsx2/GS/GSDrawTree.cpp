// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// The front's side of the draw tree (GSDrawTree.h): what a draw is, which held record it joins, and when records go out.

#include "GS/GSDrawTree.h"
#include "GS/GS.h"
#include "GS/GSState.h"
#include "common/Console.h"

#include <cstdlib>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

// debug.armsx2.drawtree / DEBUG_ARMSX2_DRAWTREE: 0 = off, 1..16 = how many records the window holds.
static u32 DrawTreeWindow()
{
	static const u32 n = [] {
		char b[96] = {};
		if (const char* e = std::getenv("DEBUG_ARMSX2_DRAWTREE"))
			std::snprintf(b, sizeof(b), "%s", e);
#ifdef __ANDROID__
		else
			__system_property_get("debug.armsx2.drawtree", b);
#endif
		return b[0] ? std::min<u32>(static_cast<u32>(std::max(std::atoi(b), 0)), GSDrawTree::MAX_WINDOW) : 8u;
	}();
	return n;
}

void GSState::SetupDrawTree()
{
	if (DrawTreeWindow() == 0 || !GSIsHardwareRenderer())
		return;
	m_chan->tree = new GSDrawTree();
	m_chan->tree->limit = DrawTreeWindow();
}

void GSState::EndDrawTree()
{
	GSDrawTree& t = *m_chan->tree;
	t.Close();
	t.released = 0;
	ReleaseHeldRecords(m_chan->ring.Held());
}

bool GSState::DescribeDrawForTree(GSDrawTree& t, GSDrawTree::Draw& d)
{
	const GIFRegPRIM prim = *PRIM;
	const GSDrawingEnvironment& env = m_prev_env;
	const GSDrawingContext& ctx = env.CTXT[prim.CTXT];
	const GS_PRIM_CLASS pclass = GSUtil::GetPrimClass(prim.PRIM);
	const GSVertexBuff& vb = *m_vertex;

	if (t.Resting())
		return false;
	t.stat_draws++;
	t.tried_draws++;
	t.own_valid = false;
	if (pclass == GS_INVALID_CLASS || env.SCANMSK.MSK != 0 || m_state_flush_reason == GSFlushReason::AUTOFLUSH || ctx.FRAME.FBW == 0 ||
		temp_draw_rect.rempty() || (t.count == 0 && !m_mem_target->DrawsMayJoin()))
		return false;

	// The memory of the target and of the depth buffer, down to the scissor's last row.
	const bool depth = !ctx.ZBUF.ZMSK || (ctx.TEST.ZTE && ctx.TEST.ZTST != ZTST_ALWAYS);
	const u64 mem_key[2] = {(ctx.FRAME.U64 & 0xffffffffu) | (static_cast<u64>(ctx.ZBUF.U32[0]) << 32), ctx.SCISSOR.U64};
	if (t.mem_key[0] != mem_key[0] || t.mem_key[1] != mem_key[1] || t.mem[1] == 0)
	{
		const GSVector4i r(0, 0, static_cast<int>(ctx.FRAME.FBW) * 64, static_cast<int>(ctx.SCISSOR.SCAY1) + 1);
		t.mem_key[0] = mem_key[0];
		t.mem_key[1] = mem_key[1];
		t.mem[0] = ctx.FRAME.Block();
		t.mem[1] = GSLocalMemory::GetUnwrappedEndBlockAddress(ctx.FRAME.Block(), ctx.FRAME.FBW, ctx.FRAME.PSM, r);
		t.mem[2] = ctx.ZBUF.Block();
		t.mem[3] = GSLocalMemory::GetUnwrappedEndBlockAddress(ctx.ZBUF.Block(), ctx.FRAME.FBW, ctx.ZBUF.PSM, r);
	}
	if (depth && GSDrawTree::Meet(t.mem[0], t.mem[1], t.mem[2], t.mem[3]))
		return false;

	const u32 frame = ctx.FRAME.U32[0], zbuf = ctx.ZBUF.U32[0];
	if (t.count != 0 && (t.frame != frame || t.mem[1] > t.fb_end || (depth && (!t.zbuf_used || t.zbuf != zbuf || t.mem[3] > t.zb_end))))
	{
		EndDrawTree();
		if (!m_mem_target->DrawsMayJoin())
			return false;
	}
	if (t.count == 0)
	{
		t.frame = frame;
		t.zbuf = zbuf;
		t.zbuf_used = depth;
		t.fb_start = t.mem[0];
		t.fb_end = t.mem[1];
		t.zb_start = t.mem[2];
		t.zb_end = t.mem[3];
		t.tex_seen = 0;
	}

	const GSLocalMemory::psm_t& tpsm = GSLocalMemory::m_psm[ctx.TEX0.PSM];
	const bool mips = prim.TME && ctx.TEX1.MXL != 0;
	if (prim.TME)
	{
		const u64 seen = (ctx.TEX0.U64 & 0x3ffffffffull) | (static_cast<u64>(ctx.TEX1.MXL) << 40) | (1ull << 63);
		if (mips || t.tex_seen != seen)
		{
			const auto apart = [&](u32 bp, u32 bw, int w, int h) {
				const u32 end = GSLocalMemory::GetUnwrappedEndBlockAddress(bp, std::max(bw, 1u), ctx.TEX0.PSM, GSVector4i(0, 0, w, h));
				return !GSDrawTree::Meet(bp, end, t.fb_start, t.fb_end) && (!t.zbuf_used || !GSDrawTree::Meet(bp, end, t.zb_start, t.zb_end));
			};
			const int w = 1 << std::min<u32>(ctx.TEX0.TW, 10), h = 1 << std::min<u32>(ctx.TEX0.TH, 10);
			bool ok = apart(ctx.TEX0.TBP0, ctx.TEX0.TBW, w, h);
			const u64 bps[2] = {ctx.MIPTBP1.U64, ctx.MIPTBP2.U64};
			for (u32 i = 1; ok && i <= std::min<u32>(ctx.TEX1.MXL, 6); i++)
			{
				const u64 b = bps[(i - 1) / 3] >> (((i - 1) % 3) * 20);
				ok = apart(static_cast<u32>(b & 0x3fff), static_cast<u32>((b >> 14) & 0x3f), std::max(w >> i, 1), std::max(h >> i, 1));
			}
			t.tex_seen = seen;
			t.tex_apart = ok;
		}
		if (!t.tex_apart)
			return false;
	}

	const bool triangles = pclass == GS_TRIANGLE_CLASS && !prim.AA1;
	if (triangles && !vb.fmm_valid)
	{
		// A fan: the kick keeps no bounds of it. What is asked below, position and alpha, comes from its vertices.
		GSVertexKernels::FmmAccReset(m_vertex->fmm_acc, false, false);
		for (u32 i = 0; i < m_index->tail; i++)
		{
			const GSVertex& v = vb.buff[m_index->buff[i]];
			GSVertexKernels::FmmAccumVertex(m_vertex->fmm_acc, GSVector4i(v.m[0]), GSVector4i(v.m[1]), false, false, true);
		}
	}
	const bool rejects = ctx.TEST.ATE && ctx.TEST.ATST != ATST_ALWAYS;
	d.rect = temp_draw_rect;
	d.ofx = static_cast<int>(ctx.XYOFFSET.OFX);
	d.ofy = static_cast<int>(ctx.XYOFFSET.OFY);
	d.zmin = triangles ? vb.fmm_acc.pmin.U32[2] : 0;
	d.zmax = triangles ? vb.fmm_acc.pmax.U32[2] : 0xffffffffu;
	d.flat = d.zmin == d.zmax;
	const u32 zbits = GSLocalMemory::m_psm[ctx.ZBUF.PSM].trbpp;
	d.solid = triangles && ctx.TEST.ZTE && ctx.TEST.ZTST >= ZTST_GEQUAL && !ctx.ZBUF.ZMSK && ctx.FRAME.FBMSK == 0 && !ctx.TEST.DATE &&
		(!prim.ABE || ctx.ALPHA.IsOpaque()) && (!rejects || ctx.TEST.AFAIL == AFAIL_KEEP) && (zbits >= 32 || d.zmax < (1u << zbits));
	d.joins = triangles && vb.tail <= GSDrawTree::MAX_JOINED_VERTICES / 2;
	// The renderer may take such a draw in steps, each over all of its triangles: one that touches the record stays out of it.
	d.apart = ctx.TEST.DATE || !env.COLCLAMP.CLAMP || (prim.ABE && env.PABE.PABE) || (rejects && ctx.TEST.AFAIL != AFAIL_KEEP) ||
		(ctx.FRAME.FBMSK != 0 && ctx.FRAME.FBMSK != 0xff000000u);
	if (!d.joins)
		return true;

	// The renderer picks its blending by the alpha it finds in the vertices: only draws it would treat alike join.
	const u32 amin = vb.fmm_acc.cmin.U8[11], amax = vb.fmm_acc.cmax.U8[11];
	d.aclass = !prim.ABE ? 0 : amin == amax ? 0x100 | amin : amax <= 128 ? 1 : 2;

	// So it does with the mip level, one for the whole draw by its nearest and farthest vertex (GSVertexTrace::Update).
	d.levels = mips && !ctx.TEX1.LCM && !prim.FST;
	if (d.levels)
	{
		if (!vb.fmm_valid)
		{
			d.joins = false;
			return true;
		}
		const GSVector4 lod = GSVector4::cast(vb.fmm_acc.tmax).uph(GSVector4::cast(vb.fmm_acc.tmin)).log2(3).neg() *
			static_cast<float>(1 << ctx.TEX1.L) + static_cast<float>(ctx.TEX1.K) / 16;
		d.lod_min = std::min(lod.x, lod.y);
		d.lod_max = std::max(lod.x, lod.y);
	}

	d.key = {};
	d.key[0] = prim.U32[0] & ~0x207u; // without the primitive type (all triangles here) and the context number
	d.key[1] = ctx.XYOFFSET.U64;
	d.key[2] = ctx.SCISSOR.U64;
	d.key[3] = ctx.TEST.U32[0];
	d.key[4] = ctx.FRAME.U64;
	d.key[5] = ctx.ZBUF.U64;
	d.key[6] = prim.ABE ? ctx.ALPHA.U64 : 0;
	d.key[7] = ctx.FBA.FBA | (env.DTHE.DTHE << 1) | (env.COLCLAMP.CLAMP << 2) | (env.PABE.PABE << 3);
	d.key[8] = env.DTHE.DTHE ? env.DIMX.U64 : 0;
	d.key[9] = prim.FGE ? env.FOGCOL.U32[0] : 0;
	if (prim.TME)
	{
		d.key[10] = ctx.TEX0.U64 & (tpsm.pal ? 0x1fffffffffffffffull : 0x1fffffffffull); // a palette's load bits aside
		d.key[11] = ctx.TEX1.U64;
		d.key[12] = ctx.CLAMP.U64;
		d.key[13] = env.TEXA.U64;
		d.key[14] = mips ? ctx.MIPTBP1.U64 : 0;
		d.key[15] = mips ? ctx.MIPTBP2.U64 : 0;
		if (tpsm.pal)
		{
			d.key[16] = t.palette.Read(ctx.TEX0);
			d.key[17] = ctx.TEX0.CSM ? env.TEXCLUT.U64 : 0;
		}
	}
	u64 h = 0;
	for (const u64 k : d.key)
		h = GSDrawTree::Mix(h, k);
	d.hash = h;
	return true;
}

bool GSState::JoinDrawTree(GSDrawTree& t, const GSDrawTree::Draw& d, const GSBackQueue::DrawPrivRegs& priv)
{
	if (!d.joins)
		return false;
	u32 at = t.count;
	while (at > 0 && !t.SameState(t.At(at - 1), d))
		at--;
	if (at == 0)
		return false;

	GSDrawTree::Held& h = t.At(at - 1);
	GSBackQueue::DrawRecord& rec = *h.rec;
	GSVertexBuff& to = *rec.vertex;
	GSIndexBuff& ti = *rec.index;
	const GSVertexBuff& vb = *m_vertex;
	const u32 count = m_index->tail;
	if (to.tail + vb.tail > std::min(GSDrawTree::MAX_JOINED_VERTICES, to.maxcount) || ti.tail + count > to.maxcount * 6 ||
		(d.levels && !GSDrawTree::SameLevels(h, d)) || rec.packed_uv_hack_flag != m_isPackedUV_HackFlag || std::memcmp(&rec.priv, &priv, sizeof(priv)) != 0)
		return false;

	const auto own_cells = [&]() {
		if (!t.own_valid)
			t.own_valid = GSDrawTree::MakeCells(t.own, vb.buff, m_index->buff, count, 3, d.ofx, d.ofy, d.rect);
		return t.own_valid;
	};
	for (u32 i = d.apart ? at - 1 : at; i < t.count; i++)
	{
		GSDrawTree::Held& x = t.At(i);
		// A pixel apart, for the rounding of an upscale.
		const int y0 = std::max(x.rect.y, d.rect.y) - 1, y1 = std::min(x.rect.w, d.rect.w) + 1;
		if (std::max(x.rect.x, d.rect.x) >= std::min(x.rect.z, d.rect.z) + 1 || y0 + 1 >= y1)
			continue;
		if (i >= at && x.solid && d.solid && (d.zmin > x.zmax || d.zmax < x.zmin))
			continue;
		if (!x.cells_valid)
		{
			const int per_prim = GSUtil::GetClassVertexCount(GSUtil::GetPrimClass(x.prim));
			x.cells_valid = GSDrawTree::MakeCells(x.cells, x.rec->vertex->buff, x.rec->index->buff, x.rec->index->tail, per_prim, x.ofx, x.ofy, x.rect);
		}
		if (!x.cells_valid || !own_cells() || t.own.Meets(x.cells, std::max(y0, 0), std::min(y1, GSDrawTree::Cells::SIDE * 8 - 1)))
		{
			t.stat_blocked++;
			return false;
		}
	}

	// In it goes: its vertices behind the record's own, its bounds into the record's.
	std::memcpy(&to.buff[to.tail], vb.buff, sizeof(GSVertex) * vb.tail);
	const u16 base = static_cast<u16>(to.tail);
	const u16* RESTRICT src = m_index->buff;
	u16* RESTRICT dst = ti.buff + ti.tail;
	for (u32 i = 0; i < count; i++)
		dst[i] = static_cast<u16>(src[i] + base);
	to.tail += vb.tail;
	to.next = to.tail; // what the renderer uploads: every index is below it
	to.head = to.tail;
	ti.tail += count;

	GSVertexKernels::FmmAcc& a = to.fmm_acc;
	const GSVertexKernels::FmmAcc& b = vb.fmm_acc;
	if (PRIM->TME && !PRIM->FST && !(a.tnan | b.tnan).eq(GSVector4i::zero()))
		to.fmm_valid = false; // the renderer walks the vertices itself
	to.fmm_valid &= vb.fmm_valid;
	a.pmin = a.pmin.min_u32(b.pmin);
	a.pmax = a.pmax.max_u32(b.pmax);
	a.cmin = a.cmin.min_u8(b.cmin);
	a.cmax = a.cmax.max_u8(b.cmax);
	if (PRIM->TME && PRIM->FST)
	{
		a.tmin = a.tmin.min_u16(b.tmin);
		a.tmax = a.tmax.max_u16(b.tmax);
	}
	else if (PRIM->TME)
	{
		a.tmin = GSVector4i::cast(GSVector4::cast(a.tmin).min(GSVector4::cast(b.tmin)));
		a.tmax = GSVector4i::cast(GSVector4::cast(a.tmax).max(GSVector4::cast(b.tmax)));
	}
	rec.draw_rect = rec.draw_rect.runion(temp_draw_rect);
	rec.native_draw_rect = rec.native_draw_rect.runion(temp_native_draw_rect);
	// "The next draw ends a channel shuffle" is a one-shot word to the back; nothing passed here is part of one.
	rec.channel_shuffle_finish |= m_channel_shuffle_finish;
	m_channel_shuffle_finish = false;

	if (h.cells_valid)
	{
		h.cells_valid = own_cells();
		if (h.cells_valid)
			h.cells.Add(t.own);
	}
	h.rect = h.rect.runion(d.rect);
	h.zmin = std::min(h.zmin, d.zmin);
	h.zmax = std::max(h.zmax, d.zmax);
	h.lod_min = std::min(h.lod_min, d.lod_min);
	h.lod_max = std::max(h.lod_max, d.lod_max);
	t.stat_joined++;
	t.tried_joined++;
	return true;
}

void GSState::HoldInDrawTree(GSDrawTree& t, const GSDrawTree::Draw& d, GSBackQueue::DrawRecord* rec)
{
	// Pushing may have found the ring full and ended the window; this record is then the first of a new one.
	if (t.count == t.limit)
	{
		const u32 n = (t.count > 1 ? t.At(1).place : t.released + m_chan->ring.Held() - 1) - t.released;
		t.released += n;
		ReleaseHeldRecords(n);
		const u8 first = t.order[0];
		for (u32 i = 1; i < t.count; i++)
			t.order[i - 1] = t.order[i];
		t.order[t.count - 1] = first;
		t.count--;
	}
	GSDrawTree::Held& h = t.window[t.order[t.count++]];
	static_cast<GSDrawTree::Draw&>(h) = d;
	h.rec = rec;
	h.prim = PRIM->PRIM;
	h.place = t.released + m_chan->ring.Held() - 1;
	h.cells_valid = t.own_valid;
	if (t.own_valid)
		h.cells = t.own;
}
