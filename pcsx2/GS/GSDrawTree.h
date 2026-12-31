// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/GSBackQueue.h"
#include "GS/GSLocalMemory.h"
#include "GS/GSUtil.h"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>

// The draw tree: draws of one state that a game sends apart (car, shadow, car, shadow...) go to the back thread as one.
//
// The front keeps its last few draw records in the ring unpublished (the window). A draw whose state a held record already
// has is added to that record's vertices, if its place in the order does not matter against every draw it passes:
//   - they touch no common 8x8 cell of the target, or
//   - both are solid, test and write depth, and their depth ranges do not meet (the nearer one wins in either order).
// The order inside a joined draw stays the game's. Nothing else is ever passed: an upload, a move, a vsync, a drain, a new
// target or depth buffer, a texture or a palette read from the target ends the window. A palette load stays in its place in
// the ring; what a draw reads of the palette is part of its state here.
class GSDrawTree
{
public:
	static constexpr u32 MAX_WINDOW = 16;
	static constexpr u32 MAX_JOINED_VERTICES = 16384;
	static constexpr u32 KEY_WORDS = 20;

	/// Which 8x8 cells of the first 1024x1024 pixels of a target a draw may touch.
	class Cells
	{
	public:
		static constexpr int SIDE = 128;

		void Clear() { std::memset(m_row, 0, sizeof(m_row)); }

		/// Rectangle in pixels, right and bottom included, inside the target.
		__fi void Add(int x0, int y0, int x1, int y1)
		{
			const int c0 = x0 >> 3, c1 = x1 >> 3;
			const u64 lo = Bits(c0, c1), hi = Bits(c0 - 64, c1 - 64);
			for (int y = y0 >> 3; y <= (y1 >> 3); y++)
			{
				m_row[y][0] |= lo;
				m_row[y][1] |= hi;
			}
		}

		void Add(const Cells& o)
		{
			for (int y = 0; y < SIDE; y++)
			{
				m_row[y][0] |= o.m_row[y][0];
				m_row[y][1] |= o.m_row[y][1];
			}
		}

		/// `y0`, `y1`: the pixel rows both may touch.
		bool Meets(const Cells& o, int y0, int y1) const
		{
			u64 m = 0;
			for (int y = y0 >> 3; y <= (y1 >> 3); y++)
				m |= (m_row[y][0] & o.m_row[y][0]) | (m_row[y][1] & o.m_row[y][1]);
			return m != 0;
		}

	private:
		/// Bits a..b of a 64-bit word, for any a <= b, also outside of it.
		static __fi u64 Bits(int a, int b)
		{
			if (b < 0 || a > 63)
				return 0;
			a = std::max(a, 0);
			b = std::min(b, 63);
			return (~0ull >> (63 - (b - a))) << a;
		}

		u64 m_row[SIDE][2];
	};

	/// What of a draw decides whether it may join, and what it may pass.
	struct Draw
	{
		std::array<u64, KEY_WORDS> key;
		u64 hash;
		GSVector4i rect; // draw rect in pixels, right and bottom not included
		u32 zmin, zmax;
		int ofx, ofy; // XYOFFSET, 12.4
		u32 aclass; // what of the vertex alpha the renderer chooses its blending by
		bool joins; // may be added to a record of its own state, and be added to
		bool apart; // joins only a record it touches no cell of
		bool solid; // hides by depth alone
		bool flat; // one depth
		bool levels; // its mip level follows from its vertices, between:
		float lod_min = 0.0f, lod_max = 0.0f;
	};

	struct Held : Draw
	{
		GSBackQueue::DrawRecord* rec;
		u32 prim; // PRIM.PRIM
		u32 place; // records sent before it since the window began
		bool cells_valid;
		Cells cells;
	};

	/// The palette's 16-entry groups: which load filled each, and in which stretch between memory writes.
	struct Palette
	{
		std::array<u64, 64> group{};
		u64 epoch = 1;

		static bool Is8Bit(const GIFRegTEX0& t) { return t.PSM == PSMT8 || t.PSM == PSMT8H; }
		static u32 First(const GIFRegTEX0& t) { return ((t.CPSM & 2) == 0) ? (t.CSA & 15) : t.CSA; }

		template <typename F>
		static void Each(const GIFRegTEX0& t, F&& f)
		{
			const bool wide = (t.CPSM & 2) == 0; // 32-bit entries: the low halves at n, the high halves at n + 16
			const u32 n = Is8Bit(t) ? 16 : 1;
			for (u32 i = 0; i < n; i++)
			{
				f(First(t) + i);
				if (wide)
					f(First(t) + i + 16);
			}
		}

		void Loaded(const GIFRegTEX0& t, u32 texclut)
		{
			u64 id = Mix(0x9E3779B97F4A7C15ull, t.U64 & 0x1FFFFFE000000000ull); // CBP CPSM CSM CSA
			id = Mix(id, (epoch << 1) | Is8Bit(t));
			if (t.CSM)
				id = Mix(id, texclut);
			Each(t, [&](u32 i) { group[i & 63] = id; });
		}

		u64 Read(const GIFRegTEX0& t) const
		{
			u64 id = 1;
			Each(t, [&](u32 i) { id = Mix(id, group[i & 63]); });
			return id;
		}
	};

	static __fi u64 Mix(u64 h, u64 v)
	{
		h = (h ^ v) * 0xD6E8FEB86659FD93ull;
		return h ^ (h >> 32);
	}

	/// Its triangles' cells. False: something lies outside what Cells holds.
	static bool MakeCells(Cells& c, const GSVertex* v, const u16* index, u32 count, u32 per_prim, int ofx, int ofy, const GSVector4i& rect)
	{
		if (rect.x < 0 || rect.y < 0 || rect.z > Cells::SIDE * 8 || rect.w > Cells::SIDE * 8)
			return false;
		c.Clear();
		for (u32 i = 0; i + per_prim <= count; i += per_prim)
		{
			int x0 = INT_MAX, y0 = INT_MAX, x1 = INT_MIN, y1 = INT_MIN;
			for (u32 j = 0; j < per_prim; j++)
			{
				const GSVertex& p = v[index[i + j]];
				const int x = static_cast<int>(p.XYZ.X) - ofx, y = static_cast<int>(p.XYZ.Y) - ofy;
				x0 = std::min(x0, x);
				x1 = std::max(x1, x);
				y0 = std::min(y0, y);
				y1 = std::max(y1, y);
			}
			// A pixel more on every side: lines and points, and whatever an upscale rounds.
			x0 = std::max((x0 >> 4) - 1, rect.x);
			y0 = std::max((y0 >> 4) - 1, rect.y);
			x1 = std::min(((x1 + 15) >> 4) + 1, rect.z - 1);
			y1 = std::min(((y1 + 15) >> 4) + 1, rect.w - 1);
			if (x0 <= x1 && y0 <= y1)
				c.Add(x0, y0, x1, y1);
		}
		return true;
	}

	bool SameState(const Draw& a, const Draw& b) const
	{
		return a.joins && b.joins && a.hash == b.hash && a.aclass == b.aclass && a.flat == b.flat && (!a.flat || a.zmin == b.zmin) &&
			a.key == b.key;
	}

	/// Everything the renderer makes of a draw's nearest and farthest mip level is the same for both and for the two as one.
	static bool SameLevels(const Draw& a, const Draw& b)
	{
		struct Levels
		{
			int v[7];
			Levels(float x, float y)
				: v{static_cast<int>(std::floor(x)), static_cast<int>(std::round(x + 0.0625f)), static_cast<int>(std::round(x + 0.0625f + 0.01f)),
					  static_cast<int>(std::ceil(y)), std::ceil(x) < y, y <= 0.0f, x > 0.0f}
			{
			}
			bool operator==(const Levels& o) const { return std::memcmp(v, o.v, sizeof(v)) == 0; }
		};
		// By the bits: the build's fast math leaves out a comparison that only infinities and NaNs can fail.
		const auto small = [](float v) { return (std::bit_cast<u32>(v) & 0x7fffffffu) < std::bit_cast<u32>(1000.0f); };
		const auto sane = [&](const Draw& d) { return small(d.lod_min) && small(d.lod_max); };
		if (!sane(a) || !sane(b))
			return false;
		const Levels la(a.lod_min, a.lod_max), lb(b.lod_min, b.lod_max);
		return la == lb && la == Levels(std::min(a.lod_min, b.lod_min), std::max(a.lod_max, b.lod_max));
	}

	Held& At(u32 i) { return window[order[i]]; }

	/// Ends the window; the records in the ring are the caller's to publish.
	void Close()
	{
		stat_closed += count != 0;
		count = 0;
		palette.epoch++;
		tex_seen = 0;
	}

	/// A palette load is about to be sent. True: it may be held with the window (nothing held draws into its memory).
	/// `written`: something wrote over the palette's memory since the last load.
	bool PaletteLoad(const GIFRegTEX0& t, u32 texclut, bool written)
	{
		if (written)
			palette.epoch++;
		return count != 0 && !t.CSM && !Meet(t.CBP, t.CBP + 3, fb_start, fb_end) && (!zbuf_used || !Meet(t.CBP, t.CBP + 3, zb_start, zb_end));
	}
	void PaletteLoaded(const GIFRegTEX0& t, u32 texclut) { palette.Loaded(t, texclut); }

	/// Block ranges, last block included; ranges may run past the end of the 4 MB and come back at 0.
	static __fi bool Meet(u32 a0, u32 a1, u32 b0, u32 b1)
	{
		return (a0 <= b1 && b0 <= a1) || (a0 + GS_MAX_BLOCKS <= b1) || (b0 + GS_MAX_BLOCKS <= a1);
	}

	/// Once a frame. Looking for a place costs about a tenth of what a joined draw saves, so where fewer than one draw in
	/// eight joins the tree rests, and tries again after sixteen times the frames it looked at.
	void Frame()
	{
		if (rest != 0)
		{
			rest--;
			return;
		}
		tried_frames++;
		if (tried_draws < TRIAL_DRAWS && tried_frames < TRIAL_FRAMES)
			return;
		if (tried_joined * 8 < tried_draws)
			rest = tried_frames * 16;
		tried_draws = tried_joined = tried_frames = 0;
	}
	bool Resting() const { return rest != 0; }

	Palette palette;
	std::array<Held, MAX_WINDOW> window;
	std::array<u8, MAX_WINDOW> order = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}; // window's entries, oldest first
	u32 count = 0;
	u32 limit = 8;
	u32 released = 0; // records published since the window began: Held::place counts from there
	Cells own; // the draw being flushed
	bool own_valid = false;

	// The window's target and depth buffer, and the memory they may take.
	u32 frame = 0, zbuf = 0;
	bool zbuf_used = false;
	u32 fb_start = 0, fb_end = 0, zb_start = 0, zb_end = 0;

	// The last frame + depth + scissor whose memory was worked out.
	u64 mem_key[2] = {};
	u32 mem[4] = {};

	// The last texture looked at in this window.
	u64 tex_seen = 0;
	bool tex_apart = false;

	static constexpr u32 TRIAL_DRAWS = 2048;
	static constexpr u32 TRIAL_FRAMES = 8;
	u32 tried_draws = 0, tried_joined = 0, tried_frames = 0;
	u32 rest = 0; // frames left to rest

	u64 stat_draws = 0, stat_joined = 0, stat_blocked = 0, stat_closed = 0;
};
