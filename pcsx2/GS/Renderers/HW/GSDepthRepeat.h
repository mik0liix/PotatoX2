// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Common/GSVertex.h"

#include <cstring>
#include <vector>

/// The triangles of one draw, kept so that a later draw can be asked whether all of its triangles are among them.
///
/// A surface with several layers is drawn once a layer: the same triangles again with another texture. Once the first
/// layer has written its depth, the buffer is nowhere below these triangles, so under GEQUAL a later layer passes only
/// where the depth is its own, and its depth write changes nothing.
///
/// Triangles are the same when their positions are, bit for bit and in the same vertex order: the order is what the
/// interpolation starts from, and with another one the last bit of a pixel's depth may differ. Texture coordinates and
/// colours do not count. The later draw may repeat triangles, leave some out or bring them in another order.
class GSDepthRepeat
{
public:
	static constexpr u32 MAX_INDICES = 3 * 2048; ///< A larger draw is not kept: the copy is paid by every kept draw.
	static constexpr u32 PATIENCE = 64; ///< Draws kept in a row without a use before the class keeps fewer.
	static constexpr u32 SAMPLE = 32; ///< Then it keeps one draw in this many, until one is used.

	/// Whether the next draw that could be kept should be. Most games never draw a surface twice.
	bool ShouldKeep()
	{
		if (m_unused < PATIENCE)
			return true;
		return (++m_passed % SAMPLE) == 0;
	}

	void Keep(const GSVertex* vertices, u32 vertex_count, const u16* indices, u32 index_count)
	{
		m_xyz.resize(vertex_count);
		for (u32 i = 0; i < vertex_count; i++)
			m_xyz[i] = vertices[i].XYZ.U64;
		m_index.resize(index_count);
		if (index_count)
			std::memcpy(m_index.data(), indices, index_count * sizeof(u16));
		m_table_built = false;
		if (m_unused < PATIENCE)
			m_unused++;
	}

	/// Whether every triangle of the draw is one of those kept. Leaves at the first that is not.
	bool Covers(const GSVertex* vertices, const u16* indices, u32 index_count)
	{
		const u32 kept = static_cast<u32>(m_index.size()) / 3;
		if (kept == 0 || index_count == 0 || index_count % 3 != 0)
			return false;

		// A layer usually brings the triangles in the order they were kept in, once or several times over.
		u32 next = 0;
		bool found_one = false;
		for (u32 i = 0; i < index_count; i += 3)
		{
			const Triangle t = {vertices[indices[i]].XYZ.U64, vertices[indices[i + 1]].XYZ.U64, vertices[indices[i + 2]].XYZ.U64};
			if (t.HasNoArea())
				continue;
			if (next == kept)
				next = 0;
			if (!Is(next, t))
			{
				// The first triangle is looked for without the table, so that an unrelated draw does not pay for one.
				const u32 at = found_one ? Find(t) : Scan(t);
				if (at == NONE)
					return false;
				next = at;
			}
			next++;
			found_one = true;
		}
		if (found_one)
			m_unused = 0;
		return found_one;
	}

private:
	static constexpr u32 NONE = ~0u;

	struct Triangle
	{
		u64 a, b, c;

		/// Two corners at one place: it lights no pixel. X and Y are the low half of XYZ.
		bool HasNoArea() const
		{
			const u32 pa = static_cast<u32>(a), pb = static_cast<u32>(b), pc = static_cast<u32>(c);
			return pa == pb || pb == pc || pa == pc;
		}

		u32 Hash() const
		{
			u64 h = a * 0x9E3779B97F4A7C15ull;
			h = (h ^ (h >> 32) ^ b) * 0xC2B2AE3D27D4EB4Full;
			h = (h ^ (h >> 32) ^ c) * 0x9E3779B97F4A7C15ull;
			return static_cast<u32>(h >> 32);
		}
	};

	Triangle Kept(u32 n) const { return {m_xyz[m_index[n * 3]], m_xyz[m_index[n * 3 + 1]], m_xyz[m_index[n * 3 + 2]]}; }

	bool Is(u32 n, const Triangle& t) const
	{
		return m_xyz[m_index[n * 3]] == t.a && m_xyz[m_index[n * 3 + 1]] == t.b && m_xyz[m_index[n * 3 + 2]] == t.c;
	}

	u32 Scan(const Triangle& t) const
	{
		const u32 kept = static_cast<u32>(m_index.size()) / 3;
		for (u32 n = 0; n < kept; n++)
		{
			if (Is(n, t))
				return n;
		}
		return NONE;
	}

	u32 Find(const Triangle& t)
	{
		if (!m_table_built)
			BuildTable();
		const u32 mask = static_cast<u32>(m_table.size()) - 1;
		for (u32 slot = t.Hash() & mask; m_table[slot] != 0; slot = (slot + 1) & mask)
		{
			if (Is(m_table[slot] - 1u, t))
				return m_table[slot] - 1u;
		}
		return NONE;
	}

	/// Open addressing, at most half full: a search always meets an empty slot.
	void BuildTable()
	{
		const u32 kept = static_cast<u32>(m_index.size()) / 3;
		u32 size = 16;
		while (size < kept * 2)
			size *= 2;
		m_table.assign(size, 0);
		for (u32 n = 0; n < kept; n++)
		{
			u32 slot = Kept(n).Hash() & (size - 1);
			while (m_table[slot] != 0)
				slot = (slot + 1) & (size - 1);
			m_table[slot] = static_cast<u16>(n + 1);
		}
		m_table_built = true;
	}

	static_assert(MAX_INDICES / 3 < 0xFFFF);

	std::vector<u64> m_xyz;
	std::vector<u16> m_index;
	std::vector<u16> m_table; ///< Number of a kept triangle plus one, 0 for an empty slot.
	bool m_table_built = false;
	u32 m_unused = 0;
	u32 m_passed = 0;
};
