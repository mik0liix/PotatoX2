// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

#include <algorithm>
#include <utility>
#include <vector>

/// The alpha range of a part of a texture: the lowest and highest alpha of every 8x8 cell of its texels.
///
/// The range of the whole texture leaves an alpha test open whenever one texel anywhere in it would answer the other
/// way. A draw that samples an atlas or a strip of the texture is asked about the texels it can reach instead, and a
/// test that all of them pass (or fail) needs neither a discard nor a depth from the shader.
class GSAlphaGrid
{
public:
	static constexpr int CELL_SHIFT = 3;
	static constexpr int MAX_SIZE = 512; ///< Texels a side. Reading a larger texture again costs more than a draw saves.

	/// Texel intervals of one axis, both ends included: two where the coordinate wraps.
	struct Spans
	{
		int count = 0;
		std::pair<int, int> span[2];
	};

	enum Wrap
	{
		REPEAT, ///< CLAMP.WMS/WMT values.
		CLAMP,
		REGION_CLAMP,
		REGION_REPEAT,
	};

	/// The texels coordinates lo..hi (in texels) can read on an axis of 1 << log2_size. One texel is added at each end
	/// for the rounding of the coordinate between the vertices, and half a texel for the filter whether it is on or
	/// not. No interval: not known, take the whole texture.
	static Spans TouchedTexels(float lo, float hi, int log2_size, int wrap, int region_min, int region_max)
	{
		Spans s;
		constexpr float LIMIT = 1 << 20;
		if (!(lo >= -LIMIT && hi <= LIMIT && lo <= hi)) // false for a NaN
			return s;

		const int size = 1 << log2_size;
		const int a = FloorToInt(lo - 0.5f) - 1;
		const int b = FloorToInt(hi + 0.5f) + 1;
		switch (wrap)
		{
			case REPEAT:
			{
				if (b - a + 1 >= size)
				{
					s.span[s.count++] = {0, size - 1};
					break;
				}
				const int wa = a & (size - 1);
				const int wb = b & (size - 1);
				if (wa <= wb)
				{
					s.span[s.count++] = {wa, wb};
				}
				else
				{
					s.span[s.count++] = {wa, size - 1};
					s.span[s.count++] = {0, wb};
				}
				break;
			}
			case CLAMP:
				s.span[s.count++] = {std::clamp(a, 0, size - 1), std::clamp(b, 0, size - 1)};
				break;
			case REGION_CLAMP:
				if (region_min <= region_max)
					s.span[s.count++] = {std::clamp(a, region_min, region_max), std::clamp(b, region_min, region_max)};
				break;
			default: // the bits of a region repeat scatter the texels
				break;
		}
		return s;
	}

	/// Takes the alphas of width x height RGBA8 texels, the first of which is texel (left, top) of the texture.
	void Build(const u8* texels, u32 pitch, int left, int top, int width, int height)
	{
		m_left = left;
		m_top = top;
		m_width = width;
		m_height = height;
		m_stride = (width + (1 << CELL_SHIFT) - 1) >> CELL_SHIFT;
		const int rows = (height + (1 << CELL_SHIFT) - 1) >> CELL_SHIFT;
		m_cells.assign(static_cast<size_t>(m_stride) * rows, {255, 0});
		for (int y = 0; y < height; y++)
		{
			const u8* alpha = texels + static_cast<size_t>(y) * pitch + 3;
			std::pair<u8, u8>* cell = &m_cells[static_cast<size_t>(y >> CELL_SHIFT) * m_stride];
			for (int x = 0; x < width; cell++)
			{
				u8 mn = cell->first, mx = cell->second;
				for (const int end = std::min(x + (1 << CELL_SHIFT), width); x < end; x++, alpha += 4)
				{
					mn = std::min(mn, *alpha);
					mx = std::max(mx, *alpha);
				}
				*cell = {mn, mx};
			}
		}
	}

	bool IsBuilt() const { return !m_cells.empty(); }

	/// The lowest and highest alpha of the cells under the texels. False when some of them are outside the grid.
	bool Range(const Spans& u, const Spans& v, std::pair<u8, u8>* range) const
	{
		if (u.count == 0 || v.count == 0 || !IsBuilt())
			return false;

		int mn = 255, mx = 0;
		for (int j = 0; j < v.count; j++)
		{
			const int y0 = v.span[j].first - m_top, y1 = v.span[j].second - m_top;
			if (y0 < 0 || y1 >= m_height)
				return false;
			for (int i = 0; i < u.count; i++)
			{
				const int x0 = u.span[i].first - m_left, x1 = u.span[i].second - m_left;
				if (x0 < 0 || x1 >= m_width)
					return false;
				for (int y = y0 >> CELL_SHIFT; y <= (y1 >> CELL_SHIFT); y++)
				{
					const std::pair<u8, u8>* row = &m_cells[static_cast<size_t>(y) * m_stride];
					for (int x = x0 >> CELL_SHIFT; x <= (x1 >> CELL_SHIFT); x++)
					{
						mn = std::min<int>(mn, row[x].first);
						mx = std::max<int>(mx, row[x].second);
					}
				}
			}
		}
		*range = {static_cast<u8>(mn), static_cast<u8>(mx)};
		return true;
	}

private:
	static int FloorToInt(float f)
	{
		const int i = static_cast<int>(f);
		return i - (static_cast<float>(i) > f);
	}

	std::vector<std::pair<u8, u8>> m_cells;
	int m_left = 0;
	int m_top = 0;
	int m_width = 0;
	int m_height = 0;
	int m_stride = 0;
};
