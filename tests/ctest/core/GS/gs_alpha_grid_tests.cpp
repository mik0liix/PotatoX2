// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Pins the alpha range of a part of a texture (GS/Renderers/HW/GSAlphaGrid.h): it may be wider than the texels a draw
// reads, never narrower. An answer that misses one texel is a hole drawn solid.

#include "GS/Renderers/HW/GSAlphaGrid.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

namespace
{
	int WrapTexel(int t, int size, int wrap, int rmin, int rmax)
	{
		switch (wrap)
		{
			case GSAlphaGrid::REPEAT:
				return t & (size - 1);
			case GSAlphaGrid::CLAMP:
				return std::clamp(t, 0, size - 1);
			default:
				return std::clamp(t, rmin, rmax);
		}
	}

	bool Holds(const GSAlphaGrid::Spans& s, int t)
	{
		for (int i = 0; i < s.count; i++)
		{
			if (t >= s.span[i].first && t <= s.span[i].second)
				return true;
		}
		return false;
	}
} // namespace

TEST(GSAlphaGrid, EveryTexelAFilteredReadCanTakeIsInTheSpans)
{
	std::mt19937 rng(1);
	for (int n = 0; n < 20000; n++)
	{
		const int log2_size = rng() % 10;
		const int size = 1 << log2_size;
		const int wrap = rng() % 3;
		int rmin = rng() % size, rmax = rng() % size;
		if (rmin > rmax)
			std::swap(rmin, rmax);
		const float lo = std::uniform_real_distribution<float>(-2.0f * size - 3, 2.0f * size + 3)(rng);
		const float hi = lo + std::uniform_real_distribution<float>(0, 1.5f * size)(rng);
		const GSAlphaGrid::Spans s = GSAlphaGrid::TouchedTexels(lo, hi, log2_size, wrap, rmin, rmax);
		ASSERT_GT(s.count, 0);
		for (int i = 0; i <= 64; i++)
		{
			const float c = lo + (hi - lo) * (i / 64.0f);
			const int base = static_cast<int>(std::floor(c - 0.5f));
			for (const int t : {base, base + 1, static_cast<int>(std::floor(c))})
				ASSERT_TRUE(Holds(s, WrapTexel(t, size, wrap, rmin, rmax))) << "size " << size << " wrap " << wrap << " c " << c;
		}
	}
}

TEST(GSAlphaGrid, UnknownCoordinatesGiveNoSpans)
{
	const float nan = std::nanf("");
	EXPECT_EQ(GSAlphaGrid::TouchedTexels(nan, 4, 6, GSAlphaGrid::REPEAT, 0, 0).count, 0);
	EXPECT_EQ(GSAlphaGrid::TouchedTexels(4, nan, 6, GSAlphaGrid::REPEAT, 0, 0).count, 0);
	EXPECT_EQ(GSAlphaGrid::TouchedTexels(-INFINITY, 4, 6, GSAlphaGrid::CLAMP, 0, 0).count, 0);
	EXPECT_EQ(GSAlphaGrid::TouchedTexels(4, INFINITY, 6, GSAlphaGrid::CLAMP, 0, 0).count, 0);
	EXPECT_EQ(GSAlphaGrid::TouchedTexels(1, 4, 6, GSAlphaGrid::REGION_REPEAT, 0, 0).count, 0);
	EXPECT_EQ(GSAlphaGrid::TouchedTexels(1, 4, 6, GSAlphaGrid::REGION_CLAMP, 9, 3).count, 0);
}

TEST(GSAlphaGrid, TheRangeCoversTheTexelsAndStaysInTheTexture)
{
	std::mt19937 rng(2);
	for (int n = 0; n < 2000; n++)
	{
		const int w = 1 + rng() % 70, h = 1 + rng() % 70, left = rng() % 9, top = rng() % 9;
		const u32 pitch = (w + rng() % 5) * 4;
		std::vector<u8> tex(static_cast<size_t>(pitch) * h);
		const u8 common = static_cast<u8>(rng());
		int wmn = 255, wmx = 0;
		for (int y = 0; y < h; y++)
		{
			for (int x = 0; x < w; x++)
			{
				const u8 a = (rng() % 50) ? common : static_cast<u8>(rng());
				tex[y * pitch + x * 4 + 3] = a;
				wmn = std::min<int>(wmn, a);
				wmx = std::max<int>(wmx, a);
			}
		}
		GSAlphaGrid g;
		g.Build(tex.data(), pitch, left, top, w, h);

		int x0 = rng() % w, x1 = rng() % w, y0 = rng() % h, y1 = rng() % h;
		if (x0 > x1)
			std::swap(x0, x1);
		if (y0 > y1)
			std::swap(y0, y1);
		GSAlphaGrid::Spans u, v;
		u.count = v.count = 1;
		u.span[0] = {x0 + left, x1 + left};
		v.span[0] = {y0 + top, y1 + top};
		std::pair<u8, u8> r;
		ASSERT_TRUE(g.Range(u, v, &r));
		EXPECT_GE(r.first, wmn);
		EXPECT_LE(r.second, wmx);
		for (int y = y0; y <= y1; y++)
		{
			for (int x = x0; x <= x1; x++)
			{
				ASSERT_LE(r.first, tex[y * pitch + x * 4 + 3]);
				ASSERT_GE(r.second, tex[y * pitch + x * 4 + 3]);
			}
		}

		u.span[0].second = left + w; // one texel past the texture
		EXPECT_FALSE(g.Range(u, v, &r));
		u.span[0] = {left - 1, left};
		EXPECT_FALSE(g.Range(u, v, &r));
	}
}

TEST(GSAlphaGrid, ASolidPartOfATextureWithHolesIsSolid)
{
	std::vector<u8> tex(64 * 64 * 4, 0x80);
	for (int y = 0; y < 64; y++)
		tex[(y * 64 + 40) * 4 + 3] = 0;
	GSAlphaGrid g;
	g.Build(tex.data(), 64 * 4, 0, 0, 64, 64);
	std::pair<u8, u8> r;
	const auto range = [&](float lo, float hi) {
		return g.Range(GSAlphaGrid::TouchedTexels(lo, hi, 6, GSAlphaGrid::REPEAT, 0, 0),
			GSAlphaGrid::TouchedTexels(0, 64, 6, GSAlphaGrid::REPEAT, 0, 0), &r);
	};
	ASSERT_TRUE(range(2, 30));
	EXPECT_EQ(r, (std::pair<u8, u8>(0x80, 0x80)));
	ASSERT_TRUE(range(2, 45));
	EXPECT_EQ(r, (std::pair<u8, u8>(0, 0x80)));
	ASSERT_TRUE(range(60, 70)); // wraps to 0..8
	EXPECT_EQ(r, (std::pair<u8, u8>(0x80, 0x80)));
}
