// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Pins the triangle set behind the dropped depth write of a repeated surface (GS/Renderers/HW/GSDepthRepeat.h): "all of
// them are there" must never be said of a draw with one triangle that is not.

#include "GS/Renderers/HW/GSDepthRepeat.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <random>
#include <set>
#include <vector>

namespace
{
	struct Mesh
	{
		std::vector<GSVertex> v;
		std::vector<u16> i;
	};

	GSVertex At(u16 x, u16 y, u32 z, u32 other = 0)
	{
		GSVertex v = {};
		v.XYZ.X = x;
		v.XYZ.Y = y;
		v.XYZ.Z = z;
		v.UV = other;
		v.RGBAQ.U32[0] = other * 7;
		return v;
	}

	/// A strip of n triangles, each with an area.
	Mesh Strip(u32 n, u32 z = 100, u32 other = 0)
	{
		Mesh m;
		for (u32 k = 0; k < n + 2; k++)
			m.v.push_back(At(static_cast<u16>(k * 16), static_cast<u16>((k & 1) * 64), z + k, other));
		for (u32 k = 0; k < n; k++)
			for (u32 c = 0; c < 3; c++)
				m.i.push_back(static_cast<u16>(k + c));
		return m;
	}

	void Keep(GSDepthRepeat& r, const Mesh& m)
	{
		r.Keep(m.v.data(), static_cast<u32>(m.v.size()), m.i.data(), static_cast<u32>(m.i.size()));
	}

	bool Covers(GSDepthRepeat& r, const Mesh& m)
	{
		return r.Covers(m.v.data(), m.i.data(), static_cast<u32>(m.i.size()));
	}
} // namespace

TEST(GSDepthRepeat, NothingKeptCoversNothing)
{
	GSDepthRepeat r;
	EXPECT_FALSE(Covers(r, Strip(4)));
}

TEST(GSDepthRepeat, SameTrianglesWithAnotherTexture)
{
	GSDepthRepeat r;
	Keep(r, Strip(24, 100, 1));
	EXPECT_TRUE(Covers(r, Strip(24, 100, 2)));
}

TEST(GSDepthRepeat, SeveralLayersInOneDraw)
{
	GSDepthRepeat r;
	const Mesh one = Strip(24);
	Keep(r, one);
	Mesh three = one;
	for (int k = 0; k < 2; k++)
		three.i.insert(three.i.end(), one.i.begin(), one.i.end());
	EXPECT_TRUE(Covers(r, three));
	// One foreign triangle at the very end.
	three.v.push_back(At(5, 5, 5));
	three.i.insert(three.i.end(), {0, 1, static_cast<u16>(three.v.size() - 1)});
	EXPECT_FALSE(Covers(r, three));
}

TEST(GSDepthRepeat, PartOfTheTriangles)
{
	GSDepthRepeat r;
	const Mesh whole = Strip(50);
	Keep(r, whole);
	Mesh part = whole;
	part.i.erase(part.i.begin(), part.i.begin() + 30);
	part.i.erase(part.i.begin() + 15, part.i.begin() + 45);
	EXPECT_TRUE(Covers(r, part));
	Keep(r, part);
	EXPECT_FALSE(Covers(r, whole));
}

TEST(GSDepthRepeat, DepthAndPlaceCount)
{
	GSDepthRepeat r;
	Keep(r, Strip(8, 100));
	EXPECT_FALSE(Covers(r, Strip(8, 101)));
	Mesh moved = Strip(8, 100);
	moved.v[9].XYZ.X++;
	EXPECT_FALSE(Covers(r, moved));
	Mesh nearer = Strip(8, 100);
	nearer.v[9].XYZ.Z++;
	EXPECT_FALSE(Covers(r, nearer));
}

TEST(GSDepthRepeat, VertexOrderCounts)
{
	GSDepthRepeat r;
	const Mesh m = Strip(1);
	Keep(r, m);
	Mesh turned = m;
	turned.i = {1, 2, 0};
	EXPECT_FALSE(Covers(r, turned));
	turned.i = {2, 1, 0};
	EXPECT_FALSE(Covers(r, turned));
}

TEST(GSDepthRepeat, TrianglesWithoutAreaAreNotAskedFor)
{
	GSDepthRepeat r;
	const Mesh m = Strip(4);
	Keep(r, m);
	Mesh more = m;
	more.v.push_back(At(900, 900, 7));
	const u16 last = static_cast<u16>(more.v.size() - 1);
	more.i.insert(more.i.begin(), {last, last, 0});
	EXPECT_TRUE(Covers(r, more));
	more.i = {last, last, 0};
	EXPECT_FALSE(Covers(r, more)); // nothing was compared: no answer
}

TEST(GSDepthRepeat, TheNextKeptDrawReplacesTheTable)
{
	GSDepthRepeat r;
	const Mesh a = Strip(40, 100), b = Strip(40, 5000);
	Mesh a_turned = a, b_turned = b;
	std::rotate(a_turned.i.begin(), a_turned.i.begin() + 60, a_turned.i.end());
	std::swap_ranges(a_turned.i.begin(), a_turned.i.begin() + 3, a_turned.i.begin() + 30);
	b_turned.i = a_turned.i;
	Keep(r, a);
	EXPECT_TRUE(Covers(r, a_turned)); // builds the table
	Keep(r, b);
	EXPECT_FALSE(Covers(r, a_turned));
	EXPECT_TRUE(Covers(r, b_turned));
}

TEST(GSDepthRepeat, TheLargestDrawKept)
{
	GSDepthRepeat r;
	const Mesh m = Strip(GSDepthRepeat::MAX_INDICES / 3);
	Keep(r, m);
	Mesh back = m;
	for (size_t k = 0; k + 3 <= m.i.size(); k += 3)
		std::copy_n(m.i.end() - 3 - k, 3, back.i.begin() + k);
	EXPECT_TRUE(Covers(r, back));
}

TEST(GSDepthRepeat, AgreesWithASet)
{
	using Key = std::array<u64, 3>;
	std::mt19937 rng(7);
	u32 yes = 0, no = 0;
	for (int round = 0; round < 20000; round++)
	{
		// Few places, so that triangles meet by chance too.
		const auto make = [&](u32 triangles) {
			Mesh m;
			for (u32 k = 0; k < 6; k++)
				m.v.push_back(At(rng() % 3, rng() % 3, rng() % 2));
			for (u32 k = 0; k < triangles * 3; k++)
				m.i.push_back(static_cast<u16>(rng() % m.v.size()));
			return m;
		};
		const auto key = [](const Mesh& m, size_t k) {
			return Key{m.v[m.i[k]].XYZ.U64, m.v[m.i[k + 1]].XYZ.U64, m.v[m.i[k + 2]].XYZ.U64};
		};
		const Mesh a = make(1 + rng() % 40);
		Mesh b = a;
		if (rng() % 4 == 0)
			b = make(1 + rng() % 3);
		else
		{
			b.i.clear();
			for (u32 k = 0, n = 1 + rng() % 60; k < n; k++)
			{
				const size_t from = (rng() % (a.i.size() / 3)) * 3;
				b.i.insert(b.i.end(), a.i.begin() + from, a.i.begin() + from + 3);
			}
			if (rng() % 2)
				b.i[rng() % b.i.size()] = static_cast<u16>(rng() % b.v.size());
		}

		std::set<Key> kept;
		for (size_t k = 0; k < a.i.size(); k += 3)
			kept.insert(key(a, k));
		bool all = true, any = false;
		for (size_t k = 0; k < b.i.size(); k += 3)
		{
			const Key t = key(b, k);
			const u32 p0 = static_cast<u32>(t[0]), p1 = static_cast<u32>(t[1]), p2 = static_cast<u32>(t[2]);
			if (p0 == p1 || p1 == p2 || p0 == p2)
				continue;
			any = true;
			all &= kept.count(t) != 0;
		}

		GSDepthRepeat r;
		Keep(r, a);
		ASSERT_EQ(Covers(r, b), all && any) << "round " << round;
		(all && any ? yes : no)++;
	}
	EXPECT_GT(yes, 2000u);
	EXPECT_GT(no, 2000u);
}

TEST(GSDepthRepeat, KeepsFewerWhenNothingRepeats)
{
	GSDepthRepeat r;
	const Mesh m = Strip(4);
	for (u32 k = 0; k < GSDepthRepeat::PATIENCE; k++)
	{
		EXPECT_TRUE(r.ShouldKeep());
		Keep(r, m);
	}
	u32 kept = 0;
	for (u32 k = 0; k < GSDepthRepeat::SAMPLE * 10; k++)
	{
		if (r.ShouldKeep())
		{
			kept++;
			Keep(r, m);
		}
	}
	EXPECT_EQ(kept, 10u);
	EXPECT_TRUE(Covers(r, m));
	EXPECT_TRUE(r.ShouldKeep());
}
