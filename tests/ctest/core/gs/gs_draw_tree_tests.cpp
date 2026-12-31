// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// The draw tree's rules (GSDrawTree.h): the cells against a plain bitmap, memory ranges against a walk over the blocks, what a
// draw reads of the palette, and the ring's held records.

#include "GS/GSBackQueue.h"
#include "GS/GSDrawTree.h"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace
{
	struct Bitmap
	{
		std::vector<u8> cell = std::vector<u8>(128 * 128);
		void Add(int x0, int y0, int x1, int y1)
		{
			for (int y = y0; y <= y1; y++)
				for (int x = x0; x <= x1; x++)
					cell[(y >> 3) * 128 + (x >> 3)] = 1;
		}
		bool Meets(const Bitmap& o) const
		{
			for (size_t i = 0; i < cell.size(); i++)
				if (cell[i] && o.cell[i])
					return true;
			return false;
		}
	};
} // namespace

TEST(GsDrawTree, CellsAnswerAsABitmapDoes)
{
	std::mt19937 rng(7);
	const auto a = std::make_unique<GSDrawTree::Cells>(), b = std::make_unique<GSDrawTree::Cells>();
	int met = 0;
	for (int round = 0; round < 3000; round++)
	{
		Bitmap ma, mb;
		a->Clear();
		b->Clear();
		const int size = 1 << (rng() % 8);
		for (int i = 0; i < 6; i++)
		{
			const int x0 = rng() % 1024, y0 = rng() % 1024;
			const int x1 = std::min<int>(x0 + rng() % size, 1023), y1 = std::min<int>(y0 + rng() % size, 1023);
			((i & 1) ? a : b)->Add(x0, y0, x1, y1);
			((i & 1) ? ma : mb).Add(x0, y0, x1, y1);
		}
		ASSERT_EQ(a->Meets(*b, 0, 1023), ma.Meets(mb)) << round;
		met += ma.Meets(mb);
	}
	EXPECT_GT(met, 50);
	EXPECT_LT(met, 2950);
}

TEST(GsDrawTree, CellsHoldEveryPixelOfEveryTriangle)
{
	std::mt19937 rng(11);
	const auto c = std::make_unique<GSDrawTree::Cells>(), dot = std::make_unique<GSDrawTree::Cells>();
	const int ofx = 1700 << 4, ofy = 1800 << 4;
	const GSVector4i rect(0, 0, 640, 448);
	for (int round = 0; round < 300; round++)
	{
		GSVertex v[3] = {};
		const u16 index[3] = {0, 1, 2};
		for (GSVertex& p : v)
		{
			p.XYZ.X = static_cast<u16>(ofx + static_cast<int>(rng() % (700 * 16)) - 30 * 16);
			p.XYZ.Y = static_cast<u16>(ofy + static_cast<int>(rng() % (500 * 16)) - 30 * 16);
		}
		ASSERT_TRUE(GSDrawTree::MakeCells(*c, v, index, 3, 3, ofx, ofy, rect));
		const auto edge = [&](int i, int x, int y) {
			const GSVertex &p = v[i], &q = v[(i + 1) % 3];
			const s64 px = static_cast<int>(p.XYZ.X) - ofx, py = static_cast<int>(p.XYZ.Y) - ofy;
			const s64 qx = static_cast<int>(q.XYZ.X) - ofx, qy = static_cast<int>(q.XYZ.Y) - ofy;
			return (qx - px) * (y * 16 - py) - (qy - py) * (x * 16 - px);
		};
		for (int y = 0; y < 448; y += 3)
		{
			for (int x = 0; x < 640; x += 3)
			{
				const s64 a = edge(0, x, y), b = edge(1, x, y), d = edge(2, x, y);
				if ((a >= 0 && b >= 0 && d >= 0) || (a <= 0 && b <= 0 && d <= 0))
				{
					dot->Clear();
					dot->Add(x, y, x, y);
					ASSERT_TRUE(c->Meets(*dot, 0, 1023)) << round << " " << x << " " << y;
				}
			}
		}
	}
	EXPECT_FALSE(GSDrawTree::MakeCells(*c, nullptr, nullptr, 0, 3, 0, 0, GSVector4i(0, 0, 1025, 10)));
}

TEST(GsDrawTree, MemoryRangesMeetAlsoPastTheEnd)
{
	std::mt19937 rng(3);
	for (int round = 0; round < 4000; round++)
	{
		const u32 a0 = rng() % GS_MAX_BLOCKS, a1 = a0 + rng() % 4096, b0 = rng() % GS_MAX_BLOCKS, b1 = b0 + rng() % 4096;
		bool meet = false;
		for (u32 a = a0; a <= a1 && !meet; a++)
		{
			const u32 at = a % GS_MAX_BLOCKS;
			meet = (at >= b0 && at <= b1) || (at + GS_MAX_BLOCKS >= b0 && at + GS_MAX_BLOCKS <= b1);
		}
		ASSERT_EQ(GSDrawTree::Meet(a0, a1, b0, b1), meet) << a0 << " " << a1 << " " << b0 << " " << b1;
	}
}

TEST(GsDrawTree, PaletteIsTheSameOnlyWhenTheLoadIs)
{
	GSDrawTree::Palette p;
	GIFRegTEX0 a = {}, b = {}, whole = {};
	a.PSM = b.PSM = PSMT4;
	a.CBP = 100;
	b.CBP = 104;
	b.CSA = 1;
	whole.PSM = PSMT8;
	whole.CBP = 200;
	p.Loaded(a, 0);
	const u64 first = p.Read(a);
	p.Loaded(b, 0); // another slot
	EXPECT_EQ(p.Read(a), first);
	GIFRegTEX0 other = a;
	other.CBP = 101; // the same slot from elsewhere
	p.Loaded(other, 0);
	EXPECT_NE(p.Read(a), first);
	p.Loaded(a, 0);
	EXPECT_EQ(p.Read(a), first);
	p.Loaded(whole, 0); // over everything
	EXPECT_NE(p.Read(a), first);
	const u64 all = p.Read(whole);
	p.Loaded(b, 0); // one sixteenth of it
	EXPECT_NE(p.Read(whole), all);
	p.Loaded(whole, 0);
	EXPECT_EQ(p.Read(whole), all);
	p.epoch++; // memory was written: the same address is another palette
	p.Loaded(whole, 0);
	EXPECT_NE(p.Read(whole), all);
}

TEST(GsDrawTree, MipLevelsAreTheSameForBothAndForTheTwoAsOne)
{
	const auto draw = [](float lo, float hi) {
		GSDrawTree::Draw d = {};
		d.levels = true;
		d.lod_min = lo;
		d.lod_max = hi;
		return d;
	};
	EXPECT_TRUE(GSDrawTree::SameLevels(draw(1.1f, 1.3f), draw(1.2f, 1.4f)));
	EXPECT_FALSE(GSDrawTree::SameLevels(draw(1.1f, 1.3f), draw(1.1f, 2.3f))); // reaches a farther level
	EXPECT_FALSE(GSDrawTree::SameLevels(draw(1.1f, 1.3f), draw(1.6f, 1.7f))); // rounds to another
	EXPECT_FALSE(GSDrawTree::SameLevels(draw(-0.5f, -0.1f), draw(0.1f, 0.2f))); // the other filter
	const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
	EXPECT_FALSE(GSDrawTree::SameLevels(draw(-inf, 1.0f), draw(-inf, 1.0f)));
	EXPECT_FALSE(GSDrawTree::SameLevels(draw(nan, nan), draw(nan, nan)));
}

TEST(GsDrawTree, RestsWhereLittleJoinsAndTriesAgain)
{
	const auto t = std::make_unique<GSDrawTree>();
	const auto frame = [&](u32 draws, u32 joined) {
		if (!t->Resting())
		{
			t->tried_draws += draws;
			t->tried_joined += joined;
		}
		t->Frame();
	};
	for (int i = 0; i < 100; i++)
	{
		frame(3000, 400);
		ASSERT_FALSE(t->Resting());
	}
	frame(3000, 300);
	for (int i = 0; i < 16; i++)
	{
		ASSERT_TRUE(t->Resting()) << i;
		frame(3000, 0);
	}
	EXPECT_FALSE(t->Resting());
}

TEST(GsDrawTree, HeldRecordsReachTheConsumerOnlyWhenReleased)
{
	GSBackQueue::SpscRing<int, 8> ring;
	for (int i = 0; i < 8; i++)
	{
		int* slot = ring.BeginPush();
		ASSERT_NE(slot, nullptr);
		*slot = i;
		ring.CommitPushHeld();
	}
	EXPECT_EQ(ring.BeginPush(), nullptr);
	EXPECT_EQ(ring.Peek(), nullptr);
	ring.ReleaseHeld(3);
	EXPECT_EQ(ring.Held(), 5u);
	for (int i = 0; i < 3; i++)
	{
		ASSERT_NE(ring.Peek(), nullptr);
		EXPECT_EQ(*ring.Peek(), i);
		ring.Pop();
	}
	EXPECT_EQ(ring.Peek(), nullptr);
	ring.ReleaseHeld(5);
	EXPECT_EQ(*ring.Peek(), 3);
}
