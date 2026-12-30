// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Twin targets (GS/Renderers/Common/GSTwinTargets.h) through GSDevice::RenderHW, on the deviceless None backend with a
// DoRenderHW that rasterizes: a pair of targets over one depth buffer must hold the same pixels whether the draws were
// held or drawn as they came. The rasterizer lights a pixel when its centre is inside, tests and writes depth, and
// stores a flat colour (plus the target's own, for a blended draw).

#include <gtest/gtest.h>

#include "GS/Renderers/Common/GSTwinTargets.h"
#include "GS/Renderers/Null/GSDeviceNone.h"

#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <vector>

namespace
{
	constexpr int SIZE = 64;

	class Raster final : public GSDeviceNone
	{
	public:
		std::map<const GSTexture*, std::vector<u32>> memory;
		std::vector<const GSTexture*> passes; ///< the colour target of every draw, repeats left out
		u32 draws = 0;

		Raster() { m_max_texture_size = 8192; }

		std::vector<u32>& Of(const GSTexture* t)
		{
			std::vector<u32>& m = memory[t];
			m.resize(SIZE * SIZE);
			return m;
		}

		void DoRenderHW(GSHWDrawConfig& c) override
		{
			draws++;
			if (passes.empty() || passes.back() != c.rt)
				passes.push_back(c.rt);
			std::vector<u32>& colour = Of(c.rt);
			std::vector<u32>& depth = Of(c.ds);
			for (u32 i = 0; i + 2 < c.nindices; i += 3)
			{
				const GSVertex* v[3] = {&c.verts[c.indices[i]], &c.verts[c.indices[i + 1]], &c.verts[c.indices[i + 2]]};
				const auto edge = [&](int a, int b, int x, int y) {
					return (static_cast<int>(v[b]->XYZ.X) - v[a]->XYZ.X) * (y - static_cast<int>(v[a]->XYZ.Y)) -
						   (static_cast<int>(v[b]->XYZ.Y) - v[a]->XYZ.Y) * (x - static_cast<int>(v[a]->XYZ.X));
				};
				const u32 z = v[0]->XYZ.Z, rgba = v[2]->RGBAQ.U32[0];
				for (int y = std::max(0, c.scissor.y); y < std::min(SIZE, c.scissor.w); y++)
				{
					for (int x = std::max(0, c.scissor.x); x < std::min(SIZE, c.scissor.z); x++)
					{
						const int px = x * 16 + 8, py = y * 16 + 8;
						const int e0 = edge(0, 1, px, py), e1 = edge(1, 2, px, py), e2 = edge(2, 0, px, py);
						if (!((e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0)))
							continue;
						u32& d = depth[y * SIZE + x];
						if (c.depth.ztst == ZTST_GEQUAL ? z < d : c.depth.ztst == ZTST_GREATER ? z <= d : false)
							continue;
						if (c.depth.zwe)
							d = z;
						u32& p = colour[y * SIZE + x];
						p = c.blend.enable ? p + rgba : rgba;
					}
				}
			}
		}
	};

	std::unique_ptr<GSTexture> Target(bool depth = false)
	{
		auto t = std::make_unique<GSTextureNone>(depth ? GSTexture::DepthStencil : GSTexture::RenderTarget, SIZE, SIZE, 1,
			depth ? GSTexture::Format::DepthStencil : GSTexture::Format::Color);
		t->SetState(GSTexture::State::Dirty);
		return t;
	}

	struct Draw
	{
		int rt = 0; ///< 0 or 1
		std::vector<GSVertex> verts;
		std::vector<u16> indices;
		GSVector4i scissor{0, 0, SIZE, SIZE};
		u32 ztst = ZTST_GEQUAL;
		bool zwe = true, blend = false;
		bool iip = false; ///< shaded or flat: the vertex and pixel shaders' output only
	};

	/// Runs the draws; what the two targets and the depth hold in the end.
	struct Result
	{
		std::vector<u32> t1, t2, z;
		size_t passes;
		u32 draws;
	};

	class TwinTargets : public testing::Test
	{
	protected:
		void SetUp() override { m_saved = std::move(g_gs_device); }
		void TearDown() override { g_gs_device = std::move(m_saved); }

		Result Run(const std::vector<Draw>& draws, bool at_once, const std::function<void(Raster&, size_t, GSTexture**)>& between = {})
		{
			g_gs_device = std::make_unique<Raster>();
			Raster& dev = static_cast<Raster&>(*g_gs_device);
			auto t1 = Target(), t2 = Target(), z = Target(true);
			GSTexture* const t[3] = {t1.get(), t2.get(), z.get()};
			for (size_t i = 0; i < draws.size(); i++)
			{
				const Draw& d = draws[i];
				auto c = std::make_unique<GSHWDrawConfig>();
				std::memset(static_cast<void*>(c.get()), 0, sizeof(*c));
				c->rt = t[d.rt];
				c->ds = t[2];
				c->topology = GSHWDrawConfig::Topology::Triangle;
				c->indices_per_prim = 3;
				c->verts = d.verts.data();
				c->nverts = static_cast<u32>(d.verts.size());
				c->indices = d.indices.data();
				c->nindices = static_cast<u32>(d.indices.size());
				c->scissor = d.scissor;
				c->drawarea = d.scissor;
				c->colormask.wrgba = 0xF;
				c->depth.ztst = d.ztst;
				c->depth.zwe = d.zwe;
				c->blend.enable = d.blend;
				c->vs.iip = c->ps.iip = d.iip;
				c->cb_vs.vertex_scale = GSVector2(2.0f / (SIZE * 16), 2.0f / (SIZE * 16));
				c->cb_vs.vertex_offset = GSVector2(1.0f, 1.0f);
				if (at_once)
					dev.DoRenderHW(*c);
				else
					dev.RenderHW(*c);
				if (between)
					between(dev, i, const_cast<GSTexture**>(t));
			}
			dev.FlushDeferredDraws();
			Result r{dev.Of(t[0]), dev.Of(t[1]), dev.Of(t[2]), dev.passes.size(), dev.draws};
			dev.Destroy();
			return r;
		}

		/// Both ways; the same pixels. Returns the held way.
		Result Same(const std::vector<Draw>& draws)
		{
			const Result a = Run(draws, true), b = Run(draws, false);
			EXPECT_EQ(a.t1, b.t1);
			EXPECT_EQ(a.t2, b.t2);
			EXPECT_EQ(a.z, b.z);
			return b;
		}

	private:
		std::unique_ptr<GSDevice> m_saved;
	};

	/// A piece of 1..3 triangles, each flat in depth, somewhere over the target and past its edges.
	Draw Piece(std::mt19937& rng, u32 colour)
	{
		Draw d;
		const u32 tris = 1 + rng() % 3;
		for (u32 t = 0; t < tris; t++)
		{
			const u32 z = rng() % 6;
			for (u32 i = 0; i < 3; i++)
			{
				GSVertex v = {};
				v.XYZ.X = static_cast<u16>(rng() % (80 * 16));
				v.XYZ.Y = static_cast<u16>(rng() % (80 * 16));
				v.XYZ.Z = z;
				v.RGBAQ.U32[0] = colour + t;
				d.verts.push_back(v);
				d.indices.push_back(static_cast<u16>(t * 3 + i));
			}
		}
		return d;
	}

	/// The same piece into the second target.
	Draw Second(Draw d, u32 colour)
	{
		d.rt = 1;
		d.ztst = ZTST_GEQUAL;
		d.zwe = false;
		for (size_t i = 0; i < d.verts.size(); i++)
			d.verts[i].RGBAQ.U32[0] = colour + static_cast<u32>(i / 3);
		return d;
	}

	std::vector<Draw> Pairs(std::mt19937& rng, u32 n)
	{
		std::vector<Draw> draws;
		for (u32 i = 0; i < n; i++)
		{
			draws.push_back(Piece(rng, 0x1000 + i * 16));
			draws.push_back(Second(draws.back(), 0x9000 + i * 16));
		}
		return draws;
	}
} // namespace

TEST_F(TwinTargets, PairsBecomeTwoPassesWithTheSamePixels)
{
	std::mt19937 rng(1);
	const Result r = Same(Pairs(rng, 100));
	// The first pair goes by and is learned; the other 99 are one pass per target.
	EXPECT_EQ(r.passes, 4u);
	EXPECT_EQ(r.draws, 4u);
}

TEST_F(TwinTargets, RandomStreamsKeepEveryPixel)
{
	for (u32 seed = 0; seed < 400; seed++)
	{
		SCOPED_TRACE(seed);
		std::mt19937 rng(seed);
		std::vector<Draw> draws;
		for (u32 i = 0; i < 40; i++)
		{
			Draw a = Piece(rng, 0x1000 + i * 16);
			const u32 kind = rng() % 16;
			a.ztst = rng() % 4 ? ZTST_GEQUAL : ZTST_GREATER;
			if (rng() % 3 == 0)
				a.scissor = GSVector4i(rng() % 32, rng() % 32, 32 + rng() % 33, 32 + rng() % 33);
			a.blend = kind == 0;
			Draw b = Second(a, 0x9000 + i * 16);
			b.blend = kind == 1;
			b.zwe = rng() % 4 == 0;
			a.iip = rng() % 4 == 0;
			b.iip = rng() % 4 == 0;
			if (kind == 2)
				b.verts[0].XYZ.X ^= 16; // another surface
			if (kind == 3)
				b.scissor.z--;
			if (kind == 4)
				a.ztst = ZTST_ALWAYS; // depth may fall
			if (kind != 5)
				draws.push_back(a);
			if (kind != 6)
				draws.push_back(b);
			if (kind == 7)
				draws.push_back(b);
		}
		Same(draws);
	}
}

TEST_F(TwinTargets, AFlatPieceWithAShadedTwinStaysInTheRun)
{
	std::mt19937 rng(2);
	std::vector<Draw> draws = Pairs(rng, 60);
	for (size_t i = 0; i < draws.size(); i++)
		draws[i].iip = (rng() & 3) == 0;
	EXPECT_EQ(Same(draws).passes, 4u);
}

TEST_F(TwinTargets, AFirstWithoutItsSecondIsDrawnAfterTheSeconds)
{
	std::mt19937 rng(3);
	std::vector<Draw> draws = Pairs(rng, 10);
	draws.push_back(Piece(rng, 0x5000));
	Draw over = draws.back();
	for (GSVertex& v : over.verts)
		v.XYZ.Z = 9;
	draws.back() = over;
	const Result r = Same(draws);
	EXPECT_EQ(r.passes, 5u);
}

TEST_F(TwinTargets, ScissorsThatCutAreNotJoined)
{
	std::mt19937 rng(4);
	std::vector<Draw> draws = Pairs(rng, 20);
	for (size_t i = 0; i < draws.size(); i++)
		draws[i].scissor = (i / 2) & 1 ? GSVector4i(0, 0, 20, SIZE) : GSVector4i(30, 10, SIZE, 50);
	const Result r = Same(draws);
	EXPECT_EQ(r.passes, 4u);
	EXPECT_GT(r.draws, 4u);
}

TEST_F(TwinTargets, LookingAtATargetDrawsWhatIsHeld)
{
	std::mt19937 rng(5);
	const std::vector<Draw> draws = Pairs(rng, 12);
	const auto look = [&](std::vector<u32>& out) {
		return [&out](Raster& dev, size_t i, GSTexture** t) {
			if (i != 13)
				return;
			dev.FlushDeferredDrawsFor(t[1]);
			out = dev.Of(t[1]);
		};
	};
	std::vector<u32> at_once, held;
	Run(draws, true, look(at_once));
	Run(draws, false, look(held));
	EXPECT_EQ(at_once, held);
}

TEST_F(TwinTargets, AStreamWithoutPairsIsLeftAlone)
{
	std::mt19937 rng(6);
	std::vector<Draw> draws;
	for (u32 i = 0; i < 30; i++)
		draws.push_back(Piece(rng, i * 16));
	EXPECT_EQ(Same(draws).draws, 30u);
}

TEST_F(TwinTargets, ATargetPairThatStoppedIsForgotten)
{
	std::mt19937 rng(7);
	std::vector<Draw> draws = Pairs(rng, 3);
	for (u32 i = 0; i < 40; i++)
		draws.push_back(Piece(rng, 0x5000 + i * 16));
	const u64 before = g_twin_draws[2].load();
	Same(draws);
	EXPECT_EQ(g_twin_draws[2].load() - before, GSTwinTargets::MAX_MISSES);
}
