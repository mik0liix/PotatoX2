// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// The kick kernel's conversion pass (GSVertexKickKernel::ConvertJobs) against the
// pass it replaced, kept here as the oracle, on the same inputs.
//
// The pass it replaced tested every vertex for its place in the job and built each
// vertex with GSVertexKernels::ParsePackedRecord_Neon and FmmAccumVertex.
// ConvertJobs splits a job into stretches and has its own parse and fold. So the
// comparison is of everything the pass writes -- the vertex buffer, byte for byte,
// and the seven vectors of the bounds -- for every layout, both primitive
// classes, every depth-clamp mode, every texture and shading mode and both
// settings of keep_gif_q, over records chosen to sit where the two forms could
// part: a Q of +0, -0, either infinity, quiet and signalling NaNs of both signs
// and the denormals; S and T that make the divide produce a NaN or an infinity;
// UV words with the bits above fourteen set; acc_slot and colour_slot at every
// position against a job's slots; and the first and last record of a chunk
// against unreadable pages.

#include <gtest/gtest.h>

#include "GS/GS.h"
#include "GS/GSVertexKickKernel.h"

#ifdef ARCH_ARM64

#include "gs_kick_bench.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace
{
	using GSVertexKernels::FmmAcc;
	using GSVertexKernels::PackedLayout;
	using GSVertexKickKernel::ConvertArgs;
	using GSVertexKickKernel::ConvertJob;
	using GSVertexKickKernel::Invariants;

	// The oracle: the conversion pass as it stood before ConvertJobs was split
	// into stretches (ARMSX2 gs-runs 4810bf1ae9), verbatim but for its name.
	template <GSVertexKernels::PackedLayout layout, bool triangle, bool clamp>
	__forceinline_odr void OldConvertJobs(const ConvertArgs& args)
	{
		const Invariants& inv = *args.inv;
		const GIFPackedLayout off = inv.off;
		const u32 stride = GSVertexKernels::LayoutStride<layout>(off);
		const GIFPackedReg* RESTRICT rin = args.rin;
		GSVertex* RESTRICT vbuff = args.vbuff;
		GSVector4i carry = GSVector4i::zero();
		if constexpr (GSVertexKernels::LayoutCarriesM0(layout))
			carry = inv.carry_m0;
		const u64 uvfog = inv.uvfog;
		[[maybe_unused]] const GSVector4i clamp_keep = clamp ? inv.clamp_keep : GSVector4i::zero();
		[[maybe_unused]] const GSVector4i clamp_shifted = clamp ? inv.clamp_shifted : GSVector4i::zero();
		const GSVertexKernels::PackedParseConsts kc = GSVertexKernels::MakePackedParseConsts(inv.keep_gif_q);
#ifdef ARCH_ARM64
		[[maybe_unused]] const u32 shade = inv.shade;
		[[maybe_unused]] const bool tme = (shade & 1u) != 0;
		[[maybe_unused]] const bool fst = (shade & 2u) != 0;
		[[maybe_unused]] const bool iip = (shade & 4u) != 0;
		GSVertexKernels::FmmAcc a;
		if constexpr (triangle)
			a = *args.acc;
#endif

		GSVector4i m0, m1;
		for (const ConvertJob* RESTRICT q = args.jobs; q != args.jobs_end; q++)
		{
			const GIFPackedReg* RESTRICT rv = rin + q->from * stride;
			GSVertex* RESTRICT out = vbuff + q->slot;
			u32 left = q->to - q->from;
#ifdef ARCH_ARM64
			[[maybe_unused]] u32 s = q->slot;
			[[maybe_unused]] const u32 acc_slot = q->acc_slot;
			[[maybe_unused]] const u32 colour_slot = q->colour_slot;
#endif
			do
			{
				GSVertexKernels::ParsePackedRecord_Fast<layout>(rv, off, uvfog, carry, kc, m0, m1);
				if constexpr (clamp)
					m1 = (m1 & clamp_keep) | (m1.srl32<8>() & clamp_shifted);

				out->m[0] = m0;
				out->m[1] = m1;

#ifdef ARCH_ARM64
				if constexpr (triangle)
				{
					if (s >= acc_slot)
						GSVertexKernels::FmmAccumVertex(a, m0, m1, tme, fst, iip || s >= colour_slot);
					s++;
				}
#endif
				rv += stride;
				out++;
			} while (--left != 0);
		}

#ifdef ARCH_ARM64
		if constexpr (triangle)
			*args.acc = a;
#endif
	}

	using PassFn = void (*)(const ConvertArgs&);

	template <PackedLayout layout, bool triangle, bool clamp>
	__noinline void NewPass(const ConvertArgs& args)
	{
		GSVertexKickKernel::ConvertJobs<layout, triangle, clamp>(args);
	}

	template <PackedLayout layout, bool triangle, bool clamp>
	__noinline void OldPass(const ConvertArgs& args)
	{
		OldConvertJobs<layout, triangle, clamp>(args);
	}

#define LAYOUT_ROW(pass, layout) \
	{ \
		{&pass<layout, false, false>, &pass<layout, false, true>}, \
		{&pass<layout, true, false>, &pass<layout, true, true>}, \
	}
#define PASS_TABLE(pass) \
	{ \
		LAYOUT_ROW(pass, PackedLayout::TripleXYZF2), LAYOUT_ROW(pass, PackedLayout::TripleXYZ2), \
		LAYOUT_ROW(pass, PackedLayout::NopTripleXYZF2), LAYOUT_ROW(pass, PackedLayout::PairSTQXYZ2), \
		LAYOUT_ROW(pass, PackedLayout::PairUVXYZ2), LAYOUT_ROW(pass, PackedLayout::PairRGBAQXYZ2), \
		LAYOUT_ROW(pass, PackedLayout::UvTripleXYZF2), LAYOUT_ROW(pass, PackedLayout::PairUVXYZF2), \
		LAYOUT_ROW(pass, PackedLayout::NopTripleXYZ2), LAYOUT_ROW(pass, PackedLayout::PairRGBAQXYZF2), \
	}

	constexpr u32 kLayouts = 10;

	// [layout][triangle][clamp]
	constexpr PassFn kNewPass[kLayouts][2][2] = PASS_TABLE(NewPass);
	constexpr PassFn kOldPass[kLayouts][2][2] = PASS_TABLE(OldPass);

	constexpr const char* kLayoutNames[kLayouts] = {"TripleXYZF2", "TripleXYZ2", "NopTripleXYZF2", "PairSTQXYZ2",
		"PairUVXYZ2", "PairRGBAQXYZ2", "UvTripleXYZF2", "PairUVXYZF2", "NopTripleXYZ2", "PairRGBAQXYZF2"};

	// std::mt19937 with a 32-bit result, which is what it produces.
	struct Rng
	{
		std::mt19937 gen;
		explicit Rng(u32 seed)
			: gen(seed)
		{
		}
		u32 operator()() { return static_cast<u32>(gen()); }
	};

	constexpr u32 kChunk = GSVertexKickKernel::kChunkVertices;
	constexpr u32 kSlots = 320;

	// Float bit patterns a Q, an S or a T can hold that the fix-ups, the divide
	// and the masked min and max each treat as a case of their own.
	constexpr u32 kSpecialFloats[] = {
		0x00000000u, 0x80000000u, // +0, -0
		0x7F800000u, 0xFF800000u, // +inf, -inf
		0x7FC00000u, 0xFFC00000u, // quiet NaN
		0x7F800001u, 0xFF800001u, // signalling NaN
		0x7FFFFFFFu, 0xFFFFFFFFu, // NaN, all mantissa bits
		0x00000001u, 0x007FFFFFu, // denormals
		0x00800000u, 0x7F7FFFFFu, // FLT_MIN, FLT_MAX
		0xFF7FFFFFu, 0x3F800000u, // -FLT_MAX, 1.0
	};

	// The chunk's records, with an unreadable page on each side: the first record
	// starts on the page after one, or the last ends on the page before the other.
	class RecordPages
	{
	public:
		RecordPages()
		{
			m_page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
			m_data = ((kChunk * 8 * sizeof(GIFPackedReg)) + m_page - 1) / m_page * m_page;
			m_map = static_cast<u8*>(mmap(nullptr, m_data + 2 * m_page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
			if (m_map == MAP_FAILED)
			{
				m_map = nullptr;
				return;
			}
			mprotect(m_map, m_page, PROT_NONE);
			mprotect(m_map + m_page + m_data, m_page, PROT_NONE);
		}
		~RecordPages()
		{
			if (m_map)
				munmap(m_map, m_data + 2 * m_page);
		}
		bool ok() const { return m_map != nullptr; }
		// `bytes` of records, against the page before them or the page after.
		GIFPackedReg* Place(size_t bytes, bool at_end) const
		{
			u8* const first = m_map + m_page;
			return reinterpret_cast<GIFPackedReg*>(at_end ? (first + m_data - bytes) : first);
		}

	private:
		size_t m_page = 0;
		size_t m_data = 0;
		u8* m_map = nullptr;
	};

	struct PassSetup
	{
		u32 layout;
		bool triangle;
		GSLimit24BitDepth clamp; // Disabled takes the pass's no-clamp arm
		u32 shade;               // bit 0 TME, bit 1 FST, bit 2 IIP
		bool keep_gif_q;
	};

	Invariants MakeInvariants(const PassSetup& su, Rng& rng)
	{
		Invariants inv = {};
		inv.shade = su.shade;
		inv.keep_gif_q = su.keep_gif_q;
		inv.clamp_enabled = (su.clamp != GSLimit24BitDepth::Disabled);
		GSVertexKickKernel::MakeDepthClampMasks(su.clamp, inv.clamp_keep, inv.clamp_shifted);
		inv.uvfog = (static_cast<u64>(rng()) << 32) | rng();
		for (u32 i = 0; i < 4; i++)
			inv.carry_m0.U32[i] = (rng() & 3) ? rng() : kSpecialFloats[rng() % std::size(kSpecialFloats)];

		// Where the layout's descriptors sit. The contiguous triples ignore this;
		// every other layout gets a stride of up to six with its descriptors at
		// distinct places in it, in any order.
		const PackedLayout l = static_cast<PackedLayout>(su.layout);
		if (GSVertexKernels::LayoutIsContiguousTriple(l))
		{
			inv.off = {3, 0, 1, 2};
		}
		else
		{
			const u32 used = GSVertexKernels::LayoutHasSeparateRgba(l) ? 3 : 2;
			const u32 stride = used + rng() % (7 - used);
			u32 place[6] = {0, 1, 2, 3, 4, 5};
			for (u32 i = 0; i < used; i++)
				std::swap(place[i], place[i + rng() % (stride - i)]);
			inv.off = {stride, place[0], (used == 3) ? place[2] : 0u, place[1]};
		}
		return inv;
	}

	u32 PlausibleFloat(Rng& rng)
	{
		const u32 r = rng();
		if ((r & 7) == 0)
			return kSpecialFloats[(r >> 3) % std::size(kSpecialFloats)];
		if ((r & 7) == 1)
			return rng();
		const float f = (static_cast<float>(static_cast<int>(rng() >> 8) - (1 << 23)) / static_cast<float>(1 << 12));
		u32 bits;
		std::memcpy(&bits, &f, sizeof(bits));
		return bits;
	}

	// Random bytes everywhere, then floats worth dividing in the first three
	// words of every descriptor: whichever of them the layout reads as {S, T, Q}
	// then holds numbers, zeros, infinities and NaNs rather than noise.
	void FillRecords(GIFPackedReg* r, u32 regs, Rng& rng)
	{
		for (u32 i = 0; i < regs; i++)
		{
			for (u32 w = 0; w < 4; w++)
				r[i].U32[w] = rng();
			if (rng() & 1)
			{
				for (u32 w = 0; w < 3; w++)
					r[i].U32[w] = PlausibleFloat(rng);
			}
		}
	}

	struct Result
	{
		std::vector<GSVertex> vbuff;
		FmmAcc acc;
	};

	Result RunPass(PassFn fn, const GIFPackedReg* rin, const std::vector<ConvertJob>& jobs, const Invariants& inv,
		const FmmAcc& acc0, u32 seed)
	{
		Result res;
		res.vbuff.resize(kSlots);
		std::mt19937 fill(seed);
		for (GSVertex& v : res.vbuff)
		{
			u32 words[8];
			for (u32& w : words)
				w = static_cast<u32>(fill());
			std::memcpy(&v, words, sizeof(words));
		}
		res.acc = acc0;
		const ConvertArgs args = {rin, res.vbuff.data(), jobs.data(), jobs.data() + jobs.size(), &res.acc, &inv};
		fn(args);
		return res;
	}

	FmmAcc MakeAcc(const PassSetup& su, Rng& rng)
	{
		FmmAcc a;
		GSVertexKernels::FmmAccReset(a, (su.shade & 1u) != 0, (su.shade & 2u) != 0);
		// Sometimes as a draw's earlier vertices would have left it.
		if (rng() & 1)
		{
			GSVector4i m0, m1;
			for (u32 i = 0; i < 4; i++)
			{
				m0.U32[i] = PlausibleFloat(rng);
				m1.U32[i] = rng();
			}
			GSVertexKernels::FmmAccumVertex(a, m0, m1, (su.shade & 1u) != 0, (su.shade & 2u) != 0, true);
		}
		return a;
	}

	::testing::AssertionResult SameResult(const Result& a, const Result& b)
	{
		for (u32 i = 0; i < kSlots; i++)
		{
			if (std::memcmp(&a.vbuff[i], &b.vbuff[i], sizeof(GSVertex)) != 0)
			{
				const u32* x = reinterpret_cast<const u32*>(&a.vbuff[i]);
				const u32* y = reinterpret_cast<const u32*>(&b.vbuff[i]);
				char buf[256];
				std::snprintf(buf, sizeof(buf),
					"slot %u: old %08x %08x %08x %08x | %08x %08x %08x %08x, new %08x %08x %08x %08x | %08x %08x %08x %08x", i,
					x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
				return ::testing::AssertionFailure() << buf;
			}
		}
		static const char* const names[7] = {"pmin", "pmax", "tmin", "tmax", "tnan", "cmin", "cmax"};
		const GSVector4i* const x = &a.acc.pmin;
		const GSVector4i* const y = &b.acc.pmin;
		static_assert(sizeof(FmmAcc) == 7 * sizeof(GSVector4i));
		for (u32 i = 0; i < 7; i++)
		{
			if (std::memcmp(&x[i], &y[i], sizeof(GSVector4i)) != 0)
			{
				char buf[160];
				std::snprintf(buf, sizeof(buf), "%s: old %08x %08x %08x %08x, new %08x %08x %08x %08x", names[i], x[i].U32[0],
					x[i].U32[1], x[i].U32[2], x[i].U32[3], y[i].U32[0], y[i].U32[1], y[i].U32[2], y[i].U32[3]);
				return ::testing::AssertionFailure() << buf;
			}
		}
		return ::testing::AssertionSuccess();
	}

	std::string Describe(const PassSetup& su)
	{
		char buf[160];
		std::snprintf(buf, sizeof(buf), "%s, %s, clamp %d, shade %u, keep_gif_q %d", kLayoutNames[su.layout],
			su.triangle ? "triangle" : "sprite", static_cast<int>(su.clamp), su.shade, su.keep_gif_q ? 1 : 0);
		return buf;
	}

	constexpr GSLimit24BitDepth kClampModes[3] = {GSLimit24BitDepth::Disabled, GSLimit24BitDepth::PrioritizeLower,
		GSLimit24BitDepth::PrioritizeUpper};

	template <typename F>
	void ForEverySetup(F&& f)
	{
		for (u32 layout = 0; layout < kLayouts; layout++)
		{
			for (u32 triangle = 0; triangle < 2; triangle++)
			{
				for (const GSLimit24BitDepth clamp : kClampModes)
				{
					for (u32 shade = 0; shade < 8; shade++)
					{
						for (u32 keep = 0; keep < 2; keep++)
							f(PassSetup{layout, triangle != 0, clamp, shade, keep != 0});
					}
				}
			}
		}
	}

	// Both passes on one input; true if the results are the same.
	::testing::AssertionResult Compare(const PassSetup& su, const GIFPackedReg* rin, const std::vector<ConvertJob>& jobs,
		const Invariants& inv, const FmmAcc& acc0, u32 seed, Result* out = nullptr)
	{
		const bool clamp = inv.clamp_enabled;
		const Result o = RunPass(kOldPass[su.layout][su.triangle][clamp], rin, jobs, inv, acc0, seed);
		const Result n = RunPass(kNewPass[su.layout][su.triangle][clamp], rin, jobs, inv, acc0, seed);
		if (out)
			*out = n;
		return SameResult(o, n);
	}
} // namespace

// Job lists as the kernel's plan could never make them and as it does: any
// number of jobs, any stretch of the chunk, slots that overlap an earlier job's,
// acc_slot and colour_slot below, inside and above the job or absent.
TEST(GsKickConvert, MatchesOnRandomJobs)
{
	RecordPages pages;
	ASSERT_TRUE(pages.ok());
	Rng rng(0x5EED0001u);
	u64 bounds_moved = 0, nan_recorded = 0, cases = 0;

	ForEverySetup([&](const PassSetup& su) {
		for (u32 round = 0; round < 40; round++)
		{
			const Invariants inv = MakeInvariants(su, rng);
			const u32 stride = GSVertexKernels::LayoutIsContiguousTriple(static_cast<PackedLayout>(su.layout)) ? 3 : inv.off.stride;
			const u32 count = 1 + rng() % kChunk;
			GIFPackedReg* const rin = pages.Place(count * stride * sizeof(GIFPackedReg), (round & 1) != 0);
			FillRecords(rin, count * stride, rng);

			std::vector<ConvertJob> jobs;
			const u32 njobs = 1 + rng() % 6;
			for (u32 j = 0; j < njobs; j++)
			{
				const u32 from = rng() % count;
				const u32 to = from + 1 + rng() % (count - from);
				const u32 len = to - from;
				const u32 slot = rng() % (kSlots - len + 1);
				const auto mark = [&]() -> u32 {
					switch (rng() % 5)
					{
						case 0:
							return ~0u;
						case 1:
							return slot - std::min(slot, rng() % 4);
						case 2:
							return slot + len + rng() % 3;
						default:
							return slot + rng() % len;
					}
				};
				const u32 acc_slot = mark();
				const u32 colour_slot = mark();
				jobs.push_back({from, to, slot, acc_slot, colour_slot});
			}

			const FmmAcc acc0 = MakeAcc(su, rng);
			Result res;
			const u32 seed = rng();
			ASSERT_TRUE(Compare(su, rin, jobs, inv, acc0, seed, &res)) << Describe(su) << ", round " << round;
			cases++;
			if (std::memcmp(&res.acc, &acc0, sizeof(FmmAcc)) != 0)
				bounds_moved++;
			if ((res.acc.tnan.U64[0] | res.acc.tnan.U64[1]) != 0)
				nan_recorded++;
		}
	});

	// The comparison is not of two passes that both did nothing.
	EXPECT_EQ(cases, kLayouts * 2 * 3 * 8 * 2 * 40);
	EXPECT_GT(bounds_moved, cases / 4);
	EXPECT_GT(nan_recorded, cases / 50);
}

// One job over the whole chunk at every count the kernel can pass, with the
// chunk's first record on the page after an unreadable one and then with its
// last record ending against an unreadable one: a load that leaves the chunk
// on either side faults.
TEST(GsKickConvert, MatchesAtEveryCountAgainstUnreadablePages)
{
	RecordPages pages;
	ASSERT_TRUE(pages.ok());
	Rng rng(0x5EED0002u);

	for (u32 layout = 0; layout < kLayouts; layout++)
	{
		for (u32 triangle = 0; triangle < 2; triangle++)
		{
			for (u32 count = 1; count <= kChunk; count++)
			{
				for (u32 at_end = 0; at_end < 2; at_end++)
				{
					const PassSetup su = {layout, triangle != 0, kClampModes[count % 3], rng() & 7u, (rng() & 7u) == 0};
					const Invariants inv = MakeInvariants(su, rng);
					const u32 stride = GSVertexKernels::LayoutIsContiguousTriple(static_cast<PackedLayout>(layout)) ? 3 : inv.off.stride;
					GIFPackedReg* const rin = pages.Place(count * stride * sizeof(GIFPackedReg), at_end != 0);
					FillRecords(rin, count * stride, rng);

					// A convert-only stretch, then the bounds, as a drawn run leaves it.
					const u32 slot = rng() % (kSlots - count + 1);
					const u32 acc_slot = slot + rng() % (count + 1);
					const std::vector<ConvertJob> jobs = {{0, count, slot, acc_slot, acc_slot + rng() % 3}};
					ASSERT_TRUE(Compare(su, rin, jobs, inv, MakeAcc(su, rng), rng()))
						<< Describe(su) << ", count " << count << ", at_end " << at_end;
				}
			}
		}
	}
}

// acc_slot and colour_slot at every position from below a job's first slot to
// above its last, for every texture and shading mode: the three stretches at
// every length, including none.
TEST(GsKickConvert, MatchesAtEveryStretchBoundary)
{
	RecordPages pages;
	ASSERT_TRUE(pages.ok());
	Rng rng(0x5EED0003u);
	constexpr u32 n = 7;
	constexpr u32 slot = 40;

	for (u32 layout = 0; layout < kLayouts; layout++)
	{
		for (u32 shade = 0; shade < 8; shade++)
		{
			const PassSetup su = {layout, true, GSLimit24BitDepth::Disabled, shade, false};
			const Invariants inv = MakeInvariants(su, rng);
			const u32 stride = GSVertexKernels::LayoutIsContiguousTriple(static_cast<PackedLayout>(layout)) ? 3 : inv.off.stride;
			GIFPackedReg* const rin = pages.Place(n * stride * sizeof(GIFPackedReg), true);
			FillRecords(rin, n * stride, rng);
			const FmmAcc acc0 = MakeAcc(su, rng);

			for (u32 a = slot - 2; a <= slot + n + 2; a++)
			{
				for (u32 c = slot - 2; c <= slot + n + 2; c++)
				{
					const std::vector<ConvertJob> jobs = {{0, n, slot, a, c}};
					ASSERT_TRUE(Compare(su, rin, jobs, inv, acc0, 7)) << Describe(su) << ", acc_slot " << a << ", colour_slot " << c;
				}
				const std::vector<ConvertJob> none = {{0, n, slot, a, ~0u}};
				ASSERT_TRUE(Compare(su, rin, none, inv, acc0, 7)) << Describe(su) << ", acc_slot " << a << ", no colour_slot";
			}
			const std::vector<ConvertJob> neither = {{0, n, slot, ~0u, ~0u}};
			ASSERT_TRUE(Compare(su, rin, neither, inv, acc0, 7)) << Describe(su) << ", no acc_slot";
		}
	}
}

// The Q fix-ups by their definition, not only by the oracle: a Q of +0 becomes
// FLT_MIN on the four layouts that read Q from the record, a NaN Q becomes
// FLT_MAX on the NOP-padded ones alone, every other Q passes, and under
// keep_gif_q every Q passes.
TEST(GsKickConvert, QFixUpsAreTheDefinition)
{
	RecordPages pages;
	ASSERT_TRUE(pages.ok());
	Rng rng(0x5EED0004u);
	const u32 triples[4] = {static_cast<u32>(PackedLayout::TripleXYZF2), static_cast<u32>(PackedLayout::TripleXYZ2),
		static_cast<u32>(PackedLayout::NopTripleXYZF2), static_cast<u32>(PackedLayout::NopTripleXYZ2)};
	u32 zeros = 0, nans = 0;

	for (const u32 layout : triples)
	{
		for (u32 keep = 0; keep < 2; keep++)
		{
			for (u32 triangle = 0; triangle < 2; triangle++)
			{
				const PassSetup su = {layout, triangle != 0, GSLimit24BitDepth::Disabled, 5, keep != 0};
				const Invariants inv = MakeInvariants(su, rng);
				const bool padded = !GSVertexKernels::LayoutIsContiguousTriple(static_cast<PackedLayout>(layout));
				const u32 stride = padded ? inv.off.stride : 3;
				const u32 off_a = padded ? inv.off.off_a : 0;
				const u32 count = static_cast<u32>(std::size(kSpecialFloats));
				GIFPackedReg* const rin = pages.Place(count * stride * sizeof(GIFPackedReg), true);
				FillRecords(rin, count * stride, rng);
				for (u32 i = 0; i < count; i++)
				{
					// S, T and the colour's low bytes zero as well: only Q may be touched.
					rin[i * stride + off_a].U32[0] = (i & 1) ? 0u : kSpecialFloats[(i + 5) % count];
					rin[i * stride + off_a].U32[1] = (i & 2) ? 0u : kSpecialFloats[(i + 9) % count];
					rin[i * stride + off_a].U32[2] = kSpecialFloats[i];
				}

				const std::vector<ConvertJob> jobs = {{0, count, 3, 5, 5}};
				Result res;
				ASSERT_TRUE(Compare(su, rin, jobs, inv, MakeAcc(su, rng), 11, &res)) << Describe(su);
				for (u32 i = 0; i < count; i++)
				{
					const u32 q = kSpecialFloats[i];
					const bool is_nan = (q & 0x7FFFFFFFu) > 0x7F800000u;
					u32 want = q;
					if (!keep && q == 0)
					{
						want = 0x00800000u;
						zeros++;
					}
					if (!keep && is_nan && padded)
					{
						want = 0x7F7FFFFFu;
						nans++;
					}
					const GSVertex& v = res.vbuff[3 + i];
					u32 got[4];
					std::memcpy(got, &v.m[0], sizeof(got));
					EXPECT_EQ(got[3], want) << Describe(su) << ", Q " << std::hex << q;
					EXPECT_EQ(got[0], rin[i * stride + off_a].U32[0]) << Describe(su) << ", S with Q " << std::hex << q;
					EXPECT_EQ(got[1], rin[i * stride + off_a].U32[1]) << Describe(su) << ", T with Q " << std::hex << q;
				}
			}
		}
	}
	EXPECT_EQ(zeros, 4u * 2);
	EXPECT_EQ(nans, 6u * 2 * 2);
}

// A record's own UV keeps fourteen bits a half whatever else the descriptor
// holds, and the fields the tag does not write come from the carried state.
TEST(GsKickConvert, RecordUVIsMaskedAndTheRestIsCarried)
{
	RecordPages pages;
	ASSERT_TRUE(pages.ok());
	Rng rng(0x5EED0005u);

	for (u32 layout = 0; layout < kLayouts; layout++)
	{
		const PackedLayout l = static_cast<PackedLayout>(layout);
		const PassSetup su = {layout, false, GSLimit24BitDepth::Disabled, 3, false};
		Invariants inv = MakeInvariants(su, rng);
		inv.uvfog = 0xA5A5A5A5C3C3C3C3ull;
		const u32 stride = GSVertexKernels::LayoutIsContiguousTriple(l) ? 3 : inv.off.stride;
		const u32 off_a = GSVertexKernels::LayoutIsContiguousTriple(l) ? 0 : inv.off.off_a;
		constexpr u32 count = 4;
		GIFPackedReg* const rin = pages.Place(count * stride * sizeof(GIFPackedReg), true);
		FillRecords(rin, count * stride, rng);
		if (GSVertexKernels::LayoutHasUV(l))
		{
			for (u32 i = 0; i < count; i++)
			{
				rin[i * stride + off_a].U32[0] = 0xFFFF0000u | (0xC000u + 0x1234u * (i + 1));
				rin[i * stride + off_a].U32[1] = 0xFFFF0000u | (0x8000u + 0x0421u * (i + 1));
			}
		}

		const std::vector<ConvertJob> jobs = {{0, count, 0, ~0u, ~0u}};
		Result res;
		ASSERT_TRUE(Compare(su, rin, jobs, inv, MakeAcc(su, rng), 13, &res)) << Describe(su);
		for (u32 i = 0; i < count; i++)
		{
			const GSVertex& v = res.vbuff[i];
			if (GSVertexKernels::LayoutHasUV(l))
			{
				EXPECT_EQ(v.U, (0xC000u + 0x1234u * (i + 1)) & 0x3FFFu) << kLayoutNames[layout];
				EXPECT_EQ(v.V, (0x8000u + 0x0421u * (i + 1)) & 0x3FFFu) << kLayoutNames[layout];
			}
			else
			{
				EXPECT_EQ(v.UV, 0xC3C3C3C3u) << kLayoutNames[layout];
			}
			if (!GSVertexKernels::LayoutIsXYZF2(l))
			{
				EXPECT_EQ(v.FOG, 0xA5A5A5A5u) << kLayoutNames[layout];
			}
			if (l == PackedLayout::PairUVXYZ2 || l == PackedLayout::PairUVXYZF2)
			{
				EXPECT_EQ(std::memcmp(&v.m[0], &inv.carry_m0, 16), 0) << kLayoutNames[layout];
			}
		}
	}
}

// ---------------------------------------------------------------------------
// The paired fold (ConvertArgs::xy_known, KickOff::kOffPairFold).
//
// With X and Y known to the caller, the textured Gouraud loop folds Z, the fog
// word and the colour of two vertices at a time, leaves X and Y alone, and does
// not keep the bounds of the bytes of S and T, which nothing reads. First the
// loop by itself, against the same oracle as above; then the whole kernel,
// chunk after chunk, with the part on and off and against the bounds' own
// definition.
// ---------------------------------------------------------------------------
namespace
{
	using GSBackQueue::IndexBuff;
	using GSBackQueue::VertexBuff;

	constexpr u32 kTexturedGouraud = 5; // TME and IIP, no FST

	// The bytes of S and T in the colour bounds, which nothing reads.
	void DropUnreadLanes(FmmAcc& a)
	{
		a.cmin.U64[0] = 0;
		a.cmax.U64[0] = 0;
	}

	::testing::AssertionResult SameAcc(const char* what, FmmAcc a, FmmAcc b)
	{
		DropUnreadLanes(a);
		DropUnreadLanes(b);
		Result ra, rb;
		ra.vbuff.resize(kSlots);
		rb.vbuff.resize(kSlots);
		std::memset(static_cast<void*>(ra.vbuff.data()), 0, kSlots * sizeof(GSVertex));
		std::memset(static_cast<void*>(rb.vbuff.data()), 0, kSlots * sizeof(GSVertex));
		ra.acc = a;
		rb.acc = b;
		const ::testing::AssertionResult r = SameResult(ra, rb);
		return r ? r : (::testing::AssertionFailure() << what << ": " << r.message());
	}

	u32 FloatBits(float f)
	{
		u32 u;
		std::memcpy(&u, &f, sizeof(u));
		return u;
	}

	// A small number for S and T, a positive one for Q: what lets the fold finish
	// without its second, vertex by vertex, pass.
	u32 CleanCoord(Rng& rng) { return FloatBits(static_cast<float>(static_cast<int>(rng() % 4001) - 2000) / 16.0f); }
	u32 CleanQ(Rng& rng) { return FloatBits(static_cast<float>(1 + rng() % 256) / 32.0f); }

	Invariants CleanInvariants(const PassSetup& su, Rng& rng)
	{
		Invariants inv = MakeInvariants(su, rng);
		// Lane 2 is a colour or the latched Q, by the layout: a positive number serves as both.
		inv.carry_m0.U32[0] = CleanCoord(rng);
		inv.carry_m0.U32[1] = CleanCoord(rng);
		inv.carry_m0.U32[2] = CleanQ(rng);
		inv.carry_m0.U32[3] = CleanQ(rng);
		return inv;
	}

	void FillCleanRecords(GIFPackedReg* r, u32 count, const Invariants& inv, Rng& rng)
	{
		FillRecords(r, count * inv.off.stride, rng);
		for (u32 i = 0; i < count; i++)
		{
			GIFPackedReg& a = r[i * inv.off.stride + inv.off.off_a];
			a.U32[0] = CleanCoord(rng);
			a.U32[1] = CleanCoord(rng);
			a.U32[2] = CleanQ(rng);
		}
	}
} // namespace

// Every stretch length from one to nine, clean and with every special float in S,
// in T and in Q at every place of the stretch.
TEST(GsKickConvert, PairedFoldMatchesAtEveryLengthAndPlace)
{
	RecordPages pages;
	ASSERT_TRUE(pages.ok());
	Rng rng(0x5EED0006u);
	u32 clean_engaged = 0, clean_cases = 0;

	for (u32 layout = 0; layout < kLayouts; layout++)
	{
		const PackedLayout l = static_cast<PackedLayout>(layout);
		const bool st_record = GSVertexKernels::LayoutIsTriple(l) || l == PackedLayout::PairSTQXYZ2;
		for (const GSLimit24BitDepth clamp : kClampModes)
		{
			for (u32 keep = 0; keep < 2; keep++)
			{
				const PassSetup su = {layout, true, clamp, kTexturedGouraud, keep != 0};
				for (u32 n = 1; n <= 9; n++)
				{
					// Place n * 3 is the clean one.
					for (u32 place = 0; place <= (st_record ? n * 3 : 0); place++)
					{
						const bool clean = !st_record || place == n * 3;
						for (u32 k = 0; k < (clean ? 4u : static_cast<u32>(std::size(kSpecialFloats))); k++)
						{
							const Invariants inv = CleanInvariants(su, rng);
							GIFPackedReg* const rin = pages.Place(n * inv.off.stride * sizeof(GIFPackedReg), (k & 1) != 0);
							FillCleanRecords(rin, n, inv, rng);
							if (!clean)
								rin[(place / 3) * inv.off.stride + inv.off.off_a].U32[place % 3] = kSpecialFloats[k];

							// Two jobs, so that the second starts from the first's bounds, and a
							// first stretch that is converted and not folded.
							const u32 cut = rng() % n;
							std::vector<ConvertJob> jobs;
							if (cut != 0)
								jobs.push_back({0, cut, 10, 10, 10});
							jobs.push_back({cut, n, 40, 40 + rng() % 2, 41});

							const FmmAcc acc0 = MakeAcc(su, rng);
							const u32 seed = rng();
							const Result o = RunPass(kOldPass[layout][1][inv.clamp_enabled], rin, jobs, inv, acc0, seed);

							Result res;
							res.vbuff = RunPass([](const ConvertArgs&) {}, rin, jobs, inv, acc0, seed).vbuff;
							res.acc = acc0;
							const ConvertArgs args = {rin, res.vbuff.data(), jobs.data(), jobs.data() + jobs.size(), &res.acc, &inv, true};
							kNewPass[layout][1][inv.clamp_enabled](args);

							if (clean)
							{
								clean_cases++;
								if (std::memcmp(&res.acc.cmin, &o.acc.cmin, 8) != 0 || std::memcmp(&res.acc.cmax, &o.acc.cmax, 8) != 0)
									clean_engaged++;
							}

							// X and Y are the caller's: left as they were, or folded all the same,
							// and never past the vertices' own bounds.
							for (u32 lane = 0; lane < 2; lane++)
							{
								EXPECT_GE(res.acc.pmin.U32[lane], o.acc.pmin.U32[lane]);
								EXPECT_LE(res.acc.pmin.U32[lane], acc0.pmin.U32[lane]);
								EXPECT_LE(res.acc.pmax.U32[lane], o.acc.pmax.U32[lane]);
								EXPECT_GE(res.acc.pmax.U32[lane], acc0.pmax.U32[lane]);
								res.acc.pmin.U32[lane] = o.acc.pmin.U32[lane];
								res.acc.pmax.U32[lane] = o.acc.pmax.U32[lane];
							}
							Result want = o;
							DropUnreadLanes(want.acc);
							DropUnreadLanes(res.acc);
							ASSERT_TRUE(SameResult(want, res))
								<< Describe(su) << ", length " << n << ", place " << place << ", special " << k << ", cut " << cut;
						}
					}
				}
			}
		}
	}
	// The paired loop was really the one that ran.
	EXPECT_GT(clean_engaged, clean_cases / 4);
}

namespace
{
	using ChunkFn = GSVector4i (*)(const GIFPackedReg* RESTRICT, u32, VertexBuff* RESTRICT, IndexBuff* RESTRICT,
		const Invariants&, u32* RESTRICT, GSVector4i* RESTRICT);

#define CHUNK_ROW(layout) \
	{ \
		&GSVertexKickKernel::RunChunk<GS_TRIANGLESTRIP, layout>, &GSVertexKickKernel::RunChunk<GS_TRIANGLELIST, layout> \
	}
	// [layout][list]
	constexpr ChunkFn kRunChunk[kLayouts][2] = {CHUNK_ROW(PackedLayout::TripleXYZF2), CHUNK_ROW(PackedLayout::TripleXYZ2),
		CHUNK_ROW(PackedLayout::NopTripleXYZF2), CHUNK_ROW(PackedLayout::PairSTQXYZ2), CHUNK_ROW(PackedLayout::PairUVXYZ2),
		CHUNK_ROW(PackedLayout::PairRGBAQXYZ2), CHUNK_ROW(PackedLayout::UvTripleXYZF2), CHUNK_ROW(PackedLayout::PairUVXYZF2),
		CHUNK_ROW(PackedLayout::NopTripleXYZ2), CHUNK_ROW(PackedLayout::PairRGBAQXYZF2)};
#undef CHUNK_ROW

	constexpr u32 kDrawVertices = 700;

	// One set of buffers and what the kernel hands back, for one setting of kick_off.
	struct Rig
	{
		std::vector<GSVertex> vertices;
		std::vector<u16> indices;
		VertexBuff vb;
		IndexBuff ib;
		GSVertex last;
		GSVector4i rect;
		GSVector4i native_rect;
		u32 state;

		explicit Rig(u32 most = kDrawVertices)
			: vertices(most + 8)
			, indices((most + 8) * 6)
		{
			// Both rigs start from the same bytes, padding included.
			std::memset(static_cast<void*>(vertices.data()), 0x5A, vertices.size() * sizeof(GSVertex));
			std::memset(static_cast<void*>(&vb), 0, sizeof(vb));
			std::memset(static_cast<void*>(&last), 0, sizeof(last));
			vb.buff = vertices.data();
			vb.maxcount = static_cast<u32>(vertices.size());
			ib.buff = indices.data();
			ib.tail = 0;
			rect = native_rect = GSVector4i::zero();
			state = 0;
		}

		void Run(ChunkFn fn, const GIFPackedReg* r, u32 count, Invariants inv, u32 kick_off)
		{
			inv.kick_off = kick_off;
			inv.last_out = &last;
			rect = fn(r, count, &vb, &ib, inv, &state, &native_rect);
		}
	};

	::testing::AssertionResult SameRigs(const Rig& a, const Rig& b)
	{
		const auto differs = [](const char* what) { return ::testing::AssertionFailure() << what << " differs"; };
		if (a.vb.head != b.vb.head || a.vb.tail != b.vb.tail || a.vb.next != b.vb.next || a.vb.xy_tail != b.vb.xy_tail)
			return differs("the cursor");
		if (a.ib.tail != b.ib.tail || std::memcmp(a.ib.buff, b.ib.buff, a.ib.tail * sizeof(u16)) != 0)
			return differs("the index buffer");
		if (std::memcmp(a.vb.buff, b.vb.buff, a.vb.tail * sizeof(GSVertex)) != 0)
			return differs("the vertex buffer");
		if (std::memcmp(a.vb.xy, b.vb.xy, sizeof(a.vb.xy)) != 0 || std::memcmp(a.vb.kick_ring, b.vb.kick_ring, sizeof(a.vb.kick_ring)) != 0)
			return differs("a ring");
		if (a.vb.fmm_valid != b.vb.fmm_valid || a.vb.fmm_watermark != b.vb.fmm_watermark)
			return differs("the watermark or the valid flag");
		if (a.state != b.state || std::memcmp(&a.rect, &b.rect, sizeof(a.rect)) != 0 ||
			std::memcmp(&a.native_rect, &b.native_rect, sizeof(a.native_rect)) != 0)
			return differs("a draw rect");
		if (std::memcmp(&a.last, &b.last, sizeof(a.last)) != 0)
			return differs("the last vertex");
		return SameAcc("bounds, off against on", a.vb.fmm_acc, b.vb.fmm_acc);
	}

	// What the bounds are: every vertex an index names, folded once.
	FmmAcc BoundsOfIndexed(const Rig& r)
	{
		FmmAcc a;
		GSVertexKernels::FmmAccReset(a, true, false);
		std::vector<bool> seen(r.vertices.size());
		for (u32 i = 0; i < r.ib.tail; i++)
		{
			const u32 v = r.ib.buff[i];
			if (seen[v])
				continue;
			seen[v] = true;
			GSVertexKernels::FmmAccumVertex(a, GSVector4i(r.vb.buff[v].m[0]), GSVector4i(r.vb.buff[v].m[1]), true, false, true);
		}
		return a;
	}
} // namespace

// A draw in chunks of every size, so that primitives begin in one and end in the
// next. Few vertices stand out, one at a time, and drawn and rejected ones are
// mixed: a vertex left out of the bounds, or a rejected one let in, moves them.
TEST(GsKickConvert, PairedFoldMatchesThroughTheKernelAcrossChunks)
{
	Rng rng(0x5EED0007u);
	u32 engaged = 0, chunks = 0, seams = 0, mended = 0, invalid = 0;

	for (u32 layout = 0; layout < kLayouts; layout++)
	{
		for (u32 list = 0; list < 2; list++)
		{
			for (u32 round = 0; round < 200; round++)
			{
				const PassSetup su = {layout, true, kClampModes[(round % 8 == 0) ? (rng() % 3) : 0], kTexturedGouraud, (round % 8) == 1};
				Invariants inv = CleanInvariants(su, rng);
				const u32 stride = inv.off.stride;
				const ChunkFn fn = kRunChunk[layout][list];

				// Offsets from none to one that puts the scissor's far edge past sixteen
				// bits, which is where the four-wide decision hands over to the wide one.
				const u32 ofs[4] = {0, 1024 * 16, 1728 * 16 + (rng() & 15), 0xE800};
				const int ofx = static_cast<int>(ofs[rng() % 4]), ofy = static_cast<int>(ofs[rng() % 4]);
				inv.xyof = GSVector4i(ofx, ofy, ofx, ofy);
				const int shift = std::array<int, 3>{4, 2, 0}[rng() % 3];
				inv.grid = GSVertexKernels::MakeCullGrid(shift, (shift == 4) ? 4 : 0);
				const GSVector4i cull(-8, -8, 640 * 16 - 8, 448 * 16 - 8);
				inv.bounds = (shift == 4) ? GSVertexKernels::MakeBandedCullBounds(cull) : GSVertexKernels::MakeRawCullBounds(cull);
				inv.track_native_rect = (rng() & 7) == 0;

				Rig on, off;
				// Before a draw's first primitive the bounds hold anything.
				on.vb.fmm_valid = off.vb.fmm_valid = (rng() & 1) != 0;
				on.vb.fmm_acc = off.vb.fmm_acc = MakeAcc(su, rng);

				const u32 total = 1 + rng() % 400;
				const u32 most = std::array<u32, 4>{7, 12, 40, kChunk}[rng() % 4];
				const u32 adc_one_in = 2 + rng() % 12;
				for (u32 done = 0; done < total;)
				{
					const u32 count = std::min(total - done, 1 + rng() % most);
					std::vector<GIFPackedReg> rec(count * stride);
					FillCleanRecords(rec.data(), count, inv, rng);
					// Half the chunks have a zero, a NaN or another special in S, T or Q.
					if ((rng() & 1) && GSVertexKernels::LayoutIsTriple(static_cast<PackedLayout>(layout)))
					{
						mended++;
						rec[(rng() % count) * stride + inv.off.off_a].U32[(rng() & 1) ? 2 : (rng() % 3)] =
							kSpecialFloats[(rng() & 1) ? (rng() % 8) : (rng() % std::size(kSpecialFloats))];
					}
					for (u32 i = 0; i < count; i++)
					{
						GIFPackedReg& p = rec[i * stride + inv.off.off_xyz];
						int x = (300 + static_cast<int>(rng() % 40)) * 16 + static_cast<int>(rng() & 15);
						int y = (200 + static_cast<int>(rng() % 40)) * 16 + static_cast<int>(rng() & 15);
						if (rng() % 10 == 0)
							x = static_cast<int>(rng() % (900 * 16)) - 100 * 16;
						if (rng() % 10 == 0)
							y = static_cast<int>(rng() % (700 * 16)) - 100 * 16;
						p.U32[0] = (p.U32[0] & 0xFFFF0000u) | (static_cast<u32>(x + ofx) & 0xFFFFu);
						p.U32[1] = (p.U32[1] & 0xFFFF0000u) | (static_cast<u32>(y + ofy) & 0xFFFFu);
						p.U32[3] = (p.U32[3] & ~0x8000u) | ((rng() % adc_one_in == 0) ? 0x8000u : 0u);
					}

					// As a fan's primitive does: no bounds from here to the end of the draw.
					if (on.ib.tail != 0 && rng() % 200 == 0)
					{
						on.vb.fmm_valid = off.vb.fmm_valid = false;
						invalid++;
					}

					const u32 pending = on.vb.tail - on.vb.head;
					const u32 itail = on.ib.tail;
					on.Run(fn, rec.data(), count, inv, 0);
					off.Run(fn, rec.data(), count, inv, GSVertexKickKernel::kOffPairFold | GSVertexKickKernel::kOffRingPair);

					SCOPED_TRACE(::testing::Message() << Describe(su) << (list ? ", list" : ", strip") << ", round " << round
						<< ", at " << done << ", count " << count << ", pending " << pending << ", shift " << shift
						<< ", offset " << ofx << " " << ofy);
					ASSERT_TRUE(SameRigs(off, on));
					if (on.vb.fmm_valid && on.ib.tail != 0)
					{
						ASSERT_TRUE(SameAcc("bounds, indexed vertices against on", BoundsOfIndexed(on), on.vb.fmm_acc));
						if (std::memcmp(&on.vb.fmm_acc.cmin, &off.vb.fmm_acc.cmin, 8) != 0 ||
							std::memcmp(&on.vb.fmm_acc.cmax, &off.vb.fmm_acc.cmax, 8) != 0)
							engaged++;
					}
					chunks++;
					if (pending != 0 && count > GSVertexKickKernel::kScalarDecideVertices && on.ib.tail != itail)
						seams++;
					done += count;
				}
			}
		}
	}

	// The paired loop ran, primitives crossed from chunk to chunk, and the
	// second pass over a stretch and the bounds given up mid-draw were met.
	EXPECT_GT(engaged, chunks / 50);
	EXPECT_GT(seams, chunks / 10);
	EXPECT_GT(mended, 100u);
	EXPECT_GT(invalid, 10u);
}

// ---------------------------------------------------------------------------
// Not a test: a stopwatch for the kernel's switchable parts, for where a game's
// own noise hides them. Skipped unless KICK_BENCH=1.
//
//   KICK_BENCH=1 KICK_BENCH_CPU=4 KICK_BENCH_OFF=4 ./gs_kick_tests --gtest_filter=GsKickBench.*
//
// KICK_BENCH_OFF: the KickOff bits set on the old side (default kOffPairFold);
// KICK_BENCH_NEW: the ones set on the new side (default none). KICK_BENCH_CPU:
// the core to stay on. KICK_BENCH_QUADS: how many turns of new, old, old, new (default 20).
//
// The chunks are textured Gouraud strips, {STQ, RGBAQ, XYZF2}, each begun by a
// PRIM write, with the sizes and the vertices a draw that KICKSTAT gave for
// three games. "stream" reads 2 MB of records, the size of the packet ring, and
// writes eight draws' buffers in turn; "hot" keeps to 64 KB and one.
// ---------------------------------------------------------------------------
namespace
{
	struct BenchScene
	{
		const char* name;
		u32 share[5];     // of the chunks, in thousandths, by the ranges below
		u32 range[5][2];
		u32 draw_vertices;
		u32 rejected;     // chunks wholly off the screen, thousandths
		u32 crossing;     // chunks across its edge, thousandths
	};
	constexpr BenchScene kBenchScenes[] = {
		{"God of War II", {49, 32, 479, 416, 24}, {{6, 15}, {16, 31}, {32, 63}, {64, 127}, {128, 128}}, 944, 110, 270},
		{"SpongeBob", {63, 109, 463, 365, 0}, {{6, 15}, {16, 31}, {32, 55}, {64, 76}, {128, 128}}, 160, 90, 110},
		{"Dragon Ball", {614, 331, 55, 0, 0}, {{6, 13}, {16, 31}, {32, 63}, {64, 127}, {128, 128}}, 35, 160, 60},
	};

	struct BenchChunk
	{
		u32 at; // its first record in the stream
		u32 count;
		bool ends_draw;
	};

	struct BenchStream
	{
		std::vector<GIFPackedReg> records;
		std::vector<BenchChunk> chunks;
		u64 vertices = 0;
	};

	BenchStream MakeBenchStream(const BenchScene& scene, size_t bytes, const Invariants& inv, Rng& rng)
	{
		BenchStream s;
		s.records.reserve(bytes / sizeof(GIFPackedReg) + kChunk * 3 + 1);
		u32 in_draw = 0;
		while (s.records.size() * sizeof(GIFPackedReg) < bytes)
		{
			u32 pick = rng() % 1000, size = 0;
			while (size < 4 && pick >= scene.share[size])
				pick -= scene.share[size++];
			const u32 lo = scene.range[size][0], hi = scene.range[size][1];
			const u32 count = lo + rng() % (hi - lo + 1);

			s.records.emplace_back(); // the tag
			const u32 at = static_cast<u32>(s.records.size());
			s.records.resize(at + count * 3);
			GIFPackedReg* const r = &s.records[at];
			FillCleanRecords(r, count, inv, rng);

			// A strip that wanders right in a zigzag: inside the screen, over its left edge, or off it.
			const u32 where = rng() % 1000;
			int x = (100 + static_cast<int>(rng() % 200)) * 16;
			if (where < scene.rejected)
				x = -1200 * 16;
			else if (where < scene.rejected + scene.crossing)
				x = -static_cast<int>(count) * 16;
			int y = (60 + static_cast<int>(rng() % 300)) * 16;
			for (u32 i = 0; i < count; i++)
			{
				x += 16 + static_cast<int>(rng() % 32);
				y += ((i & 1) ? -1 : 1) * (120 + static_cast<int>(rng() % 48));
				GIFPackedReg& p = r[i * 3 + 2];
				p.U32[0] = (p.U32[0] & 0xFFFF0000u) | (static_cast<u32>(x + inv.xyof.I32[0]) & 0xFFFFu);
				p.U32[1] = (p.U32[1] & 0xFFFF0000u) | (static_cast<u32>(y + inv.xyof.I32[1]) & 0xFFFFu);
				p.U32[3] = (p.U32[3] & ~0x8000u) | (i < 2 ? 0x8000u : 0u);
			}

			in_draw += count;
			const bool ends = in_draw >= scene.draw_vertices;
			if (ends)
				in_draw = 0;
			s.chunks.push_back({at, count, ends});
			s.vertices += count;
		}
		s.chunks.back().ends_draw = true;
		return s;
	}

	// The stream once through. Returns the indices written, so that both sides can be seen to do the same.
	__noinline u64 RunBenchStream(const BenchStream& s, std::vector<std::unique_ptr<Rig>>& rigs, const Invariants& inv)
	{
		u64 indices = 0;
		size_t which = 0;
		const auto begin_draw = [&]() {
			Rig& r = *rigs[which];
			r.vb.head = r.vb.tail = r.vb.next = 0;
			r.ib.tail = 0;
		};
		begin_draw();
		for (const BenchChunk& c : s.chunks)
		{
			Rig& r = *rigs[which];
			// GSState::ApplyPRIM.
			if (r.ib.tail == 0)
				r.vb.next = 0;
			r.vb.head = r.vb.tail = r.vb.next;
			r.vb.fmm_watermark = std::min(r.vb.fmm_watermark, r.vb.next);
			r.rect = GSVertexKickKernel::RunChunk<GS_TRIANGLESTRIP, PackedLayout::TripleXYZF2>(
				&s.records[c.at], c.count, &r.vb, &r.ib, inv, &r.state, &r.native_rect);
			if (c.ends_draw)
			{
				indices += r.ib.tail;
				which = (which + 1) % rigs.size();
				begin_draw();
			}
		}
		return indices;
	}
} // namespace

TEST(GsKickBench, SwitchablePartsOldAgainstNew)
{
	if (BenchEnv("KICK_BENCH", 0) == 0)
		GTEST_SKIP() << "KICK_BENCH=1 runs it";

	// Every word of this one goes out by printf, and at once: on the device a failed assertion ended the program while
	// its message was being made (std::bad_cast), and took the lines still in the buffer with it.
	std::setvbuf(stdout, nullptr, _IOLBF, 1024);

	const u32 off = static_cast<u32>(BenchEnv("KICK_BENCH_OFF", GSVertexKickKernel::kOffPairFold));
	const u32 off_new = static_cast<u32>(BenchEnv("KICK_BENCH_NEW", 0));
	const int quads = std::max(2, BenchEnv("KICK_BENCH_QUADS", 20));
	const int cpu = BenchStayOnCore();
	std::printf("KICKBENCH core %d, %.3f GHz, new side gskickoff %u, old side %u, %d quads; ns a vertex\n", cpu, BenchClock(cpu), off_new, off, quads);

	for (const BenchScene& scene : kBenchScenes)
	{
		for (const bool hot : {false, true})
		{
			Rng rng(0x5EED0100u);
			Invariants inv = CleanInvariants({0, true, kClampModes[0], kTexturedGouraud, false}, rng);
			const int ofx = 1728 * 16, ofy = 1824 * 16;
			inv.xyof = GSVector4i(ofx, ofy, ofx, ofy);
			inv.grid = GSVertexKernels::MakeCullGrid(4, 4);
			inv.bounds = GSVertexKernels::MakeBandedCullBounds(GSVector4i(-8, -8, 640 * 16 - 8, 448 * 16 - 8));
			inv.track_native_rect = false;
			GSVertex last;
			inv.last_out = &last;
			Invariants side[2] = {inv, inv}; // new, old
			side[0].kick_off = off_new;
			side[1].kick_off = off;
			// kOffReady is GSState's to act on; here it is whether the constants come with the chunk.
			for (Invariants& i : side)
			{
				i.decide_ready = (i.kick_off & GSVertexKickKernel::kOffReady) == 0;
				if (i.decide_ready)
					i.decide = GSVertexKickKernel::MakeDecideReady<false>(GSVertexKickKernel::MakeDecideBounds(i, 4));
			}

			const BenchStream stream = MakeBenchStream(scene, hot ? (64u << 10) : (2u << 20), inv, rng);
			std::vector<std::unique_ptr<Rig>> rigs;
			for (int i = 0; i < (hot ? 1 : 8); i++)
				rigs.push_back(std::make_unique<Rig>(scene.draw_vertices + kChunk * 2));

			const u64 indices = RunBenchStream(stream, rigs, side[0]);
			const u64 indices_old = RunBenchStream(stream, rigs, side[1]);
			if (indices == 0 || indices_old != indices)
			{
				std::printf("KICKBENCH %s: the sides differ, %llu indices and %llu\n", scene.name,
					static_cast<unsigned long long>(indices), static_cast<unsigned long long>(indices_old));
				return;
			}

			using Clock = std::chrono::steady_clock;
			int turns = 1;
			const auto slice = [&](int which) {
				const Clock::time_point t0 = Clock::now();
				u64 seen = 0;
				for (int i = 0; i < turns; i++)
					seen += RunBenchStream(stream, rigs, side[which]);
				const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
				if (seen != indices * static_cast<u64>(turns))
					std::printf("KICKBENCH %s: a pass wrote other indices\n", scene.name);
				return ns / static_cast<double>(stream.vertices * turns);
			};
			// About ten milliseconds a slice.
			while (slice(0) * static_cast<double>(stream.vertices * turns) < 1e7 && turns < (1 << 20))
				turns *= 2;

			const double clock0 = BenchClock(cpu);
			const BenchNumbers n = BenchQuads(slice, quads);
			const double clock1 = BenchClock(cpu);
			std::printf("KICKBENCH %-14s %-6s new %7.2f old %7.2f, new - old %+.3f +- %.3f (%+.2f%% +- %.2f%%) | %.1f vertices a chunk, "
						"%.2f indices a vertex, clock %.3f-%.3f GHz\n",
				scene.name, hot ? "hot" : "stream", n.fresh, n.old, n.diff, n.error, 100 * n.diff / n.old, 100 * n.error / n.old,
				static_cast<double>(stream.vertices) / static_cast<double>(stream.chunks.size()),
				static_cast<double>(indices) / static_cast<double>(stream.vertices), clock0, clock1);
			std::fflush(stdout);
		}
	}
}

#endif // ARCH_ARM64
