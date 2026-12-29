// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+
//
// mVU_XGKICK_light against mVU_XGKICK_: the same random packets, run ends and reader progress through both. Every
// packet's bytes in the buffer, the buffer's positions and what is counted as unread must be the same, and the light
// call must leave x9-x15 and v8-v31 as they were.

#include "harness/VuTestHarness.h"

#include "Config.h"
#include "Gif_Unit.h"
#include "MTVU.h"
#include "VUmicro.h"
#include "arm64/VuOff-arm64.h"

#include <gtest/gtest.h>

#include <cstring>
#include <random>
#include <vector>

void* mVUtestKickFn(bool light);

namespace recompiler_tests {
namespace {

struct Step
{
	u32 at, size, packed, readAmount, offset;
	u64 hash;
	u32 told; // what the EE is to hear of (SIGNAL, FINISH, LABEL)
	bool operator==(const Step& o) const
	{
		return at == o.at && size == o.size && packed == o.packed && readAmount == o.readAmount && offset == o.offset && hash == o.hash && told == o.told;
	}
};

u64 Hash(const u8* p, u32 n)
{
	u64 h = 1469598103934665603ull;
	for (u32 i = 0; i < n; i += 8)
	{
		u64 v;
		std::memcpy(&v, p + i, 8);
		h = (h ^ v) * 1099511628211ull;
	}
	return h;
}

// The call with known values in the registers it must keep; how many of them changed.
u32 KickAndCheck(void* fn, u32 addr, bool check)
{
	alignas(16) u64 vin[48], vout[48], gout[7];
	for (u32 i = 0; i < 48; i++)
		vin[i] = 0x0123456789abcdefull * (i + 3) ^ addr;
	register void* f asm("x16") = fn;
	register u64 a asm("x0") = addr;
	register u64* in asm("x19") = vin;
	register u64* out asm("x20") = vout;
	register u64* g asm("x21") = gout;
	asm volatile(
		"mov x9, #109\n mov x10, #110\n mov x11, #111\n mov x12, #112\n mov x13, #113\n mov x14, #114\n mov x15, #115\n"
		"mov x22, x19\n"
		"ld1 {v8.2d-v11.2d}, [x22], #64\n ld1 {v12.2d-v15.2d}, [x22], #64\n ld1 {v16.2d-v19.2d}, [x22], #64\n"
		"ld1 {v20.2d-v23.2d}, [x22], #64\n ld1 {v24.2d-v27.2d}, [x22], #64\n ld1 {v28.2d-v31.2d}, [x22]\n"
		"blr x16\n"
		"stp x9, x10, [x21]\n stp x11, x12, [x21, #16]\n stp x13, x14, [x21, #32]\n str x15, [x21, #48]\n"
		"mov x22, x20\n"
		"st1 {v8.2d-v11.2d}, [x22], #64\n st1 {v12.2d-v15.2d}, [x22], #64\n st1 {v16.2d-v19.2d}, [x22], #64\n"
		"st1 {v20.2d-v23.2d}, [x22], #64\n st1 {v24.2d-v27.2d}, [x22], #64\n st1 {v28.2d-v31.2d}, [x22]\n"
		: "+r"(f), "+r"(a)
		: "r"(in), "r"(out), "r"(g)
		: "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x17", "x22", "x30",
		"v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
		"v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc");
	if (!check)
		return 0;
	u32 bad = 0;
	for (u32 i = 0; i < 48; i++)
		bad += vin[i] != vout[i];
	for (u32 i = 0; i < 7; i++)
		bad += gout[i] != 109 + i;
	return bad;
}

// Whether the light call is to keep this packet: every tag PACKED, less than 16 KB, and in a tag with A+D among its
// registers no quadword that could name a register from 0x60 up. `ad`: there was such a tag.
bool IsLight(const u8* mem, u32 at, bool& ad)
{
	for (u32 size = 0;;)
	{
		u64 lo, regs;
		std::memcpy(&lo, mem + ((at + size) & 0x3fff), 8);
		std::memcpy(&regs, mem + ((at + size + 8) & 0x3fff), 8);
		if (lo & (3ull << 58))
			return false;
		const u32 len = static_cast<u32>(lo & 0x7fff) * ((static_cast<u32>(lo >> 60) - 1 & 15) + 1) * 16;
		size += 16;
		if (size + len >= 0x4000)
			return false;
		bool has = false;
		for (u32 n = 0; n < 16; n++)
			has |= ((regs >> (4 * n)) & 15) == 0xE;
		for (u32 q = 0; has && q < len; q += 16)
		{
			ad = true;
			if ((mem[(at + size + q + 8) & 0x3fff] & 0x7f) >= 0x60)
				return false;
		}
		size += len;
		if (lo & 0x8000)
			return true;
	}
}

// `big`: packets of up to ~8 KB, so the buffer wraps many times.
std::vector<Step> RunKicks(bool light, u32 seed, bool big, u32 kicks, u32& bad, u32& quick, u32& quickAD)
{
	Gif_Path& p = gifUnit.gifPath[GIF_PATH_1];
	p.Reset();
	u8* const mem = vuRegs[1].Mem;
	std::mt19937 r(seed);
	for (u32 i = 0; i < 0x4000; i += 4)
	{
		const u32 v = r();
		std::memcpy(mem + i, &v, 4);
	}
	std::vector<Step> out;
	std::vector<s32> unread;
	void* const fn = mVUtestKickFn(light);
	for (u32 k = 0; k < kicks; k++)
	{
		const u32 tags = 1 + r() % 3;
		u32 addr = r() & 0x3ff, size = 0;
		if (r() % 8 && addr > 0x300)
			addr -= 0x300; // most packets do not wrap
		for (u32 t = 0; t < tags; t++)
		{
			const bool settings = r() % 5 == 0; // a tag of A+D writes alone, few of them to 0x60 and up
			const u32 nreg = settings ? 1 + r() % 2 : 1 + r() % 16, nloop = r() % 6 ? 1 + r() % (big ? 12 : 3) : 0;
			const u32 kind = settings ? 2 : r() % 16; // 0 REGLIST, 1 IMAGE, else PACKED
			const u64 flg = kind == 0 ? 1 : kind == 1 ? 2 : 0;
			const u32 len = flg == 1 ? ((nreg * nloop + 1) >> 1) * 16 : flg == 2 ? nloop * 16 : nreg * nloop * 16;
			const u64 lo = nloop | (t + 1 == tags ? 0x8000ull : 0) | (flg << 58) | (static_cast<u64>(nreg & 15) << 60);
			u64 regs = 0;
			for (u32 n = 0; n < 16; n++)
				regs |= static_cast<u64>(r() % 40 && !settings ? 1 + r() % 5 : 0xE) << (4 * n);
			for (u32 q = 0; settings && q < len; q += 16)
				mem[(addr * 16 + size + 16 + q + 8) & 0x3fff] = static_cast<u8>(r() % 100 ? r() % 0x60 : 0x60 + r() % 3) | (r() % 9 ? 0 : 0x80);
			std::memcpy(mem + ((addr * 16 + size) & 0x3fff), &lo, 8);
			std::memcpy(mem + ((addr * 16 + size + 8) & 0x3fff), &regs, 8);
			size += 16 + len;
		}
		const u32 before = p.curSize;
		// The full call asks for room again, the light one leaves the limit alone: one less tells them apart.
		const u32 mark = light && g_p1Kick.limit ? --g_p1Kick.limit : 0;
		bool ad = false;
		const bool want = mark && before + size <= mark && IsLight(mem, addr * 16, ad);
		// (the high address bits are the program's: ignored)
		bad += KickAndCheck(fn, addr | ((r() & 7) << 10), light);
		bad += light && want != (mark && g_p1Kick.limit == mark);
		quick += want;
		quickAD += want && ad;
		const u32 at = p.curSize - size;
		out.push_back({at, size, p.gsPack.size, static_cast<u32>(p.getReadAmount()), static_cast<u32>(p.gsPack.offset), Hash(p.buffer + at, size),
			vu1Thread.mtvuInterrupts.exchange(0)});
		if (p.curOffset != p.curSize)
			bad++;
		if (r() % 24 == 0)
		{
			unread.push_back(p.gsPack.size + p.gsPack.readAmount);
			p.FinishGSPacketMTVU();
		}
		// the GS thread: far behind at times, never so far that the VU thread would wait for it
		s64 left = 0;
		for (const s32 u : unread)
			left += u;
		while (!unread.empty() && (left > p.buffLimit / 4 || r() % 40 == 0))
		{
			p.GetGSPacketMTVU(); // (what is popped is the packet looked at last)
			p.PopGSPacketMTVU();
			p.readAmount.fetch_sub(unread.front());
			left -= unread.front();
			unread.erase(unread.begin());
		}
	}
	p.Reset();
	vu1Thread.mtvuInterrupts.store(0);
	return out;
}

} // namespace

TEST(MvuKickLight, SameBufferAndRegistersAsTheFullCall)
{
	if (!vuKickLight())
		GTEST_SKIP() << "the light kick is switched off";
	VuTestHarness h(1);
	const bool vu1 = EmuConfig.Cpu.Recompiler.EnableVU1, thread = EmuConfig.Speedhacks.vuThread;
	EmuConfig.Cpu.Recompiler.EnableVU1 = true;
	EmuConfig.Speedhacks.vuThread = true;
	const auto sink = gif_test_hooks::g_path1_sink;
	gif_test_hooks::g_path1_sink = nullptr;
	u32 bad = 0, quick = 0, quickAD = 0, total = 0;
	for (u32 seed = 1; seed <= 12 && !HasFailure(); seed++)
	{
		const bool big = seed & 1;
		const u32 n = big ? 6000 : 3000;
		u32 none = 0;
		const auto a = RunKicks(false, seed, big, n, bad, none, none);
		const auto b = RunKicks(true, seed, big, n, bad, quick, quickAD);
		total += n;
		for (u32 i = 0; i < n; i++)
			if (!(a[i] == b[i]))
			{
				ADD_FAILURE() << "seed " << seed << " kick " << i << ": at " << a[i].at << "/" << b[i].at << " size " << a[i].size;
				break;
			}
	}
	gif_test_hooks::g_path1_sink = sink;
	EmuConfig.Cpu.Recompiler.EnableVU1 = vu1;
	EmuConfig.Speedhacks.vuThread = thread;
	EXPECT_EQ(bad, 0u);
	EXPECT_GT(quick, total / 2) << "the light road was hardly taken";
	EXPECT_GT(quickAD, 1000u) << "hardly any of them with A+D writes";
	std::printf("light road taken by %u of %u kicks, %u of them with A+D writes\n", quick, total, quickAD);
}

} // namespace recompiler_tests
