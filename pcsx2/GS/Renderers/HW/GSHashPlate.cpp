// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/HW/GSHashPlate.h"
#include "common/WaitMap.h"
#include "GS/Renderers/HW/GSTextureCache.h"
#include "GS/GSBlockId.h"
#include "GS/GSLittleStage.h"

#include "common/Console.h"
#include "common/Threading.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

namespace GSHashPlate
{
namespace
{
	// Room for two whole local memories of pages: one upload never puts more than one on the plate. A slot is a
	// piece: a page and the blocks of it to take.
	constexpr u64 kSlots = 1024;
	constexpr u64 kSlotMask = kSlots - 1;
	constexpr u32 kPageBlocks = 32;

	u32 s_page[kSlots];
	u32 s_bits[kSlots];
	u64* s_hashes = nullptr; // the cache the pending blocks' identities go to
	constexpr u32 kPageWords = 1024 / 64;
	u64 s_on_plate[kPageWords] = {}; // the pages put since the last Finish (the arbiter's own)
	bool s_any_on_plate = false;
	u32 s_watch_us = 0;
	// A sleeping worker is woken only when at least this many pieces wait untaken (debug.armsx2.g2hashwake /
	// DEBUG_ARMSX2_G2HASHWAKE; 0 or 1 = at every publication, the old way). A wake is a futex system call on the GS
	// back plus a context switch on a little core, dearer than hashing a few pages: small uploads (video in macroblock
	// strips, small textures) stay on the plate and the GS back eats them in Finish, as it would without the plate.
	// RG405M GoW2, 4 cool rounds: 32 no worse than waking at every publication (GS back 14.89 vs 14.94 ms).
	u32 s_wake_min = 32;
	const u8* s_vm = nullptr; // the local memory they are read from

	// Positions only grow, so a stale one can never be taken for a new one.
	alignas(64) std::atomic<u64> s_total{0}; // published by the arbiter
	alignas(64) std::atomic<u64> s_next{0};  // the next block to take, moved by whoever takes a piece
	alignas(64) std::atomic<u64> s_done{0};  // pieces whose identities are in the cache
	alignas(64) u64 s_put = 0;               // the arbiter's own write position
	alignas(64) std::atomic<u32> s_sleepers{0};
	Threading::KernelSemaphore s_wake;

	int s_workers = 0;
	bool s_active = false;
	std::atomic<bool> s_exit{false};
	std::vector<std::thread> s_threads;

	bool s_stat = false;
	bool s_verify = false; // DEBUG_ARMSX2_G2HASHVERIFY=1: the block hash cache's verify mode, as the plate's self-test
	std::atomic<u64> s_n_put{0}, s_n_self{0}, s_n_finish{0}, s_n_wait{0}, s_wait_ns{0}, s_n_wake{0}, s_n_nowake{0};
	u64 s_stat_last = 0;

	u64 NowNs()
	{
		return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now().time_since_epoch()).count());
	}

	int ReadWorkers()
	{
		const char* e = std::getenv("DEBUG_ARMSX2_G2HASH");
		int n = (e && *e) ? std::atoi(e) : 1; // on by default (one little-core worker); 0 switches it off
#if defined(__ANDROID__)
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2hash", v) > 0)
			n = std::atoi(v);
		char s[PROP_VALUE_MAX] = {};
		s_stat = __system_property_get("debug.armsx2.g2hashstat", s) > 0 && s[0] == '1';
#endif
		if (const char* st = std::getenv("DEBUG_ARMSX2_G2HASHSTAT"); st && *st == '1')
			s_stat = true;
		if (const char* vf = std::getenv("DEBUG_ARMSX2_G2HASHVERIFY"); vf && *vf == '1')
			s_verify = s_stat = true;
		// No watching by default: RG405M GoW2 (15 placements, 3 rounds), every link that watched lost screen frames --
		// the watcher holds a little core that the GS back stage and the record link wait to run on. 0 = sleep at once.
		s_watch_us = 0;
		if (const char* w = std::getenv("DEBUG_ARMSX2_G2HASHWATCH"); w && *w)
			s_watch_us = static_cast<u32>(std::atoi(w));
#if defined(__ANDROID__)
		char wv[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2hashwatch", wv) > 0)
			s_watch_us = static_cast<u32>(std::atoi(wv));
#endif
		if (const char* wk = std::getenv("DEBUG_ARMSX2_G2HASHWAKE"); wk && *wk)
			s_wake_min = static_cast<u32>(std::atoi(wk));
#if defined(__ANDROID__)
		char wkv[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.g2hashwake", wkv) > 0)
			s_wake_min = static_cast<u32>(std::atoi(wkv));
#endif
		return std::clamp(n, 0, 4);
	}

	/// Takes one piece and eats it. Returns its blocks, 0 when nothing was left to take.
	u32 EatOne()
	{
		u64 c = s_next.load(std::memory_order_relaxed);
		for (;;)
		{
			const u64 n = s_total.load(std::memory_order_acquire);
			if (c >= n)
				return 0;
			if (!s_next.compare_exchange_weak(c, c + 1, std::memory_order_acquire, std::memory_order_relaxed))
				continue;

			const u32 first = s_page[c & kSlotMask] * kPageBlocks;
			u32 bits = s_bits[c & kSlotMask];
			const u8* ptrs[kPageBlocks];
			u32 blocks[kPageBlocks];
			u64 ids[kPageBlocks];
			u32 count = 0;
			while (bits)
			{
				const u32 b = first + static_cast<u32>(__builtin_ctz(bits));
				bits &= bits - 1;
				blocks[count] = b;
				ptrs[count] = s_vm + static_cast<size_t>(b) * 256;
				count++;
			}
			GSBlockId::HashMany(ptrs, ids, count, 0xFFFFFFFFu);
			u64* const hashes = s_hashes;
			for (u32 i = 0; i < count; i++)
				hashes[blocks[i]] = ids[i];
			s_done.fetch_add(1, std::memory_order_release);
			return count;
		}
	}

#if defined(__aarch64__)
	__fi u64 Ticks()
	{
		u64 t;
		__asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
		return t;
	}
	__fi u64 TickHz()
	{
		u64 f;
		__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
		return f;
	}
	/// WFE until the word's line is written by another core (or the event stream ticks).
	__fi void WatchWord(const std::atomic<u64>& word, u64 seen)
	{
		u64 now;
		__asm__ volatile(
			"sevl\n"
			"wfe\n"
			"ldaxr %0, [%1]\n"
			"cmp   %0, %2\n"
			"b.ne  1f\n"
			"wfe\n"
			"1:\n"
			: "=&r"(now)
			: "r"(&word), "r"(seen)
			: "cc", "memory");
		(void)now;
	}
#else
	__fi u64 Ticks() { return NowNs(); }
	__fi u64 TickHz() { return 1000000000ull; }
	__fi void WatchWord(const std::atomic<u64>&, u64) { std::this_thread::yield(); }
#endif

	void Worker(int index)
	{
		Threading::SetNameOfCurrentThread(index == 0 ? "GS Plate 0" : index == 1 ? "GS Plate 1" : index == 2 ? "GS Plate 2" : "GS Plate 3");
#if defined(__linux__)
		// The little cores (debug.armsx2.g2hashmask overrides; 0 = unpinned).
		if (const u64 mask = GSLittleStage::StageMaskFromProp("debug.armsx2.g2hashmask"); mask != 0)
		{
			cpu_set_t set;
			CPU_ZERO(&set);
			for (int i = 0; i < 64; i++)
				if (mask & (u64{1} << i))
					CPU_SET(i, &set);
			sched_setaffinity(0, sizeof(set), &set);
		}
#endif
		// Watch the plate a while after the last piece (uploads come in bursts within a frame), then sleep in the
		// kernel, so that an idle worker does not hold a little core.
		const u64 watch = TickHz() * s_watch_us / 1000000;
		while (!s_exit.load(std::memory_order_acquire))
		{
			while (EatOne())
			{
			}
			const u64 seen = s_total.load(std::memory_order_acquire);
			const u64 t0 = Ticks();
			while (s_next.load(std::memory_order_relaxed) >= s_total.load(std::memory_order_acquire) &&
				   !s_exit.load(std::memory_order_relaxed))
			{
				if (Ticks() - t0 < watch)
				{
					WatchWord(s_total, seen);
					continue;
				}
				// Sleep, unless a publication slipped in: the arbiter publishes, fences, then reads s_sleepers.
				s_sleepers.fetch_add(1, std::memory_order_seq_cst);
				if (s_next.load(std::memory_order_seq_cst) >= s_total.load(std::memory_order_seq_cst) &&
					!s_exit.load(std::memory_order_seq_cst))
				{
					s_wake.Wait();
					break;
				}
				// Not asleep after all: the count is taken back, or, if the arbiter took it first, the post it owes for
				// it is. Left behind, either would come round for ever: a post for nothing wakes a worker, which counts
				// itself again, and with every such race there is one more of them.
				u32 sleepers = s_sleepers.load(std::memory_order_relaxed);
				while (sleepers != 0 && !s_sleepers.compare_exchange_weak(sleepers, sleepers - 1, std::memory_order_relaxed))
				{
				}
				if (sleepers == 0)
					s_wake.Wait();
				break;
			}
		}
	}

	void StatTick()
	{
		const u64 now = NowNs();
		if (s_stat_last == 0)
			s_stat_last = now;
		if (now - s_stat_last < 2000000000ull)
			return;
		const double s = double(now - s_stat_last) / 1e9;
		auto take = [](std::atomic<u64>& c) { return static_cast<double>(c.exchange(0, std::memory_order_relaxed)); };
		const double put = take(s_n_put), self = take(s_n_self), fin = take(s_n_finish), waits = take(s_n_wait),
					 wait_ns = take(s_wait_ns), wakes = take(s_n_wake), nowakes = take(s_n_nowake);
		Console.WriteLn("G2HASH per s: pages put %.0f | eaten by GS back %.0f (%.1f%%) | finishes %.0f | waits %.0f %.2f ms | wakes %.0f | wakes skipped %.0f (min %u)",
			put / s, self / s, put > 0 ? 100.0 * self / put : 0.0, fin / s, waits / s, wait_ns / 1e6 / s, wakes / s, nowakes / s, s_wake_min);
		if (s_verify)
		{
			const GSTextureCache::BlockHashVerifyReport r = GSTextureCache::GetBlockHashVerifyReport();
			Console.WriteLn("G2HASH verify (total): levels %llu blocks %llu STALE %llu | lookups %llu extra misses %llu FALSE HITS %llu",
				(unsigned long long)r.levels, (unsigned long long)r.blocks, (unsigned long long)r.stale_blocks,
				(unsigned long long)r.lookups, (unsigned long long)r.extra_misses, (unsigned long long)r.false_hits);
		}
		s_stat_last = now;
	}
} // namespace

void Start()
{
	if (s_active)
		return;
	s_workers = ReadWorkers();
	if (s_workers == 0)
		return;
	s_total.store(0);
	s_next.store(0);
	s_done.store(0);
	s_put = 0;
	s_hashes = nullptr;
	s_vm = nullptr;
	s_sleepers.store(0);
	s_exit.store(false);
	for (int i = 0; i < s_workers; i++)
		s_threads.emplace_back(Worker, i);
	if (GSLittleStage::Mask() != 0)
		GSLittleStage::g_extra_stages.fetch_add(s_workers);
	if (s_verify)
		GSTextureCache::SetBlockHashVerify(true);
	s_active = true;
	Console.WriteLn("GS hash plate: %d workers.", s_workers);
}

void Stop()
{
	if (!s_active)
		return;
	Finish();
	s_exit.store(true, std::memory_order_seq_cst);
	for (int i = 0; i < s_workers; i++)
		s_wake.Post();
	for (std::thread& t : s_threads)
		t.join();
	s_threads.clear();
	if (GSLittleStage::Mask() != 0)
		GSLittleStage::g_extra_stages.fetch_sub(s_workers);
	s_active = false;
}

int Workers()
{
	static const int n = ReadWorkers();
	return n;
}

bool Active()
{
	return s_active;
}

void Begin(u64* hashes, const u8* vm, u32 count)
{
	if (s_hashes != hashes || s_vm != vm || s_put + count - s_done.load(std::memory_order_acquire) > kSlots)
		Finish();
	s_hashes = hashes;
	s_vm = vm;
}

bool OnPlate(u32 page)
{
	page &= 1023;
	return s_any_on_plate && ((s_on_plate[page >> 6] >> (page & 63)) & 1);
}

void Put(u32 page, u32 blocks)
{
	s_on_plate[(page & 1023) >> 6] |= u64(1) << (page & 63);
	s_any_on_plate = true;
	s_page[s_put & kSlotMask] = page;
	s_bits[s_put & kSlotMask] = blocks;
	s_put++;
}

void Publish()
{
	const u64 before = s_total.load(std::memory_order_relaxed);
	if (s_put == before)
		return;
	if (s_stat)
		s_n_put.fetch_add(s_put - before, std::memory_order_relaxed);
	s_total.store(s_put, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (s_sleepers.load(std::memory_order_relaxed)) [[unlikely]]
	{
		// Too little waits to pay for a wake: it stays on the plate for a later, bigger publication or for Finish.
		if (s_wake_min > 1 && s_put - s_next.load(std::memory_order_relaxed) < s_wake_min)
		{
			if (s_stat)
				s_n_nowake.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		const u32 n = s_sleepers.exchange(0, std::memory_order_relaxed);
		for (u32 i = 0; i < n; i++)
			s_wake.Post();
		if (s_stat)
			s_n_wake.fetch_add(n, std::memory_order_relaxed);
	}
}

void Finish()
{
	if (!s_active)
		return;
	const u64 total = s_total.load(std::memory_order_relaxed);
	if (s_any_on_plate)
	{
		std::fill(std::begin(s_on_plate), std::end(s_on_plate), 0);
		s_any_on_plate = false;
	}
	if (s_done.load(std::memory_order_acquire) == total)
	{
		if (s_stat)
			StatTick();
		return;
	}
	// Eat what is left: the arbiter is a worker too while it would otherwise wait.
	u64 eaten = 0;
	while (EatOne())
		eaten++;
	if (s_stat)
		s_n_self.fetch_add(eaten, std::memory_order_relaxed), s_n_finish.fetch_add(1, std::memory_order_relaxed);
	if (s_done.load(std::memory_order_acquire) != total)
	{
		WAITMAP_SCOPE();
		const u64 t0 = s_stat ? NowNs() : 0;
		u32 spins = 0;
		while (s_done.load(std::memory_order_acquire) != total)
		{
			if (++spins < 2000)
			{
#if defined(__aarch64__)
				__asm__ volatile("yield");
#endif
			}
			else
			{
				std::this_thread::yield();
			}
		}
		if (s_stat)
			s_n_wait.fetch_add(1, std::memory_order_relaxed), s_wait_ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
	}
	if (s_stat)
		StatTick();
}
} // namespace GSHashPlate
