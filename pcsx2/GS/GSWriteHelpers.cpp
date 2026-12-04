// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "GS/GSWriteHelpers.h"

#include "common/Threading.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ANDROID__) || defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#endif

namespace GSWriteHelpers
{
	namespace
	{
		// Waits in WFE until another core writes the cache line of `word` (or it is already not `expected`), the
		// event stream fires, or an interrupt comes: the core rests instead of spinning, and wakes as soon as the
		// GS thread posts a job, without a system call. Same as IopThread.cpp's watch.
		inline void WaitForLineChange(const std::atomic<u64>& word, u64 expected)
		{
#if defined(__aarch64__) && !defined(_MSC_VER)
			u64 seen;
			__asm__ __volatile__(
				"sevl\n"
				"wfe\n"
				"ldaxr %0, [%1]\n"
				"cmp   %0, %2\n"
				"b.ne  1f\n"
				"wfe\n"
				"1:\n"
				: "=&r"(seen)
				: "r"(&word), "r"(expected)
				: "cc", "memory");
			(void)seen;
#else
			(void)word;
			(void)expected;
			std::this_thread::yield();
#endif
		}

		struct Job
		{
			RowsFn fn = nullptr;
			void* ctx = nullptr;
			int rows = 0;
			int chunk_rows = 0;
			std::atomic<int> chunks{0};
		};

		struct Pool
		{
			int helpers = 0;
			int min_bytes = 32 * 1024;
			int spin_us = 0; // spin after a job before sleeping (debug.armsx2.wispin); 0 sleeps at once
			int chunk_granules = 0; // block rows per chunk (debug.armsx2.wichunk); 0 = about two chunks per thread
			int reserve = 4; // debug.armsx2.wireserve: a helper leaves the last `reserve` chunks to the GS thread (A55 ~3-4x slower than A75)
			int nap_us = 0; // debug.armsx2.winap: helpers wake themselves every nap_us; the GS thread never wakes them
			std::atomic<u64> stat_helper_rows{0}, stat_rows{0}; // rows written by helpers, rows shared in all
			u64 stat_wait_ns = 0, stat_own_ns = 0, stat_jobs = 0, stat_jobs_helped = 0, stat_waits = 0; // GS thread only
			std::atomic<u64> stat_cas_fail{0};
			// Self-tuning (debug.armsx2.wiadapt, on with "auto"): every window of jobs the GS thread weighs what the
			// helpers saved it (their rows at its own cost per row) against what it waited for them. Waiting costs more
			// than half the saving: the reserve doubles, and at its cap one helper stops. Almost no waits: the reserve
			// shrinks and a stopped helper comes back. So equal cores end with every helper and a small reserve, slow or
			// busy little cores with few or none, and a phone gets what it can carry.
			bool adapt = false;
			std::atomic<int> active{0}; // helpers allowed to claim (index < active)
			std::atomic<int> reserve_live{4};
			u32 idle_windows = 0;
			std::vector<std::thread> threads;

			// Two job slots by job id parity: the caller waits for every chunk of a job before the next one, so a slot
			// is only rewritten two jobs later. `next` holds (job id << 48 | front << 24 | back): the GS thread claims
			// chunks from the front, helpers from the back, so helpers only pick up what the GS thread has not reached
			// (a bonus, not a share it must wait for). A claim is a compare-exchange of the whole word, id included,
			// so a late helper cannot take a chunk of a newer job.
			Job jobs[2];
			u32 job_id = 0;
			alignas(64) std::atomic<u64> generation{0}; // bumped per job, wakes helpers; own cache line for WFE
			alignas(64) char pad_after_generation = 0;
			std::atomic<u64> next{0};
			std::atomic<int> done{0}; // chunks written of the current job
			std::atomic<bool> quit{false};

			std::mutex mtx;
			std::condition_variable cv;
			std::atomic<int> sleeping{0};

			// Claims and writes chunks of the current job until none are left: from the front (GS thread) or the back.
			void Work(bool from_back)
			{
				u64 v = next.load(std::memory_order_acquire);
				for (;;)
				{
					const u32 front = static_cast<u32>(v >> 24) & 0xFFFFFF;
					const u32 back = static_cast<u32>(v) & 0xFFFFFF;
					// A helper only takes a chunk the GS thread is far enough from: it must be done before the GS thread
					// would reach it, or the GS thread waits for it (measured: ~7 us a job on the RG405M).
					if (front >= back || (from_back && back - front <= static_cast<u32>(reserve_live.load(std::memory_order_relaxed))))
						return;
					const Job& j = jobs[(v >> 48) & 1];
					const u64 nv = from_back ? v - 1 : v + (1ull << 24);
					if (!next.compare_exchange_weak(v, nv, std::memory_order_acq_rel, std::memory_order_acquire))
						{
							stat_cas_fail.fetch_add(1, std::memory_order_relaxed);
							continue; // v reloaded: another claim, or a newer job
						}
					const int c = static_cast<int>(from_back ? back - 1 : front);
					const int first = c * j.chunk_rows;
					const int n = std::min(j.chunk_rows, j.rows - first);
					j.fn(j.ctx, first, n);
					if (from_back)
						stat_helper_rows.fetch_add(n, std::memory_order_relaxed);
					done.fetch_add(1, std::memory_order_release);
					v = next.load(std::memory_order_acquire);
				}
			}

			void HelperMain(int index, u64 mask)
			{
				char name[32];
				std::snprintf(name, sizeof(name), "GS write %d", index);
				Threading::SetNameOfCurrentThread(name);
#if defined(__ANDROID__) || defined(__linux__)
				if (mask)
				{
					cpu_set_t set;
					CPU_ZERO(&set);
					for (int i = 0; i < 64; i++)
						if (mask & (1ull << i))
							CPU_SET(i, &set);
					sched_setaffinity(0, sizeof(set), &set);
				}
#endif
				u64 seen = generation.load(std::memory_order_acquire);
				while (!quit.load(std::memory_order_relaxed))
				{
					// Spin a while for the next job of the burst (off by default: the little cores also run the EE and
					// IOP threads part of the time), then sleep.
					const auto spin_end = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
					u64 g;
					while ((g = generation.load(std::memory_order_acquire)) == seen && std::chrono::steady_clock::now() < spin_end)
						WaitForLineChange(generation, seen);
					if (g == seen && nap_us > 0)
					{
						// Self-paced: nap and look again, so the GS thread pays no wake-up.
						std::this_thread::sleep_for(std::chrono::microseconds(nap_us));
						continue;
					}
					if (g == seen)
					{
						std::unique_lock lock(mtx);
						sleeping.fetch_add(1, std::memory_order_acq_rel);
						cv.wait(lock, [&] { return generation.load(std::memory_order_acquire) != seen || quit.load(); });
						sleeping.fetch_sub(1, std::memory_order_acq_rel);
						g = generation.load(std::memory_order_acquire);
					}
					seen = g;
					if (index < active.load(std::memory_order_relaxed))
						Work(true);
				}
			}

			// The cores with the lowest maximum clock (the little cluster); 0 when they cannot be told apart.
			static u64 LittleCores()
			{
#if defined(__ANDROID__) || defined(__linux__)
				// cpu_capacity first: some kernels report the same cpuinfo_max_freq for every core (RG405M: 2002000 on
				// all eight) while capacity tells the clusters apart (544 little, 1024 big).
				const long n = sysconf(_SC_NPROCESSORS_CONF);
				auto read_all = [n](const char* leaf) {
					std::vector<long> v;
					for (long i = 0; i < n && i < 64; i++)
					{
						char path[96];
						std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/%s", i, leaf);
						long f = 0;
						if (FILE* fp = std::fopen(path, "r"))
						{
							if (std::fscanf(fp, "%ld", &f) != 1)
								f = 0;
							std::fclose(fp);
						}
						v.push_back(f);
					}
					return v;
				};
				std::vector<long> freq = read_all("cpu_capacity");
				if (freq.empty() || *std::min_element(freq.begin(), freq.end()) == *std::max_element(freq.begin(), freq.end()))
					freq = read_all("cpufreq/cpuinfo_max_freq");
				if (freq.empty())
					return 0;
				const long lo = *std::min_element(freq.begin(), freq.end());
				const long hi = *std::max_element(freq.begin(), freq.end());
				if (lo <= 0 || lo == hi)
					return 0;
				u64 mask = 0;
				for (size_t i = 0; i < freq.size(); i++)
					if (freq[i] == lo)
						mask |= 1ull << i;
				return mask;
#else
				return 0;
#endif
			}

			Pool()
			{
				// "auto": one helper per little core where there are four or more, and on a phone whose cores are all alike
				// (POCO X8 Pro: 8x A725) every core but four (EE, VU1, GS, GS back), unpinned. A layout with fewer than
				// four little cores gets none. debug.armsx2.wihelp: "auto", a count, or 0 (off, the default).
				u64 mask = LittleCores();
				const int little = __builtin_popcountll(mask);
				const int cores = static_cast<int>(std::thread::hardware_concurrency());
				bool all_alike = false;
#if defined(__ANDROID__)
				char v[PROP_VALUE_MAX] = {};
				if (__system_property_get("debug.armsx2.wihelp", v) > 0)
				{
					const bool is_auto = std::strcmp(v, "auto") == 0;
					all_alike = (mask == 0 && cores >= 6);
					helpers = is_auto ? (little >= 4 ? little : (all_alike ? std::min(cores - 4, 4) : 0)) : std::clamp(std::atoi(v), 0, 8);
					adapt = is_auto;
				}
				if (__system_property_get("debug.armsx2.wiadapt", v) > 0)
					adapt = v[0] != '0';
				if (__system_property_get("debug.armsx2.wimin", v) > 0 && std::atoi(v) > 0)
					min_bytes = std::atoi(v);
				if (__system_property_get("debug.armsx2.wispin", v) > 0)
					spin_us = std::clamp(std::atoi(v), 0, 5000);
				if (__system_property_get("debug.armsx2.wireserve", v) > 0)
					reserve = std::clamp(std::atoi(v), 0, 1000);
				if (__system_property_get("debug.armsx2.winap", v) > 0)
					nap_us = std::clamp(std::atoi(v), 0, 100000);
				if (__system_property_get("debug.armsx2.wichunk", v) > 0)
					chunk_granules = std::clamp(std::atoi(v), 0, 4096);
#endif
				if (!mask && !all_alike)
					helpers = 0; // cannot tell the little cores apart: helpers would land on the big ones
				active.store(helpers);
				reserve_live.store(adapt ? 1 : reserve);
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_INFO, "armsx2-wih", "%d helpers, little cores mask %llx%s%s", helpers, (unsigned long long)mask,
					all_alike ? " (all cores alike, unpinned)" : "", adapt ? ", self-tuning" : "");
#endif
				for (int i = 0; i < helpers; i++)
					threads.emplace_back([this, i, mask] { HelperMain(i, mask); });
			}

			~Pool()
			{
				quit.store(true);
				{
					std::lock_guard lock(mtx);
					generation.fetch_add(1, std::memory_order_acq_rel);
				}
				cv.notify_all();
				for (std::thread& t : threads)
					t.join();
			}
		};

		Pool& GetPool()
		{
			static Pool pool;
			return pool;
		}
	} // namespace

	bool Enabled() { return GetPool().helpers > 0; }

	int MinBytes() { return GetPool().min_bytes; }

	void Run(RowsFn fn, void* ctx, int rows, int granule)
	{
		Pool& p = GetPool();
		granule = std::max(granule, 1);
		const int units = (rows + granule - 1) / granule;
		// Twice as many chunks as threads by default; debug.armsx2.wichunk sets block rows per chunk (1 = finest).
		const int want = std::max(1, std::min(units, 2 * (p.helpers + 1)));
		const int chunk_rows = p.chunk_granules > 0 ? p.chunk_granules * granule : ((units + want - 1) / want) * granule;
		const int chunks = std::min((rows + chunk_rows - 1) / chunk_rows, 0xFFFFFF);
		if (p.helpers == 0 || chunks < 2 || p.active.load(std::memory_order_relaxed) == 0)
		{
			fn(ctx, 0, rows);
			// Every helper stopped: try one again after ~20000 jobs (about 10-30 s), the scene may have changed.
			if (p.adapt && p.helpers > 0 && chunks >= 2 && ++p.idle_windows >= 20000)
			{
				p.idle_windows = 0;
				p.reserve_live.store(1);
				p.active.store(1);
			}
			return;
		}

		const u32 id = ++p.job_id;
		Job& j = p.jobs[id & 1];
		j.fn = fn;
		j.ctx = ctx;
		j.rows = rows;
		j.chunk_rows = chunk_rows;
		j.chunks.store(chunks, std::memory_order_relaxed);
		p.done.store(0, std::memory_order_relaxed);
		p.next.store((static_cast<u64>(id & 0xFFFF) << 48) | static_cast<u64>(chunks), std::memory_order_release);
		if (p.nap_us == 0 && p.sleeping.load(std::memory_order_acquire) > 0)
		{
			{
				std::lock_guard lock(p.mtx);
				p.generation.fetch_add(1, std::memory_order_acq_rel);
			}
			p.cv.notify_all();
		}
		else
		{
			p.generation.fetch_add(1, std::memory_order_acq_rel);
		}

		const auto t0 = std::chrono::steady_clock::now();
		p.Work(false);
		const auto t1 = std::chrono::steady_clock::now();
		// A helper that claimed a chunk finishes it; wait for those.
		bool waited = false;
		while (p.done.load(std::memory_order_acquire) < chunks)
		{
			waited = true;
#if defined(__aarch64__)
			__asm__ __volatile__("yield");
#endif
		}
		const auto t2 = std::chrono::steady_clock::now();
		p.stat_own_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
		p.stat_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
		p.stat_jobs++;
		p.stat_waits += waited;
		p.stat_jobs_helped += (p.next.load(std::memory_order_relaxed) & 0xFFFFFF) < static_cast<u32>(chunks);

		// Share of the rows the helpers wrote, logged every 4 MB of shared rows' worth of jobs (about every 2000).
		p.stat_rows.fetch_add(rows, std::memory_order_relaxed);
		static u32 s_jobs = 0;
		if (++s_jobs % 2000 == 0)
		{
			const u64 hr = p.stat_helper_rows.exchange(0), tr = p.stat_rows.exchange(0);
			if (p.adapt)
			{
				const double own_row_ns = (tr > hr) ? double(p.stat_own_ns) / double(tr - hr) : 0.0;
				const double saved_ns = own_row_ns * double(hr);
				const double waited_ns = double(p.stat_wait_ns);
				const double wait_share = double(p.stat_waits) / double(p.stat_jobs);
				int r = p.reserve_live.load(), a = p.active.load();
				if (waited_ns > 0.5 * saved_ns && wait_share > 0.02)
				{
					if (r < 64)
						r *= 2;
					else if (a > 0)
						a--, r = 1;
				}
				else if (wait_share < 0.02)
				{
					r = std::max(r - 1, 1);
					if (a < p.helpers)
						a++;
				}
				p.reserve_live.store(r);
				p.active.store(a);
			}
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_INFO, "armsx2-wih",
				"helpers wrote %.1f%% of shared rows | GS %.1f ns per own row | per job: GS own %.1f us, GS wait %.1f us | jobs helped %.1f%%, waited %.1f%% | cas fails %llu | active %d reserve %d",
				tr ? 100.0 * hr / tr : 0.0, (tr > hr) ? double(p.stat_own_ns) / double(tr - hr) : 0.0, p.stat_own_ns / 1e3 / p.stat_jobs, p.stat_wait_ns / 1e3 / p.stat_jobs,
				100.0 * p.stat_jobs_helped / p.stat_jobs, 100.0 * p.stat_waits / p.stat_jobs, (unsigned long long)p.stat_cas_fail.exchange(0), p.active.load(), p.reserve_live.load());
#endif
			p.stat_own_ns = p.stat_wait_ns = p.stat_jobs = p.stat_jobs_helped = p.stat_waits = 0;
		}
	}
} // namespace GSWriteHelpers
