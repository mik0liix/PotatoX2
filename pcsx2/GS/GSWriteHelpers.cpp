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
			std::vector<std::thread> threads;

			// Two job slots by job id parity: the caller waits for every chunk of a job before the next one, so a slot
			// is only rewritten two jobs later. `next` holds (job id << 32 | next chunk); a chunk is claimed by a
			// compare-exchange that also checks the id, so a late helper cannot take a chunk of a newer job.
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

			// Claims and writes chunks of the current job until none are left.
			void Work()
			{
				u64 v = next.load(std::memory_order_acquire);
				for (;;)
				{
					const Job& j = jobs[(v >> 32) & 1];
					const int c = static_cast<int>(static_cast<u32>(v));
					if (c >= j.chunks.load(std::memory_order_acquire))
						return;
					if (!next.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire))
						continue; // v reloaded: another claim, or a newer job
					const int first = c * j.chunk_rows;
					j.fn(j.ctx, first, std::min(j.chunk_rows, j.rows - first));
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
					if (g == seen)
					{
						std::unique_lock lock(mtx);
						sleeping.fetch_add(1, std::memory_order_acq_rel);
						cv.wait(lock, [&] { return generation.load(std::memory_order_acquire) != seen || quit.load(); });
						sleeping.fetch_sub(1, std::memory_order_acq_rel);
						g = generation.load(std::memory_order_acquire);
					}
					seen = g;
					Work();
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
				// One helper per little core, and none on a phone with fewer than four little cores (a 2+6 layout has
				// no spare little cores to give). debug.armsx2.wihelp: "auto", a count, or 0 (off, the default).
				const u64 mask = LittleCores();
				const int little = __builtin_popcountll(mask);
#if defined(__ANDROID__)
				char v[PROP_VALUE_MAX] = {};
				if (__system_property_get("debug.armsx2.wihelp", v) > 0)
					helpers = (std::strcmp(v, "auto") == 0) ? (little >= 4 ? little : 0) : std::clamp(std::atoi(v), 0, 8);
				if (__system_property_get("debug.armsx2.wimin", v) > 0 && std::atoi(v) > 0)
					min_bytes = std::atoi(v);
				if (__system_property_get("debug.armsx2.wispin", v) > 0)
					spin_us = std::clamp(std::atoi(v), 0, 5000);
#endif
				if (!mask)
					helpers = 0; // cannot tell the little cores apart: helpers would land on the big ones
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_INFO, "armsx2-wih", "%d helpers, little cores mask %llx", helpers, (unsigned long long)mask);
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
		// Twice as many chunks as threads, so the faster caller takes the larger share.
		const int want = std::max(1, std::min(units, 2 * (p.helpers + 1)));
		const int chunk_rows = ((units + want - 1) / want) * granule;
		const int chunks = (rows + chunk_rows - 1) / chunk_rows;
		if (p.helpers == 0 || chunks < 2)
		{
			fn(ctx, 0, rows);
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
		p.next.store(static_cast<u64>(id) << 32, std::memory_order_release);
		if (p.sleeping.load(std::memory_order_acquire) > 0)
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

		p.Work();
		// A helper that claimed a chunk finishes it; wait for those.
		while (p.done.load(std::memory_order_acquire) < chunks)
		{
#if defined(__aarch64__)
			__asm__ __volatile__("yield");
#endif
		}
	}
} // namespace GSWriteHelpers
