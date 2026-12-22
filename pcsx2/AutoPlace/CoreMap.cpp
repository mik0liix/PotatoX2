// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "AutoPlace/CoreMap.h"

#include "common/Console.h"
#include "common/FileSystem.h"
#include "common/Path.h"

#include "fmt/format.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace CoreMap
{
	namespace
	{
		std::string s_cache_dir;
		std::once_flag s_once;
		Map s_map;
		std::string s_fingerprint;  // of the map built
		bool s_unsaved = false;     // measured before the cache folder was known

		void Save()
		{
			if (s_cache_dir.empty() || !s_map.valid)
				return;
			std::string text = s_fingerprint + "\n";
			for (const Core& c : s_map.cores)
				text += fmt::format("{} ", c.speed);
			text += "\n";
			FileSystem::EnsureDirectoryExists(s_cache_dir.c_str(), true);
			s_unsaved = !FileSystem::WriteStringToFile(Path::Combine(s_cache_dir, "coremap.txt").c_str(), text);
		}

		bool Enabled()
		{
			if (const char* e = std::getenv("DEBUG_ARMSX2_COREMAP"); e && *e)
				return *e != '0';
#if defined(__ANDROID__)
			char v[PROP_VALUE_MAX] = {};
			if (__system_property_get("debug.armsx2.coremap", v) > 0)
				return v[0] != '0';
#endif
			return true;
		}

#if defined(__linux__)
		u32 ReadSysfs(u32 cpu, const char* node)
		{
			char path[128];
			std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/%s", cpu, node);
			u32 v = 0;
			if (std::FILE* f = std::fopen(path, "r"))
			{
				if (std::fscanf(f, "%u", &v) != 1)
					v = 0;
				std::fclose(f);
			}
			return v;
		}

		// The same work on every core: a chain of dependent integer steps with loads from a table that fits any L1
		// and a branch on the data. It stands for the emulator's own kind of work (a JIT's integer code), and its
		// rate is the core's speed at the clock the governor gives a busy thread.
		u64 Loop(std::chrono::steady_clock::duration span)
		{
			alignas(64) static thread_local u32 table[4096];
			for (u32 i = 0; i < 4096; i++)
				table[i] = i * 2654435761u;
			u32 x = 12345, acc = 0;
			u64 n = 0;
			const auto end = std::chrono::steady_clock::now() + span;
			do
			{
				for (u32 k = 0; k < 256; k++)
				{
					x = x * 1664525u + 1013904223u;
					const u32 t = table[(x >> 12) & 4095];
					acc += (t & 1) ? (t >> 3) : (x ^ t);
					table[(acc >> 7) & 4095] ^= x;
				}
				n += 256;
			} while (std::chrono::steady_clock::now() < end);
			static std::atomic<u32> sink;
			sink.store(acc, std::memory_order_relaxed);
			return n;
		}

		// Iterations per millisecond on processor `id`, 0 if the thread could not be put there.
		double MeasureCore(u32 id)
		{
			double best = 0.0;
			std::thread t([id, &best] {
				cpu_set_t set;
				CPU_ZERO(&set);
				CPU_SET(id, &set);
				if (sched_setaffinity(0, sizeof(set), &set) != 0)
					return;
				Loop(std::chrono::milliseconds(40)); // the governor raises the clock of a busy core
				for (int r = 0; r < 4; r++)
				{
					const auto a = std::chrono::steady_clock::now();
					const u64 n = Loop(std::chrono::milliseconds(10));
					const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
					best = std::max(best, static_cast<double>(n) / ms);
				}
			});
			t.join();
			return best;
		}
#endif

		std::string Fingerprint(const std::vector<Core>& cores)
		{
			std::string f = fmt::format("v1 n={}", cores.size());
			for (const Core& c : cores)
				f += fmt::format(" {}:{}:{}", c.id, c.sysfs_capacity, c.max_khz);
#if defined(__linux__)
			// the cores online: a map measured with some cores switched off (a power or thermal service,
			// hotplug) says nothing about them, so it is kept for that same set only
			if (std::FILE* fo = std::fopen("/sys/devices/system/cpu/online", "r"))
			{
				char on[64] = {};
				if (std::fgets(on, sizeof(on), fo))
				{
					std::string o(on);
					while (!o.empty() && (o.back() == '\n' || o.back() == '\r'))
						o.pop_back();
					f += " on=" + o;
				}
				std::fclose(fo);
			}
#endif
#if defined(__linux__)
			utsname u;
			if (uname(&u) == 0)
				f += fmt::format(" rel={}", u.release);
#endif
			return f;
		}

		void AssignTiers(Map& m)
		{
			std::vector<u32> order;
			for (u32 i = 0; i < m.cores.size(); i++)
				if (m.cores[i].speed)
					order.push_back(i);
			std::sort(order.begin(), order.end(), [&m](u32 a, u32 b) { return m.cores[a].speed > m.cores[b].speed; });
			u32 tier = 0, top = 0;
			for (u32 i : order)
			{
				Core& c = m.cores[i];
				if (top == 0)
					top = c.speed;
				else if (c.speed * 100 < top * 87)
				{
					tier++;
					top = c.speed;
				}
				c.tier = tier;
			}
			m.tiers = order.empty() ? 0 : tier + 1;
		}

		void Build()
		{
			if (!Enabled())
				return;
#if defined(__linux__)
			const long n = sysconf(_SC_NPROCESSORS_CONF);
			if (n <= 0)
				return;
			Map m;
			m.cores.resize(static_cast<size_t>(n));
			for (u32 i = 0; i < m.cores.size(); i++)
				m.cores[i] = {i, ReadSysfs(i, "cpu_capacity"), ReadSysfs(i, "cpufreq/cpuinfo_max_freq"), 0, 0};
			const std::string fp = Fingerprint(m.cores);
			const std::string file = s_cache_dir.empty() ? std::string() : Path::Combine(s_cache_dir, "coremap.txt");

			if (!file.empty())
			{
				if (std::optional<std::string> text = FileSystem::ReadFileToString(file.c_str()))
				{
					const size_t nl = text->find('\n');
					if (nl != std::string::npos && text->compare(0, nl, fp) == 0)
					{
						const char* p = text->c_str() + nl + 1;
						bool ok = true;
						for (Core& c : m.cores)
						{
							char* e = nullptr;
							c.speed = static_cast<u32>(std::strtoul(p, &e, 10));
							ok &= (e != p);
							p = e;
						}
						m.from_cache = ok;
					}
				}
			}
			if (!m.from_cache)
			{
				const auto a = std::chrono::steady_clock::now();
				std::vector<double> rate(m.cores.size(), 0.0);
				double best = 0.0;
				for (u32 i = 0; i < m.cores.size(); i++)
					best = std::max(best, rate[i] = MeasureCore(i));
				if (best <= 0.0)
					return;
				for (u32 i = 0; i < m.cores.size(); i++)
					m.cores[i].speed = static_cast<u32>(rate[i] / best * 1024.0 + 0.5);
				m.measure_ms = static_cast<u32>(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
				// a core that could not be measured (offline): this map is used now but never saved
				bool whole = true;
				for (double r : rate)
					whole &= r > 0.0;
				s_unsaved = whole;
			}
			AssignTiers(m);
			m.valid = m.tiers > 0;
			std::string line;
			for (const Core& c : m.cores)
				line += fmt::format(" {}:{}/t{}", c.id, c.speed, c.tier);
			Console.WriteLn(fmt::format("CoreMap: {} cores, {} tiers ({}):{}", m.cores.size(), m.tiers,
				m.from_cache ? std::string("from cache") : fmt::format("measured in {} ms", m.measure_ms), line));
			s_map = std::move(m);
			s_fingerprint = fp;
			if (s_unsaved)
				Save();
#endif
		}
	} // namespace

	void SetCacheDir(const std::string& dir)
	{
		s_cache_dir = dir;
		// Measured before the folder was known (a settings default asked first): kept now. The cache read is missed
		// only on that one boot.
		if (s_unsaved)
			Save();
	}

	const Map& Get()
	{
		std::call_once(s_once, Build);
		return s_map;
	}

	u32 SpeedOf(u32 id)
	{
		const Map& m = Get();
		return (m.valid && id < m.cores.size()) ? m.cores[id].speed : 0;
	}

	u32 TierSpeedOf(u32 id)
	{
		const Map& m = Get();
		if (!m.valid || id >= m.cores.size() || !m.cores[id].speed)
			return 0;
		u32 top = 0;
		for (const Core& c : m.cores)
			if (c.tier == m.cores[id].tier)
				top = std::max(top, c.speed);
		return top;
	}

	u64 TierMask(u32 t)
	{
		const Map& m = Get();
		u64 mask = 0;
		if (m.valid)
			for (const Core& c : m.cores)
				if (c.tier == t && c.speed && c.id < 64)
					mask |= u64{1} << c.id;
		return mask;
	}
} // namespace CoreMap
