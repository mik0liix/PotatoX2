// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "common/WaitMap.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <map>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <pthread.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#endif

namespace
{
	struct Cell
	{
		u64 n = 0;
		u64 ns = 0;
	};
	using Key = std::tuple<std::string, const void*, const void*>;

	std::mutex s_lock;
	std::map<Key, Cell> s_cells;
	std::atomic<u32> s_frames{0};

	const std::string& ThreadName()
	{
		static thread_local std::string name;
		if (name.empty())
		{
			char buf[32] = {};
#if !defined(_WIN32)
			pthread_getname_np(pthread_self(), buf, sizeof(buf));
#endif
			name = buf[0] ? buf : "?";
			for (char& c : name)
				if (c == ' ')
					c = '_';
		}
		return name;
	}

	std::string Where(const void* ra)
	{
		if (!ra)
			return "-";
		char buf[160];
#if !defined(_WIN32)
		Dl_info info = {};
		if (dladdr(ra, &info) && info.dli_fname)
		{
			const char* base = std::strrchr(info.dli_fname, '/');
			// -4: the call instruction, not the one after it.
			std::snprintf(buf, sizeof(buf), "%s+0x%zx", base ? base + 1 : info.dli_fname,
				static_cast<size_t>(static_cast<const char*>(ra) - static_cast<const char*>(info.dli_fbase) - 4));
			return buf;
		}
#endif
		std::snprintf(buf, sizeof(buf), "%p", ra);
		return buf;
	}

	void Print(const char* line)
	{
		std::fprintf(stderr, "%s\n", line);
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_INFO, "ARMSX2WAIT", "%s", line);
#endif
	}
} // namespace

bool WaitMap::EnabledSlow()
{
	const char* e = std::getenv("DEBUG_ARMSX2_WAITMAP");
	bool on = e && *e == '1';
#if defined(__ANDROID__)
	char v[PROP_VALUE_MAX] = {};
	if (__system_property_get("debug.armsx2.waitmap", v) > 0)
		on = v[0] == '1';
#endif
	return on;
}

void WaitMap::Note(const void* ra0, const void* ra1, u64 ns)
{
	const std::string& name = ThreadName();
	std::lock_guard<std::mutex> lock(s_lock);
	Cell& c = s_cells[Key(name, ra0, ra1)];
	c.n++;
	c.ns += ns;
}

void WaitMap::OnFrame()
{
	if (!Enabled())
		return;
	const u32 f = s_frames.fetch_add(1, std::memory_order_relaxed) + 1;
	if (f % kWindowFrames != 0)
		return;

	std::vector<std::pair<Key, Cell>> cells;
	{
		std::lock_guard<std::mutex> lock(s_lock);
		cells.assign(s_cells.begin(), s_cells.end());
		s_cells.clear();
	}
	std::sort(cells.begin(), cells.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	char line[512];
	std::snprintf(line, sizeof(line), "WAITMAP: window frames=%u..%u sites=%zu", f - kWindowFrames, f, cells.size());
	Print(line);
	const double frames = kWindowFrames;
	for (const auto& [key, c] : cells)
	{
		std::snprintf(line, sizeof(line), "WAITMAP: %-16s %8.2f ms/f %8.1f n/f  %s <- %s", std::get<0>(key).c_str(),
			static_cast<double>(c.ns) / 1e6 / frames, static_cast<double>(c.n) / frames, Where(std::get<1>(key)).c_str(),
			Where(std::get<2>(key)).c_str());
		Print(line);
	}
}
