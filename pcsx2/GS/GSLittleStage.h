// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include <atomic>

#include "common/Pcsx2Types.h"
#include "AutoPlace/CoreMap.h"

#include <bit>
#include <cstdio>

#if defined(__ANDROID__)
#include <cstdlib>
#include <sys/system_properties.h>
#include <unistd.h>
#endif

// The GS back stage on the little cores, for phones with at most three cores above the little cluster and at least
// four little ones (Unisoc T618, Helio G85/G99: 2+6; Snapdragon 765: 1+1+6; any 3+5).
//
// There the EE, VU1 and GS threads already fill every core above the little ones, so the GS
// multi-threading split only pays when its back stage (draw translation and the Vulkan backend) goes
// to the idle little cores: measured on an RG405M (T618), GoW2, the GS thread's big-core time fell
// from ~16 to ~9.5 ms a frame with the frame rate unchanged, while the split on the big cores lost
// 2-8%. With four or more faster cores (flagship 1+3+4, 1+5+2, 4+4) a fast core is free for it, and the usual
// placement next to the GS thread applies.
//
// The clusters are told apart by cpu_capacity: some kernels report one cpuinfo_max_freq for every
// core (the RG405M says 2002000 on all eight) while capacity is 1024 big, 544 little.
namespace GSLittleStage
{
	/// The core the GS back stage last woke on (-1 unknown): other little-core work keeps off it.
	inline std::atomic<int> g_back_cpu{-1};

	/// The garland's one budget of little cores: the stages that hold a little core for good besides GS back (garland
	/// 2's record link), so that the pools taking little-core work (EE2's builders) size themselves to what is left.
	inline std::atomic<int> g_extra_stages{0};

	/// The little cores to run the GS back stage on, or 0 when there are four or more faster cores, fewer than
	/// four little ones, all cores alike, or the layout cannot be read. debug.armsx2.gsstage=0 turns it off (Android), =1 forces it.
	/// The slowest cluster whatever its size (set by Mask(); 0 when all cores are alike or unknown).
	inline u64 s_little_any = 0;

	inline u64 Mask()
	{
#if defined(__ANDROID__)
		static const u64 s_mask = [] {
			char v[PROP_VALUE_MAX] = {};
			const bool have_prop = __system_property_get("debug.armsx2.gsstage", v) > 0;
			if (have_prop && v[0] == '0')
				return u64{0};
			const long n = sysconf(_SC_NPROCESSORS_CONF);
			long cap[64] = {};
			long hi = 0, lo = 0;
			// The measured speeds (auto settings, AutoPlace/CoreMap) where there are any, else the kernel's capacity.
			// Both go through tiers: cores within 13% of each other are one cluster, as a measurement is never exact.
			const bool measured = CoreMap::Get().valid;
			for (long i = 0; i < n && i < 64; i++)
			{
				if (measured)
				{
					cap[i] = static_cast<long>(CoreMap::TierSpeedOf(static_cast<u32>(i)));
				}
				else
				{
					char path[96];
					std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpu_capacity", i);
					if (FILE* fp = std::fopen(path, "r"))
					{
						if (std::fscanf(fp, "%ld", &cap[i]) != 1)
							cap[i] = 0;
						std::fclose(fp);
					}
				}
				if (cap[i] <= 0)
					return u64{0};
				hi = (i == 0 || cap[i] > hi) ? cap[i] : hi;
				lo = (i == 0 || cap[i] < lo) ? cap[i] : lo;
			}
			if (hi == lo)
				return u64{0};
			// Little = the slowest cluster; faster = every core above it (big and prime alike).
			u64 faster = 0, little = 0;
			for (long i = 0; i < n && i < 64; i++)
			{
				if (cap[i] == lo)
					little |= u64{1} << i;
				else
					faster |= u64{1} << i;
			}
			s_little_any = little;
			const bool fits = std::popcount(faster) <= 3 && std::popcount(little) >= 4;
			return (fits || (have_prop && v[0] == '1')) ? little : u64{0};
		}();
		return s_mask;
#else
		return 0;
#endif
	}
	/// The little cores EE2's block builders may use: the slowest cluster when it has three or
	/// more cores, whatever the faster ones (unlike Mask(), GS back's rule); 0 otherwise.
	inline u64 BuilderMask();

	/// The cores a garland 2 thread is pinned to: `prop` (a cpu mask, 0 = not pinned, the scheduler places it) when
	/// set, else the little stage's Mask(). Lets the placement be chosen per device without a build.
	inline u64 StageMaskFromProp(const char* prop)
	{
#if defined(__ANDROID__)
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get(prop, v) > 0 && v[0])
			return static_cast<u64>(std::strtoull(v, nullptr, 0));
#else
		(void)prop;
#endif
		return Mask();
	}

	/// more cores, whatever the faster ones (unlike Mask(), GS back's rule); 0 otherwise.
	/// Little cores the emulator's background pools leave to the system: 1 (debug.armsx2.osreserve=0: none).
	inline int OsReserve()
	{
#if defined(__ANDROID__)
		static const int s_reserve = [] {
			char v[PROP_VALUE_MAX] = {};
			return (__system_property_get("debug.armsx2.osreserve", v) > 0 && v[0] == '0') ? 0 : 1;
		}();
		return s_reserve;
#else
		return 0;
#endif
	}

	inline u64 BuilderMask()
	{
		Mask();
		return std::popcount(s_little_any) >= 3 ? s_little_any : u64{0};
	}
} // namespace GSLittleStage
