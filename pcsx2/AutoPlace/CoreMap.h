// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

#include <string>
#include <vector>

// The host's cores as this build measured them, not as a table says (auto settings, part 1).
//
// Every placement rule used to read the kernel's cpu_capacity (or cpuinfo_max_freq), which some kernels leave out,
// set alike on every core, or set from a vendor table that does not match the silicon. Here each core runs the same
// short integer loop, pinned to it, after a warm-up long enough for the frequency governor to raise its clock, and
// the best of a few timed runs is its speed. The speeds are kept per hardware fingerprint (core count, the kernel's
// capacities and maximum clocks, the kernel release) in the cache folder: a new phone or a firmware update measures
// again, any other boot reads the file. Tiers: cores within 13% of the fastest core of their tier are one tier.
//
// Off (DEBUG_ARMSX2_COREMAP=0 / debug.armsx2.coremap=0): Valid() is false and callers keep the kernel's figures.
namespace CoreMap
{
	struct Core
	{
		u32 id = 0;          // the processor number (sched_setaffinity's)
		u32 sysfs_capacity = 0; // the kernel's cpu_capacity, 0 if none
		u32 max_khz = 0;     // cpuinfo_max_freq, 0 if none
		u32 speed = 0;       // measured, the fastest core = 1024
		u32 tier = 0;        // 0 = the fastest tier
	};

	struct Map
	{
		bool valid = false;
		bool from_cache = false;
		u32 measure_ms = 0;
		std::vector<Core> cores; // by processor number
		u32 tiers = 0;
	};

	/// Where the measured speeds are kept (EmuFolders::Cache). Before the first Get(); without it, nothing is kept.
	void SetCacheDir(const std::string& dir);

	/// The map, measured or read on the first call (that call waits for the measurement, a few hundred ms once per
	/// hardware fingerprint).
	const Map& Get();

	/// Measured speed of processor `id` (fastest = 1024), 0 if unknown or the map is off.
	u32 SpeedOf(u32 id);

	/// The speed of processor `id`'s tier (its fastest core's): one figure for every core of a tier, so a rule that
	/// compares capacities sees clusters, not measurement noise. 0 if unknown or the map is off.
	u32 TierSpeedOf(u32 id);

	/// The processors of tier `t` as a mask (first 64 processors), 0 if none.
	u64 TierMask(u32 t);
} // namespace CoreMap
