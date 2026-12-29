// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// What the GsKickBench stopwatches share. See gs_kick_convert_tests.cpp for the
// switches they read from the environment.

#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>

inline int BenchEnv(const char* name, int otherwise)
{
	const char* const e = std::getenv(name);
	return (e && *e) ? std::atoi(e) : otherwise;
}

// The core's clock in GHz, or 0 where it cannot be read.
inline double BenchClock(int cpu)
{
	char path[96];
	std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
	double khz = 0;
	if (std::FILE* const f = std::fopen(path, "r"))
	{
		if (std::fscanf(f, "%lf", &khz) != 1)
			khz = 0;
		std::fclose(f);
	}
	return khz / 1e6;
}

// Goes to the core KICK_BENCH_CPU names, if any. Returns the core it is on.
inline int BenchStayOnCore()
{
	if (const int cpu = BenchEnv("KICK_BENCH_CPU", -1); cpu >= 0)
	{
		cpu_set_t set;
		CPU_ZERO(&set);
		CPU_SET(cpu, &set);
		if (sched_setaffinity(0, sizeof(set), &set) != 0)
			std::printf("KICKBENCH cannot stay on core %d: %s\n", cpu, std::strerror(errno));
	}
	return sched_getcpu();
}

struct BenchNumbers
{
	double fresh, old, diff, error;
};

// slice(0) is a turn of the new side, slice(1) of the old one: new, old, old, new, `quads` times.
template <typename Slice>
BenchNumbers BenchQuads(const Slice& slice, int quads)
{
	double sum[2] = {}, diff = 0, diff2 = 0;
	for (int q = 0; q < quads; q++)
	{
		const double a0 = slice(0), b0 = slice(1), b1 = slice(1), a1 = slice(0);
		sum[0] += a0 + a1;
		sum[1] += b0 + b1;
		const double d = (a0 + a1 - b0 - b1) / 2;
		diff += d;
		diff2 += d * d;
	}
	const double n = quads, mean = diff / n;
	return {sum[0] / (2 * n), sum[1] / (2 * n), mean, std::sqrt(std::max(0.0, (diff2 / n - mean * mean) / (n - 1)))};
}
