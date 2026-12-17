// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

#include <atomic>
#include <chrono>

// The wait map (bench only, DEBUG_ARMSX2_WAITMAP=1 / debug.armsx2.waitmap=1): every time a thread waits for another
// -- a semaphore, a full ring, an empty queue -- the wall time is booked to the waiting thread and the place in the
// code that asked to wait (two return addresses, symbolized offline: tools/q/waitmap.py). Printed every
// WaitMap::kWindowFrames frames: waits and milliseconds per frame. Off, a wait costs one relaxed load.
namespace WaitMap
{
	static constexpr u32 kWindowFrames = 100;

	bool EnabledSlow();
	inline bool Enabled()
	{
		static const bool on = EnabledSlow();
		return on;
	}

	/// Books ns of waiting at the site (ra0, ra1) to the calling thread.
	void Note(const void* ra0, const void* ra1, u64 ns);
	/// Once per emulated frame (any one thread): prints and resets the window every kWindowFrames frames.
	void OnFrame();

	/// Times the scope; only the outermost scope on a thread books (a semaphore inside a timed stall is the stall).
	class Scope
	{
	public:
		__attribute__((always_inline)) Scope(const void* ra0, const void* ra1)
		{
			if (!Enabled()) [[likely]]
				return;
			if (Depth()++ != 0)
				return;
			m_ra0 = ra0;
			m_ra1 = ra1;
			m_t0 = std::chrono::steady_clock::now();
		}
		__attribute__((always_inline)) ~Scope()
		{
			if (!Enabled()) [[likely]]
				return;
			if (--Depth() != 0 || !m_ra0)
				return;
			const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m_t0).count();
			Note(m_ra0, m_ra1, static_cast<u64>(ns));
		}

	private:
		static u32& Depth()
		{
			static thread_local u32 depth = 0;
			return depth;
		}
		const void* m_ra0 = nullptr;
		const void* m_ra1 = nullptr;
		std::chrono::steady_clock::time_point m_t0{};
	};
} // namespace WaitMap

// The caller's return address only: a deeper frame is not safe to read -- JIT code calls in without a frame record.
#define WAITMAP_SCOPE() WaitMap::Scope waitmap_scope_(__builtin_return_address(0), nullptr)
