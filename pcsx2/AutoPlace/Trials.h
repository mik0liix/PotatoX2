// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

#include <string>
#include <vector>

// Auto settings, part 3: a switch whose best value differs between phones is not guessed, it is tried while the game
// runs, and the result is kept per game and GPU.
//
// Each lever has two choices; choice 0 is the default, the one in force while the frames keep up with the screen
// (there a switch could only change how the frames are shown, not how many). When the frames fall behind the screen,
// the levers go to their slow-scene choices: the decided ones, and for the first undecided lever, a trial.
//
// A trial gathers evidence rather than judging once: windows of 60 presents (the first 20 of each not counted, as a
// switch takes a moment to settle) in pairs, default and challenger, the order turned round every pair (A B, B A, ...)
// so that a scene getting heavier or the phone getting hotter counts the same against both. Each pair gives the
// challenger's frame time relative to the default's; a pair whose default window keeps up with the screen tells
// nothing (the scene went light) and is dropped. From six pairs on, the challenger wins when the mean is at least 1.5%
// faster with a t statistic below -3.5, and loses when the t statistic is above 3.5, or after 20 pairs when it is
// above -1 and the mean is under 0.75% faster, or after 60 pairs at all. Replayed over real play traces (GoW2 RG405M,
// GoW1 Helio G80, 2026-12-15), a lever with no effect won 1.7-1.9% of trials and a lever 3% slower 0.2-0.3%, against
// 19-22% and 8-12% for the earlier rule (3 pairs, 2 of 3); one 5% faster won 66-84%, 10% faster 88-96%.
//
// The evidence is kept with the verdict, so a trial left unfinished (the scene went light, the game closed) goes on
// in the next slow scene or the next session. A verdict is not for ever: after 10 sessions of the game the lever is
// tried again (a new driver, a hotter summer, a later part of the game).
namespace AutoPlace
{
	class Trials
	{
	public:
		/// `file`: where the evidence and verdicts are kept (empty: not kept). `key`: the game and GPU they belong to.
		void Reset(const std::string& file, const std::string& key);
		/// Adds a lever with two choices and returns its index. Its saved state, if any, is loaded and counts a session.
		int AddLever(const char* name);
		/// A present happened `frame_ms` after the one before. True when a lever's choice changed: apply Choice().
		bool OnFrame(double frame_ms, double screen_ms);
		int Choice(int lever) const { return m_levers[lever].now; }
		int Levers() const { return static_cast<int>(m_levers.size()); }
		/// What this frame changed in the trials' state, for the log (empty for a trial's own steps).
		const std::string& Note() const { return m_note; }

		static constexpr int kWindow = 60;
		static constexpr int kSettle = 20;
		static constexpr int kExpireSessions = 10;

	private:
		struct Lever
		{
			std::string name;
			int now = 0;      // in force
			int verdict = -1; // slow-scene choice decided (-1: not yet)
			int sessions = 0; // sessions since the verdict
			u32 pairs = 0;    // the evidence: pairs counted, sum and sum of squares of the relative differences
			double sum = 0.0, sumsq = 0.0;
		};

		void SetAll(bool slow);
		void StartTrial();
		void EndWindow(double mean, double screen_ms);
		void AddPair(Lever& l, double base_ms, double chal_ms);
		void Save();

		std::vector<Lever> m_levers;
		std::string m_file, m_key, m_note;
		bool m_slow = false;
		int m_bad = 0, m_good = 0;
		int m_frames = 0;
		double m_sum = 0.0;
		// The trial running: lever (-1 none), pair number (sets the order), which window of the pair, its first mean.
		int m_trial = -1;
		u32 m_pair = 0;
		int m_half = 0;
		double m_first = 0.0;
		u32 m_unsaved = 0;
		bool m_changed = false;
	};
} // namespace AutoPlace
