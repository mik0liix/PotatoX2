// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// Maximum performance mode for a device that cannot hold a game's speed ("Potato mode"). Off by default, and while it is
// off nothing here runs but one test of a flag per vsync.
//
// Turned on, it takes the worst moments the player went through since it was first on (or the present one, when there is
// none yet), plays each again with coarser and coarser settings, and keeps the mildest that holds the game's full speed
// on all of them. The player is put back where they were. While the game then runs and comes late, it is
// made to compute fewer frames where it knows how (see Clock), else a late frame is not drawn,
// and a place that is still slow is remembered for the next setup.
//
// Everything here is the CPU thread's, but for IsOn() and IsSettingUp().

#pragma once

namespace PotatoMode
{
	/// Bench: on whatever the setting (EmuCore/PotatoMode) says. The setup starts at the next vsync.
	void Force(bool on);

	/// Bench: the filler pictures (GS/Renderers/HW/GSFiller.h) 1 on, 0 off, less: as the setting EmuCore/PotatoFiller says.
	void ForceFillers(int on);

	/// Any thread.
	bool IsOn();

	/// While the moments are played over: the player's presses are not for the game. Any thread.
	bool IsSettingUp();

	/// What the setup is doing, for a host that shows something over it: the number of the trial that begins,
	/// kSetupReady when the settings are chosen, kSetupStopped when it ends without that. CPU thread; null: nobody asks.
	constexpr int kSetupReady = -1;
	constexpr int kSetupStopped = 0;
	extern void (*g_on_setup)(int what);

	/// Once per vsync, where the state may be saved and loaded.
	void OnVSync();

	/// The game's own frame rate is being lowered when it is late. CPU thread.
	bool IsPacing();

	/// At a vsync's start: frames the game is behind the limiter (less than 0: ahead).
	void OnLimiter(float late);

	/// After the configuration was rebuilt from the settings, their lock free: reads the switch, puts the mode's values over.
	void OverrideConfig();

	/// Another game, or none: forgets the moments.
	void OnGameChanged();
} // namespace PotatoMode
