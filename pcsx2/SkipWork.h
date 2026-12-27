// SPDX-FileCopyrightText: 2026 ARMSX2 contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

/// Potato mode, games it is known for: on a frame that is dropped the game does not do the work of drawing it either.
/// All of it on the CPU thread, with the EE between two blocks.
namespace SkipWork
{
	/// Each vsync, before the frame is decided on: follows the game, a loaded state, and dropping being switched on and off.
	void OnVSync();

	bool IsOn();

	/// The picture the game prepared last was left out: nothing of it is there to be drawn or shown.
	bool WasLeftOut();

	/// Whether the next picture it begins to prepare is to be left out.
	void LeaveOutNext(bool leave_out);

	/// While one lives, the game's code in memory is the game's own: for a savestate.
	struct Original
	{
		Original();
		~Original();
	};
} // namespace SkipWork
