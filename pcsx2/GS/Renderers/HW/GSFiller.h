// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Common/GSDevice.h"

#include <atomic>
#include <memory>

/// Filler pictures. Where the device cannot give the game all its frames, a picture stays on the screen for several vsyncs.
/// On the later ones the GPU shows it moved on the way the world on it was moving, one motion for the whole picture, so that
/// straight lines stay straight. The game computes nothing for it. The status bar does not move: the world is taken before the
/// game lays it on top. Where the motion is not certain nothing is shown and the picture stays, as without this.
namespace GSFiller
{
	/// 0: off. n: shown on the n-th vsync that brings no new picture. Any thread.
	extern std::atomic<int> g_at;

	/// GS thread, before a draw into a target as large as the display. `clears`: a new scene starts. `overlay`: a small
	/// textured draw that neither tests nor writes depth.
	void SeeDraw(GSTexture* rt, const GSTexture* from, bool clears, bool overlay, bool whole);

	/// GS thread, outside the present: a new picture is about to be shown.
	void NewPicture(GSTexture* picture, const GSVector4& src_uv, const GSVector4& draw_rect);

	/// GS thread: a vsync without a new picture. True if a filler is to be shown now with Show.
	bool Repeat();
	void Show();

	/// GS thread. The device is going away, or the fillers were turned off: textures, thread and what was measured go.
	void Release();
	bool HoldsAnything();
} // namespace GSFiller
