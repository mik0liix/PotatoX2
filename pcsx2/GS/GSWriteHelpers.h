// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

// Helpers on the little cores for the block-aligned part of a host-to-local image upload.
//
// The aligned part writes whole bsx x bsy blocks, a row of blocks at a time; different block rows are different
// blocks, so the rows can be written in any order and on any thread. Run() cuts the rows into chunks, wakes the
// helpers, and claims chunks itself as well: the GS thread never sits idle, and when no helper is awake in time it
// writes every chunk itself, the same bytes in the same places as before. It returns once every chunk is written.
//
// Helpers keep spinning a short while after a job, because uploads come in bursts within a frame; then they sleep.
namespace GSWriteHelpers
{
	using RowsFn = void (*)(void* ctx, int first_row, int rows);

	/// True when the helpers are running. Off unless enabled (debug.armsx2.wihelp=N on Android, N helpers, 0 off).
	bool Enabled();

	/// Minimum bytes for an upload to be shared; smaller ones are written by the caller alone.
	int MinBytes();

	/// Writes rows [0, rows) with fn, in chunks of `granule` rows (the block height), helpers taking chunks too.
	void Run(RowsFn fn, void* ctx, int rows, int granule);
} // namespace GSWriteHelpers
