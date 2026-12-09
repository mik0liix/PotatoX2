// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

// EE2: a new EE (R5900) execution engine, written from scratch beside the old
// arm64 recompiler, which it does not touch.
//
// It runs inside the interpreter's provider (Cpu == &intCpu), so every place in
// the emulator that tells the interpreter apart (exceptions, TLB misses,
// cancel/exit, the idle-loop skip) treats it as the interpreter, and its
// results are defined as the interpreter's: the interpreter is the reference
// it is checked against, byte for byte.
//
// What it adds is compiling: a block is one issue-model path (from where
// control arrives up to the next branch's delay slot, a path-ending
// instruction or a page edge). Its cycle charges are worked out once, when the
// block is built, from the same R5900::Issue model the interpreter steps at run
// time, so the two charge every path the same.
namespace ee2
{
	// The engine is selected for this boot (bench switch debug.armsx2.ee2=1 for now).
	bool Enabled();

	// Bench reference: the plain interpreter in the same configuration (debug.armsx2.eeint=1).
	bool BenchForceInterpreter();

	// Drops every compiled block (intReset, intShutdown, settings changes).
	void Reset();

	// Code at [addr, addr + size_words * 4) changed: drop the blocks over it.
	// `addr` may be virtual (COP0 TLB changes) or physical (write protection).
	void Clear(u32 addr, u32 size_words);

	// Runs the booted EE forever; leaves only through the interpreter's
	// fastjmp (exit or cancel).
	[[noreturn]] void RunLoop();
} // namespace ee2
