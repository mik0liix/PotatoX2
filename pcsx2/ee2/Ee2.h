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
// Armed by EE2 around a handler call: the charge for breaking the path there,
// which an exception (cpuException -> intIssuePathBreak) adds instead of the
// interpreter's own (EE2 keeps that state empty outside branches). The JIT
// writes both words with one store pair.
struct Ee2BreakState
{
	u32 armed;
	u32 charge;
};
extern Ee2BreakState g_ee2Break;

namespace ee2
{
	// The engine is selected for this boot (bench switch debug.armsx2.ee2=1 for now).
	bool Enabled();
	// The event test at a branch only once an event is due (cycle has reached
	// nextEventCycle), the way the recompiler tests, instead of the
	// interpreter's at every branch. On under EE2; debug.armsx2.eeint=2 gives the
	// plain interpreter the same rule, as EE2's byte-exact reference.
	bool GateEventTests();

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

	// A VU0 macro FMAC instruction (COP2 ADD/SUB/MUL/MADD/MSUB, any form), or an
	// EE<->VU0 transfer (QMFC2 QMTC2 CFC2 LQC2 SQC2), as one C++ call
	// (Ee2Vu.cpp). Returns false, having done nothing, when VU0 is busy (or an
	// LQC2/SQC2 address is not plain memory): the interpreter's handler must
	// run then. QMFC2 and CFC2 write GPR rt in cpuRegs.
	using VuMacroFn = bool (*)(u32 code);
	// The function for `code`, or null if it is not one of those.
	VuMacroFn LookupVuMacro(u32 code);

	// COP1 ADD.S SUB.S MUL.S C.EQ/LT/LE.S as drop-in replacements for the
	// interpreter's handlers (same reads of cpuRegs.code and fpuRegs, same
	// results and FCR31), or null.
	using FpuFastFn = void (*)();
	FpuFastFn LookupFpuFast(u32 code);
} // namespace ee2
