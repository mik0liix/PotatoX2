// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

#include <atomic>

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

// The state generated code touches as it runs, in one place it reaches from
// one pinned register (x20) with one load or store: the interpreter's cycle
// remainder and wait-loop memory, the break charge, the cycle-rate selector,
// EE2's pending-clear flag and dispatch cache, and a table of the C functions
// it calls. Its owners keep using their own names for these (references).
struct Ee2Ctx
{
	u32 block_cycles;         // the interpreter's cpuBlockCycles (offset 0)
	u32 last_branch_to;       // the interpreter's intLastBranchTo
	Ee2BreakState brk;        // g_ee2Break
	s8 cycle_rate;            // EECycleRate's effective selector
	std::atomic<bool> pending; // EE2: clears queued, leave to RunLoop
	u8 pad[6];
	void* cache;              // EE2's dispatch cache
	void* code_base;          // its code region: the compact cache's entries are offsets in it (loaded with cache by one LDP)
	void* fpu;                // &fpuRegs
	void* vu0;                // &VU0
	void* vmapp;              // &vtlbdata.vmap
	u32 jump_to;              // a register jump's target across its delay slot
	// The return stack (returns as the host's own bl/ret, its return predictor
	// guessing them): a call pushes its return pc and the code that goes on
	// there; a return to that pc takes it with RET. A ring: overflow only loses
	// old entries. rs_top: the top entry's byte offset in rs.
	u32 rs_top;
	struct Ret
	{
		u32 pc; // 1: none
		u32 pad;
		const void* host;
	};
	void* rs_ptr;              // the top entry, kept in x29 while the code runs
	alignas(256) Ret rs[16];   // 256-aligned: x29 wraps by its low byte
	alignas(16) s32 vshift[4]; // {3, 2, 1, 0}: a lane's flag nibble to its MAC position
	alignas(16) u32 venmask[16][4]; // an FMAC's dest field (x = bit 3) as lane masks
	static constexpr u32 kFnSlots = 1024;
	const void* fn[kFnSlots]; // call targets
	// The in-line VU0 FMAC's rare lanes (VuFmacFix): in fs, ft (broadcast),
	// ACC; out the result words, each lane's flag nibble and product sticky.
	alignas(16) u32 vtmp[6][4];
	alignas(16) u32 vsave[16][4]; // v16-v31 across that call
	u64 xsave[4];                 // x5-x8 across that call
};
extern Ee2Ctx g_ee2Ctx;
extern Ee2BreakState& g_ee2Break;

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

	// The branch sides' learning, looked at every so often (the EE thread's event test).
	void LearnTick();

	// Drops every compiled block (intReset, intShutdown, settings changes).
	void Reset();

	// A page fault at host `pc`: if it is one of EE2's fastmem accesses, the
	// site is patched to its page-table path and true returned (retry there).
	bool HandleFault(uptr pc);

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
	// These keep x9-x15 (preserve_most): EE2 calls them with guest registers
	// cached there.
#define EE2_KEEPREGS __attribute__((preserve_most))
	typedef bool EE2_KEEPREGS VuMacroFnT(u32 code);
	using VuMacroFn = VuMacroFnT*;
	// The function for `code`, or null if it is not one of those.
	VuMacroFn LookupVuMacro(u32 code);

	// COP1 ADD.S SUB.S MUL.S C.EQ/LT/LE.S as drop-in replacements for the
	// interpreter's handlers (same reads of cpuRegs.code and fpuRegs, same
	// results and FCR31), or null.
	typedef void EE2_KEEPREGS FpuFastFnT();
	using FpuFastFn = FpuFastFnT*;
	FpuFastFn LookupFpuFast(u32 code);

	// A VU0 macro FMAC (COP2 ADD/SUB/MUL/MADD/MSUB in any form) decoded:
	// kind 0 ADD 1 SUB 2 MUL 3 MADD 4 MSUB; src 0-3 a broadcast lane of ft,
	// 4 the whole ft, 5 I, 6 Q; to_acc for the ACC-destination forms.
	bool DecodeFmac(u32 code, int& kind, int& src, bool& to_acc);
	// The in-line FMAC's rare lanes, exactly: g_ee2Ctx.vtmp in and out.
	void EE2_KEEPREGS VuFmacFix(u32 code);
	// VU0 run up to the EE's cycle (vu0Sync's catch-up), for a busy LQC2/SQC2.
	void VuCatchUp();
	// A handler run behind a register-keeping call (the JIT keeps its state).
	void EE2_KEEPREGS KeepRun(void (*fn)());
} // namespace ee2
