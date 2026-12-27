// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "R5900OpcodeTables.h"
#include "R5900IssueModel.h"
#include "VMManager.h"
#include "Elfheader.h"
#include "Cache.h"
#include "EECycleRate.h"
#include "ee_divtrace.h"
#include "no-jit-improvements.h"

#include "DebugTools/Breakpoints.h"

#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "fmt/format.h"
#include <string>
#include <unordered_map>
#include <vector>
#include "common/FastJmp.h"

#include <float.h>

using namespace R5900;		// for OPCODE and OpcodeImpl

extern int vu0branch, vu1branch;

static int branch2 = 0;
static u32 cpuBlockCycles = 0;		// 3 bit fixed point version of cycle count

// The issue model's state for the path being executed. Every instruction is
// charged what it adds to the path (R5900::Issue::Step) as it runs; where the
// path leaves, its exit is charged and the state starts over.
static R5900::Issue::State s_issue;

// Eighths of a cycle per model cycle: one cycle, two with dual issue off
// (Config.DIE clear), as every charge has been.
extern u32 g_vu1_programs; // MTVU.cpp
extern std::atomic<int> g_drop_level; // GS.cpp
bool g_split_skip = false; // MTGS.cpp
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
#include <chrono>
namespace SplitLab
{
	// A TRIAL, off unless debug.armsx2.split is set, for Dragon Ball Z Sparking! Meteor (SLPS-25815) only: on a dropped frame the
	// game does not do the work of drawing it either. It patches the game's code in memory, so no savestate should be written
	// while it is on. Also the runner's tools it was found with: who calls whom in the game and what each costs.
	struct Frame { u32 func, ret, sp; u64 start, child; };
	struct Stack { u32 sp; u64 n; std::vector<Frame> f; };
	struct Fn { u64 calls, incl, self; };
	static std::vector<Stack> s_stacks;
	static size_t s_cur = 0;
	static std::unordered_map<u32, Fn> s_fn;
	static std::unordered_map<u64, Fn> s_edge;
	static std::string s_path;
	static int s_from = 0, s_to = 0, s_vsync = 0;
	static bool s_on = false;

	static Stack& Pick(u32 sp)
	{
		for (size_t i = 0; i < s_stacks.size(); i++)
			if (std::abs(static_cast<s32>(s_stacks[i].sp - sp)) < 0x4000)
			{
				s_cur = i;
				s_stacks[i].sp = sp;
				return s_stacks[i];
			}
		s_stacks.push_back({sp, 0, {}});
		s_cur = s_stacks.size() - 1;
		return s_stacks.back();
	}
	void Call(u32 func, u32 ret, u32 sp)
	{
		Stack& s = Pick(sp);
		if (s.f.size() > 400)
			s.f.clear();
		s.f.push_back({func, ret, sp, s.n, 0});
	}
	void Return(u32 to, u32 sp)
	{
		Stack& s = Pick(sp);
		size_t i = s.f.size();
		while (i > 0 && !(s.f[i - 1].ret == to && s.f[i - 1].sp == sp))
			i--;
		if (i == 0)
			return;
		while (s.f.size() >= i)
		{
			const Frame x = s.f.back();
			s.f.pop_back();
			const u64 incl = s.n - x.start;
			Fn& fn = s_fn[x.func];
			fn.calls++;
			fn.self += incl - std::min(incl, x.child);
			if (std::none_of(s.f.begin(), s.f.end(), [&](const Frame& y) { return y.func == x.func; }))
				fn.incl += incl;
			Fn& e = s_edge[(static_cast<u64>(s.f.empty() ? 0 : s.f.back().func) << 32) | x.func];
			e.calls++;
			e.incl += incl;
			if (!s.f.empty())
				s.f.back().child += incl;
		}
	}
	// EERUNNER_SKIP=<function hex>:<mask>[,...]: every call of it goes through a stub in memory the game does not use; the stub
	// counts and returns at once while (count & mask) != 0. EERUNNER_RAM=<path>:<vsync>: the EE's memory at that vsync.
	static constexpr u32 kStub = 0x000FE000, kFlag = 0x000FC03C;
	static void Skips()
	{
		if (s_vsync == 2 && std::getenv("EERUNNER_DROP"))
			g_drop_level.store(std::atoi(std::getenv("EERUNNER_DROP")));
		if (s_vsync == 2)
		{
			const char* e = std::getenv("EERUNNER_SKIP");
			u32 at = kStub;
			while (e && *e)
			{
				u32 func = 0, mask = 1;
				if (std::sscanf(e, "%x:%u", &func, &mask) < 1)
					break;
				const u32 count = at - 0x2000 + 0x3c; // on a page without code: a write beside the stub has it compiled again each time
				u32* const w = reinterpret_cast<u32*>(eeMem->Main + at);
				const u32 code[] = {0x3c180000 | ((count + 0x8000) >> 16), 0x8f190000 | (count & 0xffff), 0x27390001, 0xaf190000 | (count & 0xffff),
					0x33390000 | mask, 0x17200003, 0, 0x08000000 | (func >> 2), 0, 0x03e00008, 0x00001025};
				// (the branch goes to jr ra; its slot clears v0)
				u32 c2[12];
				std::copy(std::begin(code), std::end(code), c2);
				std::copy(c2, c2 + 11, w);
				*reinterpret_cast<u32*>(eeMem->Main + count) = std::getenv("EERUNNER_PHASE") ? std::atoi(std::getenv("EERUNNER_PHASE")) : 0;
				Cpu->Clear(at, 16);
				int sites = 0;
				u32* const ram = reinterpret_cast<u32*>(eeMem->Main);
				for (u32 a = 0x100000; a < 0x400000; a += 4)
				{
					if (ram[a / 4] == (0x0c000000 | (func >> 2)))
					{
						ram[a / 4] = 0x0c000000 | (at >> 2);
						Cpu->Clear(a, 1);
						sites++;
					}
				}
				Console.WriteLn(fmt::format("SPLITLAB skip {:x} mask {} sites {}", func, mask, sites));
				at += 0x40;
				e = std::strchr(e, ',');
				if (e)
					e++;
			}
		}
		if (const char* e = std::getenv("EERUNNER_RAM"))
		{
			char path[256] = {};
			int v = 0;
			if (std::sscanf(e, "%255[^:]:%d", path, &v) == 2 && v == s_vsync)
				if (std::FILE* o = std::fopen(path, "wb"))
				{
					std::fwrite(eeMem->Main, 1, 0x2000000, o);
					std::fclose(o);
				}
		}
		static u32 programs = 0;
		static const bool say = std::getenv("EERUNNER_SAY") != nullptr;
		if (say)
		{
			u64 n = 0;
			for (const Stack& s : s_stacks)
				n += s.n;
			Console.WriteLn(fmt::format("SPLITLAB vsync {} vu1 {} ee {} count {}", s_vsync, g_vu1_programs - programs, n, *reinterpret_cast<u32*>(eeMem->Main + kStub - 0x2000 + 0x3c)));
		}
		programs = g_vu1_programs;
	}

	// In the app, live: debug.armsx2.split 0 plain, 1 every other frame dropped, 2 and the game does not prepare it, 9 the three in turn.
	// The stubs ask a word that MTGS.cpp's DecideDrop writes.
	static void Live()
	{
#ifdef __ANDROID__
		static int mode = -1, shown = 0;
		static u32 n = 0, first_site = 0, drops = 0;
		static auto t0 = std::chrono::steady_clock::now();
		static const u32 funcs[] = {0x115950, 0x12ccc8, 0x115de0, 0x102708, 0x10ff40, 0x258eb8};
		if ((n++ % 30) == 0)
		{
			char v[92] = {};
			mode = __system_property_get("debug.armsx2.split", v) > 0 ? std::atoi(v) : -1;
		}
		if (mode < 0)
			return;
		u32* const ram = reinterpret_cast<u32*>(eeMem->Main);
		if ((n % 30) == 1 && (first_site == 0 || ram[first_site / 4] == (0x0c000000 | (funcs[0] >> 2))))
		{
			int sites = 0;
			for (size_t i = 0; i < std::size(funcs); i++)
			{
				const u32 at = kStub + static_cast<u32>(i) * 0x40;
				// lui t8; lw t9; bnez t9 -> jr ra; j func; jr ra with v0 = 0
				const u32 flag = kFlag;
				const u32 code[] = {0x3c180000 | ((flag + 0x8000) >> 16), 0x8f190000 | (flag & 0xffff), 0x17200003, 0, 0x08000000 | (funcs[i] >> 2), 0, 0x03e00008, 0x00001025};
				for (u32 a = 0x100000; a < 0x400000; a += 4)
					if (ram[a / 4] == (0x0c000000 | (funcs[i] >> 2)))
					{
						if (sites == 0)
							std::copy(std::begin(code), std::end(code), ram + at / 4);
						if (i == 0 && sites == 0)
							first_site = a;
						ram[a / 4] = 0x0c000000 | (at >> 2);
						Cpu->Clear(a, 1);
						sites++;
					}
				std::copy(std::begin(code), std::end(code), ram + at / 4);
				Cpu->Clear(at, 8);
			}
			Console.WriteLn(fmt::format("SPLIT sites {} first {:x}", sites, first_site));
		}
		if ((n % 420) == 0)
		{
			const auto t = std::chrono::steady_clock::now();
			const double s = std::chrono::duration<double>(t - t0).count();
			t0 = t;
			Console.WriteLn(fmt::format("SPLIT mode {} speed {:.1f}% programs {}", shown, 42000.0 / s / 59.94, g_vu1_programs - drops));
			drops = g_vu1_programs;
			shown = mode >= 10 ? mode - 10 : mode >= 8 ? (shown + 1) % 3 : mode; // 8: in turn and without the speed limit; 10-12: one, without
			if (mode == 8 || mode >= 10)
				VMManager::SetLimiterMode(LimiterModeType::Unlimited);
			g_drop_level.store(shown > 0 ? 2 : 0);
			g_split_skip = shown == 2 && first_site != 0;
		}
#endif
	}

	void OnVSync()
	{
		Live();
		if (s_vsync == 0)
		{
			if (const char* e = std::getenv("EERUNNER_PROF"))
			{
				char path[256] = {};
				if (std::sscanf(e, "%255[^:]:%d:%d", path, &s_from, &s_to) == 3)
					s_path = path;
			}
		}
		s_vsync++;
		Skips();
		if (s_path.empty())
			return;
		if (s_vsync == s_from)
		{
			s_on = true;
			s_fn.clear();
			s_edge.clear();
			for (Stack& s : s_stacks)
				s.n = 0, s.f.clear();
		}
		if (s_vsync == s_to)
		{
			s_on = false;
			if (std::FILE* o = std::fopen(s_path.c_str(), "w"))
			{
				u64 all = 0;
				for (const Stack& s : s_stacks)
				{
					all += s.n;
					std::fprintf(o, "S %x %llu\n", s.sp, static_cast<unsigned long long>(s.n));
				}
				std::fprintf(o, "A %llu %d\n", static_cast<unsigned long long>(all), s_to - s_from);
				for (const auto& [k, v] : s_fn)
					std::fprintf(o, "F %x %llu %llu %llu\n", k, static_cast<unsigned long long>(v.calls), static_cast<unsigned long long>(v.incl), static_cast<unsigned long long>(v.self));
				for (const auto& [k, v] : s_edge)
					std::fprintf(o, "E %x %x %llu %llu\n", static_cast<u32>(k >> 32), static_cast<u32>(k), static_cast<unsigned long long>(v.calls), static_cast<unsigned long long>(v.incl));
				std::fclose(o);
				Console.WriteLn("SPLITLAB profile written");
			}
		}
	}
} // namespace SplitLab

static __fi u32 intIssueEighths()
{
	return 8 * (2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1));
}

static __fi void intIssueStep(u32 pc, u32 code)
{
	const u32 cost = R5900::Issue::Step(s_issue, pc, code);
	if (SplitLab::s_on && !SplitLab::s_stacks.empty())
		SplitLab::s_stacks[SplitLab::s_cur].n += cost;
	cpuBlockCycles += cost * intIssueEighths();
}

static void intIssueEndPath(R5900::Issue::Exit exit)
{
	cpuBlockCycles += R5900::Issue::EndCost(s_issue, exit) * intIssueEighths();
	R5900::Issue::Reset(s_issue);
}

void intIssueLikelyNotTaken()
{
	intIssueEndPath(R5900::Issue::Exit::LikelyNotTaken);
}

// An exception (cpuException -> here) ends the path where it is.
void intIssuePathBreak()
{
	intIssueEndPath(R5900::Issue::Exit::None);
}
static std::string disOut;
static bool intExitExecution = false;
// An exit asked from another thread (the Android pause/stop JNI calls Cpu->ExitExecution from
// the UI thread): only this flag, taken at the next event test on the CPU thread. Jumping to
// intJmpBuf there would run that thread on the CPU thread's stack.
static std::atomic<bool> intExitRequested{false};
static fastjmp_buf intJmpBuf;
static u32 intLastBranchTo = 0;

void intEventTest();

// Charge raw block cycles for a syscall handler the interpreter
// SKIPPED (FlushCache/iFlushCache under g_skip_flushcache_syscall), mirroring the
// JIT's recSYSCALL `s_nBlockCycles += 5650`. cpuBlockCycles is the same 3-bit
// fixed-point accumulator as the JIT's s_nBlockCycles with identical scaling
// (intUpdateCPUCycles == scaleblockcycles_calculation), so adding the same raw
// constant keeps the cycle-derived hardware (EE timers) in lockstep across the
// skip. Gated entirely by the caller; no effect in production.
void intChargeSkippedHandlerCycles(u32 raw_block_cycles)
{
	cpuBlockCycles += raw_block_cycles;
}

void intUpdateCPUCycles()
{
	const bool lowcycles = (cpuBlockCycles <= 40);
	const s8 cyclerate = EECycleRate::GetEffective();
	u32 scale_cycles = 0;

	if (cyclerate == 0 || lowcycles || cyclerate < -99 || cyclerate > 3)
		scale_cycles = cpuBlockCycles >> 3;

	else if (cyclerate > 1)
		scale_cycles = cpuBlockCycles >> (2 + cyclerate);

	else if (cyclerate == 1)
		scale_cycles = (cpuBlockCycles >> 3) / 1.3f; // Adds a mild 30% increase in clockspeed for value 1.

	else if (cyclerate == -1) // the mildest value.
		// These values were manually tuned to yield mild speedup with high compatibility
		scale_cycles = (cpuBlockCycles <= 80 || cpuBlockCycles > 168 ? 5 : 7) * cpuBlockCycles / 32;

	else
		scale_cycles = ((5 + (-2 * (cyclerate + 1))) * cpuBlockCycles) >> 5;

	// Ensure block cycle count is never less than 1.
	cpuRegs.cycle += (scale_cycles < 1) ? 1 : scale_cycles;

#ifdef PCSX2_RECOMPILER_TESTS
	const u32 raw_before = cpuBlockCycles;
#endif

	if (cyclerate > 1)
	{
		cpuBlockCycles &= (0x1 << (cyclerate + 2)) - 1;
	}
	else
	{
		cpuBlockCycles &= 0x7;
	}

#ifdef PCSX2_RECOMPILER_TESTS
	// Test hook: every charge scaled by (1024 + extra) / 1024, the fraction
	// carried from one charge to the next, as the recompiler's hook does.
	if (const u32 extra = R5900::Issue::g_testExtraPer1024)
	{
		static u64 s_acc = 0;
		s_acc += static_cast<u64>(raw_before - cpuBlockCycles) * extra;
		cpuRegs.cycle += s_acc >> 13;
		s_acc &= 0x1FFF;
	}
#endif
}

#ifdef PCSX2_RECOMPILER_TESTS
// Test-only counterpart of recEeScaleBlockCyclesForTest: the interpreter keeps
// its own hand-written copy of the same seven formulas, so the characterization
// table drives both and requires them to agree. Restores cpuBlockCycles and
// cpuRegs.cycle.
u32 intScaleBlockCyclesForTest(u32 raw_block_cycles, u32* out_remainder)
{
	const u32 saved_block = cpuBlockCycles;
	const u32 saved_cycle = cpuRegs.cycle;
	cpuBlockCycles = raw_block_cycles;
	intUpdateCPUCycles();
	const u32 charge = cpuRegs.cycle - saved_cycle;
	if (out_remainder)
		*out_remainder = cpuBlockCycles;
	cpuBlockCycles = saved_block;
	cpuRegs.cycle = saved_cycle;
	return charge;
}
#endif

// These macros are used to assemble the repassembler functions

void intBreakpoint(bool memcheck)
{
	const u32 pc = cpuRegs.pc;
 	if (CBreakPoints::CheckSkipFirst(BREAKPOINT_EE, pc) != 0)
	{
		CBreakPoints::ClearSkipFirst(BREAKPOINT_EE);
		return;
	}

	if (!memcheck)
	{
		auto cond = CBreakPoints::GetBreakPointCondition(BREAKPOINT_EE, pc);
		if (cond && !cond->Evaluate())
			return;

		if(!CBreakPoints::HandleBreakpointHit(BREAKPOINT_EE, pc))
			return;
	}

	CBreakPoints::SetBreakpointTriggered(true, BREAKPOINT_EE);
	VMManager::SetPaused(true);
	Cpu->ExitExecution();
}

void intMemcheck(u32 op, u32 bits, bool store)
{
	// compute accessed address
	u32 start = cpuRegs.GPR.r[(op >> 21) & 0x1F].UL[0];
	if (static_cast<s16>(op) != 0)
		start += static_cast<s16>(op);
	if (bits == 128)
		start &= ~0x0F;

	start = standardizeBreakpointAddress(start);
	const u32 end = start + bits/8;

	const auto checks = CBreakPoints::GetMemChecks(BREAKPOINT_EE);
	for (size_t i = 0; i < checks.size(); i++)
	{
		const auto& check = checks[i];

		if (check.result == 0)
			continue;
		if ((check.memCond & MEMCHECK_WRITE) == 0 && store)
			continue;
		if ((check.memCond & MEMCHECK_READ) == 0 && !store)
			continue;

		if (check.hasCond)
		{
			if (!check.cond.Evaluate())
				continue;
		}

		if (start < check.end && check.start < end)
			intBreakpoint(true);
	}
}

void intCheckMemcheck()
{
	const u32 pc = cpuRegs.pc;
	const int needed = isMemcheckNeeded(pc);
	if (needed == 0)
		return;

	const u32 op = memRead32(needed == 2 ? pc + 4 : pc);
	const OPCODE& opcode = GetInstruction(op);

	const bool store = (opcode.flags & IS_STORE) != 0;
	switch (opcode.flags & MEMTYPE_MASK)
	{
		case MEMTYPE_BYTE:
			intMemcheck(op, 8, store);
			break;
		case MEMTYPE_HALF:
			intMemcheck(op, 16, store);
			break;
		case MEMTYPE_WORD:
			intMemcheck(op, 32, store);
			break;
		case MEMTYPE_DWORD:
			intMemcheck(op, 64, store);
			break;
		case MEMTYPE_QWORD:
			intMemcheck(op, 128, store);
			break;
	}
}

static void execI()
{
	// execI is called for every instruction so it must remains as light as possible.
	// If you enable the next define, Interpreter will be much slower (around
	// ~4fps on 3.9GHz Haswell vs ~8fps (even 10fps on dev build))
	// Extra note: due to some cycle count issue PCSX2's internal debugger is
	// not yet usable with the interpreter
//#define EXTRA_DEBUG
#if defined(EXTRA_DEBUG) || defined(PCSX2_DEVBUILD)
	// check if any breakpoints or memchecks are triggered by this instruction
	if (isBreakpointNeeded(cpuRegs.pc))
		intBreakpoint(false);

	intCheckMemcheck();

	CBreakPoints::CommitClearSkipFirst(BREAKPOINT_EE);
#endif

	const u32 pc = cpuRegs.pc;
	// We need to increase the pc before executing the memRead32. An exception could appears
	// and it expects the PC counter to be pre-incremented
	cpuRegs.pc += 4;

	// interprete instruction
	cpuRegs.code = memRead32( pc );

	const OPCODE& opcode = GetCurrentInstruction();
#if 0
	static long int runs = 0;
	//use this to find out what opcodes your game uses. very slow! (rama)
	runs++;
	 //leave some time to startup the testgame
	if (runs > 1599999999)
	{
		 //find all opcodes beginning with "L"
		if (opcode.Name[0] == 'L')
		{
			Console.WriteLn ("Load %s", opcode.Name);
		}
	}
#endif

#if 0
	static long int print_me = 0;
	// Based on cycle
	// if ( cpuRegs.cycle > 0x4f24d714 )
	// Or dump from a particular PC (useful to debug handler/syscall)
	if (pc == 0x80000000)
	{
		print_me = 2000;
	}
	if (print_me)
	{
		print_me--;
		disOut.clear();
		disR5900Fasm(disOut, cpuRegs.code, pc);
		CPU_LOG( disOut.c_str() );
	}
#endif


	intIssueStep(pc, cpuRegs.code);

	opcode.interpret();

#ifdef PCSX2_RECOMPILER_TESTS
	// One sample per retired instruction (including branch delay slots, which also
	// flow through execI). cpuRegs.pc now points at the next instruction to execute,
	// so a sample with pc=X is "architectural state just before executing X" — the
	// same point the JIT block hook captures for block entry X. Off unless
	// ee_divtrace::g_enabled was set for this frame (single relaxed load otherwise).
	// Test-hook only — release builds drop the per-instruction probe entirely.
	if (ee_divtrace::g_enabled.load(std::memory_order_relaxed))
		ee_divtrace::RecordSample(cpuRegs.pc);
#endif
}

static bool execCachedI(u32 pc, u32 code, const OPCODE& opcode)
{
	// A previous instruction can redirect execution without using an opcode
	// marked as a branch (for example, an exception). Stop at that boundary.
	if (cpuRegs.pc != pc)
		return false;

	cpuRegs.pc = pc + 4;
	cpuRegs.code = code;
	intIssueStep(pc, code);
	opcode.interpret();

#ifdef PCSX2_RECOMPILER_TESTS
	if (ee_divtrace::g_enabled.load(std::memory_order_relaxed))
		ee_divtrace::RecordSample(cpuRegs.pc);
#endif

	return (opcode.flags & IS_BRANCH) == 0 && cpuRegs.pc == (pc + 4);
}

// A taken branch after its delay slot: the idle-loop skip, then to the target.
static __fi void intTakenBranchTail(u32 tar)
{
	if (Cpu == &intCpu)
	{
		if (intLastBranchTo == tar && EmuConfig.Speedhacks.WaitLoop)
		{
			intUpdateCPUCycles();
			bool can_skip = true;
			if (tar != 0x81fc0)
			{
				if ((cpuRegs.pc - tar) < (4 * 10))
				{
					for (u32 i = tar; i < cpuRegs.pc; i += 4)
					{
						if (PSM(i) != 0)
						{
							can_skip = false;
							break;
						}
					}
				}
				else
					can_skip = false;
			}
	
			if (can_skip)
			{
				if (static_cast<s64>(cpuRegs.nextEventCycle - cpuRegs.cycle) > 0)
					cpuRegs.cycle = cpuRegs.nextEventCycle;
				else
					cpuRegs.nextEventCycle = cpuRegs.cycle;
				eeFastForwardKind |= IopThread::FastForward::Interpreter;
			}
		}
	}
	intLastBranchTo = tar;
	cpuRegs.pc = tar;
	cpuRegs.branch = 0;
}

static __fi void _doBranch_shared(u32 tar)
{
	branch2 = cpuRegs.branch = 1;
	execI();

	// branch being 0 means an exception was thrown, since only the exception
	// handler should ever clear it.

	if( cpuRegs.branch != 0 )
	{
		// The path ends after its delay slot. (An exception in the slot ended
		// it already, in cpuException.)
		intIssueEndPath(R5900::Issue::ExitFor(s_issue, tar));

		intTakenBranchTail(tar);
	}
}

static void doBranch( u32 target )
{
	_doBranch_shared( target );
	intUpdateCPUCycles();
	intEventTest();
}

void intDoBranch(u32 target)
{
	//Console.WriteLn("Interpreter Branch ");
	_doBranch_shared( target );

	if( Cpu == &intCpu )
	{
		intUpdateCPUCycles();
		intEventTest();
	}
}

void intSetBranch()
{
	branch2 = /*cpuRegs.branch =*/ 1;
}

////////////////////////////////////////////////////////////////////
// R5900 Branching Instructions!
// These are the interpreter versions of the branch instructions.  Unlike other
// types of interpreter instructions which can be called safely from the recompilers,
// these instructions are not "recSafe" because they may not invoke the
// necessary branch test logic that the recs need to maintain sync with the
// cpuRegs.pc and delaySlot instruction and such.

namespace R5900 {
namespace Interpreter {
namespace OpcodeImpl {

/*********************************************************
* Jump to target                                         *
* Format:  OP target                                     *
*********************************************************/
// fixme: looking at the other branching code, shouldn't those _SetLinks in BGEZAL and such only be set
// if the condition is true? --arcum42

void J()
{
	doBranch(_JumpTarget_);
}

void JAL()
{
	// 0x3563b8 is the start address of the function that invalidate entry in TLB cache
	if (EmuConfig.Gamefixes.GoemonTlbHack) {
		if (_JumpTarget_ == 0x3563b8)
			GoemonUnloadTlb(cpuRegs.GPR.n.a0.UL[0]);
	}
	_SetLink(31);
	const u32 lab_target = _JumpTarget_;
	doBranch(_JumpTarget_);
	if (SplitLab::s_on)
		SplitLab::Call(lab_target, cpuRegs.GPR.n.ra.UL[0], cpuRegs.GPR.n.sp.UL[0]);
}

/*********************************************************
* Register branch logic                                  *
* Format:  OP rs, rt, offset                             *
*********************************************************/

void BEQ()  // Branch if Rs == Rt
{
	if (cpuRegs.GPR.r[_Rs_].SD[0] == cpuRegs.GPR.r[_Rt_].SD[0])
		doBranch(_BranchTarget_);
	else
		intEventTest();
}

void BNE()  // Branch if Rs != Rt
{
	if (cpuRegs.GPR.r[_Rs_].SD[0] != cpuRegs.GPR.r[_Rt_].SD[0])
		doBranch(_BranchTarget_);
	else
		intEventTest();
}

/*********************************************************
* Register branch logic                                  *
* Format:  OP rs, offset                                 *
*********************************************************/

void BGEZ()    // Branch if Rs >= 0
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] >= 0)
	{
		doBranch(_BranchTarget_);
	}
}

void BGEZAL() // Branch if Rs >= 0 and link
{
	_SetLink(31);
	if (cpuRegs.GPR.r[_Rs_].SD[0] >= 0)
	{
		doBranch(_BranchTarget_);
	}
}

void BGTZ()    // Branch if Rs >  0
{
	if (cpuRegs.GPR.r[_Rs_].SD[0] > 0)
	{
		doBranch(_BranchTarget_);
	}
}

void BLEZ()   // Branch if Rs <= 0
{
	if (cpuRegs.GPR.r[_Rs_].SD[0] <= 0)
	{
		doBranch(_BranchTarget_);
	}
}

void BLTZ()    // Branch if Rs <  0
{
	if (cpuRegs.GPR.r[_Rs_].SD[0] < 0)
	{
		doBranch(_BranchTarget_);
	}
}

void BLTZAL()  // Branch if Rs <  0 and link
{
	_SetLink(31);
	if (cpuRegs.GPR.r[_Rs_].SD[0] < 0)
	{
		doBranch(_BranchTarget_);
	}
}

/*********************************************************
* Register branch logic  Likely                          *
* Format:  OP rs, offset                                 *
*********************************************************/


void BEQL()    // Branch if Rs == Rt
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] == cpuRegs.GPR.r[_Rt_].SD[0])
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BNEL()     // Branch if Rs != Rt
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] != cpuRegs.GPR.r[_Rt_].SD[0])
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BLEZL()    // Branch if Rs <= 0
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] <= 0)
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BGTZL()     // Branch if Rs >  0
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] > 0)
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BLTZL()     // Branch if Rs <  0
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] < 0)
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BGEZL()     // Branch if Rs >= 0
{
	if(cpuRegs.GPR.r[_Rs_].SD[0] >= 0)
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BLTZALL()   // Branch if Rs <  0 and link
{
	_SetLink(31);
	if(cpuRegs.GPR.r[_Rs_].SD[0] < 0)
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

void BGEZALL()   // Branch if Rs >= 0 and link
{
	_SetLink(31);
	if(cpuRegs.GPR.r[_Rs_].SD[0] >= 0)
	{
		doBranch(_BranchTarget_);
	}
	else
	{
		cpuRegs.pc +=4;
		intIssueLikelyNotTaken();
		intEventTest();
	}
}

/*********************************************************
* Register jump                                          *
* Format:  OP rs, rd                                     *
*********************************************************/
void JR()
{
	// 0x33ad48 and 0x35060c are the return address of the function (0x356250) that populate the TLB cache
	if (EmuConfig.Gamefixes.GoemonTlbHack) {
		const u32 add = cpuRegs.GPR.r[_Rs_].UL[0];
		if (add == 0x33ad48 || add == 0x35060c)
			GoemonPreloadTlb();
	}
	const u32 lab_to = cpuRegs.GPR.r[_Rs_].UL[0];
	const bool lab_ret = _Rs_ == 31;
	doBranch(lab_to);
	if (SplitLab::s_on && lab_ret)
		SplitLab::Return(lab_to, cpuRegs.GPR.n.sp.UL[0]);
}

void JALR()
{
	const u32 temp = cpuRegs.GPR.r[_Rs_].UL[0];

	if (_Rd_)  _SetLink(_Rd_);

	doBranch(temp);
	if (SplitLab::s_on)
		SplitLab::Call(temp, cpuRegs.GPR.n.ra.UL[0], cpuRegs.GPR.n.sp.UL[0]);
}

} } }		// end namespace R5900::Interpreter::OpcodeImpl


// --------------------------------------------------------------------------------------
//  R5900cpu/intCpu interface (implementations)
// --------------------------------------------------------------------------------------

static void intReserve()
{
	// fixme : detect cpu for use the optimize asm code
}

static void intReset()
{
	R5900::Issue::Reset(s_issue);
	cpuRegs.branch = 0;
	branch2 = 0;
	NoJITImprovements::ResetEEBlockCache();
}

// The event test instance for the IOP thread mode in effect. The interpreter reaches it through this
// pointer, which the IOP thread code sets with the mode; the JIT has the address baked into its
// dispatcher instead and pays no load.
CpuEventTestFn g_intEventTestShared = &_cpuEventTest_Shared<IopThreadMode::Off>;

void intEventTest()
{

	// Perform counters, ints, and IOP updates:
	g_intEventTestShared();

	// A relaxed look first (no store on every event test), as recEventTest
	// does; the acquire exchange only when a request is there.
	if (intExitExecution || (intExitRequested.load(std::memory_order_relaxed) && intExitRequested.exchange(false, std::memory_order_acquire)))
	{
		intExitExecution = false;
		if (CHECK_EEREC)
			writebackCache();
		fastjmp_jmp(&intJmpBuf, 1);
	}
}

static void intSafeExitExecution()
{
	if (!VMManager::Internal::IsOnCPUThread())
	{
		intExitRequested.store(true, std::memory_order_release);
		return;
	}
	// If we're currently processing events, we can't safely jump out of the interpreter here, because we'll
	// leave things in an inconsistent state. So instead, we flag it for exiting once cpuEventTest() returns.
	if (eeEventTestIsActive)
		intExitExecution = true;
	else
	{
		if (CHECK_EEREC)
			writebackCache();
		fastjmp_jmp(&intJmpBuf, 1);
	}
}

static void intCancelInstruction()
{
	// See execute function.
	fastjmp_jmp(&intJmpBuf, 0);
}

static void intExecute()
{
	// This will come back as zero the first time it runs, or on instruction cancel.
	// It will come back as nonzero when we exit execution.
	if (fastjmp_set(&intJmpBuf) != 0)
		return;

	for (;;)
	{
		if (!VMManager::Internal::HasBootedELF())
		{
			// Avoid reloading every instruction.
			u32 elf_entry_point = VMManager::Internal::GetCurrentELFEntryPoint();
			u32 eeload_main = g_eeloadMain;
			u32 eeload_exec = g_eeloadExec;

			while (true)
			{
				execI();

				if (cpuRegs.pc == EELOAD_START)
				{
					// The EELOAD _start function is the same across all BIOS versions afaik
					const u32 mainjump = memRead32(EELOAD_START + 0x9c);
					if (mainjump >> 26 == 3) // JAL
						g_eeloadMain = ((EELOAD_START + 0xa0) & 0xf0000000U) | (mainjump << 2 & 0x0fffffffU);

					eeload_main = g_eeloadMain;
				}
				else if (cpuRegs.pc == eeload_main)
				{
					eeloadHook();
					if (VMManager::Internal::IsFastBootInProgress())
					{
						// See comments on this code in iR5900.cpp's recRecompile()
						const u32 typeAexecjump = memRead32(EELOAD_START + 0x470);
						const u32 typeBexecjump = memRead32(EELOAD_START + 0x5B0);
						const u32 typeCexecjump = memRead32(EELOAD_START + 0x618);
						const u32 typeDexecjump = memRead32(EELOAD_START + 0x600);
						if ((typeBexecjump >> 26 == 3) || (typeCexecjump >> 26 == 3) || (typeDexecjump >> 26 == 3)) // JAL to 0x822B8
							g_eeloadExec = EELOAD_START + 0x2B8;
						else if (typeAexecjump >> 26 == 3) // JAL to 0x82170
							g_eeloadExec = EELOAD_START + 0x170;
						else
							Console.WriteLn("intExecute: Could not enable launch arguments for fast boot mode; unidentified BIOS version! Please report this to the PCSX2 developers.");

						eeload_exec = g_eeloadExec;
					}

					elf_entry_point = VMManager::Internal::GetCurrentELFEntryPoint();
				}
				else if (cpuRegs.pc == eeload_exec)
				{
					eeloadHook2();
				}
				else if (cpuRegs.pc == elf_entry_point)
				{
					VMManager::Internal::EntryPointCompilingOnCPUThread();
					break;
				}
			}
		}
		else
		{
			while (true)
			{
				if (!NoJITImprovements::ExecuteEEBlock(cpuRegs.pc, execCachedI))
					execI();
			}
		}
	}
}

static void intStep()
{
	// Arm the cancel target: intCancelInstruction (TLB miss / vtlb_Miss path)
	// longjmps to intJmpBuf, which only intExecute used to arm — a cancel
	// during a single Step (debugger stepping, recompiler_tests interp
	// oracle) jumped through an unarmed buffer straight to PC=0. A cancelled
	// instruction has already vectored via cpuException, so returning here
	// with pc on the exception vector is exactly one completed "step".
	if (fastjmp_set(&intJmpBuf) != 0)
		return;
	execI();
}

static void intClear(u32 Addr, u32 Size)
{
	NoJITImprovements::InvalidateEEBlockCache(Addr, Size);
}

static void intShutdown() {
	NoJITImprovements::ResetEEBlockCache();
}

R5900cpu intCpu =
{
	intReserve,
	intShutdown,

	intReset,
	intStep,
	intExecute,

	intSafeExitExecution,
	intCancelInstruction,

	intClear
};
