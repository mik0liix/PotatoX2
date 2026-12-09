// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "ee2/Ee2.h"

#include "Common.h"
#include "R5900.h"
#include "R5900IssueModel.h"
#include "R5900OpcodeTables.h"
#include "vtlb.h"

#include <atomic>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

// The interpreter's engine state EE2 shares (Interpreter.cpp).
extern u32& intBlockCyclesRef();
extern R5900::Issue::State& intIssueStateRef();
extern void intExecOneForEE2();
// Armed while EE2 runs a straight-line instruction: the charge for breaking the
// path there, which cpuException's intIssuePathBreak adds instead of its own
// (EE2 keeps the interpreter's issue state empty outside branches).
extern bool g_ee2BreakArmed;
extern u32 g_ee2BreakCharge;

namespace ee2
{
	namespace
	{
		using namespace R5900;

		struct Inst
		{
			u32 code;
			void (*fn)();
			u32 eighths;  // what Step charges for it
			u32 end_none; // EndCost(None) of the path after it: the charge if the path breaks there
		};

		enum class End : u8
		{
			None,   // path-ending instruction or page edge: the path ends after the last inst
			Branch, // the path's branch follows; the interpreter's branch handler runs it
		};

		struct Block
		{
			u32 start = 0;
			u32 phys = 0;
			u32 eighths_per_cycle = 0;
			End end = End::None;
			bool manual = false; // page under manual protection: verify the words at every entry
			std::vector<Inst> insts;
			// End::Branch: the branch, its charge, and the issue state just after it.
			u32 branch_code = 0;
			void (*branch_fn)() = nullptr;
			u32 branch_eighths = 0;
			Issue::State after_branch{};
			std::vector<u32> words; // manual pages: the block's words incl. the branch
			u32 bytes() const { return (static_cast<u32>(insts.size()) + (end == End::Branch ? 1u : 0u)) * 4; }
		};

		std::unordered_map<u32, std::unique_ptr<Block>> s_blocks;      // by virtual start pc
		std::unordered_map<u32, std::vector<u32>> s_by_vpage;            // virtual page -> block starts
		std::unordered_map<u32, std::vector<u32>> s_by_ppage;            // physical page -> block starts
		// Blocks dropped while one of them may still be running; freed at the next block boundary.
		std::vector<std::unique_ptr<Block>> s_graveyard;

		// Clears can arrive from any thread (the write-protection fault handler runs on the writer's thread,
		// e.g. an IOP-side DMA into EE RAM), in signal context: no allocation, only a short spin lock that the EE
		// thread holds while it copies the queue out (it never faults there). Applied between blocks; a full queue
		// degrades to dropping everything.
		struct PendingClear
		{
			u32 addr, size_words;
		};
		constexpr u32 kPendingSlots = 256;
		PendingClear s_pending[kPendingSlots];
		u32 s_pending_count = 0;
		bool s_pending_overflow = false;
		std::atomic_flag s_pending_lock = ATOMIC_FLAG_INIT;
		std::atomic<bool> s_pending_any{false};

		void LockPending()
		{
			while (s_pending_lock.test_and_set(std::memory_order_acquire))
			{
			}
		}
		void UnlockPending() { s_pending_lock.clear(std::memory_order_release); }

		u32 EighthsPerCycle()
		{
			return 8 * (2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1));
		}

		void Drop(u32 start)
		{
			auto it = s_blocks.find(start);
			if (it == s_blocks.end())
				return;
			s_graveyard.push_back(std::move(it->second));
			s_blocks.erase(it);
		}

		void DropPageIndex(std::unordered_map<u32, std::vector<u32>>& index, u32 page)
		{
			auto it = index.find(page);
			if (it == index.end())
				return;
			for (u32 start : it->second)
				Drop(start);
			index.erase(it);
		}

		Block* Build(u32 start)
		{
			auto b = std::make_unique<Block>();
			b->start = start;
			b->phys = start & 0x1FFFFFFF; // the RAM/ROM mirrors fold onto physical the way the old recompiler's HWADDR does
			b->eighths_per_cycle = EighthsPerCycle();
			const u32 E = b->eighths_per_cycle;

			const bool thread_stack = ((start >> 12) == 0x81) || ((start >> 12) == 0x80001);
			const vtlb_ProtectionMode mode = thread_stack ? ProtMode_Manual : mmap_GetRamPageInfo(b->phys);
			b->manual = (mode == ProtMode_Manual);

			Issue::State st;
			Issue::Reset(st);
			for (u32 pc = start;; pc += 4)
			{
				bool valid = false;
				const u32 code = vtlb_ramRead<mem32_t>(pc, &valid);
				if (!valid)
					break;
				const OPCODE& op = GetInstruction(code);
				if (Issue::IsBranch(code) || (op.flags & IS_BRANCH))
				{
					b->branch_eighths = Issue::Step(st, pc, code) * E;
					b->after_branch = st;
					b->branch_code = code;
					b->branch_fn = op.interpret;
					b->end = End::Branch;
					break;
				}
				Inst in;
				in.code = code;
				in.fn = op.interpret;
				in.eighths = Issue::Step(st, pc, code) * E;
				in.end_none = Issue::EndCost(st, Issue::Exit::None) * E;
				b->insts.push_back(in);
				if (Issue::EndsPath(code) || ((pc + 4) & 0xFFF) == 0)
					break;
			}
			if (b->insts.empty() && b->end != End::Branch)
				return nullptr;

			if (b->manual)
			{
				for (const Inst& in : b->insts)
					b->words.push_back(in.code);
				if (b->end == End::Branch)
					b->words.push_back(b->branch_code);
			}
			else if (mode == ProtMode_None || mode == ProtMode_Write)
			{
				mmap_MarkCountedRamPage(b->phys);
			}

			Block* raw = b.get();
			s_blocks[start] = std::move(b);
			s_by_vpage[start >> 12].push_back(start);
			s_by_ppage[raw->phys >> 12].push_back(start);
			return raw;
		}

		bool StillCurrent(const Block& b)
		{
			if (b.eighths_per_cycle != EighthsPerCycle())
				return false;
			if (b.manual && vtlb_memSafeCmpBytes(b.start, b.words.data(), static_cast<u32>(b.words.size() * 4)) != 0)
				return false;
			return true;
		}

		Block* Lookup(u32 pc)
		{
			auto it = s_blocks.find(pc);
			if (it != s_blocks.end())
			{
				if (StillCurrent(*it->second))
					return it->second.get();
				Drop(pc);
			}
			return Build(pc);
		}

		// The path the interpreter left open: a not-taken branch's delay slot or a
		// path-ending instruction ran last. The interpreter charges its tail at
		// the next Step; a block starts from a fresh state, so charge it here.
		void FlushOpenPath()
		{
			Issue::State& s = intIssueStateRef();
			if (s.steps == 0)
				return;
			if (s.complete)
			{
				intBlockCyclesRef() += Issue::EndCost(s, s.branch_code ? Issue::ExitFor(s, s.branch_pc + 8) : Issue::Exit::None) * EighthsPerCycle();
				Issue::Reset(s);
				return;
			}
			// Mid-path (should not happen): finish it the interpreter's way.
			while (intIssueStateRef().steps != 0 && !intIssueStateRef().complete)
				intExecOneForEE2();
			FlushOpenPath();
		}

		void Run(const Block& b)
		{
			u32& bc = intBlockCyclesRef();
			u32 pc = b.start;
			for (const Inst& in : b.insts)
			{
				cpuRegs.pc = pc + 4;
				cpuRegs.code = in.code;
				bc += in.eighths;
				g_ee2BreakCharge = in.end_none;
				g_ee2BreakArmed = true;
				in.fn();
				if (!g_ee2BreakArmed)
					return; // an exception broke the path (charged in intIssuePathBreak)
				g_ee2BreakArmed = false;
				if (cpuRegs.pc != pc + 4)
				{
					bc += in.end_none; // a redirect without an exception (ERET)
					return;
				}
				pc += 4;
			}
			if (b.end == End::None)
			{
				bc += b.insts.back().end_none; // the path ends here; the interpreter charges this at the next Step
				return;
			}

			// The branch, through the interpreter's own handler, with the issue
			// state it would have had: the handler runs the delay slot, charges
			// the exit, applies the idle-loop skip and runs the event test.
			intIssueStateRef() = b.after_branch;
			cpuRegs.pc = pc + 4;
			cpuRegs.code = b.branch_code;
			bc += b.branch_eighths;
			b.branch_fn();
			// A non-likely branch not taken leaves its delay slot to the next
			// instruction fetch: run it here (the event test may have vectored
			// away instead).
			if (cpuRegs.pc == pc + 4 && intIssueStateRef().branch_pending)
				intExecOneForEE2();
		}
	} // namespace

	bool Enabled()
	{
#ifdef __ANDROID__
		static const bool s_on = [] {
			char v[PROP_VALUE_MAX] = {};
			return __system_property_get("debug.armsx2.ee2", v) > 0 && v[0] == '1';
		}();
		return s_on;
#else
		return false;
#endif
	}

	bool BenchForceInterpreter()
	{
#ifdef __ANDROID__
		static const bool s_on = [] {
			char v[PROP_VALUE_MAX] = {};
			return __system_property_get("debug.armsx2.eeint", v) > 0 && v[0] == '1';
		}();
		return s_on;
#else
		return false;
#endif
	}

	void Reset()
	{
		for (auto& kv : s_blocks)
			s_graveyard.push_back(std::move(kv.second));
		s_blocks.clear();
		s_by_vpage.clear();
		s_by_ppage.clear();
		mmap_ResetBlockTracking();
	}

	static void ApplyClear(u32 addr, u32 size_words)
	{
		if (size_words == 0)
			return;
		const u32 first = addr >> 12;
		const u32 last = (addr + size_words * 4 - 1) >> 12;
		for (u32 p = first; p <= last; p++)
		{
			DropPageIndex(s_by_vpage, p);
			DropPageIndex(s_by_ppage, p);
		}
	}

	void Clear(u32 addr, u32 size_words)
	{
		LockPending();
		if (s_pending_count < kPendingSlots)
			s_pending[s_pending_count++] = {addr, size_words};
		else
			s_pending_overflow = true;
		UnlockPending();
		s_pending_any.store(true, std::memory_order_release);
	}

	static void ApplyPendingClears()
	{
		PendingClear local[kPendingSlots];
		LockPending();
		s_pending_any.store(false, std::memory_order_relaxed);
		const u32 n = s_pending_count;
		std::memcpy(local, s_pending, n * sizeof(PendingClear));
		const bool overflow = s_pending_overflow;
		s_pending_count = 0;
		s_pending_overflow = false;
		UnlockPending();
		if (overflow)
		{
			Reset();
			return;
		}
		for (u32 i = 0; i < n; i++)
			ApplyClear(local[i].addr, local[i].size_words);
	}

	void RunLoop()
	{
		for (;;)
		{
			if (s_pending_any.load(std::memory_order_acquire))
				ApplyPendingClears();
			if (!s_graveyard.empty())
				s_graveyard.clear();
			FlushOpenPath();
			if (const Block* b = Lookup(cpuRegs.pc))
				Run(*b);
			else
				intExecOneForEE2();
		}
	}
} // namespace ee2
