// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "ee2/Ee2.h"

#include "Common.h"
#include "R5900.h"
#include "R5900IssueModel.h"
#include "R5900OpcodeTables.h"
#include "vtlb.h"
#include "Memory.h"
#include "arm64/AsmHelpers.h"
#include "common/Perf.h"
#include "EECycleRate.h"

#include <atomic>
#include <deque>
#include <functional>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#include <android/log.h>
#endif
// TEMP-STATS
static u64 st_loops, st_builds, st_stale, st_fallback, st_manual, st_clears, st_flush;

// The interpreter's engine state EE2 shares (Interpreter.cpp).
extern u32& intBlockCyclesRef();
extern R5900::Issue::State& intIssueStateRef();
extern void intExecOneForEE2();
extern void intEE2TakenBranch(u32 tar);
extern void intEE2UpdateAndEventTest();
extern void intEE2EventTest();
extern u32* intEE2LastBranchToPtr();

namespace a64 = vixl::aarch64;

namespace ee2
{
	namespace
	{
		using namespace R5900;
		u32 Off();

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
			// A branch EE2 runs itself (the plain R5900 branches and jumps with
			// an ordinary delay slot on the same page); otherwise RunBranch.
			struct Plan
			{
				bool native = false;
				u8 cond = 0;          // a64 condition of "taken" over cmp(rs, rt-or-0); 0xFF: always
				bool cmp_rt = false;  // BEQ/BNE compare two registers
				bool likely = false;
				bool reg_jump = false; // JR/JALR: target from rs
				bool test_nt = false; // BEQ/BNE: event test when not taken, before the slot
				bool test_likely_nt = true; // likely not taken: event test (not BC1xL)
				bool fcc = false;     // BC1x: on the FPU condition bit
				u32 rs = 0, rt = 0;
				u32 link = 0;         // register written with the return address, 0 if none
				u32 target = 0;       // static target
				u32 slot_code = 0;
				void (*slot_fn)() = nullptr;
				u32 slot_eighths = 0, slot_break = 0, taken_end = 0, nt_end = 0, branch_break = 0, likely_nt_end = 0;
			} plan;
			std::vector<u32> words; // manual pages: the block's words incl. the branch and its slot
			const void* code = nullptr; // the compiled block: void()
			u32 bytes() const { return (static_cast<u32>(insts.size()) + (end == End::Branch ? 1u : 0u)) * 4; }
		};

		std::unordered_map<u32, std::unique_ptr<Block>> s_blocks;      // by virtual start pc
		std::unordered_map<u32, std::vector<u32>> s_by_vpage;            // virtual page -> block starts
		std::unordered_map<u32, std::vector<u32>> s_by_ppage;            // physical page -> block starts
		// Direct-mapped front of s_blocks for the dispatcher.
		struct CacheEntry
		{
			u32 pc;
			u32 pad;
			const void* entry; // the block's code if dispatch may enter it unchecked (not manual), else null
			Block* block;
			u64 pad2;
		};
		static_assert(sizeof(CacheEntry) == 32);
		constexpr u32 kCacheBits = 16;
		CacheEntry s_cache[1u << kCacheBits];
		__fi CacheEntry& CacheSlot(u32 pc) { return s_cache[(pc >> 2) & ((1u << kCacheBits) - 1)]; }
		void UnlinkAll();
		void ClearCache()
		{
			std::memset(s_cache, 0, sizeof(s_cache));
			UnlinkAll(); // what the cache stood for (the cycle scale) is checked again at dispatch
		}
		u32 s_cache_eighths = 0; // the cycle scale the cache's entries were checked against
		bool s_fpr_relocated = false; // the FPR slot format the code was compiled for
		u32 s_compiled_cfg = ~0u;      // the settings the code was compiled under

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
		std::atomic<bool>& s_pending_any = g_ee2Ctx.pending;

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

		void Unlink(u32 target);

		void Drop(u32 start)
		{
			auto it = s_blocks.find(start);
			if (it == s_blocks.end())
				return;
			Unlink(start);
			CacheEntry& ce = CacheSlot(start);
			if (ce.block == it->second.get())
				ce = {};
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

		bool Emit(Block& b);
		void DropAllCode();
		void LinkIncoming(const Block& b);

		void PlanBranch(Block& b, u32 bpc, u32 code, const Issue::State& after, u32 E)
		{
			Block::Plan p;
			const u32 op = code >> 26, rs = (code >> 21) & 31, rt = (code >> 16) & 31;
			const u32 btarget = bpc + 4 + static_cast<u32>(static_cast<s32>(static_cast<s16>(code & 0xFFFF)) * 4);
			const u32 jtarget = ((code & 0x03FFFFFF) << 2) | ((bpc + 4) & 0xF0000000);
			p.rs = rs;
			p.rt = rt;
			bool ok = true;
			switch (op)
			{
				case 0x00:
					if ((code & 63) == 0x08 && !EmuConfig.Gamefixes.GoemonTlbHack) // JR
						p.reg_jump = true, p.cond = 0xFF;
					else if ((code & 63) == 0x09) // JALR
						p.reg_jump = true, p.cond = 0xFF, p.link = (code >> 11) & 31;
					else
						ok = false;
					break;
				case 0x01:
				{
					static constexpr u8 conds[4] = {a64::lt, a64::ge, a64::lt, a64::ge};
					if (rt > 0x13 || (rt > 3 && rt < 0x10))
					{
						ok = false;
						break;
					}
					p.cond = conds[rt & 3];
					p.likely = (rt & 2) != 0;
					p.link = (rt & 0x10) ? 31 : 0;
					p.target = btarget;
					break;
				}
				case 0x02: p.cond = 0xFF; p.target = jtarget; break; // J
				case 0x03: // JAL
					if (EmuConfig.Gamefixes.GoemonTlbHack)
						ok = false;
					p.cond = 0xFF; p.target = jtarget; p.link = 31;
					break;
				case 0x04: case 0x05: case 0x14: case 0x15: // BEQ BNE BEQL BNEL
					p.cond = (op & 1) ? a64::ne : a64::eq;
					p.cmp_rt = true;
					p.likely = op >= 0x14;
					p.test_nt = !p.likely;
					p.target = btarget;
					break;
				case 0x06: case 0x07: case 0x16: case 0x17: // BLEZ BGTZ BLEZL BGTZL
					p.cond = (op & 1) ? a64::gt : a64::le;
					p.likely = op >= 0x16;
					p.target = btarget;
					break;
				case 0x11: // BC1F BC1T BC1FL BC1TL
					if (rs != 8 || rt > 3 || (Off() & 32))
					{
						ok = false;
						break;
					}
					p.fcc = true;
					p.cond = (rt & 1) ? a64::ne : a64::eq;
					p.likely = (rt & 2) != 0;
					p.test_likely_nt = false;
					p.target = btarget;
					break;
				default:
					ok = false;
			}
			const u32 spc = bpc + 4;
			bool valid = false;
			const u32 slot = ok && (spc & 0xFFF) != 0 ? vtlb_ramRead<mem32_t>(spc, &valid) : 0;
			if (!ok || !valid || Issue::IsBranch(slot) || (GetInstruction(slot).flags & IS_BRANCH) || Issue::EndsPath(slot))
				return; // RunBranch

			Issue::State s2 = after;
			p.slot_code = slot;
			p.slot_fn = GetInstruction(slot).interpret;
			p.slot_eighths = Issue::Step(s2, spc, slot) * E;
			p.slot_break = Issue::EndCost(s2, Issue::Exit::None) * E;
			p.taken_end = Issue::EndCost(s2, Issue::ExitFor(s2, p.target)) * E;
			p.nt_end = Issue::EndCost(s2, Issue::ExitFor(s2, bpc + 8)) * E;
			p.branch_break = Issue::EndCost(after, Issue::Exit::None) * E;
			p.likely_nt_end = Issue::EndCost(after, Issue::Exit::LikelyNotTaken) * E;
			p.native = true;
			b.plan = p;
		}

		Block* LookupSlow(u32 pc);

		Block* Build(u32 start)
		{
			st_builds++;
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
					PlanBranch(*b, pc, code, st, E);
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
				if (b->plan.native)
					b->words.push_back(b->plan.slot_code);
			}
			else if (mode == ProtMode_None || mode == ProtMode_Write)
			{
				mmap_MarkCountedRamPage(b->phys);
			}

			if (!Emit(*b))
			{
				DropAllCode(); // code cache full: start over (no block is running here)
				if (!Emit(*b))
					return nullptr;
			}
			Block* raw = b.get();
			s_blocks[start] = std::move(b);
			LinkIncoming(*raw);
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
			CacheEntry& ce = CacheSlot(pc);
			if (ce.block && ce.pc == pc)
			{
				Block* cb = ce.block;
				if (!cb->manual && cb->eighths_per_cycle == EighthsPerCycle())
					return cb;
			}
			Block* r = LookupSlow(pc);
			if (r)
				ce = {pc, 0, r->manual ? nullptr : r->code, r, 0};
			return r;
		}

		Block* LookupSlow(u32 pc)
		{
			auto it = s_blocks.find(pc);
			if (it != s_blocks.end())
			{
				st_manual += it->second->manual;
				if (StillCurrent(*it->second))
					return it->second.get();
				st_stale++;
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
			st_flush++;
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

		// The path's branch, through the interpreter's own handler with the issue
		// state it would have had: the handler runs the delay slot, charges the
		// exit, applies the idle-loop skip and runs the event test.
		void RunBranch(const Block* b)
		{
			const u32 bpc = b->start + static_cast<u32>(b->insts.size()) * 4;
			intIssueStateRef() = b->after_branch;
			cpuRegs.pc = bpc + 4;
			cpuRegs.code = b->branch_code;
			intBlockCyclesRef() += b->branch_eighths;
			b->branch_fn();
			// A non-likely branch not taken leaves its delay slot to the next
			// instruction fetch: run it here (the event test may have vectored
			// away instead).
			if (cpuRegs.pc == bpc + 4 && intIssueStateRef().branch_pending)
				intExecOneForEE2();
		}

		//////////////////////////////////////////////////////////////////////
		// Code generation
		//////////////////////////////////////////////////////////////////////

		u8* s_code_ptr = nullptr;
		u8* s_block_start = nullptr; // of the block being emitted
		bool s_slot_handler = false;  // its taken slot may run a handler
		// Fastmem sites: the access instruction and its page-table path, so a
		// fault there can patch the site to that path (HandleFault).
		struct PendingFault
		{
			ptrdiff_t site;
			a64::Label* vm;
		};
		std::vector<PendingFault> s_new_faults;
		std::unordered_map<uptr, uptr> s_fault_sites; // site -> page-table path
		u8* s_code_end = nullptr;
		constexpr size_t kCodeSlack = 256 * 1024; // a block never needs more

		// Pinned while blocks run (set by the enter stub). x22: the fastmem
		// base. x23: the register-jump target across the delay slot. x21 and
		// x26-x28 (callee-saved) and x5-x15 cache guest registers.
		const a64::Register RSTATE = a64::x19;   // &cpuRegs
		const a64::Register RCYCLES = a64::x20;  // &cpuBlockCycles (the interpreter's)
		const a64::Register RVMAP = a64::x24;    // vtlbdata.vmap
		const a64::Register RFASTMEM = a64::x22; // vtlbdata.fastmem_base
		const a64::Register RCYC = a64::w25;     // cpuBlockCycles' value

		constexpr size_t kStubBytes = 4096;
		const u8* s_enter = nullptr;
		const u8* s_exit = nullptr;
		const u8* s_dispatch = nullptr;

		constexpr s64 GprOff(u32 r) { return static_cast<s64>(offsetof(cpuRegisters, GPR) + r * sizeof(GPR_reg)); }
		constexpr s64 kOffHI = static_cast<s64>(offsetof(cpuRegisters, HI));
		constexpr s64 kOffLO = static_cast<s64>(offsetof(cpuRegisters, LO));
		constexpr s64 kOffPC = static_cast<s64>(offsetof(cpuRegisters, pc));
		constexpr s64 kOffCode = static_cast<s64>(offsetof(cpuRegisters, code));
		constexpr s64 kOffBranch = static_cast<s64>(offsetof(cpuRegisters, branch));
		constexpr s64 kOffCycle = static_cast<s64>(offsetof(cpuRegisters, cycle));
		constexpr s64 kOffNextEvent = static_cast<s64>(offsetof(cpuRegisters, nextEventCycle));

		a64::MemOperand Gpr(u32 r) { return a64::MemOperand(RSTATE, GprOff(r)); }

		// Ee2Ctx, at RCTX (x20).
		constexpr s64 kCtxLastBranch = static_cast<s64>(offsetof(Ee2Ctx, last_branch_to));
		constexpr s64 kCtxBreak = static_cast<s64>(offsetof(Ee2Ctx, brk));
		constexpr s64 kCtxRate = static_cast<s64>(offsetof(Ee2Ctx, cycle_rate));
		constexpr s64 kCtxPending = static_cast<s64>(offsetof(Ee2Ctx, pending));
		constexpr s64 kCtxCache = static_cast<s64>(offsetof(Ee2Ctx, cache));
		constexpr s64 kCtxFpu = static_cast<s64>(offsetof(Ee2Ctx, fpu));
		constexpr s64 kCtxFn = static_cast<s64>(offsetof(Ee2Ctx, fn));
		a64::MemOperand Ctx(s64 off) { return a64::MemOperand(a64::x20, off); }

		// A C function through the context's table: two instructions.
		std::unordered_map<const void*, u32> s_fn_slots;
		void EmitCall(const void* fn)
		{
			auto it = s_fn_slots.find(fn);
			u32 slot;
			if (it != s_fn_slots.end())
				slot = it->second;
			else if (s_fn_slots.size() < Ee2Ctx::kFnSlots)
			{
				slot = static_cast<u32>(s_fn_slots.size());
				g_ee2Ctx.fn[slot] = fn;
				s_fn_slots.emplace(fn, slot);
			}
			else
			{
				armEmitCall(fn);
				return;
			}
			armAsm->Ldr(a64::x16, Ctx(kCtxFn + 8 * static_cast<s64>(slot)));
			armAsm->Blr(a64::x16);
		}

		//////////////////////////////////////////////////////////////////////
		// Guest register cache
		//
		// Within a block the low 64 bits of EE GPRs live in host registers and
		// reach cpuRegs only where something else reads them: before a call
		// into C and on the way out. Callee-saved host registers survive pure
		// handler calls; caller-saved ones are given up across every call.
		//////////////////////////////////////////////////////////////////////

		// TEMP bisect: debug.armsx2.ee2off bits disable 1 regcache, 2 memfast, 4 trap, 8 pure, 16 chain, 32 bc1, 64 fpr mem
		u32 Off()
		{
			static const u32 v = [] {
				char b[PROP_VALUE_MAX] = {};
				return __system_property_get("debug.armsx2.ee2off", b) > 0 ? static_cast<u32>(strtoul(b, nullptr, 0)) : 0u;
			}();
			return v;
		}

		// TEMP profiling aid (ee2off bit 0x10000): every compiled block appended to
		// ee2code.bin as {'E2BK', guest pc, guest count, host size, host addr (u64),
		// guest words, host bytes}, for disassembling the hot blocks off-device.
		template <typename B>
		void DumpBlock(const B& b, const u8* host, u32 size)
		{
			static FILE* f = std::fopen("/sdcard/Android/data/com.armsx2/files/ee2code.bin", "wb");
			if (!f)
				return;
			const u32 head[4] = {0x4B423245u, b.start, static_cast<u32>(b.insts.size()), size};
			const u64 addr = reinterpret_cast<uptr>(host);
			std::fwrite(head, sizeof(head), 1, f);
			std::fwrite(&addr, sizeof(addr), 1, f);
			for (const auto& in : b.insts)
				std::fwrite(&in.code, 4, 1, f);
			std::fwrite(host, 1, size, f);
			std::fflush(f);
		}

		constexpr int kPool = 15;
		constexpr int kCalleePool = 4;
		constexpr int kKeepPool = 11; // [0, 11) survive an EE2_KEEPREGS call (x9-x15 too)
		const a64::Register kPoolRegs[kPool] = {a64::x21, a64::x26, a64::x27, a64::x28,
			a64::x9, a64::x10, a64::x11, a64::x12, a64::x13, a64::x14, a64::x15, a64::x5, a64::x6, a64::x7, a64::x8};

		struct Alloc
		{
			s8 host_of[32];
			s8 guest_of[kPool];
			bool dirty[kPool];
			u32 last[kPool];
			u32 clock;
		};
		Alloc A;

		// Pinned guest registers: the four most used (v0 sp v1 a0) keep pool
		// slots [0, 4) (x21 x26-x28, callee-saved) across blocks. At every block
		// boundary inside the code (links, dispatch, loops) those host registers
		// hold the guest values and cpuRegs agrees with them, so a block starts
		// with them loaded; the enter stub loads them, and a path that went
		// through C reloads them before it goes on to another block. Within a
		// block they are ordinary cache entries, except that a dropped one comes
		// back to its own slot.
		constexpr int kPinned = 4;
		constexpr u8 kPinnedGuest[kPinned] = {2, 29, 3, 4};
		bool PinOn() { return !(Off() & 0x1000000); }
		int PinSlot(u32 r)
		{
			if (!PinOn())
				return -1;
			for (int i = 0; i < kPinned; i++)
				if (kPinnedGuest[i] == r)
					return i;
			return -1;
		}
		int FirstFree() { return PinOn() ? kPinned : 0; }

		void AllocReset()
		{
			std::memset(A.host_of, -1, sizeof(A.host_of));
			std::memset(A.guest_of, -1, sizeof(A.guest_of));
			std::memset(A.dirty, 0, sizeof(A.dirty));
			std::memset(A.last, 0, sizeof(A.last));
			A.clock = 1;
			if (PinOn())
				for (int i = 0; i < kPinned; i++)
				{
					A.host_of[kPinnedGuest[i]] = static_cast<s8>(i);
					A.guest_of[i] = static_cast<s8>(kPinnedGuest[i]);
				}
		}

		// Before going on to another block: the pinned ones the block dropped,
		// back from cpuRegs (which has them: every way out writes back first).
		void RestorePinned()
		{
			if (!PinOn())
				return;
			for (int i = 0; i < kPinned; i++)
			{
				const u32 g = kPinnedGuest[i];
				if (A.host_of[g] < 0)
				{
					armAsm->Ldr(kPoolRegs[i], Gpr(g));
					A.host_of[g] = static_cast<s8>(i);
					A.guest_of[i] = static_cast<s8>(g);
					A.dirty[i] = false;
				}
			}
		}
		// After a call into C on a way out to another block: all of them.
		void LoadPinnedAll()
		{
			if (!PinOn())
				return;
			for (int i = 0; i < kPinned; i++)
				armAsm->Ldr(kPoolRegs[i], Gpr(kPinnedGuest[i]));
		}

		void StoreBack(int h)
		{
			armAsm->Str(kPoolRegs[h], Gpr(static_cast<u32>(A.guest_of[h])));
		}

		void Unmap(int h)
		{
			if (A.guest_of[h] >= 0)
				A.host_of[A.guest_of[h]] = -1;
			A.guest_of[h] = -1;
			A.dirty[h] = false;
		}

		int Pick()
		{
			int best = -1;
			for (int h = FirstFree(); h < kPool; h++)
			{
				if (A.guest_of[h] < 0)
					return h;
				if (best < 0 || A.last[h] < A.last[best])
					best = h;
			}
			if (A.dirty[best])
				StoreBack(best);
			Unmap(best);
			return best;
		}

		// The guest register's value in a host register (r0: `zero_scratch`, zeroed).
		a64::Register Read(u32 r, const a64::Register& zero_scratch)
		{
			if (r == 0)
			{
				armAsm->Mov(zero_scratch, 0);
				return zero_scratch;
			}
			int h = A.host_of[r];
			if (h < 0)
			{
				h = PinSlot(r);
				if (h < 0)
					h = Pick();
				armAsm->Ldr(kPoolRegs[h], Gpr(r));
				A.host_of[r] = static_cast<s8>(h);
				A.guest_of[h] = static_cast<s8>(r);
			}
			A.last[h] = A.clock++;
			return kPoolRegs[h];
		}

		// A host register that becomes the guest register's value (r != 0); its
		// old value stays if it was cached.
		a64::Register Write(u32 r)
		{
			int h = A.host_of[r];
			if (h < 0)
			{
				h = PinSlot(r);
				if (h < 0)
					h = Pick();
				A.host_of[r] = static_cast<s8>(h);
				A.guest_of[h] = static_cast<s8>(r);
			}
			A.dirty[h] = true;
			A.last[h] = A.clock++;
			return kPoolRegs[h];
		}

		void WriteBackAll()
		{
			for (int h = 0; h < kPool; h++)
				if (A.dirty[h])
				{
					StoreBack(h);
					A.dirty[h] = false;
				}
		}

		// On a side path: what `s` holds dirty to cpuRegs, state unchanged.
		void WriteBackOf(const Alloc& s)
		{
			for (int h = 0; h < kPool; h++)
				if (s.dirty[h])
					armAsm->Str(kPoolRegs[h], Gpr(static_cast<u32>(s.guest_of[h])));
		}

		// On a side path after a call: every register `s` caches, from cpuRegs.
		void ReloadOf(const Alloc& s)
		{
			for (int h = 0; h < kPool; h++)
				if (s.guest_of[h] >= 0)
					armAsm->Ldr(kPoolRegs[h], Gpr(static_cast<u32>(s.guest_of[h])));
		}

		void InvalidateCallerSaved()
		{
			for (int h = kCalleePool; h < kPool; h++)
				Unmap(h);
		}

		// Before a call to an EE2_KEEPREGS function: the pool registers it may
		// still clobber (x5-x8) go to cpuRegs.
		void PrepareKeepCall()
		{
			for (int h = kKeepPool; h < kPool; h++)
			{
				if (A.dirty[h])
					StoreBack(h);
				Unmap(h);
			}
		}
		// The guest register's value to cpuRegs, staying cached (clean).
		void CleanGuest(u32 r)
		{
			if (r != 0 && A.host_of[r] >= 0 && A.dirty[A.host_of[r]])
			{
				StoreBack(A.host_of[r]);
				A.dirty[A.host_of[r]] = false;
			}
		}

		void InvalidateGuest(u32 r)
		{
			if (r != 0 && A.host_of[r] >= 0)
				Unmap(A.host_of[r]);
		}

		void InvalidateAll()
		{
			for (int h = 0; h < kPool; h++)
				Unmap(h);
		}

		// The instructions with a native body: pure register arithmetic that
		// cannot raise, touch memory or read cpuRegs.code / pc. Each mirrors the
		// interpreter's implementation (R5900OpcodeImpl.cpp) bit for bit on the
		// low 64 bits of the destination, nothing for r0.
		bool EmitNative(u32 code)
		{
			const u32 op = code >> 26;
			const u32 rs = (code >> 21) & 31, rt = (code >> 16) & 31, rd = (code >> 11) & 31, sa = (code >> 6) & 31;
			const s64 imm = static_cast<s16>(code & 0xFFFF);
			const u64 immu = code & 0xFFFF;
			const a64::Register x0 = a64::x0, x1 = a64::x1;

			if (op == 0)
			{
				const u32 fn = code & 63;
				switch (fn)
				{
					case 0x00: // SLL (also NOP)
					case 0x02: // SRL
					case 0x03: // SRA
					{
						if (rd == 0)
							return true;
						const a64::Register t = Read(rt, x0);
						const a64::Register d = Write(rd);
						if (fn == 0x00)
							armAsm->Lsl(d.W(), t.W(), sa);
						else if (fn == 0x02)
							armAsm->Lsr(d.W(), t.W(), sa);
						else
							armAsm->Asr(d.W(), t.W(), sa);
						armAsm->Sxtw(d, d.W());
						return true;
					}
					case 0x04: // SLLV
					case 0x06: // SRLV
					case 0x07: // SRAV
					{
						if (rd == 0)
							return true;
						const a64::Register t = Read(rt, x0);
						const a64::Register s = Read(rs, x1); // the w-form shifts use the low 5 bits, as & 0x1f does
						const a64::Register d = Write(rd);
						if (fn == 0x04)
							armAsm->Lsl(d.W(), t.W(), s.W());
						else if (fn == 0x06)
							armAsm->Lsr(d.W(), t.W(), s.W());
						else
							armAsm->Asr(d.W(), t.W(), s.W());
						armAsm->Sxtw(d, d.W());
						return true;
					}
					case 0x0A: // MOVZ
					case 0x0B: // MOVN
					{
						if (rd == 0)
							return true;
						const a64::Register t = Read(rt, x0);
						const a64::Register s = Read(rs, x1);
						Read(rd, a64::x2);
						const a64::Register d = Write(rd);
						armAsm->Cmp(t, 0);
						armAsm->Csel(d, s, d, fn == 0x0A ? a64::eq : a64::ne);
						return true;
					}
					case 0x10: // MFHI
					case 0x12: // MFLO
					{
						if (rd == 0)
							return true;
						const a64::Register d = Write(rd);
						armAsm->Ldr(d, a64::MemOperand(RSTATE, fn == 0x10 ? kOffHI : kOffLO));
						return true;
					}
					case 0x11: // MTHI
					case 0x13: // MTLO
					{
						const a64::Register s = Read(rs, x0);
						armAsm->Str(s, a64::MemOperand(RSTATE, fn == 0x11 ? kOffHI : kOffLO));
						return true;
					}
					case 0x14: // DSLLV
					case 0x16: // DSRLV
					case 0x17: // DSRAV
					{
						if (rd == 0)
							return true;
						const a64::Register t = Read(rt, x0);
						const a64::Register s = Read(rs, x1); // the x-form shifts use the low 6 bits, as & 0x3f does
						const a64::Register d = Write(rd);
						if (fn == 0x14)
							armAsm->Lsl(d, t, s);
						else if (fn == 0x16)
							armAsm->Lsr(d, t, s);
						else
							armAsm->Asr(d, t, s);
						return true;
					}
					case 0x21: // ADDU
					case 0x23: // SUBU
					{
						if (rd == 0)
							return true;
						const a64::Register s = Read(rs, x0);
						const a64::Register t = Read(rt, x1);
						const a64::Register d = Write(rd);
						if (fn == 0x21)
							armAsm->Add(d.W(), s.W(), t.W());
						else
							armAsm->Sub(d.W(), s.W(), t.W());
						armAsm->Sxtw(d, d.W());
						return true;
					}
					case 0x24: // AND
					case 0x25: // OR
					case 0x26: // XOR
					case 0x27: // NOR
					case 0x2D: // DADDU
					case 0x2F: // DSUBU
					case 0x2A: // SLT
					case 0x2B: // SLTU
					{
						if (rd == 0)
							return true;
						if ((fn == 0x25 || fn == 0x2D) && (rs == 0 || rt == 0))
						{
							// A move (or a zero): no scratch zero, no ALU op.
							const u32 src = rs == 0 ? rt : rs;
							if (src == 0)
								armAsm->Mov(Write(rd), 0);
							else
							{
								const a64::Register v = Read(src, x0);
								armAsm->Mov(Write(rd), v);
							}
							return true;
						}
						const a64::Register s = Read(rs, x0);
						const a64::Register t = Read(rt, x1);
						const a64::Register d = Write(rd);
						switch (fn)
						{
							case 0x24: armAsm->And(d, s, t); break;
							case 0x25: armAsm->Orr(d, s, t); break;
							case 0x26: armAsm->Eor(d, s, t); break;
							case 0x27: armAsm->Orr(d, s, t); armAsm->Mvn(d, d); break;
							case 0x2D: armAsm->Add(d, s, t); break;
							case 0x2F: armAsm->Sub(d, s, t); break;
							case 0x2A: armAsm->Cmp(s, t); armAsm->Cset(d, a64::lt); break;
							case 0x2B: armAsm->Cmp(s, t); armAsm->Cset(d, a64::lo); break;
						}
						return true;
					}
					case 0x38: // DSLL
					case 0x3A: // DSRL
					case 0x3B: // DSRA
					case 0x3C: // DSLL32
					case 0x3E: // DSRL32
					case 0x3F: // DSRA32
					{
						if (rd == 0)
							return true;
						const u32 amount = sa + (fn >= 0x3C ? 32 : 0);
						const a64::Register t = Read(rt, x0);
						const a64::Register d = Write(rd);
						if (fn == 0x38 || fn == 0x3C)
							armAsm->Lsl(d, t, amount);
						else if (fn == 0x3A || fn == 0x3E)
							armAsm->Lsr(d, t, amount);
						else
							armAsm->Asr(d, t, amount);
						return true;
					}
					default:
						return false;
				}
			}

			switch (op)
			{
				case 0x09: // ADDIU
				{
					if (rt == 0)
						return true;
					if (rs == 0)
					{
						armAsm->Mov(Write(rt), static_cast<s64>(imm));
						return true;
					}
					const a64::Register s = Read(rs, x0);
					const a64::Register d = Write(rt);
					armAsm->Add(d.W(), s.W(), imm);
					armAsm->Sxtw(d, d.W());
					return true;
				}
				case 0x19: // DADDIU
				{
					if (rt == 0)
						return true;
					if (rs == 0)
					{
						armAsm->Mov(Write(rt), static_cast<s64>(imm));
						return true;
					}
					const a64::Register s = Read(rs, x0);
					const a64::Register d = Write(rt);
					armAsm->Add(d, s, imm);
					return true;
				}
				case 0x0A: // SLTI
				case 0x0B: // SLTIU
				{
					if (rt == 0)
						return true;
					const a64::Register s = Read(rs, x0);
					armAsm->Mov(x1, imm); // SLTIU compares against the sign-extended immediate as unsigned
					const a64::Register d = Write(rt);
					armAsm->Cmp(s, x1);
					armAsm->Cset(d, op == 0x0A ? a64::lt : a64::lo);
					return true;
				}
				case 0x0C: // ANDI
				case 0x0D: // ORI
				case 0x0E: // XORI
				{
					if (rt == 0)
						return true;
					if (rs == 0)
					{
						armAsm->Mov(Write(rt), op == 0x0C ? 0 : static_cast<u64>(immu));
						return true;
					}
					const a64::Register s = Read(rs, x0);
					const a64::Register d = Write(rt);
					if (op == 0x0C)
						armAsm->And(d, s, immu);
					else if (op == 0x0D)
						armAsm->Orr(d, s, immu);
					else
						armAsm->Eor(d, s, immu);
					return true;
				}
				case 0x0F: // LUI
				{
					if (rt == 0)
						return true;
					const a64::Register d = Write(rt);
					armAsm->Mov(d, static_cast<s64>(static_cast<s32>(code << 16)));
					return true;
				}
				default:
					return false;
			}
		}

		// Charges batch in `pending` and fold into RCYC (the interpreter's
		// cpuBlockCycles, kept in a register while blocks run) wherever both
		// sides of a join must agree and before anything reads it.
		void AddCycles(u32 eighths)
		{
			if (eighths != 0)
				armAsm->Add(RCYC, RCYC, eighths);
		}

		// Charges the main line has not folded yet at a memory access or a VU
		// macro (set by EmitBlock around those emitters). Only their slow side
		// can reach C that reads the count, so it folds them there and takes
		// them back after (mod 2^32: right even when the callee consumed the
		// count, a counter read's intUpdateCPUCycles); the main line folds them
		// at its next flush, before any other call that reads the count.
		u32 s_defer = 0;
		void SlowEnter(u32 defer) { AddCycles(defer); }
		void SlowLeave(u32 defer)
		{
			if (defer != 0)
				armAsm->Sub(RCYC, RCYC, defer);
		}

		// A call into C: the cycle register goes to memory around it (the
		// callee may charge, convert or longjmp). Guest registers are the
		// caller's business.
		void CallC(const void* fn)
		{
			armAsm->Str(RCYC, a64::MemOperand(RCYCLES));
			EmitCall(fn);
			armAsm->Ldr(RCYC, a64::MemOperand(RCYCLES));
		}

		// Cold code: side paths (handler fallbacks) go after the block's main
		// line, so the hot path stays dense in the instruction cache. Their
		// labels must outlive the emitter's frame.
		std::deque<a64::Label> s_labels;
		std::vector<std::function<void()>> s_cold;
		a64::Label* NewLabel() { return &s_labels.emplace_back(); }
		void Cold(std::function<void()> f)
		{
			if (Off() & 1024)
				f(); // bisect: in line (the caller has branched round it)
			else
				s_cold.push_back(std::move(f));
		}

		void StorePC(u32 pc)
		{
			armAsm->Mov(a64::w0, pc);
			armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffPC));
		}

		void StoreCode(u32 code)
		{
			armAsm->Mov(a64::w0, code);
			armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffCode));
		}

		void Arm(u32 charge)
		{
			armAsm->Mov(a64::w0, 1);
			armAsm->Mov(a64::w1, charge);
			armAsm->Stp(a64::w0, a64::w1, Ctx(kCtxBreak));
		}

		// After an armed call: to `consumed` if an exception broke the path, else disarm.
		void Disarm(a64::Label* consumed)
		{
			armAsm->Ldr(a64::w0, Ctx(kCtxBreak));
			armAsm->Cbz(a64::w0, consumed);
			armAsm->Str(a64::wzr, Ctx(kCtxBreak));
		}

		// The dispatch sequence (see EmitStubs), here or at the stub. Each block
		// exit carries its own copy, so each has its own indirect branch for the
		// host to predict instead of all of them sharing the stub's one.
		void EmitDispatch()
		{
			a64::Label out;
			armAsm->Ldrb(a64::w0, Ctx(kCtxPending));
			armAsm->Cbnz(a64::w0, &out);
			armAsm->Ldr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			armAsm->Ldr(a64::x2, Ctx(kCtxCache));
			armAsm->Ubfx(a64::x1, a64::x0, 2, kCacheBits);
			armAsm->Add(a64::x1, a64::x2, a64::Operand(a64::x1, a64::LSL, 5));
			armAsm->Ldr(a64::w2, a64::MemOperand(a64::x1));
			armAsm->Cmp(a64::w2, a64::w0);
			armAsm->B(a64::ne, &out);
			armAsm->Ldr(a64::x3, a64::MemOperand(a64::x1, 8));
			armAsm->Cbz(a64::x3, &out);
			armAsm->Br(a64::x3);
			armAsm->Bind(&out);
			armEmitJmp(s_exit);
		}

		void JumpTo(const u8* stub)
		{
			if (stub == s_dispatch && (Off() & 16))
				stub = s_exit;
			if (stub == s_dispatch)
			{
				EmitDispatch();
				return;
			}
			armEmitJmp(stub);
		}

		void SetPendingFlag()
		{
			armAsm->Mov(a64::w0, 1);
			armAsm->Strb(a64::w0, Ctx(kCtxPending));
		}

		// Handlers that only compute on registers: no exception, no memory, no
		// pc, no cycle reads (COP1 arithmetic and moves, MMI, MULT/DIV, SA moves).
		bool IsPureHandler(u32 code)
		{
			if (Off() & 8)
				return false;
			const u32 op = code >> 26;
			if (op == 0x1C) // MMI
				return true;
			if (op == 0x11) // COP1 but its branches
				return ((code >> 21) & 31) != 8;
			if (op == 0x00)
			{
				switch (code & 63)
				{
					case 0x0F: // SYNC
					case 0x18: case 0x19: case 0x1A: case 0x1B: // MULT MULTU DIV DIVU
					case 0x28: case 0x29: // MFSA MTSA
						return true;
				}
			}
			return false;
		}

		// A pure handler: it reads guest registers from cpuRegs and may write
		// rd or rt (MMI, MULT, MFSA: rd; MFC1, CFC1: rt).
		void EmitPureCall(u32 code, void (*fn)())
		{
			const u32 cop1_rs = (code >> 21) & 31;
			if ((code >> 26) == 0x11 && (cop1_rs == 0 || cop1_rs == 4) && !(code & 0x7FF) && !g_eeFprSlotsRelocated && !(Off() & 64))
			{
				// MFC1: rt = the FPR's word, sign-extended. MTC1: the FPR's
				// slot = rt's low word, zero-extended (SetWord).
				const u32 rt = (code >> 16) & 31, fs = (code >> 11) & 31;
				const s64 off = reinterpret_cast<u8*>(&fpuRegs.fpr[fs]) - reinterpret_cast<u8*>(&fpuRegs);
				if (cop1_rs == 0)
				{
					if (rt == 0)
						return;
					armAsm->Ldr(a64::x1, Ctx(kCtxFpu));
					armAsm->Ldrsw(Write(rt), a64::MemOperand(a64::x1, off));
				}
				else
				{
					const a64::Register v = Read(rt, a64::x0);
					armAsm->Ldr(a64::x1, Ctx(kCtxFpu));
					armAsm->Mov(a64::w0, v.W());
					armAsm->Str(a64::x0, a64::MemOperand(a64::x1, off));
				}
				return;
			}
			if (const FpuFastFn fast = (Off() & 256) ? nullptr : LookupFpuFast(code))
			{
				// FPRs and FCR31 only: guest registers stay where they are.
				StoreCode(code);
				PrepareKeepCall();
				EmitCall(reinterpret_cast<const void*>(fast));
				return;
			}
			WriteBackAll();
			StoreCode(code);
			EmitCall(reinterpret_cast<const void*>(fn));
			InvalidateCallerSaved();
			InvalidateGuest((code >> 11) & 31);
			InvalidateGuest((code >> 16) & 31);
		}

		// The handler call itself, as execI makes it: pc past the instruction,
		// code set, the path-break charge armed for an exception (which exits:
		// the vector is in pc). A redirect without one (ERET) ends the path.
		// Guest registers must be in cpuRegs.
		// In a taken branch's delay slot (`taken_slot`) the handler runs with
		// cpuRegs.branch set, and after an exception doBranch still converts the
		// cycles and tests events.
		void EmitHandlerCallRaw(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			StorePC(pc + 4);
			StoreCode(in.code);
			if (taken_slot)
			{
				armAsm->Mov(a64::w0, 1);
				armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffBranch));
			}
			Arm(in.end_none);
			CallC(reinterpret_cast<const void*>(in.fn));
			if (taken_slot)
			{
				a64::Label exc, ok;
				Disarm(&exc);
				armAsm->B(&ok);
				armAsm->Bind(&exc);
				CallC(reinterpret_cast<const void*>(&intEE2UpdateAndEventTest));
				armAsm->B(&exit);
				armAsm->Bind(&ok);
			}
			else
				Disarm(&exit);
			a64::Label next;
			armAsm->Ldr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			armAsm->Mov(a64::w1, pc + 4);
			armAsm->Cmp(a64::w0, a64::w1);
			armAsm->B(a64::eq, &next);
			AddCycles(in.end_none);
			armAsm->B(&exit);
			armAsm->Bind(&next);
			// COP0 writes may change the cycle scale (Config) or the interrupt
			// state: stop chaining after this block so RunLoop looks again.
			if ((in.code >> 26) == 0x10)
				SetPendingFlag();
		}

		void EmitHandlerCall(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			WriteBackAll();
			EmitHandlerCallRaw(in, pc, exit, taken_slot);
			InvalidateAll();
		}

		// A VU0 macro FMAC: the whole-vector C++ op (Ee2Vu.cpp), which touches
		// only VU0 and cpuRegs.code; while VU0 is busy it declines and the
		// interpreter's handler runs (finishing VU0 moves the cycle count).
		void EmitVuMacro(const Inst& in, u32 pc, a64::Label& exit, VuMacroFn fn)
		{
			// The functions read GPRs only from cpuRegs (LQC2/SQC2 rs, QMTC2
			// rt) and write them there (QMFC2 CFC2 rt): those go to cpuRegs
			// first, the rest stay cached across the call.
			const u32 op = in.code >> 26;
			const bool gpr_side = op != 0x12 || !((in.code >> 25) & 1);
			if (gpr_side)
			{
				CleanGuest((in.code >> 21) & 31);
				CleanGuest((in.code >> 16) & 31);
			}
			PrepareKeepCall();
			armAsm->Mov(a64::w0, in.code);
			EmitCall(reinterpret_cast<const void*>(fn));
			if (op == 0x12 && gpr_side)
				InvalidateGuest((in.code >> 16) & 31); // QMFC2 CFC2 write rt (clean: dropped)
			// Declined: the handler, with every cached register written back
			// first and reloaded after, so both paths join as one.
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			const Alloc after = A;
			const u32 defer = s_defer;
			armAsm->Cbz(a64::w0, slow);
			if (Off() & 1024)
				armAsm->B(done);
			Cold([=, &exit] {
				armAsm->Bind(slow);
				SlowEnter(defer);
				WriteBackOf(after);
				EmitHandlerCallRaw(in, pc, exit);
				ReloadOf(after);
				SlowLeave(defer);
				armAsm->B(done);
			});
			armAsm->Bind(done);
		}

		// The side path of a fast path: from state `before` (what held at the
		// branch to it), the handler, then every register of `after` (the fast
		// path's end state) reloaded so both paths join with the same cache.
		void EmitSlowPath(const Inst& in, u32 pc, const Alloc& before, const Alloc& after, a64::Label& exit, bool taken_slot, u32 defer = 0)
		{
			SlowEnter(defer);
			WriteBackOf(before);
			EmitHandlerCallRaw(in, pc, exit, taken_slot);
			ReloadOf(after);
			SlowLeave(defer);
		}

		// One load or store's register side (EmitMemory): w2 = the address,
		// x1 = &fpr for LWC1/SWC1, `val` the stored GPR, `d` the loaded one.
		struct Access
		{
			u32 size;
			bool store, sign, fpr;
			u32 rt;
			a64::Register val, d;
		};
		ptrdiff_t EmitAccess(const Access& a, const a64::MemOperand& mem)
		{
			ptrdiff_t site;
			auto here = [] { return armGetCurrentCodePointer() - s_block_start; };
			if (a.fpr)
			{
				if (a.store)
				{
					armAsm->Ldr(a64::w0, a64::MemOperand(a64::x1));
					site = here();
					armAsm->Str(a64::w0, mem);
				}
				else
				{
					site = here();
					armAsm->Ldr(a64::w0, mem);
					armAsm->Str(a64::x0, a64::MemOperand(a64::x1)); // SetWord: the word, zero-extended
				}
				return site;
			}
			if (a.store)
			{
				if (a.size == 16)
					armAsm->Ldr(a64::q0, Gpr(a.rt));
				site = here();
				switch (a.size)
				{
					case 1: armAsm->Strb(a.val.W(), mem); break;
					case 2: armAsm->Strh(a.val.W(), mem); break;
					case 4: armAsm->Str(a.val.W(), mem); break;
					case 8: armAsm->Str(a.val, mem); break;
					case 16: armAsm->Str(a64::q0, mem); break;
				}
				return site;
			}
			site = here();
			switch (a.size)
			{
				case 1: if (a.sign) armAsm->Ldrsb(a.d, mem); else armAsm->Ldrb(a.d.W(), mem); break;
				case 2: if (a.sign) armAsm->Ldrsh(a.d, mem); else armAsm->Ldrh(a.d.W(), mem); break;
				case 4: if (a.sign) armAsm->Ldrsw(a.d, mem); else armAsm->Ldr(a.d.W(), mem); break;
				case 8: armAsm->Ldr(a.d, mem); break;
				case 16:
					armAsm->Ldr(a64::q0, mem);
					armAsm->Str(a64::q0, Gpr(a.rt));
					break;
			}
			return site;
		}
		// Through the vtlb's page table (a handler page goes to `slow`).
		void EmitVmapAccess(const Access& a, a64::Label* slow)
		{
			armAsm->Lsr(a64::w4, a64::w2, 12);
			armAsm->Ldr(a64::x3, a64::MemOperand(RVMAP, a64::x4, a64::LSL, 3));
			armAsm->Add(a64::x3, a64::x3, a64::Operand(a64::w2, a64::UXTW));
			armAsm->Tbnz(a64::x3, 63, slow);
			EmitAccess(a, a64::MemOperand(a64::x3));
		}
		bool UseFastmem() { return CHECK_FASTMEM && vtlb_private::vtlbdata.fastmem_base != 0 && !(Off() & 0x400000); }

		// Loads and stores of GPRs: straight to host memory when the vtlb maps
		// the page to memory and the address is aligned, else the handler
		// (MMIO, TLB misses, address errors, all through the interpreter's code).
		bool EmitMemory(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			const u32 code = in.code;
			const u32 op = code >> 26, rs = (code >> 21) & 31, rt = (code >> 16) & 31;
			u32 size = 0;
			bool store = false, sign = false, fpr = false;
			if (Off() & 2)
				return false;
			switch (op)
			{
				case 0x31: size = 4; fpr = true; break;               // LWC1
				case 0x39: size = 4; fpr = true; store = true; break; // SWC1
				case 0x20: size = 1; sign = true; break; // LB
				case 0x24: size = 1; break;              // LBU
				case 0x21: size = 2; sign = true; break; // LH
				case 0x25: size = 2; break;              // LHU
				case 0x23: size = 4; sign = true; break; // LW
				case 0x27: size = 4; break;              // LWU
				case 0x37: size = 8; break;              // LD
				case 0x1E: size = 16; break;             // LQ
				case 0x28: size = 1; store = true; break; // SB
				case 0x29: size = 2; store = true; break; // SH
				case 0x2B: size = 4; store = true; break; // SW
				case 0x3F: size = 8; store = true; break; // SD
				case 0x1F: size = 16; store = true; break; // SQ
				default: return false;
			}
			if (!store && rt == 0 && !fpr)
				return false; // a read for its side effects only: rare, the handler does it
			if (fpr && (Off() & 64))
				return false;
			if (fpr && g_eeFprSlotsRelocated)
				return false; // the slot holds a relocated format: Word()/SetWord() convert
			if (!CHECK_EEREC && CHECK_CACHE)
				return false; // the interpreter's data cache model owns memory

			const a64::Register addr = a64::w2, host = a64::x3;
			const s32 imm = static_cast<s16>(code & 0xFFFF);
			const a64::Register base = Read(rs, a64::x2);
			a64::Register val = a64::x0;
			if (store && size <= 8 && !fpr)
				val = Read(rt, a64::x0);
			if (store && size == 16 && A.host_of[rt] >= 0 && A.dirty[A.host_of[rt]])
			{
				StoreBack(A.host_of[rt]); // SQ stores all 128 bits from cpuRegs
				A.dirty[A.host_of[rt]] = false;
			}
			if (imm != 0)
				armAsm->Add(addr, base.W(), static_cast<s64>(imm));
			else
				armAsm->Mov(addr, base.W());
			const Alloc before = A;

			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			if (size == 16)
				armAsm->And(addr, addr, ~15u);
			else if (size > 1)
			{
				armAsm->Tst(addr, size - 1);
				armAsm->B(a64::ne, slow);
			}
			// The access itself, the same on both maps; returns where the
			// instruction that touches guest memory starts.
			Access acc{size, store, sign, fpr, rt, val, a64::x0};
			if (fpr)
			{
				armAsm->Ldr(a64::x1, Ctx(kCtxFpu));
				armAsm->Add(a64::x1, a64::x1, static_cast<s64>(reinterpret_cast<u8*>(&fpuRegs.fpr[rt]) - reinterpret_cast<u8*>(&fpuRegs)));
			}
			else if (!store && size < 16)
				acc.d = Write(rt);
			const bool fast = UseFastmem();
			a64::Label* const vm = fast ? NewLabel() : slow;
			if (fast)
			{
				// Through the fastmem window: one instruction. A page that is not
				// plain memory there faults once, and the site is patched to the
				// page-table path below for good.
				const ptrdiff_t site = EmitAccess(acc, a64::MemOperand(RFASTMEM, addr, a64::UXTW));
				s_new_faults.push_back({site, vm});
			}
			else
				EmitVmapAccess(acc, slow);
			if (!store && size == 16 && !fpr)
				InvalidateGuest(rt); // clean or stale: cpuRegs has all 128 bits now
			const Alloc after = A;
			const u32 defer = s_defer;
			if (Off() & 1024)
				armAsm->B(done);
			Cold([=, &exit] {
				if (fast)
				{
					armAsm->Bind(vm);
					EmitVmapAccess(acc, slow);
					armAsm->B(done);
				}
				armAsm->Bind(slow);
				EmitSlowPath(in, pc, before, after, exit, taken_slot, defer);
				armAsm->B(done);
			});
			armAsm->Bind(done);
			return true;
		}

		// ADD ADDI SUB DADD DADDI DSUB: the interpreter's overflow test is a
		// signed add of rs and (rt, imm or the negated rt) at 32 or 64 bits;
		// ADDS's V flag is exactly that. Overflow goes to the handler, which
		// raises the exception without writing.
		bool EmitTrapArith(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			const u32 code = in.code, op = code >> 26;
			const u32 rs = (code >> 21) & 31, rt = (code >> 16) & 31, rd = (code >> 11) & 31;
			if (Off() & 4)
				return false;
			bool wide, neg = false, use_imm = false;
			u32 dst;
			if (op == 0x08 || op == 0x18) // ADDI DADDI
			{
				wide = op == 0x18;
				use_imm = true;
				dst = rt;
			}
			else if (op == 0x00 && ((code & 63) == 0x20 || (code & 63) == 0x22 || (code & 63) == 0x2C || (code & 63) == 0x2E))
			{
				const u32 fn = code & 63; // ADD SUB DADD DSUB
				wide = fn >= 0x2C;
				neg = (fn & 2) != 0;
				dst = rd;
			}
			else
				return false;

			const s64 imm = static_cast<s16>(code & 0xFFFF);
			const a64::Register s = Read(rs, a64::x0);
			const a64::Register t = use_imm ? a64::x1 : Read(rt, a64::x1);
			const Alloc before = A;
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			if (use_imm)
				armAsm->Mov(a64::x1, imm);
			if (wide)
			{
				if (neg)
				{
					armAsm->Neg(a64::x1, t);
					armAsm->Adds(a64::x0, s, a64::x1);
				}
				else
					armAsm->Adds(a64::x0, s, t);
			}
			else
			{
				if (neg)
				{
					armAsm->Neg(a64::w1, t.W());
					armAsm->Adds(a64::w0, s.W(), a64::w1);
				}
				else
					armAsm->Adds(a64::w0, s.W(), t.W());
			}
			armAsm->B(a64::vs, slow);
			if (dst != 0)
			{
				const a64::Register d = Write(dst);
				if (wide)
					armAsm->Mov(d, a64::x0);
				else
					armAsm->Sxtw(d, a64::w0);
			}
			const Alloc after = A;
			if (Off() & 1024)
				armAsm->B(done);
			Cold([=, &exit] {
				armAsm->Bind(slow);
				EmitSlowPath(in, pc, before, after, exit, taken_slot);
				armAsm->B(done);
			});
			armAsm->Bind(done);
			return true;
		}

		// The delay slot, as the interpreter runs it: in a taken branch with
		// cpuRegs.branch set (an exception clears it and doBranch still updates
		// the cycle count and tests events), otherwise as a plain instruction.
		void EmitSlot(const Block::Plan& p, u32 spc, bool taken, a64::Label& exit)
		{
			AddCycles(p.slot_eighths);
			if (EmitNative(p.slot_code))
				return;
			if (IsPureHandler(p.slot_code))
			{
				EmitPureCall(p.slot_code, p.slot_fn);
				return;
			}
			Inst in;
			in.code = p.slot_code;
			in.fn = p.slot_fn;
			in.end_none = p.slot_break;
			if (taken)
				s_slot_handler = true; // a handler may run with cpuRegs.branch set: the tail clears it
			if (!EmitMemory(in, spc, exit, taken) && !EmitTrapArith(in, spc, exit, taken))
				EmitHandlerCall(in, spc, exit, taken);
		}

		// cpuRegs.cycle += the block's cycles as intUpdateCPUCycles converts them
		// at the default cycle rate (the caller has checked it is 0): eighths >> 3,
		// at least 1, the remainder kept. Leaves the new cycle in x2.
		// intUpdateCPUCycles at rate 0: cycle += max(1, c >> 3), c &= 7; plus
		// `extra` (w3, 0 or 1) for a second conversion right behind the first,
		// which finds c below 8 and so adds exactly 1. x2 = the new cycle.
		void EmitUpdateCycles(bool extra = false)
		{
			armAsm->Ldr(a64::x2, a64::MemOperand(RSTATE, kOffCycle));
			armAsm->Lsr(a64::w0, RCYC, 3);
			armAsm->Cmp(a64::w0, 0);
			armAsm->Csinc(a64::w0, a64::w0, a64::wzr, a64::ne);
			armAsm->Add(a64::x2, a64::x2, a64::x0);
			if (extra)
				armAsm->Add(a64::x2, a64::x2, a64::x3);
			armAsm->Str(a64::x2, a64::MemOperand(RSTATE, kOffCycle));
			armAsm->And(RCYC, RCYC, 7);
		}

		// To `skip` unless an event is due: (s64)(cycle - nextEventCycle) < 0
		// skips, as the gated intEventTest does. Cycle in x2.
		void EmitEventDueCheck(a64::Label& skip)
		{
			armAsm->Ldr(a64::x3, a64::MemOperand(RSTATE, kOffNextEvent));
			armAsm->Sub(a64::x3, a64::x2, a64::x3);
			armAsm->Tbnz(a64::x3, 63, &skip);
		}

		// Is the idle-loop skip in intTakenBranchTail possible for this static
		// target? Only for the BIOS idle loop or a short loop over unmapped words.
		bool WaitLoopMaySkip(u32 tar, u32 pc_after_slot)
		{
			if (tar == 0x81fc0)
				return true;
			if ((pc_after_slot - tar) >= 4 * 10)
				return false;
			for (u32 i = tar; i < pc_after_slot; i += 4)
				if (PSM(i) != nullptr)
					return false;
			return true;
		}

		// The taken branch's tail, Interpreter.cpp's intTakenBranchTail +
		// intUpdateCPUCycles + intEventTest, inline for the default cycle rate.
		// A repeat of the last taken target with the wait-loop speedhack on
		// converts the cycles twice (the interpreter's own check does); where
		// the idle-loop skip could apply, and at any other cycle rate, the C tail.
		// The block being emitted: its start, for a loop back onto it.
		a64::Label* s_entry = nullptr;
		u32 s_entry_pc = 0;
		// A countdown loop onto itself (ADDIU r, r, -1, NOPs, BNE r, zero with
		// a NOP slot): its register, else -1, and the cycles one turn adds.
		int s_spin_reg = -1;
		u32 s_spin_cycles = 0;

		void FindSpin(const Block& b)
		{
			s_spin_reg = -1;
			const Block::Plan& p = b.plan;
			if (Off() & 2048 || !s_entry || b.end != End::Branch || !p.native || p.reg_jump || p.likely || p.fcc ||
				p.link != 0 || p.target != b.start || p.slot_code != 0 || p.cond != static_cast<u8>(a64::ne) ||
				(p.cmp_rt && p.rt != 0))
				return;
			int reg = -1;
			u32 e = b.branch_eighths + p.slot_eighths + p.taken_end;
			for (const Inst& in : b.insts)
			{
				e += in.eighths;
				if (in.code == 0)
					continue;
				const u32 rs = (in.code >> 21) & 31, rt = (in.code >> 16) & 31;
				if (reg >= 0 || (in.code >> 26) != 0x09 || (in.code & 0xFFFF) != 0xFFFF || rs != rt || rt == 0)
					return;
				reg = static_cast<int>(rt);
			}
			if (reg < 0 || static_cast<u32>(reg) != p.rs || e < 8 || (e & 7) != 0)
				return;
			// Each turn: c (< 8) + e eighths convert to e / 8 cycles, c unchanged;
			// the wait-loop repeat adds its 1.
			s_spin_reg = reg;
			s_spin_cycles = e / 8 + (EmuConfig.Speedhacks.WaitLoop ? 1u : 0u);
		}

		// After a turn of the spin loop that found no event due (x2 = cycle):
		// the turns before the next due check or the last turn, done at once,
		// so the next turn runs exactly as the k-th one would have.
		void EmitSpinSkip()
		{
			const u32 r = static_cast<u32>(s_spin_reg);
			a64::Label none;
			armAsm->Ldr(a64::x3, a64::MemOperand(RSTATE, kOffNextEvent));
			armAsm->Sub(a64::x3, a64::x3, a64::x2);
			armAsm->Sub(a64::x3, a64::x3, 1);          // > 0 - 1: turn j is safe while j * D < next - cycle
			armAsm->Mov(a64::x4, s_spin_cycles);
			armAsm->Udiv(a64::x3, a64::x3, a64::x4);   // turns before one could be due
			armAsm->Ldr(a64::w5, Gpr(r));
			armAsm->Sub(a64::w6, a64::w5, 1);          // turns before the last (r != 0 here)
			armAsm->Cmp(a64::x3, a64::x6);
			armAsm->Csel(a64::x3, a64::x3, a64::x6, a64::lo);
			armAsm->Cbz(a64::x3, &none);
			armAsm->Sub(a64::w5, a64::w5, a64::w3);
			armAsm->Sxtw(a64::x5, a64::w5);
			armAsm->Str(a64::x5, Gpr(r));
			if (PinSlot(r) >= 0)
				armAsm->Mov(kPoolRegs[PinSlot(r)], a64::x5);
			armAsm->Madd(a64::x2, a64::x3, a64::x4, a64::x2);
			armAsm->Str(a64::x2, a64::MemOperand(RSTATE, kOffCycle));
			armAsm->Bind(&none);
		}

		// Block linking. A static exit jumps straight to its target's code with
		// one patched B; until the target exists (or after it is dropped, or
		// the cache is cleared) the B goes to the exit's own cold dispatch.
		// pc is stored only on the way out: the blocks do not read it.
		struct LinkSite
		{
			u8* site;
			const u8* cold;
		};
		std::unordered_map<u32, std::vector<LinkSite>> s_links; // target pc -> sites
		struct PendingLink
		{
			ptrdiff_t site;
			a64::Label* cold;
			u32 target;
		};
		std::vector<PendingLink> s_new_links; // of the block being emitted

		bool Linkable(const Block& t)
		{
			return !t.manual && t.code && t.eighths_per_cycle == EighthsPerCycle();
		}
		void Patch(u8* site, const void* dest) { armEmitJmpPtr(site, dest, true); }
		void LinkIncoming(const Block& b)
		{
			if (!Linkable(b))
				return;
			auto it = s_links.find(b.start);
			if (it != s_links.end())
				for (const LinkSite& l : it->second)
					Patch(l.site, b.code);
		}
		void Unlink(u32 target)
		{
			auto it = s_links.find(target);
			if (it != s_links.end())
				for (const LinkSite& l : it->second)
					Patch(l.site, l.cold);
		}
		void UnlinkAll()
		{
			for (auto& kv : s_links)
				for (const LinkSite& l : kv.second)
					Patch(l.site, l.cold);
		}

		// Registers in cpuRegs, RCYC live: on to the block at `target`.
		void LinkTo(u32 target)
		{
			RestorePinned();
			if (Off() & 4096)
			{
				StorePC(target);
				JumpTo(s_dispatch);
				return;
			}
			a64::Label* const cold = NewLabel();
			armAsm->Ldrb(a64::w0, Ctx(kCtxPending));
			armAsm->Cbnz(a64::w0, cold);
			s_new_links.push_back({armGetCurrentCodePointer() - s_block_start, cold, target});
			armAsm->B(cold);
			Cold([cold, target] {
				armAsm->Bind(cold);
				StorePC(target);
				JumpTo(s_dispatch);
			});
		}

		// x2 = cpuRegs.cycle: the event test if one is due, then on to `target`.
		void ExitTo(u32 target, bool test_event)
		{
			if (test_event)
			{
				a64::Label* const due = NewLabel();
				armAsm->Ldr(a64::x3, a64::MemOperand(RSTATE, kOffNextEvent));
				armAsm->Sub(a64::x3, a64::x2, a64::x3);
				armAsm->Tbz(a64::x3, 63, due);
				Cold([due, target] {
					armAsm->Bind(due);
					StorePC(target);
					CallC(reinterpret_cast<const void*>(&intEE2EventTest));
					LoadPinnedAll();
					JumpTo(s_dispatch);
				});
			}
			LinkTo(target);
		}

		void EmitTakenTail(const Block::Plan& p, u32 bpc)
		{
			const u32 pc_after = bpc + 8;
			const bool waitloop = EmuConfig.Speedhacks.WaitLoop;
			RestorePinned();
			if (p.reg_jump)
				armAsm->Mov(a64::w1, a64::w23);
			else
				armAsm->Mov(a64::w1, p.target);

			if (!p.reg_jump && waitloop && WaitLoopMaySkip(p.target, pc_after))
			{
				StorePC(pc_after); // the idle-loop check measures from here
				armAsm->Mov(a64::w0, a64::w1);
				CallC(reinterpret_cast<const void*>(&intEE2TakenBranch));
				LoadPinnedAll();
				JumpTo(s_dispatch);
				return;
			}
			a64::Label* const slow = NewLabel();
			armAsm->Ldrsb(a64::w0, Ctx(kCtxRate));
			armAsm->Cbnz(a64::w0, slow);
			if (waitloop)
			{
				// A repeat of the last target gets the wait-loop check's own
				// conversion first; it is folded into the one below (w3 = 1).
				armAsm->Ldr(a64::w0, Ctx(kCtxLastBranch));
				armAsm->Cmp(a64::w0, a64::w1);
				armAsm->Cset(a64::w3, a64::eq);
				if (p.reg_jump)
				{
					// A short backward register jump might be an idle loop over
					// unmapped words, or the BIOS one: the C tail decides.
					a64::Label not_repeat;
					armAsm->B(a64::ne, &not_repeat);
					armAsm->Mov(a64::w0, pc_after);
					armAsm->Sub(a64::w0, a64::w0, a64::w1);
					armAsm->Cmp(a64::w0, 4 * 10);
					armAsm->B(a64::lo, slow);
					armAsm->Mov(a64::w0, 0x81fc0);
					armAsm->Cmp(a64::w1, a64::w0);
					armAsm->B(a64::eq, slow);
					armAsm->Bind(&not_repeat);
				}
			}
			armAsm->Str(a64::w1, Ctx(kCtxLastBranch));
			if (s_slot_handler || (Off() & 8192))
				armAsm->Str(a64::wzr, a64::MemOperand(RSTATE, kOffBranch));
			EmitUpdateCycles(waitloop);
			if (p.reg_jump)
			{
				a64::Label no_event;
				armAsm->Str(a64::w1, a64::MemOperand(RSTATE, kOffPC));
				EmitEventDueCheck(no_event);
				CallC(reinterpret_cast<const void*>(&intEE2EventTest));
				LoadPinnedAll();
				armAsm->Bind(&no_event);
				JumpTo(s_dispatch);
			}
			else if (p.target == s_entry_pc && s_entry)
			{
				// A loop onto this block's own start: straight back to it while
				// no event is due and nothing is pending.
				const u32 target = p.target;
				a64::Label* const due = NewLabel();
				a64::Label* const out = NewLabel();
				armAsm->Ldr(a64::x3, a64::MemOperand(RSTATE, kOffNextEvent));
				armAsm->Sub(a64::x3, a64::x2, a64::x3);
				armAsm->Tbz(a64::x3, 63, due);
				if (s_spin_reg >= 0)
					EmitSpinSkip();
				armAsm->Ldrb(a64::w0, Ctx(kCtxPending));
				armAsm->Cbnz(a64::w0, out);
				armAsm->B(s_entry);
				Cold([due, out, target] {
					armAsm->Bind(due);
					StorePC(target);
					CallC(reinterpret_cast<const void*>(&intEE2EventTest));
					LoadPinnedAll();
					JumpTo(s_dispatch);
					armAsm->Bind(out);
					StorePC(target);
					JumpTo(s_exit);
				});
			}
			else
				ExitTo(p.target, true);

			Cold([slow, pc_after] {
				armAsm->Bind(slow);
				StorePC(pc_after); // the idle-loop check measures from here (w1 = target)
				armAsm->Mov(a64::w0, a64::w1);
				CallC(reinterpret_cast<const void*>(&intEE2TakenBranch));
				LoadPinnedAll();
				JumpTo(s_dispatch);
			});
		}

		// The path's branch and delay slot with the interpreter's semantics
		// (Interpreter.cpp's handlers and doBranch, FPU.cpp's BC1), every charge
		// precomputed. Leaves through the dispatcher.
		void EmitBranch(const Block& b, u32 bpc, u32 pending, a64::Label& exit)
		{
			const Block::Plan& p = b.plan;
			AddCycles(pending);
			if (p.reg_jump)
				armAsm->Mov(a64::w23, Read(p.rs, a64::x0).W()); // JALR reads rs before the link (rd may be rs)
			else if (p.link != 0)
			{
				// BLTZAL & co. link first and then compare (rs may be ra).
				armAsm->Mov(Write(p.link), static_cast<u64>(bpc + 8));
			}
			if (p.fcc)
			{
				armAsm->Ldr(a64::x1, Ctx(kCtxFpu));
				armAsm->Ldr(a64::w0, a64::MemOperand(a64::x1, reinterpret_cast<u8*>(&fpuRegs.fprc[31]) - reinterpret_cast<u8*>(&fpuRegs)));
				armAsm->Tst(a64::w0, 0x00800000);
				armAsm->Cset(a64::w3, static_cast<a64::Condition>(p.cond));
			}
			else if (p.cond != 0xFF)
			{
				const a64::Register s = Read(p.rs, a64::x0);
				if (p.cmp_rt)
					armAsm->Cmp(s, Read(p.rt, a64::x1));
				else
					armAsm->Cmp(s, 0);
				armAsm->Cset(a64::w3, static_cast<a64::Condition>(p.cond));
			}
			if (p.reg_jump && p.link != 0)
				armAsm->Mov(Write(p.link), static_cast<u64>(bpc + 8));
			a64::Label nt;
			const Alloc split = A;
			if (p.cond != 0xFF)
				armAsm->Cbz(a64::w3, &nt);

			// Taken.
			EmitSlot(p, bpc + 4, true, exit);
			WriteBackAll();
			AddCycles(p.taken_end);
			EmitTakenTail(p, bpc);
			if (p.cond == 0xFF)
				return;

			armAsm->Bind(&nt);
			A = split;
			if (p.likely)
			{
				WriteBackAll();
				AddCycles(p.likely_nt_end);
				if (p.test_likely_nt)
					armAsm->Ldr(a64::x2, a64::MemOperand(RSTATE, kOffCycle));
				ExitTo(bpc + 8, p.test_likely_nt);
				return;
			}
			if (p.test_nt)
			{
				// Only when an event is due; the cache stays as it is otherwise.
				a64::Label* const due = NewLabel();
				a64::Label* const back = NewLabel();
				const Alloc keep = A;
				const u32 brk = p.branch_break;
				armAsm->Ldr(a64::x2, a64::MemOperand(RSTATE, kOffCycle));
				armAsm->Ldr(a64::x3, a64::MemOperand(RSTATE, kOffNextEvent));
				armAsm->Sub(a64::x3, a64::x2, a64::x3);
				armAsm->Tbz(a64::x3, 63, due);
				Cold([=, &exit] {
					armAsm->Bind(due);
					WriteBackOf(keep);
					StorePC(bpc + 4);
					Arm(brk);
					CallC(reinterpret_cast<const void*>(&intEE2EventTest));
					Disarm(&exit);
					ReloadOf(keep);
					armAsm->B(back);
				});
				armAsm->Bind(back);
			}
			EmitSlot(p, bpc + 4, false, exit);
			WriteBackAll();
			AddCycles(p.nt_end);
			ExitTo(bpc + 8, false);
		}

		// The shared stubs at the head of the code region: enter (from RunLoop,
		// x0 = block code), exit (back to RunLoop) and dispatch (to the block at
		// cpuRegs.pc if the cache has an enterable one and nothing is pending,
		// else exit). Blocks have no frame of their own and jump between each
		// other through dispatch; guest registers are in cpuRegs at every jump.
		void EmitStubs()
		{
			armSetAsmPtr(SysMemory::GetEE2Rec(), kStubBytes, nullptr);
			armStartBlock();

			s_exit = armGetCurrentCodePointer();
			armAsm->Str(RCYC, a64::MemOperand(RCYCLES));
			armAsm->Ldp(a64::x27, a64::x28, a64::MemOperand(a64::sp, 80));
			armAsm->Ldp(a64::x25, a64::x26, a64::MemOperand(a64::sp, 64));
			armAsm->Ldp(a64::x23, a64::x24, a64::MemOperand(a64::sp, 48));
			armAsm->Ldp(a64::x21, a64::x22, a64::MemOperand(a64::sp, 32));
			armAsm->Ldp(a64::x19, a64::x20, a64::MemOperand(a64::sp, 16));
			armAsm->Ldp(a64::x29, a64::x30, a64::MemOperand(a64::sp, 96, a64::PostIndex));
			armAsm->Ret();

			s_enter = armGetCurrentCodePointer();
			armAsm->Stp(a64::x29, a64::x30, a64::MemOperand(a64::sp, -96, a64::PreIndex));
			armAsm->Mov(a64::x29, a64::sp);
			armAsm->Stp(a64::x19, a64::x20, a64::MemOperand(a64::sp, 16));
			armAsm->Stp(a64::x21, a64::x22, a64::MemOperand(a64::sp, 32));
			armAsm->Stp(a64::x23, a64::x24, a64::MemOperand(a64::sp, 48));
			armAsm->Stp(a64::x25, a64::x26, a64::MemOperand(a64::sp, 64));
			armAsm->Stp(a64::x27, a64::x28, a64::MemOperand(a64::sp, 80));
			armMoveAddressToReg(RSTATE, &cpuRegs);
			g_ee2Ctx.cache = s_cache;
			g_ee2Ctx.fpu = &fpuRegs;
			armMoveAddressToReg(RCYCLES, &g_ee2Ctx); // block_cycles first
			armMoveAddressToReg(RVMAP, &vtlb_private::vtlbdata.vmap);
			armAsm->Ldr(RVMAP, a64::MemOperand(RVMAP));
			armMoveAddressToReg(RFASTMEM, &vtlb_private::vtlbdata.fastmem_base);
			armAsm->Ldr(RFASTMEM, a64::MemOperand(RFASTMEM));
			armAsm->Ldr(RCYC, a64::MemOperand(RCYCLES));
			LoadPinnedAll();
			armAsm->Br(a64::x0);

			s_dispatch = armGetCurrentCodePointer();
			EmitDispatch();

			u8* const end = armEndBlock();
			armSetAsmPtr(nullptr, 0, nullptr);
			Perf::ee.Register(s_exit, static_cast<size_t>(end - s_exit), "EE2_stubs");
		}

		// A block as frameless host code entered through the stubs. Native
		// instructions run in place on cached guest registers, pure handlers
		// are plain calls, memory goes straight to host memory when it can,
		// everything else calls its interpreter handler with execI's bookkeeping.
		bool Emit(Block& b)
		{
			if (!s_code_ptr || static_cast<size_t>(s_code_end - s_code_ptr) < kCodeSlack)
				return false;
			armSetAsmPtr(s_code_ptr, s_code_end - s_code_ptr, nullptr);
			u8* const start = armStartBlock();
			s_block_start = start;
			s_new_links.clear();
			s_new_faults.clear();
			s_slot_handler = false;
			AllocReset();
			a64::Label entry;
			armAsm->Bind(&entry);
			s_entry = (Off() & 512) || b.manual ? nullptr : &entry; // manual: words checked at every entry
			s_entry_pc = b.start;
			FindSpin(b);

			a64::Label exit;
			u32 pending = 0;
			u32 pc = b.start;
			for (const Inst& in : b.insts)
			{
				pending += in.eighths;
				if (EmitNative(in.code))
				{
					if (Off() & 1)
					{
						WriteBackAll();
						InvalidateAll();
					}
					pc += 4;
					continue;
				}
				if (IsPureHandler(in.code))
				{
					EmitPureCall(in.code, in.fn);
					pc += 4;
					continue;
				}
				const bool defer = !(Off() & 0x800000);
				if (const VuMacroFn vfn = (Off() & 128) ? nullptr : LookupVuMacro(in.code))
				{
					if (!defer)
					{
						AddCycles(pending);
						pending = 0;
					}
					s_defer = pending;
					EmitVuMacro(in, pc, exit, vfn);
					s_defer = 0;
					pc += 4;
					continue;
				}
				if (!defer)
				{
					AddCycles(pending);
					pending = 0;
				}
				s_defer = pending;
				const bool mem = EmitMemory(in, pc, exit);
				s_defer = 0;
				if (mem)
				{
					pc += 4;
					continue;
				}
				AddCycles(pending);
				pending = 0;
				if (!EmitTrapArith(in, pc, exit))
					EmitHandlerCall(in, pc, exit);
				pc += 4;
			}

			if (b.end == End::None)
			{
				WriteBackAll();
				AddCycles(pending + b.insts.back().end_none);
				ExitTo(pc, false);
			}
			else if (!b.plan.native)
			{
				WriteBackAll();
				AddCycles(pending);
				armMoveAddressToReg(a64::x0, &b);
				CallC(reinterpret_cast<const void*>(&RunBranch));
			}
			else
			{
				EmitBranch(b, pc, pending + b.branch_eighths, exit);
			}
			armAsm->Bind(&exit);
			JumpTo(s_exit);
			for (const auto& f : s_cold)
				f();
			s_cold.clear();

			s_code_ptr = armEndBlock();
			for (const PendingLink& l : s_new_links)
			{
				u8* const site = start + l.site;
				const u8* const cold = start + l.cold->GetLocation();
				s_links[l.target].push_back({site, cold});
				auto it = s_blocks.find(l.target);
				if (it != s_blocks.end() && Linkable(*it->second))
					Patch(site, it->second->code);
			}
			s_new_links.clear();
			for (const PendingFault& f : s_new_faults)
				s_fault_sites[reinterpret_cast<uptr>(start + f.site)] = reinterpret_cast<uptr>(start + f.vm->GetLocation());
			s_new_faults.clear();
			s_labels.clear();
			armSetAsmPtr(nullptr, 0, nullptr);
			s_entry = nullptr;
			b.code = start;
			Perf::ee.RegisterKey(start, static_cast<size_t>(s_code_ptr - start), "EE2_", b.start);
			if (Off() & 0x10000)
				DumpBlock(b, start, static_cast<u32>(s_code_ptr - start));
			return true;
		}
	} // namespace

	bool HandleFault(uptr pc)
	{
		// A fastmem access of EE2's that found no plain memory: from now on that
		// site takes the page-table path, which the access retries at once.
		auto it = s_fault_sites.find(pc);
		if (it == s_fault_sites.end())
			return false;
		Patch(reinterpret_cast<u8*>(it->first), reinterpret_cast<const void*>(it->second));
		return true;
	}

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
			return __system_property_get("debug.armsx2.eeint", v) > 0 && (v[0] == '1' || v[0] == '2');
		}();
		return s_on;
#else
		return false;
#endif
	}

	bool GateEventTests()
	{
#ifdef __ANDROID__
		static const bool s_on = [] {
			char v[PROP_VALUE_MAX] = {};
			return Enabled() || (__system_property_get("debug.armsx2.eeint", v) > 0 && v[0] == '2');
		}();
		return s_on;
#else
		return Enabled();
#endif
	}

	namespace
	{
		void DropAllCode()
		{
			for (auto& kv : s_blocks)
				s_graveyard.push_back(std::move(kv.second));
			s_blocks.clear();
			s_links.clear(); // the code they patch is gone
			s_fault_sites.clear();
			ClearCache();
			s_by_vpage.clear();
			s_by_ppage.clear();
			s_code_ptr = SysMemory::GetEE2Rec() + kStubBytes;
			s_code_end = SysMemory::GetEE2RecEnd();
		}
	} // namespace

	void Reset()
	{
		EmitStubs();
		s_code_ptr = SysMemory::GetEE2Rec() + kStubBytes;
		s_code_end = SysMemory::GetEE2RecEnd();
		for (auto& kv : s_blocks)
			s_graveyard.push_back(std::move(kv.second));
		s_blocks.clear();
		s_links.clear(); // the code is gone: nothing may be patched there again
		s_fault_sites.clear();
		ClearCache();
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
			ApplyClear(local[i].addr, local[i].size_words), st_clears++;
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
			const u32 cfg = (EmuConfig.Speedhacks.WaitLoop ? 1u : 0u) | (EmuConfig.Gamefixes.GoemonTlbHack ? 2u : 0u);
			if (cfg != s_compiled_cfg)
			{
				s_compiled_cfg = cfg; // compiled into the branch tails and plans
				DropAllCode();
			}
			if (g_eeFprSlotsRelocated != s_fpr_relocated)
			{
				s_fpr_relocated = g_eeFprSlotsRelocated; // LWC1/SWC1 compiled for the other FPR format
				DropAllCode();
			}
			if (EighthsPerCycle() != s_cache_eighths)
			{
				s_cache_eighths = EighthsPerCycle();
				ClearCache();
			}
			if ((++st_loops & ((1u << 24) - 1)) == 0)
				__android_log_print(ANDROID_LOG_INFO, "EE2", "loops=%llu builds=%llu stale=%llu fallback=%llu manual=%llu clears=%llu flush=%llu blocks=%zu",
					(unsigned long long)st_loops, (unsigned long long)st_builds, (unsigned long long)st_stale, (unsigned long long)st_fallback,
					(unsigned long long)st_manual, (unsigned long long)st_clears, (unsigned long long)st_flush, s_blocks.size());
			if (const Block* b = Lookup(cpuRegs.pc))
				reinterpret_cast<void (*)(const void*)>(const_cast<u8*>(s_enter))(b->code);
			else
			{
				st_fallback++;
				intExecOneForEE2();
			}
		}
	}
} // namespace ee2
