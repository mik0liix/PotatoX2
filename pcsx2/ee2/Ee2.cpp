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

#include <atomic>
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

namespace a64 = vixl::aarch64;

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
			Block* block;
		};
		constexpr u32 kCacheBits = 16;
		CacheEntry s_cache[1u << kCacheBits];
		__fi CacheEntry& CacheSlot(u32 pc) { return s_cache[(pc >> 2) & ((1u << kCacheBits) - 1)]; }
		void ClearCache() { std::memset(s_cache, 0, sizeof(s_cache)); }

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
				ce = {pc, r};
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
		u8* s_code_end = nullptr;
		constexpr size_t kCodeSlack = 256 * 1024; // a block never needs more

		const a64::Register RSTATE = a64::x19;  // &cpuRegs
		const a64::Register RCYCLES = a64::x20; // &cpuBlockCycles (the interpreter's)
		const a64::Register RBREAK = a64::x21;  // &g_ee2Break

		constexpr s64 GprOff(u32 r) { return static_cast<s64>(offsetof(cpuRegisters, GPR) + r * sizeof(GPR_reg)); }
		constexpr s64 kOffHI = static_cast<s64>(offsetof(cpuRegisters, HI));
		constexpr s64 kOffLO = static_cast<s64>(offsetof(cpuRegisters, LO));
		constexpr s64 kOffPC = static_cast<s64>(offsetof(cpuRegisters, pc));
		constexpr s64 kOffCode = static_cast<s64>(offsetof(cpuRegisters, code));
		constexpr s64 kOffBranch = static_cast<s64>(offsetof(cpuRegisters, branch));

		a64::MemOperand Gpr(u32 r) { return a64::MemOperand(RSTATE, GprOff(r)); }

		// rs's low 64 bits into x (r0 reads as zero: it is never written).
		void LoadGpr(const a64::Register& x, u32 r)
		{
			if (r == 0)
				armAsm->Mov(x, 0);
			else
				armAsm->Ldr(x, Gpr(r));
		}
		void LoadGpr32(const a64::Register& w, u32 r)
		{
			if (r == 0)
				armAsm->Mov(w, 0);
			else
				armAsm->Ldr(w, Gpr(r));
		}

		// The instructions with a native body: pure register arithmetic that
		// cannot raise, touch memory or read cpuRegs.code / pc. Each mirrors the
		// interpreter's implementation (R5900OpcodeImpl.cpp) bit for bit,
		// writing only UD[0] of the destination and nothing for r0.
		bool EmitNative(u32 code)
		{
			const u32 op = code >> 26;
			const u32 rs = (code >> 21) & 31, rt = (code >> 16) & 31, rd = (code >> 11) & 31, sa = (code >> 6) & 31;
			const s64 imm = static_cast<s16>(code & 0xFFFF);
			const u64 immu = code & 0xFFFF;
			const a64::Register x0 = a64::x0, x1 = a64::x1, w0 = a64::w0, w1 = a64::w1;

			auto store64 = [&](u32 r) { armAsm->Str(x0, Gpr(r)); };
			auto sext32_store = [&](u32 r) { armAsm->Sxtw(x0, w0); armAsm->Str(x0, Gpr(r)); };

			if (op == 0)
			{
				const u32 fn = code & 63;
				switch (fn)
				{
					case 0x00: // SLL (also NOP)
					case 0x02: // SRL
					case 0x03: // SRA
						if (rd == 0)
							return true;
						LoadGpr32(w0, rt);
						if (fn == 0x00)
							armAsm->Lsl(w0, w0, sa);
						else if (fn == 0x02)
							armAsm->Lsr(w0, w0, sa);
						else
							armAsm->Asr(w0, w0, sa);
						sext32_store(rd);
						return true;
					case 0x04: // SLLV
					case 0x06: // SRLV
					case 0x07: // SRAV
						if (rd == 0)
							return true;
						LoadGpr32(w0, rt);
						LoadGpr32(w1, rs); // the shift uses the low 5 bits; the w-form shifts mask them the same
						if (fn == 0x04)
							armAsm->Lsl(w0, w0, w1);
						else if (fn == 0x06)
							armAsm->Lsr(w0, w0, w1);
						else
							armAsm->Asr(w0, w0, w1);
						sext32_store(rd);
						return true;
					case 0x0A: // MOVZ
					case 0x0B: // MOVN
					{
						if (rd == 0)
							return true;
						a64::Label skip;
						LoadGpr(x1, rt);
						if (fn == 0x0A)
							armAsm->Cbnz(x1, &skip);
						else
							armAsm->Cbz(x1, &skip);
						LoadGpr(x0, rs);
						store64(rd);
						armAsm->Bind(&skip);
						return true;
					}
					case 0x10: // MFHI
					case 0x12: // MFLO
						if (rd == 0)
							return true;
						armAsm->Ldr(x0, a64::MemOperand(RSTATE, fn == 0x10 ? kOffHI : kOffLO));
						store64(rd);
						return true;
					case 0x11: // MTHI
					case 0x13: // MTLO
						LoadGpr(x0, rs);
						armAsm->Str(x0, a64::MemOperand(RSTATE, fn == 0x11 ? kOffHI : kOffLO));
						return true;
					case 0x14: // DSLLV
					case 0x16: // DSRLV
					case 0x17: // DSRAV
						if (rd == 0)
							return true;
						LoadGpr(x0, rt);
						LoadGpr(x1, rs); // the x-form shifts mask the amount to 6 bits, as & 0x3f does
						if (fn == 0x14)
							armAsm->Lsl(x0, x0, x1);
						else if (fn == 0x16)
							armAsm->Lsr(x0, x0, x1);
						else
							armAsm->Asr(x0, x0, x1);
						store64(rd);
						return true;
					case 0x21: // ADDU
					case 0x23: // SUBU
						if (rd == 0)
							return true;
						LoadGpr32(w0, rs);
						LoadGpr32(w1, rt);
						if (fn == 0x21)
							armAsm->Add(w0, w0, w1);
						else
							armAsm->Sub(w0, w0, w1);
						sext32_store(rd);
						return true;
					case 0x24: // AND
					case 0x25: // OR
					case 0x26: // XOR
					case 0x27: // NOR
					case 0x2D: // DADDU
					case 0x2F: // DSUBU
					case 0x2A: // SLT
					case 0x2B: // SLTU
						if (rd == 0)
							return true;
						LoadGpr(x0, rs);
						LoadGpr(x1, rt);
						switch (fn)
						{
							case 0x24: armAsm->And(x0, x0, x1); break;
							case 0x25: armAsm->Orr(x0, x0, x1); break;
							case 0x26: armAsm->Eor(x0, x0, x1); break;
							case 0x27: armAsm->Orr(x0, x0, x1); armAsm->Mvn(x0, x0); break;
							case 0x2D: armAsm->Add(x0, x0, x1); break;
							case 0x2F: armAsm->Sub(x0, x0, x1); break;
							case 0x2A: armAsm->Cmp(x0, x1); armAsm->Cset(x0, a64::lt); break;
							case 0x2B: armAsm->Cmp(x0, x1); armAsm->Cset(x0, a64::lo); break;
						}
						store64(rd);
						return true;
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
						LoadGpr(x0, rt);
						if (fn == 0x38 || fn == 0x3C)
							armAsm->Lsl(x0, x0, amount);
						else if (fn == 0x3A || fn == 0x3E)
							armAsm->Lsr(x0, x0, amount);
						else
							armAsm->Asr(x0, x0, amount);
						store64(rd);
						return true;
					}
					default:
						return false;
				}
			}

			switch (op)
			{
				case 0x09: // ADDIU
					if (rt == 0)
						return true;
					LoadGpr32(w0, rs);
					armAsm->Add(w0, w0, static_cast<u32>(static_cast<s32>(imm)));
					sext32_store(rt);
					return true;
				case 0x19: // DADDIU
					if (rt == 0)
						return true;
					LoadGpr(x0, rs);
					armAsm->Add(x0, x0, imm);
					store64(rt);
					return true;
				case 0x0A: // SLTI
				case 0x0B: // SLTIU
					if (rt == 0)
						return true;
					LoadGpr(x0, rs);
					armAsm->Mov(x1, imm); // SLTIU compares against the sign-extended immediate as unsigned
					armAsm->Cmp(x0, x1);
					armAsm->Cset(x0, op == 0x0A ? a64::lt : a64::lo);
					store64(rt);
					return true;
				case 0x0C: // ANDI
				case 0x0D: // ORI
				case 0x0E: // XORI
					if (rt == 0)
						return true;
					LoadGpr(x0, rs);
					if (op == 0x0C)
						armAsm->And(x0, x0, immu);
					else if (op == 0x0D)
						armAsm->Orr(x0, x0, immu);
					else
						armAsm->Eor(x0, x0, immu);
					store64(rt);
					return true;
				case 0x0F: // LUI
					if (rt == 0)
						return true;
					armAsm->Mov(x0, static_cast<s64>(static_cast<s32>(code << 16)));
					store64(rt);
					return true;
				default:
					return false;
			}
		}

		void AddCycles(u32 eighths)
		{
			if (eighths == 0)
				return;
			armAsm->Ldr(a64::w0, a64::MemOperand(RCYCLES));
			armAsm->Add(a64::w0, a64::w0, eighths);
			armAsm->Str(a64::w0, a64::MemOperand(RCYCLES));
		}

		void EmitEpilogue()
		{
			armAsm->Ldp(a64::x23, a64::x24, a64::MemOperand(a64::sp, 48));
			armAsm->Ldp(a64::x21, a64::x22, a64::MemOperand(a64::sp, 32));
			armAsm->Ldp(a64::x19, a64::x20, a64::MemOperand(a64::sp, 16));
			armAsm->Ldp(a64::x29, a64::x30, a64::MemOperand(a64::sp, 64, a64::PostIndex));
			armAsm->Ret();
		}

		void StorePC(u32 pc)
		{
			armAsm->Mov(a64::w0, pc);
			armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffPC));
		}

		void Arm(u32 charge)
		{
			armAsm->Mov(a64::w0, 1);
			armAsm->Mov(a64::w1, charge);
			armAsm->Stp(a64::w0, a64::w1, a64::MemOperand(RBREAK));
		}

		// After an armed call: to `consumed` if an exception broke the path, else disarm.
		void Disarm(a64::Label* consumed)
		{
			armAsm->Ldr(a64::w0, a64::MemOperand(RBREAK));
			armAsm->Cbz(a64::w0, consumed);
			armAsm->Str(a64::wzr, a64::MemOperand(RBREAK));
		}

		// The delay slot, as the interpreter runs it: in a taken branch with
		// cpuRegs.branch set (an exception clears it and doBranch still updates
		// the cycle count and tests events), otherwise as a plain instruction.
		void EmitSlot(const Block::Plan& p, u32 spc, bool taken, a64::Label& exit)
		{
			AddCycles(p.slot_eighths);
			if (EmitNative(p.slot_code))
				return;
			StorePC(spc + 4);
			armAsm->Mov(a64::w0, p.slot_code);
			armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffCode));
			if (taken)
			{
				armAsm->Mov(a64::w0, 1);
				armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffBranch));
			}
			Arm(p.slot_break);
			armEmitCall(reinterpret_cast<const void*>(p.slot_fn));
			if (!taken)
			{
				Disarm(&exit);
				return;
			}
			a64::Label exc, ok;
			Disarm(&exc);
			armAsm->B(&ok);
			armAsm->Bind(&exc);
			armEmitCall(reinterpret_cast<const void*>(&intEE2UpdateAndEventTest));
			armAsm->B(&exit);
			armAsm->Bind(&ok);
		}

		// The path's branch and delay slot with the interpreter's semantics
		// (Interpreter.cpp's handlers and doBranch), every charge precomputed.
		void EmitBranch(const Block& b, u32 bpc, u32 pending, a64::Label& exit)
		{
			const Block::Plan& p = b.plan;
			AddCycles(pending);
			if (p.reg_jump)
				LoadGpr32(a64::w23, p.rs); // JALR reads rs before the link (rd may be rs)
			else if (p.link != 0)
			{
				// BLTZAL & co. link first and then compare (rs may be ra).
				armAsm->Mov(a64::x0, static_cast<u64>(bpc + 8));
				armAsm->Str(a64::x0, Gpr(p.link));
			}
			if (p.cond != 0xFF)
			{
				LoadGpr(a64::x0, p.rs);
				if (p.cmp_rt)
				{
					LoadGpr(a64::x1, p.rt);
					armAsm->Cmp(a64::x0, a64::x1);
				}
				else
					armAsm->Cmp(a64::x0, 0);
				armAsm->Cset(a64::w22, static_cast<a64::Condition>(p.cond));
			}
			if (p.reg_jump && p.link != 0)
			{
				armAsm->Mov(a64::x0, static_cast<u64>(bpc + 8));
				armAsm->Str(a64::x0, Gpr(p.link));
			}
			a64::Label nt;
			if (p.cond != 0xFF)
				armAsm->Cbz(a64::w22, &nt);

			// Taken.
			EmitSlot(p, bpc + 4, true, exit);
			AddCycles(p.taken_end);
			StorePC(bpc + 8); // the idle-loop check measures from here
			if (p.reg_jump)
				armAsm->Mov(a64::w0, a64::w23);
			else
				armAsm->Mov(a64::w0, p.target);
			armEmitCall(reinterpret_cast<const void*>(&intEE2TakenBranch));
			if (p.cond == 0xFF)
				return;
			armAsm->B(&exit);

			armAsm->Bind(&nt);
			if (p.likely)
			{
				AddCycles(p.likely_nt_end);
				StorePC(bpc + 8);
				armEmitCall(reinterpret_cast<const void*>(&intEE2EventTest));
				return;
			}
			if (p.test_nt)
			{
				StorePC(bpc + 4);
				Arm(p.branch_break);
				armEmitCall(reinterpret_cast<const void*>(&intEE2EventTest));
				Disarm(&exit);
			}
			EmitSlot(p, bpc + 4, false, exit);
			AddCycles(p.nt_end);
			StorePC(bpc + 8);
		}

		// A block as one host function. Instructions with a native body run in
		// place; every other one is a call to its interpreter handler with the
		// same pc/code/cycle/path-break bookkeeping the interpreter does.
		// Charges of native instructions are batched into the next call or exit:
		// nothing reads the cycle accumulator in between.
		bool Emit(Block& b)
		{
			if (!s_code_ptr || static_cast<size_t>(s_code_end - s_code_ptr) < kCodeSlack)
				return false;
			armSetAsmPtr(s_code_ptr, s_code_end - s_code_ptr, nullptr);
			u8* const start = armStartBlock();

			armAsm->Stp(a64::x29, a64::x30, a64::MemOperand(a64::sp, -64, a64::PreIndex));
			armAsm->Mov(a64::x29, a64::sp);
			armAsm->Stp(a64::x19, a64::x20, a64::MemOperand(a64::sp, 16));
			armAsm->Stp(a64::x21, a64::x22, a64::MemOperand(a64::sp, 32));
			armAsm->Stp(a64::x23, a64::x24, a64::MemOperand(a64::sp, 48));
			armMoveAddressToReg(RSTATE, &cpuRegs);
			armMoveAddressToReg(RCYCLES, &intBlockCyclesRef());
			armMoveAddressToReg(RBREAK, &g_ee2Break);

			a64::Label exit;
			u32 pending = 0;
			u32 pc = b.start;
			for (const Inst& in : b.insts)
			{
				pending += in.eighths;
				if (EmitNative(in.code))
				{
					pc += 4;
					continue;
				}
				AddCycles(pending);
				pending = 0;
				armAsm->Mov(a64::w0, pc + 4);
				armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffPC));
				armAsm->Mov(a64::w0, in.code);
				armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffCode));
				armAsm->Mov(a64::w0, 1);
				armAsm->Mov(a64::w1, in.end_none);
				armAsm->Stp(a64::w0, a64::w1, a64::MemOperand(RBREAK));
				armEmitCall(reinterpret_cast<const void*>(in.fn));
				armAsm->Ldr(a64::w0, a64::MemOperand(RBREAK));
				armAsm->Cbz(a64::w0, &exit); // an exception broke the path; charged in intIssuePathBreak
				armAsm->Str(a64::wzr, a64::MemOperand(RBREAK));
				a64::Label next;
				armAsm->Ldr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
				armAsm->Mov(a64::w1, pc + 4);
				armAsm->Cmp(a64::w0, a64::w1);
				armAsm->B(a64::eq, &next);
				AddCycles(in.end_none); // a redirect without an exception (ERET)
				armAsm->B(&exit);
				armAsm->Bind(&next);
				pc += 4;
			}

			if (b.end == End::None)
			{
				AddCycles(pending + b.insts.back().end_none);
				armAsm->Mov(a64::w0, pc);
				armAsm->Str(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			}
			else if (!b.plan.native)
			{
				AddCycles(pending);
				armMoveAddressToReg(a64::x0, &b);
				armEmitCall(reinterpret_cast<const void*>(&RunBranch));
			}
			else
			{
				EmitBranch(b, pc, pending + b.branch_eighths, exit);
			}
			armAsm->Bind(&exit);
			EmitEpilogue();

			s_code_ptr = armEndBlock();
			armSetAsmPtr(nullptr, 0, nullptr);
			b.code = start;
			return true;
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
			ClearCache();
			s_by_vpage.clear();
			s_by_ppage.clear();
			s_code_ptr = SysMemory::GetEE2Rec();
			s_code_end = SysMemory::GetEE2RecEnd();
		}
	} // namespace

	void Reset()
	{
		s_code_ptr = SysMemory::GetEE2Rec();
		s_code_end = SysMemory::GetEE2RecEnd();
		for (auto& kv : s_blocks)
			s_graveyard.push_back(std::move(kv.second));
		s_blocks.clear();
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
			if ((++st_loops & ((1u << 24) - 1)) == 0)
				__android_log_print(ANDROID_LOG_INFO, "EE2", "loops=%llu builds=%llu stale=%llu fallback=%llu manual=%llu clears=%llu flush=%llu blocks=%zu",
					(unsigned long long)st_loops, (unsigned long long)st_builds, (unsigned long long)st_stale, (unsigned long long)st_fallback,
					(unsigned long long)st_manual, (unsigned long long)st_clears, (unsigned long long)st_flush, s_blocks.size());
			if (const Block* b = Lookup(cpuRegs.pc))
				reinterpret_cast<void (*)()>(const_cast<void*>(b->code))();
			else
			{
				st_fallback++;
				intExecOneForEE2();
			}
		}
	}
} // namespace ee2
