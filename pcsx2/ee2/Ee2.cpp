// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include <map>
#include <tuple>
#include <arm_neon.h>
#include "Counters.h"
#include "ee2/Ee2.h"

#include "Common.h"
#include "R5900.h"
#include "R5900IssueModel.h"
#include "R5900OpcodeTables.h"
#include "VU.h"
#include "vtlb.h"
#include "Memory.h"
#include "arm64/AsmHelpers.h"
#include "common/Perf.h"
#include "EECycleRate.h"
#include "IopThread/IopThreadMode.h"
#include "GS/GSLittleStage.h"
#include "VMManager.h"
#include "common/FileSystem.h"
#include "common/Path.h"
#if defined(__ANDROID__)
#include <sched.h>
#endif

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <deque>
#include <functional>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#include <android/log.h>
#include <cstdlib>
// A switch is read from the system property, or from the environment (dots as
// underscores, DEBUG_ARMSX2_EE2=1) for the headless runner, where there are no properties.
static int Ee2Prop(const char* name, char* v)
{
	char env[64];
	size_t i = 0;
	for (; name[i] && i + 1 < sizeof(env); i++)
		env[i] = name[i] == '.' ? '_' : static_cast<char>(name[i] >= 'a' && name[i] <= 'z' ? name[i] - 32 : name[i]);
	env[i] = 0;
	if (const char* e = std::getenv(env))
	{
		std::strncpy(v, e, PROP_VALUE_MAX - 1);
		return static_cast<int>(std::strlen(v));
	}
	return __system_property_get(name, v);
}
#endif
// Counters for the EE2 logcat line (RunLoop).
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
		u32 Off2();
		u8 HotOf(u32 bpc);
		bool WaitLoopMaySkip(u32 tar, u32 pc_after_slot);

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
				bool slot_ends = false; // likely, the slot ends the path (BREAK & co.): the taken side is RunBranch's
				u8 hot = 0;           // learned: 0 unknown, 1 not taken nearly always, 2 taken nearly always
				u32 rs = 0, rt = 0;
				u32 link = 0;         // register written with the return address, 0 if none
				u32 target = 0;       // static target
				u32 slot_code = 0;
				void (*slot_fn)() = nullptr;
				u32 slot_eighths = 0, slot_break = 0, taken_end = 0, nt_end = 0, branch_break = 0, likely_nt_end = 0;
			} plan;
			u32 xslot = 0; // the delay slot's pc when it lies on the next page (registered there too)
			std::vector<u32> words; // manual pages: the block's words incl. the branch and its slot
			// A superblock's next segment: the path from a plain conditional
			// branch's fall-through (bpc + 8), compiled on in the same code so the
			// register and VU0 caches carry over. Each segment is its own issue path.
			std::unique_ptr<Block> cont;
			bool cont_tk = false; // the next segment is the taken side's target (a trace), not bpc + 8
			u32 cont_ret = 0;     // JR ra whose next segment is the return of a call the trace went into: that pc
			u32 px_sig = 0;       // its page's extra registers (0: none); a link inside the page needs the same
			u32 thunk = 0;        // bytes before the body: the entry's loads of those registers
			const void* code = nullptr; // the compiled block: void()
			u32 prefix = 0;             // bytes of main line and side-path entries (the same lazy or full)
			// Built but not installed yet (the builder's output, Install's input):
			// its links and fault sites as code offsets, its words as built, the
			// code's size and the code epoch it was built in.
			struct PLink
			{
				u32 site, cold, target, sig;
			};
			std::vector<PLink> plinks;
			std::vector<std::pair<u32, u32>> pfaults;
			// Learning: a conditional branch's counters (taken, not taken) in s_bcnt.
			struct BLearn
			{
				u32 bpc, tk, nt;
			};
			std::vector<BLearn> blearn;
			bool learn_build = false; // built with the counters (a trap's rebuild must be too)
			std::vector<u32> check;
			std::vector<std::pair<u32, u32>> check_at; // the segments' words in `check`: (pc, count)
			u32 code_size = 0;          // the main line's bytes (code_size is also where the cold part starts in offsets)
			const void* cold = nullptr; // the cold part: side paths, trap entries, taken exits' slow sides
			u32 cold_size = 0;
			u32 epoch = 0;
			// The superblock's instruction budget it was built with (a lazy side
			// path's full rebuild uses the same), and whether the budget cut it
			// short (then the garland builds it whole later: upgrade).
			u32 budget = 0;
			bool cut = false;
			bool upgrade = false;
			// The hot zone (ee2off2 0x800000 off): outside it a block counts its
			// entries (s_bcnt[heat]); the arbiter rebuilds the hot ones into the
			// zone, in the order they pass to each other, without the counter.
			u32 heat = ~0u;
			u32 heat_seen = 0;
			u32 heat_rec = ~0u; // its entry in s_heat_recs (HeatListOn)
			bool zone = false;
			std::vector<u32> succ; // the targets its links go to
			u32 bytes() const { return (static_cast<u32>(insts.size()) + (end == End::Branch ? 1u : 0u)) * 4; }
		};

		// A trap's rebuild: the old block, whose words, page mode and cycle rate the scan
		// takes instead of memory's and the page table's now (the game may have
		// written the code or a page may have gone manual since; the layout must not change).
		thread_local const Block* s_freeze = nullptr;
		bool FreezeWord(u32 pc, u32& w)
		{
			for (const Block* c = s_freeze; c; c = c->cont.get())
			{
				if (pc < c->start)
					continue;
				const u32 i = (pc - c->start) / 4;
				const u32 n = static_cast<u32>(c->insts.size());
				if (i < n)
					return w = c->insts[i].code, true;
				if (c->end == End::Branch && i == n)
					return w = c->branch_code, true;
				if (c->end == End::Branch && c->plan.native && i == n + 1)
					return w = c->plan.slot_code, true;
			}
			return false;
		}
		std::unordered_map<u32, std::unique_ptr<Block>> s_blocks;      // by virtual start pc
		// The counted blocks (outside the zone) in one dense array for ZoneTick
		// (HeatListOn): it reads their counters there, the Block of a block only
		// when it picks it. 2026-12-14, PC model: its walk over all of s_blocks
		// (some 10k nodes and Blocks over thousands of heap pages) every 15
		// frames was EE2's largest source of data TLB misses: 3.1k a frame and
		// 1.8k walks.
		bool HeatListOn() { return !(Off2() & 512); }
		struct HeatRec
		{
			u32 start, heat, seen;
			Block* b;
		};
		std::vector<HeatRec> s_heat_recs;
		void HeatRecDrop(Block* b)
		{
			const u32 i = b->heat_rec;
			if (i == ~0u)
				return;
			b->heat_rec = ~0u;
			if (i + 1 != s_heat_recs.size())
			{
				s_heat_recs[i] = s_heat_recs.back();
				s_heat_recs[i].b->heat_rec = i;
			}
			s_heat_recs.pop_back();
		}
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
		// The compact cache (CompactCacheOn): the dispatcher's half only, the
		// pc and the entry's offset in the code region in one 8-byte word, so
		// the table is a quarter as many pages (2026-12-14, PC model: the 32-byte
		// table's 497 pages took 4.6k data TLB misses and 0.65k walks a frame);
		// the blocks for Lookup in a table of their own, off the dispatch path.
		bool CompactCacheOn() { return !(Off2() & 131072); }
		struct CacheEntry8
		{
			u32 pc;
			u32 off; // the entry's offset in the code region; 0: none (the stubs are there)
		};
		alignas(4096) CacheEntry8 s_cache8[1u << kCacheBits];
		Block* s_cache_blk[1u << kCacheBits];
		__fi u32 CacheIndex(u32 pc) { return (pc >> 2) & ((1u << kCacheBits) - 1); }
		u32 CodeOff(const void* code)
		{
			const u8* const base = SysMemory::GetEE2Rec();
			const u8* const p = static_cast<const u8*>(code);
			if (!p || p <= base || p >= SysMemory::GetEE2RecEnd())
				return 0; // not entered from the dispatcher: RunLoop takes it
			return static_cast<u32>(p - base);
		}
		void UnlinkAll();
		void ClearCache()
		{
			std::memset(s_cache, 0, sizeof(s_cache));
			std::memset(s_cache8, 0, sizeof(s_cache8));
			std::memset(s_cache_blk, 0, sizeof(s_cache_blk));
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

		bool RetOn();
		// No return may go into code that is going away.
		void ClearRet()
		{
			for (auto& e : g_ee2Ctx.rs)
				e.pc = 1;
		}
		void Drop(u32 start)
		{
			auto it = s_blocks.find(start);
			if (it == s_blocks.end())
				return;
			ClearRet();
			Unlink(start);
			HeatRecDrop(it->second.get());
			CacheEntry& ce = CacheSlot(start);
			if (ce.block == it->second.get())
				ce = {};
			const u32 ci = CacheIndex(start);
			if (s_cache_blk[ci] == it->second.get())
			{
				s_cache_blk[ci] = nullptr;
				s_cache8[ci] = {};
			}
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
			// A slot on the next page: the block is registered and protected
			// there too (Install), unless that page is checked by hand.
			const bool cross = (spc & 0xFFF) == 0;
			if (cross && !s_freeze && (b.manual || ((spc >> 12) == 0x81) || ((spc >> 12) == 0x80001) || mmap_GetRamPageInfo(spc & 0x1FFFFFFF) == ProtMode_Manual))
				ok = false;
			bool valid = false;
			u32 slot = 0;
			if (s_freeze) // native then only if it was (its slot is among the old words)
				valid = ok && FreezeWord(spc, slot);
			else
				slot = ok ? vtlb_ramRead<mem32_t>(spc, &valid) : 0;
			if (!ok || !valid || Issue::IsBranch(slot) || (GetInstruction(slot).flags & IS_BRANCH))
				return; // RunBranch
			if (Issue::EndsPath(slot))
			{
				// The compilers' divide-by-zero guard (BEQL rt, zero; BREAK):
				// not taken, the slot is skipped and the path goes on natively.
				if (!p.likely || p.fcc)
					return; // RunBranch
				p.slot_ends = true;
			}
			if (cross)
				b.xslot = spc;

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
			p.hot = HotOf(bpc);
			b.plan = p;
		}

		Block* LookupSlow(u32 pc);

		// The path from `start` to its branch (with the plan), its end, or the page edge.
		void ScanPath(Block& b, u32 start)
		{
			const u32 E = b.eighths_per_cycle;
			Issue::State st;
			Issue::Reset(st);
			for (u32 pc = start;; pc += 4)
			{
				bool valid = false;
				u32 code = 0;
				if (!s_freeze || !(valid = FreezeWord(pc, code)))
					code = vtlb_ramRead<mem32_t>(pc, &valid);
				if (!valid)
					break;
				const OPCODE& op = GetInstruction(code);
				if (Issue::IsBranch(code) || (op.flags & IS_BRANCH))
				{
					b.branch_eighths = Issue::Step(st, pc, code) * E;
					b.after_branch = st;
					b.branch_code = code;
					b.branch_fn = op.interpret;
					b.end = End::Branch;
					PlanBranch(b, pc, code, st, E);
					break;
				}
				Inst in;
				in.code = code;
				in.fn = op.interpret;
				in.eighths = Issue::Step(st, pc, code) * E;
				in.end_none = Issue::EndCost(st, Issue::Exit::None) * E;
				b.insts.push_back(in);
				if (Issue::EndsPath(code) || ((pc + 4) & 0xFFF) == 0)
					break;
			}
		}

		bool SuperOn() { return !(Off() & 0x10000000); }
		// Learned branch sides (the arbiter's counts): the rare side out of line,
		// and a superblock does not go on past a branch nearly always taken.
		bool HotOn() { return !(Off() & 0x80000); }
		std::mutex s_hot_mu;
		std::unordered_map<u32, u8> s_hot;     // branch pc -> Plan::hot
		std::unordered_set<u32> s_learned;    // block starts whose branches were learned
		// A trap's rebuild: the verdicts and the learning its block was built with.
		thread_local const std::unordered_map<u32, u8>* s_hot_override = nullptr;
		thread_local int s_learn_override = -1;
		thread_local int s_heat_override = -1; // a trap's rebuild: an entry counter as the lazy block had
		thread_local bool s_zone_build = false; // emitting into the hot zone (EE thread)
		bool ZoneOn() { return !(Off2() & 0x800000); }
		bool ZoneByHeatOnly() { return (Off2() & 0x1000000) != 0; } // order by heat alone, not by who passes to whom
		// The zone takes the blocks behind 99.9% of the entries (was 98%, at most 3000).
		bool WideZoneOn() { return !(Off2() & 0x4000000); } // with StopUnjudged: touched code pages 1122 -> 1088 (PC, 2026-12-14)
		// A learned block's superblock stops at a branch no learning has judged
		// (its fall-through, never counted, mostly never runs: 2026-12-14, 86% of
		// the never-run code in the hot main lines); the rest is its own block,
		// built only if it runs.
		bool StopUnjudgedOn() { return !(Off2() & 0x8000000); }
		// A learned block's superblock does not go on into code that is a learned
		// block's own start: it passes to that block (one copy of the hot code;
		// 2026-12-14: each guest instruction was in 1.48 blocks on average).
		bool NoDupOn() { return !(Off2() & 0x10000000); }
		// The zone's code in wide windows (~0.9 MB): the main lines packed from
		// the bottom, the cold parts packed from the top, so the rarely run code
		// no longer sits between the hot code (2026-12-14, device: the zone's cold
		// parts doubled the pages the EE thread ran in, iTLB walks). The event
		// test's TBZ (+-32 KB) becomes ADDS + B.PL (+-1 MB) to reach.
		bool FarColdOn() { return !(Off2() & 0x40000000); }
		// The zone in the order blocks were first built (whole chains), not hottest
		// first (2026-12-14, PC fetch model: iTLB misses 0.94 -> 0.48 per 1000
		// instructions; device: iTLB refills 2.56 -> 1.62 (old EE 1.57), IPC 0.585 ->
		// 0.632 (old EE 0.613)).
		bool FirstBuildOrderOn() { return !(Off2() & 0x80000000); }
		// The zone's order key: the guest address's first install ever, kept over
		// rebuilds (a relearned block keeps its place among the blocks it runs
		// with; its heat counter's index is new). Off: ee2off2 0x2000000.
		bool FirstSeqOn() { return !(Off2() & 0x2000000); }
		std::unordered_map<u32, u32> s_first_seq; // guest start -> order of first install (EE thread)
		u32 FirstSeq(u32 start)
		{
			auto it = s_first_seq.find(start);
			return it == s_first_seq.end() ? ~0u : it->second;
		}
		u8 HotOf(u32 bpc)
		{
			if (!HotOn())
				return 0;
			if (s_hot_override)
			{
				auto it = s_hot_override->find(bpc);
				return it == s_hot_override->end() ? 0 : it->second;
			}
			std::lock_guard<std::mutex> lk(s_hot_mu);
			auto it = s_hot.find(bpc);
			return it == s_hot.end() ? 0 : it->second;
		}
		// The verdicts kept on disk per game (the cache folder, like the shader
		// cache): a game's next run builds its blocks in their learned layout at
		// once, no counters. Read before the game's first block, written a few
		// seconds after new verdicts (on another thread).
		u32 s_hot_crc = 0;         // the game whose verdicts are loaded
		std::string s_hot_path;
		u32 s_hot_unsaved = 0;     // verdicts since the last write
		u64 s_hot_saved_at = 0;    // cntvct of the last write
		std::string HotPathFor(const std::string& serial, u32 crc)
		{
			const std::string dir = Path::Combine(EmuFolders::Cache, "ee2");
			FileSystem::EnsureDirectoryExists(dir.c_str(), false);
			return Path::Combine(dir, fmt::format("{}_{:08X}.txt", serial.empty() ? std::string("unknown") : serial, crc));
		}
		// On the EE thread: the game changed (or is known now): its file in.
		void LoadHotForGame()
		{
			const u32 crc = VMManager::GetDiscCRC();
			if (crc == 0 || crc == s_hot_crc)
				return; // not known yet: again at the next look
			s_hot_crc = crc;
			s_hot_path = HotPathFor(VMManager::GetDiscSerial(), crc);
			std::FILE* f = FileSystem::OpenCFile(s_hot_path.c_str(), "r");
			if (!f)
				return;
			std::lock_guard<std::mutex> lk(s_hot_mu);
			char kind;
			unsigned a, h;
			while (std::fscanf(f, " %c %x %u", &kind, &a, &h) == 3)
			{
				if (kind == 'h')
					s_hot[a] = static_cast<u8>(h);
				else if (kind == 'l')
					s_learned.insert(a);
			}
			std::fclose(f);
			Console.WriteLn(fmt::format("EE2: {} branch verdicts, {} learned blocks from {}", s_hot.size(), s_learned.size(), s_hot_path));
		}
		u32 Off3();
		bool SaveCopyAwayOn() { return !(Off3() & 1); }
		void SaveHotSoon(u64 now, u64 freq)
		{
			if (!s_hot_unsaved || s_hot_path.empty() || now - s_hot_saved_at < freq * 5)
				return;
			s_hot_unsaved = 0;
			s_hot_saved_at = now;
			// Here only a copy of the tables; the text and the disk on the other thread.
			std::vector<std::pair<u32, u8>> hot;
			std::vector<u32> learned;
			// The copy on the writing thread too (SaveCopyAwayOn): walking the two
			// hash tables here cost the EE thread 0.45k data TLB misses a frame
			// (PC model, 2026-12-14). The lock keeps them still meanwhile.
			const bool away = SaveCopyAwayOn();
			if (!away)
			{
				std::lock_guard<std::mutex> lk(s_hot_mu);
				hot.assign(s_hot.begin(), s_hot.end());
				learned.assign(s_learned.begin(), s_learned.end());
			}
			std::thread([path = s_hot_path, hot = std::move(hot), learned = std::move(learned), away]() mutable {
				if (away)
				{
					std::lock_guard<std::mutex> lk(s_hot_mu);
					hot.assign(s_hot.begin(), s_hot.end());
					learned.assign(s_learned.begin(), s_learned.end());
				}
				std::string text;
				text.reserve((hot.size() + learned.size()) * 16);
				char line[32];
				for (const auto& kv : hot)
					text.append(line, std::snprintf(line, sizeof(line), "h %08x %u\n", kv.first, kv.second));
				for (u32 st : learned)
					text.append(line, std::snprintf(line, sizeof(line), "l %08x 0\n", st));
				const std::string tmp = path + ".tmp";
				if (FileSystem::WriteStringToFile(tmp.c_str(), text))
					FileSystem::RenamePath(tmp.c_str(), path.c_str());
			}).detach();
		}
		bool HasVerdict(u32 bpc)
		{
			std::lock_guard<std::mutex> lk(s_hot_mu);
			return s_hot.count(bpc) != 0;
		}
		bool Learned(u32 start)
		{
			std::lock_guard<std::mutex> lk(s_hot_mu);
			return s_learned.count(start) != 0;
		}
		constexpr u32 kBCnt = 1u << 18;
		// The counters at the head of the code region (CountNearOn): the code
		// counts with ADRP and the page offset, four instructions instead of a
		// 64-bit address in four moves and three more (2026-12-14: every entry
		// of a block outside the zone counts). Off: the static table.
		u32 s_bcnt_static[kBCnt];
		u32* s_bcnt = s_bcnt_static;
		bool CountNearOn() { return !(Off2() & 262144); }
		std::atomic<u32> s_bcnt_next{0};
		u32 NewCounter()
		{
			const u32 i = s_bcnt_next.fetch_add(1, std::memory_order_relaxed) & (kBCnt - 1);
			s_bcnt[i] = 0;
			return i;
		}
		constexpr int kMaxSegments = 16;
		constexpr size_t kMaxSuperInsts = 256;

		std::unordered_set<u32> s_need_full; // blocks a lazy side path of was taken in
		// PathFullOn: only the side paths that were taken get their code (by their
		// index in the block's lazy list); the rest stay traps. 2026-12-14: all of a
		// block's side paths came in at its first trap, and only 12.7% of that cold
		// code ever ran; on the device it doubled the zone's pages (iTLB walks).
		bool PathFullOn() { return !(Off2() & 0x20000000); }
		std::unordered_map<u32, std::vector<bool>> s_need_paths; // under s_need_mu
		thread_local std::vector<bool> s_full_paths;              // of the block being emitted
		thread_local bool s_emit_full = true; // the block being emitted gets its side paths now
		std::shared_mutex s_code_mu; // builders share it; DropAllCode/Reset take it alone
		std::mutex s_need_mu;        // s_need_full
		std::mutex s_slots_mu;       // s_fn_slots
		std::mutex s_region_mu;      // s_region_next
		u8* s_region_next = nullptr; // the code region not handed out yet
		thread_local u32 s_chunk_epoch = ~0u;
		std::atomic<u32> s_epoch{0}; // DropAllCode's count: a block built before it is not installed
		thread_local bool s_region_full = false;

		// Scan and emit, nothing registered (the caller holds s_code_mu shared).
		// The superblock: on through plain conditional branches' fall-throughs
		// on the same page (a clear of the page drops the whole block), while
		// the segments fit the budget. The pc of the segment the budget left
		// out, else 0.
		// A trace: the superblock goes on at the taken side's target where it
		// is the learned hot side (or an unconditional jump), on the same page,
		// not back into the trace (a loop keeps its exit and event test).
		bool TraceOn() { return !(Off2() & 1); }
		bool TraceJumps() { return !(Off2() & 2); }
		bool TraceTargetOk(const Block& head, u32 t);
		bool TraceFollows(const Block& head, const Block* cur)
		{
			const Block::Plan& p = cur->plan;
			if (!TraceOn() || !HotOn() || p.reg_jump || p.likely || p.slot_ends)
				return false;
			if (p.cond == 0xFF ? !TraceJumps() : p.hot != 2)
				return false;
			if (p.link == 31 && RetOn())
				return false; // a call: BL into the callee's own block (its return by RET), no copy
			if ((Off() & 0xC000) || g_ee2Ctx.cycle_rate != 0)
				return false;
			const u32 bpc = cur->start + static_cast<u32>(cur->insts.size()) * 4;
			if (EmuConfig.Speedhacks.WaitLoop && WaitLoopMaySkip(p.target, bpc + 8))
				return false;
			return TraceTargetOk(head, p.target);
		}
		bool TracePagesOn() { return !(Off2() & 4); }
		bool TraceRetOn() { return !(Off2() & 8); }
		// A segment may start at `t`: not the head, not back into the trace (a
		// loop keeps its exit and event test), on a page the trace may cover.
		bool TraceTargetOk(const Block& head, u32 t)
		{
			if (t == head.start || (t & 3))
				return false;
			if ((t >> 12) != (head.start >> 12))
			{
				if (!TracePagesOn() || ((t >> 12) == 0x81) || ((t >> 12) == 0x80001))
					return false;
				if (mmap_GetRamPageInfo(t & 0x1FFFFFFF) == ProtMode_Manual)
					return false;
			}
			for (const Block* s = &head; s; s = s->cont.get())
				if (t >= s->start && t < s->start + static_cast<u32>(s->insts.size() + 2) * 4)
					return false;
			return true;
		}
		// A trap's rebuild: the old block's segments, followed as they were (page
		// modes and such may have changed since; the layout must not).
		struct WalkStep
		{
			u32 start;
			bool tk;
			u32 ret;
		};
		thread_local const std::vector<WalkStep>* s_walk_override = nullptr;
		u32 WalkSegments(Block& head, u32 budget)
		{
			if (s_walk_override)
			{
				Block* cur = &head;
				for (const WalkStep& w : *s_walk_override)
				{
					auto c = std::make_unique<Block>();
					c->start = w.start;
					c->phys = w.start & 0x1FFFFFFF;
					c->eighths_per_cycle = head.eighths_per_cycle;
					ScanPath(*c, w.start);
					cur->cont = std::move(c);
					cur->cont_tk = w.tk;
					cur->cont_ret = w.ret;
					cur = cur->cont.get();
				}
				return 0;
			}
			Block* cur = &head;
			size_t total = cur->insts.size();
			const bool head_learned = (StopUnjudgedOn() || NoDupOn()) && HotOn() && !head.manual && Learned(head.start);
			u32 calls[kMaxSegments];
			int ncalls = 0; // the calls the trace went into: their return pcs
			for (int seg = 1; SuperOn() && seg < kMaxSegments; seg++)
			{
				const Block::Plan& p = cur->plan;
				if (cur->end != End::Branch || !p.native || p.likely)
					break;
				const u32 bpc = cur->start + static_cast<u32>(cur->insts.size()) * 4;
				u32 ret = 0;
				if (p.reg_jump && p.rs == 31 && p.link == 0 && ncalls > 0 && TraceRetOn() && TraceOn() && HotOn() &&
					!p.slot_ends && !(Off() & 0xC000) && g_ee2Ctx.cycle_rate == 0 && TraceTargetOk(head, calls[ncalls - 1]))
					ret = calls[--ncalls];
				const bool tk = !ret && TraceFollows(head, cur);
				if (!tk && !ret && (p.cond == 0xFF || p.hot == 2))
					break;
				if (!tk && !ret && p.hot == 0 && StopUnjudgedOn() && HotOn() && head_learned && !HasVerdict(bpc))
					break;
				if (NoDupOn() && head_learned && Learned(ret ? ret : tk ? p.target : bpc + 8))
					break;
				const u32 next = ret ? ret : tk ? p.target : bpc + 8;
				if (!tk && !ret && ((next >> 12) != (head.start >> 12) || (next & 0xFFF) == 0))
					break;
				if (tk && p.link == 31 && p.cond == 0xFF)
					calls[ncalls++] = bpc + 8;
				auto c = std::make_unique<Block>();
				c->start = next;
				c->phys = next & 0x1FFFFFFF;
				c->eighths_per_cycle = head.eighths_per_cycle;
				ScanPath(*c, next);
				if (c->insts.empty() && c->end != End::Branch)
					break;
				total += c->insts.size() + 2;
				if (total > budget)
					return budget < kMaxSuperInsts && total <= kMaxSuperInsts ? next : 0;
				cur->cont = std::move(c);
				cur->cont_tk = tk;
				cur->cont_ret = ret;
				cur = cur->cont.get();
			}
			return 0;
		}

		std::unique_ptr<Block> EmitScanned(std::unique_ptr<Block> b, u32 budget);
		std::unique_ptr<Block> BuildCodeInner(u32 start, u32 budget, std::unique_ptr<Block> pre);
		std::unique_ptr<Block> BuildCode(u32 start, u32 budget = kMaxSuperInsts, std::unique_ptr<Block> pre = nullptr)
		{
			return BuildCodeInner(start, budget, std::move(pre));
		}
		std::unique_ptr<Block> BuildCodeInner(u32 start, u32 budget, std::unique_ptr<Block> pre)
		{
			s_region_full = false;
			st_builds++;
			if (pre)
				return EmitScanned(std::move(pre), budget);
			auto b = std::make_unique<Block>();
			b->start = start;
			b->phys = start & 0x1FFFFFFF; // the RAM/ROM mirrors fold onto physical the way the old recompiler's HWADDR does
			b->eighths_per_cycle = s_freeze ? s_freeze->eighths_per_cycle : EighthsPerCycle();

			const bool thread_stack = ((start >> 12) == 0x81) || ((start >> 12) == 0x80001);
			const vtlb_ProtectionMode mode = thread_stack ? ProtMode_Manual : mmap_GetRamPageInfo(b->phys);
			b->manual = s_freeze ? s_freeze->manual : (mode == ProtMode_Manual);

			ScanPath(*b, start);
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
			else
			{
				b->cut = WalkSegments(*b, budget) != 0 && budget < kMaxSuperInsts;
			}
			return EmitScanned(std::move(b), budget);
		}

		// The scanned block (segments walked) on: its words, then its code.
		std::unique_ptr<Block> EmitScanned(std::unique_ptr<Block> b, u32 budget)
		{
			const u32 start = b->start;
			b->budget = budget;

			// The words as built, every segment's (they follow on): Install
			// compares them with memory once the page is watched.
			if (!b->manual)
				for (const Block* c = b.get(); c; c = c->cont.get())
				{
					b->check_at.push_back({c->start, static_cast<u32>(c->insts.size() + (c->end == End::Branch ? 1 : 0) + (c->plan.native ? 1 : 0))});
					for (const Inst& in : c->insts)
						b->check.push_back(in.code);
					if (c->end == End::Branch)
						b->check.push_back(c->branch_code);
					if (c->plan.native)
						b->check.push_back(c->plan.slot_code);
				}

			{
				std::lock_guard<std::mutex> lk(s_need_mu);
				s_emit_full = b->manual || (Off() & 0x80000000u) || s_need_full.count(start) != 0;
				s_full_paths.clear();
				if (!s_emit_full)
					if (auto np = s_need_paths.find(start); np != s_need_paths.end())
						s_full_paths = np->second;
			}
			const bool ok = Emit(*b);
			s_emit_full = true;
			s_full_paths.clear();
			if (!ok)
			{
				s_region_full = true; // the EE thread drops everything and asks again
				return nullptr;
			}
			b->epoch = s_epoch;
			return b;
		}

		Block* Install(std::unique_ptr<Block> b);
		u8* At(const Block& b, u32 off);
		Block* Build(u32 start, u32 budget = kMaxSuperInsts);
		Block* BuildZone(u32 start, u32 budget);
		Block* RebuildFrozen(u32 pc, u32 budget, bool zone);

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
			if (CompactCacheOn())
			{
				const u32 ci = CacheIndex(pc);
				Block* cb = s_cache_blk[ci];
				if (cb && s_cache8[ci].pc == pc && !cb->manual && cb->eighths_per_cycle == EighthsPerCycle())
					return cb;
				Block* r = LookupSlow(pc);
				if (r)
				{
					s_cache_blk[ci] = r;
					s_cache8[ci] = {pc, r->manual ? 0u : CodeOff(r->code)};
				}
				return r;
			}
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

		// The garland builder (debug.armsx2.ee2bg=1): a new block is built on a
		// thread on the little cores (GSLittleStage's set) while the EE thread
		// waits for it. One build at a time, and the EE thread does nothing
		// meanwhile, so the builder owns all of EE2's state for that time (the
		// hand-over is a release/acquire pair). Step one: it measures the wait.

		// Asked pc, state and answer share one cache line: one transfer each way.
		// The builders wait in WFE on this line: a store to it (an ask, or new
		// work: seq) wakes them.
		struct alignas(64) BgSlot
		{
			std::atomic<u32> state{0}; // 0 idle, 1 asked, 3 taken by a builder, 2 done
			std::atomic<u32> seq{0};   // bumped when work is queued
			u32 pc = 0;
			Block* result = nullptr;   // built, not installed (owned by the EE thread once done)
			bool full = false;         // the code region is full
			// The EE thread's own part of the ask (the arbiter): the block's scan
			// and plan, its portions already queued; null when it left it to the builder.
			Block* pre = nullptr;
			u32 budget = 0;
		};
		BgSlot s_bg;
		bool s_bg_started = false;
		int s_bg_count = 0;
		// Built ahead, for the EE thread to install between blocks.
		std::mutex s_ready_mu;
		std::vector<std::unique_ptr<Block>> s_ready;
		std::atomic<bool> s_ready_any{false};
		// Work to build ahead: the static successors of what was built.
		std::mutex s_q_mu;
		struct Work
		{
			u32 pc;
			int depth;
			u32 budget;
			u8 kind; // 0 ahead, 1 portion of an asked block (urgent), 2 upgrade (whole superblock)
		};
		std::deque<Work> s_ahead;
		std::vector<std::pair<u32, u32>> s_zone_job; // (start, budget), under s_q_mu
		std::atomic<bool> s_zone_busy{false};        // a job handed out and not done
		std::unordered_set<u32> s_seen;          // built or being built in s_seen_epoch
		std::unordered_set<u32> s_upgraded;      // whole rebuilds done or queued in s_seen_epoch
		std::unordered_set<u32> s_inflight;      // being built now
		u32 s_seen_epoch = ~0u;
		constexpr size_t kAheadCap = 256;
		constexpr int kAheadDepth = 3;
		constexpr int kBaseBuilders = 3;     // more join only for a long queue
		constexpr size_t kExtraQueue = 16;
		constexpr u32 kPortion = 32;         // the smallest portion worth handing to another core
		std::atomic<int> s_busy{0};          // builders other than the duty one at work now
		u64 s_little_mask = 0;
		void OffBackCore();
		// Idle builders sleep in the OS (a WFE-waiting thread still holds its
		// core as far as the scheduler goes): woken when work comes.
		std::mutex s_sleep_mu;
		std::condition_variable s_sleep_cv;
		std::atomic<int> s_sleepers{0};
		std::atomic<bool> s_b0_waiting{false}; // builder 0 is in its WFE wait
		std::atomic<u64> s_last_ask{0};        // cntvct of the last ask: builder 0 stays awake while they come
		inline u64 Ticks()
		{
			u64 t;
			__asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
			return t;
		}
		void WakeBuilders(bool all)
		{
			if (s_sleepers.load(std::memory_order_seq_cst) > 0)
			{
				std::lock_guard<std::mutex> lk(s_sleep_mu);
				if (all)
					s_sleep_cv.notify_all();
				else
					s_sleep_cv.notify_one();
			}
		}

		// The builders on the garland: wherever there are three little cores or
		// more (debug.armsx2.ee2bg=0 keeps building on the EE thread, =1 forces it).
		// 1: the EE thread asks for each new block and waits for it. 2: it never
		// waits: a new block is built here, on the fast core, at once, and the
		// little cores build ahead what comes after it (installed here between
		// blocks); the links then need no pending test, as with no builders.
		int BgMode()
		{
			static const int v = [] {
				char b[PROP_VALUE_MAX] = {};
				if (Ee2Prop("debug.armsx2.ee2bg", b) > 0 && b[0] >= '0' && b[0] <= '2')
					return b[0] - '0';
				return GSLittleStage::BuilderMask() != 0 ? 1 : 0;
			}();
			return v;
		}
		bool BgOn() { return BgMode() != 0; }

		// Waits for the slot's state, the core asleep in WFE until the line changes.
		void BgWaitFor(u32 want)
		{
			for (;;)
			{
				u32 v;
				__asm__ volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(&s_bg.state) : "memory");
				if (v == want)
					break;
				__asm__ volatile("wfe" ::: "memory");
			}
			__asm__ volatile("clrex" ::: "memory");
		}

		// The static places a block goes on to.
		void Successors(const Block& b, std::vector<u32>& out)
		{
			const Block* c = &b;
			while (c->cont)
				c = c->cont.get();
			if (c->end == End::Branch)
			{
				if (!c->plan.native || c->plan.reg_jump)
					return;
				out.push_back(c->plan.target);
				if (c->plan.cond != 0xFF)
					out.push_back(c->start + static_cast<u32>(c->insts.size() + 2) * 4);
			}
			else if (!c->insts.empty())
				out.push_back(c->start + static_cast<u32>(c->insts.size()) * 4);
		}

		// Under s_q_mu: the queue's view of the code's epoch.
		void QueueEpoch()
		{
			const u32 e = s_epoch.load(std::memory_order_relaxed);
			if (s_seen_epoch != e)
			{
				s_seen.clear();
				s_upgraded.clear();
				s_ahead.clear();
				if (!s_zone_job.empty())
				{
					s_zone_job.clear(); // dropped with the queue: no job will clear the mark
					s_zone_busy.store(false, std::memory_order_release);
				}
				s_seen_epoch = e;
			}
		}

		void QueueNext(const Block& blk, int depth)
		{
			std::vector<u32> next;
			if (depth < kAheadDepth)
				Successors(blk, next);
			bool any = false;
			size_t queued = 0;
			{
				std::lock_guard<std::mutex> lk(s_q_mu);
				QueueEpoch();
				for (u32 n : next)
					if (s_ahead.size() < kAheadCap && !s_seen.count(n))
						s_ahead.push_back({n, depth + 1, kMaxSuperInsts, 0}), any = true;
				if (blk.cut && s_upgraded.insert(blk.start).second)
					s_ahead.push_back({blk.start, kAheadDepth, kMaxSuperInsts, 2}), any = true;
				queued = s_ahead.size();
			}
			if (any)
			{
				s_bg.seq.fetch_add(1, std::memory_order_seq_cst);
				WakeBuilders(queued > kExtraQueue);
			}
		}

		// Takes pc out of the built-ahead blocks if it is there.
		std::unique_ptr<Block> TakeReady(u32 pc)
		{
			std::lock_guard<std::mutex> rl(s_ready_mu);
			for (auto& r : s_ready)
				if (r && r->start == pc && r->epoch == s_epoch.load(std::memory_order_relaxed))
					return std::move(r);
			return nullptr;
		}

		std::unique_ptr<Block> BuildShared(u32 pc, bool* full, u32 budget = kMaxSuperInsts, std::unique_ptr<Block> pre = nullptr)
		{
			std::shared_lock<std::shared_mutex> lk(s_code_mu);
			std::unique_ptr<Block> b = BuildCode(pc, budget, std::move(pre));
			if (full)
				*full = !b && s_region_full;
			return b;
		}

		// An asked superblock longer than a portion: the starts of its portions
		// after the first (the segments as a whole build would take them).
		// The scan is the head build's own: handed on, so cutting costs only the
		// segments past the first portion. Null when the build must scan itself.
		thread_local u32 s_share = 0; // PlanPortions' portion size
		std::unique_ptr<Block> PlanPortions(u32 pc, std::vector<u32>& out)
		{
			if (!SuperOn())
				return nullptr;
			const u32 phys = pc & 0x1FFFFFFF;
			if (((pc >> 12) == 0x81) || ((pc >> 12) == 0x80001) || mmap_GetRamPageInfo(phys) == ProtMode_Manual)
				return nullptr;
			auto head = std::make_unique<Block>();
			head->start = pc;
			head->phys = phys;
			head->eighths_per_cycle = EighthsPerCycle();
			ScanPath(*head, pc);
			if (head->insts.empty() && head->end != End::Branch)
				return nullptr;
			WalkSegments(*head, kMaxSuperInsts);
			if (!head->cont)
				return head;
			// As many portions as there are free builders (and the duty one), equal
			// shares, none under kPortion; no free builder, no cut.
			u32 total = static_cast<u32>(head->insts.size());
			for (const Block* c = head->cont.get(); c; c = c->cont.get())
				total += static_cast<u32>(c->insts.size()) + 2;
			const int free = std::max(0, (s_bg_count - 1) - s_busy.load(std::memory_order_relaxed));
			const u32 share = std::max<u32>(kPortion, (total + free) / static_cast<u32>(free + 1));
			if (free == 0 || share >= total)
				return head;
			s_share = share;
			u32 run = static_cast<u32>(head->insts.size());
			Block* last_of_first = head.get(); // the first portion's last segment
			for (Block* c = head->cont.get(); c; c = c->cont.get())
			{
				const u32 n = static_cast<u32>(c->insts.size()) + 2;
				if (run + n > share)
				{
					out.push_back(c->start);
					run = static_cast<u32>(c->insts.size());
				}
				else
				{
					run += n;
					if (out.empty())
						last_of_first = c;
				}
			}
			if (!out.empty())
			{
				last_of_first->cont.reset(); // the head is its first portion
				last_of_first->cont_tk = false;
				last_of_first->cont_ret = 0;
				head->cut = true;
			}
			return head;
		}

		void ServeAsk()
		{
			const u32 pc = s_bg.pc;
			if (s_bg.pre)
			{
				// Scanned and planned by the EE thread: only the code to make.
				std::unique_ptr<Block> pre(s_bg.pre);
				s_bg.pre = nullptr;
				bool full = false;
				std::unique_ptr<Block> blk = BuildShared(pc, &full, s_bg.budget, std::move(pre));
				s_bg.full = full;
				if (blk)
					QueueNext(*blk, 0);
				s_bg.result = blk.release();
				s_bg.state.store(2, std::memory_order_release);
				return;
			}
			std::unique_ptr<Block> blk = TakeReady(pc);
			if (!blk)
			{
				bool other = false;
				{
					std::lock_guard<std::mutex> lk(s_q_mu);
					QueueEpoch();
					other = s_inflight.count(pc) != 0;
					if (!other)
						s_seen.insert(pc);
				}
				if (other)
				{
					// Another builder is on it: wait for that one.
					for (;;)
					{
						if ((blk = TakeReady(pc)))
							break;
						std::lock_guard<std::mutex> lk(s_q_mu);
						if (!s_inflight.count(pc))
						{
							if ((blk = TakeReady(pc)))
								break;
							other = false; // built and already installed, or failed: build it
							break;
						}
					}
				}
				if (!blk)
				{
					// Long: the other portions to the garland first, all at once.
					std::vector<u32> portions;
					std::unique_ptr<Block> pre = s_bg_count > 1 ? PlanPortions(pc, portions) : nullptr;
					u32 budget = kMaxSuperInsts;
					if (!portions.empty())
					{
						budget = s_share;
						{
							std::lock_guard<std::mutex> lk(s_q_mu);
							for (auto it = portions.rbegin(); it != portions.rend(); ++it)
								if (!s_seen.count(*it))
									s_ahead.push_front({*it, 0, s_share, 1});
						}
						s_bg.seq.fetch_add(1, std::memory_order_seq_cst);
						WakeBuilders(true);
					}
					bool full = false;
					blk = BuildShared(pc, &full, budget, std::move(pre));
					s_bg.full = full;
				}
			}
			if (blk)
				QueueNext(*blk, 0);
			s_bg.result = blk.release();
			s_bg.state.store(2, std::memory_order_release);
		}

		// The zone built on the garland (ZoneAwayOn): ZoneTick's order handed to
		// one builder as one job, built in that order (the layout is the order)
		// and installed by the EE thread with the rest of what is ready
		// (2026-12-14, PC model: some 5 zone builds a frame were still the EE
		// thread's own, 0.43M instructions a frame).
		bool ZoneAwayOn();
		void ZoneJobRun(std::vector<std::pair<u32, u32>> job);

		bool BuildAhead(int index)
		{
			u32 pc;
			int depth;
			Work w;
			std::vector<std::pair<u32, u32>> zone_job;
			{
				std::lock_guard<std::mutex> lk(s_q_mu);
				QueueEpoch();
				if (s_ahead.empty() || (index >= kBaseBuilders && s_ahead.size() <= kExtraQueue && s_ahead.front().kind != 1))
					return false;
				w = s_ahead.front();
				s_ahead.pop_front();
				if (w.kind == 3)
					zone_job.swap(s_zone_job);
				pc = w.pc;
				depth = w.depth;
				if (w.kind < 2)
				{
					if (s_seen.count(pc))
						return true;
					s_seen.insert(pc);
					s_inflight.insert(pc);
				}
			}
			if (w.kind == 3)
			{
				s_busy.fetch_add(1, std::memory_order_relaxed);
				OffBackCore();
				ZoneJobRun(std::move(zone_job));
				s_busy.fetch_sub(1, std::memory_order_relaxed);
				return true;
			}
			s_busy.fetch_add(1, std::memory_order_relaxed);
			OffBackCore();
			std::unique_ptr<Block> blk = BuildShared(pc, nullptr, w.budget);
			s_busy.fetch_sub(1, std::memory_order_relaxed);
			if (blk)
			{
				blk->upgrade = w.kind == 2;
				QueueNext(*blk, depth);
				std::lock_guard<std::mutex> lk(s_ready_mu);
				s_ready.push_back(std::move(blk));
				s_ready_any.store(true, std::memory_order_release);
			}
			if (w.kind != 2)
			{
				std::lock_guard<std::mutex> lk(s_q_mu);
				s_inflight.erase(pc);
			}
			return true;
		}

		// The builder onto the little cores but the one GS back runs on.
		void PinLittle(int avoid)
		{
#if defined(__ANDROID__)
			if (!s_little_mask)
				return;
			cpu_set_t set;
			CPU_ZERO(&set);
			for (int i = 0; i < 64; i++)
				if ((s_little_mask & (u64{1} << i)) && i != avoid)
					CPU_SET(i, &set);
			sched_setaffinity(0, sizeof(set), &set);
#endif
		}
		thread_local int s_avoiding = -2;
		// Before a build: off GS back's core if this one is on it (GS back
		// watches its queue in WFE there, so the two would share one core).
		void OffBackCore()
		{
#if defined(__ANDROID__)
			const int back = GSLittleStage::g_back_cpu.load(std::memory_order_relaxed);
			if (back >= 0 && back != s_avoiding && sched_getcpu() == back)
			{
				PinLittle(back);
				s_avoiding = back;
			}
#endif
		}

		void BgThread(int index)
		{
			PinLittle(GSLittleStage::g_back_cpu.load(std::memory_order_relaxed));
			for (;;)
			{
				u32 ask = 1;
				if (s_bg.state.compare_exchange_strong(ask, 3, std::memory_order_acquire))
				{
					OffBackCore();
					ServeAsk();
					continue;
				}
				// Builder 0 is on duty: asks only, so it is free whenever the EE
				// thread asks (it asks one block at a time).
				if ((index != 0 || BgMode() == 2) && BuildAhead(index)) // mode 2: no asks, every builder ahead
					continue;
				// Idle: a short WFE wait on the slot's line (an ask or new work
				// writes it), then asleep in the OS until woken.
				const u32 seen = s_bg.seq.load(std::memory_order_acquire);
				u64 t0, t;
				__asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
				u64 freq;
				__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
				// The duty builder stays in WFE while asks keep coming (2 ms since
				// the last), so a burst is answered at once; the others, and the
				// duty one in steady play, sleep after 50 us.
				const u64 spin = freq / 20000;
				const u64 burst = freq / 500;
				bool woke = false;
				if (index == 0)
					s_b0_waiting.store(true, std::memory_order_seq_cst);
				for (;;)
				{
					u32 v;
					__asm__ volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(&s_bg.seq) : "memory");
					if (v != seen || s_bg.state.load(std::memory_order_relaxed) == 1)
					{
						woke = true;
						break;
					}
					__asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
					if (t - t0 > spin && (index != 0 || t - s_last_ask.load(std::memory_order_relaxed) > burst))
						break;
					__asm__ volatile("wfe" ::: "memory");
				}
				__asm__ volatile("clrex" ::: "memory");
				if (index == 0)
					s_b0_waiting.store(false, std::memory_order_relaxed);
				if (woke)
					continue;
				std::unique_lock<std::mutex> lk(s_sleep_mu);
				s_sleepers.fetch_add(1, std::memory_order_seq_cst);
				while (s_bg.seq.load(std::memory_order_seq_cst) == seen && s_bg.state.load(std::memory_order_seq_cst) != 1)
					s_sleep_cv.wait(lk);
				s_sleepers.fetch_sub(1, std::memory_order_relaxed);
			}
		}

		void StartBuilders()
		{
			// The little cluster (three cores or more), but for GS back's core
			// when GS back is there too: at least one builder.
			const u64 mask = GSLittleStage::BuilderMask();
			s_little_mask = mask;
			const int gs_back = GSLittleStage::Mask() ? 1 : 0;
			int n = mask ? std::clamp(static_cast<int>(__builtin_popcountll(mask)) - gs_back, 1, 7) : kBaseBuilders;
			s_bg_count = n;
			for (int i = 0; i < n; i++)
				std::thread(BgThread, i).detach();
		}

		// On the EE thread: what the builder made ahead, into the tables.
		void InstallReady()
		{
			if (!s_ready_any.load(std::memory_order_acquire))
				return;
			std::vector<std::unique_ptr<Block>> got;
			{
				std::lock_guard<std::mutex> lk(s_ready_mu);
				got.swap(s_ready);
				s_ready_any.store(false, std::memory_order_relaxed);
			}
			__asm__ volatile("isb" ::: "memory");
			for (auto& b : got)
				if (b && (!s_blocks.count(b->start) || b->upgrade))
					Install(std::move(b)); // a refused one (changed meanwhile) is built again when asked
		}

		Block* BuildVia(u32 pc)
		{
			if (!BgOn())
				return Build(pc);
			if (!s_bg_started)
			{
				StartBuilders();
				s_bg_started = true;
			}
			InstallReady();
			{
				auto it = s_blocks.find(pc);
				if (it != s_blocks.end())
					return it->second.get(); // built ahead
			}
			if (std::unique_ptr<Block> r = TakeReady(pc))
			{
				__asm__ volatile("isb" ::: "memory");
				if (Block* got = Install(std::move(r)))
					return got; // built ahead, not installed yet
			}
			if (BgMode() == 2)
			{
				{
					std::lock_guard<std::mutex> lk(s_q_mu);
					QueueEpoch();
					s_seen.insert(pc);
				}
				Block* r = Build(pc);
				if (r)
					QueueNext(*r, 0);
				return r;
			}
			// The arbiter, here on the fast core: the scan, the cycle model and
			// the plan, the portions out to the free builders at once; the code
			// itself is the garland's. A block a builder is already on is waited for.
			bool other;
			{
				std::lock_guard<std::mutex> lk(s_q_mu);
				QueueEpoch();
				other = s_inflight.count(pc) != 0;
				if (!other)
					s_seen.insert(pc);
			}
			std::unique_ptr<Block> pre;
			u32 budget = kMaxSuperInsts;
			if (!other)
			{
				std::vector<u32> portions;
				pre = PlanPortions(pc, portions);
				if (!portions.empty())
				{
					budget = s_share;
					{
						std::lock_guard<std::mutex> lk(s_q_mu);
						for (auto it = portions.rbegin(); it != portions.rend(); ++it)
							if (!s_seen.count(*it))
								s_ahead.push_front({*it, 0, s_share, 1});
					}
					s_bg.seq.fetch_add(1, std::memory_order_seq_cst);
					WakeBuilders(true);
				}
			}
			s_bg.pre = pre.release();
			s_bg.budget = budget;
			s_bg.pc = pc;
			s_last_ask.store(Ticks(), std::memory_order_relaxed);
			s_bg.state.store(1, std::memory_order_seq_cst);
			if (!s_b0_waiting.load(std::memory_order_seq_cst))
				WakeBuilders(false); // builder 0 not in its wait yet: another one may take the ask
			BgWaitFor(2);
			std::unique_ptr<Block> b(s_bg.result);
			const bool full = s_bg.full;
			s_bg.result = nullptr;
			s_bg.state.store(0, std::memory_order_relaxed);
			__asm__ volatile("isb" ::: "memory"); // the new code, as this core fetches it
			if (full)
			{
				DropAllCode();
				return Build(pc);
			}
			if (Block* r = Install(std::move(b)))
				return r;
			return Build(pc); // changed meanwhile: here, on the EE thread
		}

		Block* LookupSlow(u32 pc)
		{
			if (s_hot_crc == 0 && HotOn())
				LoadHotForGame(); // before the game's blocks are built
			auto it = s_blocks.find(pc);
			if (it != s_blocks.end())
			{
				st_manual += it->second->manual;
				if (StillCurrent(*it->second))
					return it->second.get();
				st_stale++;
				Drop(pc);
			}
			return BuildVia(pc);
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
		// RunBranch with the branch's own charge already in the count.
		void RunBranchCharged(const Block* b)
		{
			const u32 bpc = b->start + static_cast<u32>(b->insts.size()) * 4;
			intIssueStateRef() = b->after_branch;
			cpuRegs.pc = bpc + 4;
			cpuRegs.code = b->branch_code;
			b->branch_fn();
			if (cpuRegs.pc == bpc + 4 && intIssueStateRef().branch_pending)
				intExecOneForEE2();
		}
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

		// Where a builder places code: its chunk of the region starts with a
		// scratch area the block is emitted into; the block is then split into
		// a window of the chunk, the main line from the window's bottom and the
		// cold part from its top, so main lines lie next to main lines (fewer
		// pages and cache lines for the code that runs) while every branch
		// between the two stays within a TBZ's reach (32 KB).
		thread_local u8* s_scratch = nullptr;
		thread_local u8* s_win_lo = nullptr; // the current window's free gap
		thread_local u8* s_win_hi = nullptr;
		thread_local u8* s_win_end = nullptr; // the current window's end
		thread_local u8* s_chunk_end = nullptr;
		thread_local u8* s_block_start = nullptr; // of the block being emitted
		thread_local bool s_slot_handler = false;  // its taken slot may run a handler
		thread_local bool s_block_raises = false;  // the block sets the pending flag itself (SetPendingFlag)
		// Fastmem sites: the access instruction and its page-table path, so a
		// fault there can patch the site to that path (HandleFault).
		struct PendingFault
		{
			ptrdiff_t site;
			a64::Label* vm;
		};
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::vector<PendingFault>& s_new_faults_tls() { thread_local std::vector<PendingFault>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<PendingFault>(); return *p; }
#define s_new_faults (s_new_faults_tls())
		std::unordered_map<uptr, uptr> s_fault_sites; // site -> page-table path
		constexpr size_t kScratch = 256 * 1024;        // a block never needs more
		constexpr size_t kCodeChunk = 2 * 1024 * 1024; // a builder's share of the region at a time
		constexpr size_t kWindow = 32 * 1024;
		// FarColdOn: the zone's windows, two to a chunk (main and cold within +-1 MB).
		constexpr size_t kFarWindow = ((kCodeChunk - 4096 - kScratch) / 2) & ~size_t{4095};
		bool FarColdOn();
		size_t WinSize();

		// Pinned while blocks run (set by the enter stub). x22: the fastmem
		// base. x23: the register-jump target across the delay slot. x21 and
		// x26-x28 (callee-saved) and x5-x15 cache guest registers.
		const a64::Register RSTATE = a64::x19;   // &cpuRegs
		const a64::Register RCYCLES = a64::x20;  // &cpuBlockCycles (the interpreter's)
		const a64::Register RVU0 = a64::x24;     // &VU0
		const a64::Register RFPU = a64::x23;     // &fpuRegs
		const a64::Register RFASTMEM = a64::x22; // vtlbdata.fastmem_base
		// The cycle count while blocks run, in eighths relative to the next
		// event: (cpuRegs.cycle - nextEventCycle) * 8 + cpuBlockCycles. Due when
		// not negative. Memory gets it (cycle and cpuBlockCycles < 8) only
		// around calls into C, at the exit stub, and back from them after.
		const a64::Register RCYC = a64::x25;

		// The stubs: one copy at the region's start (RunLoop enters through
		// it) and one at the start of every chunk, which that chunk's blocks
		// use: their branches to them stay short (same 2 MB chunk).
		constexpr size_t kStubBytes = 4096;
		// Where the blocks' chunks start: past the stubs and, with CountNearOn, the counters.
		u8* RegionStart() { return SysMemory::GetEE2Rec() + kStubBytes + (s_bcnt != s_bcnt_static ? kBCnt * sizeof(u32) : 0); }
		const u8* s_enter = nullptr;
		thread_local const u8* s_exit = nullptr;
		thread_local const u8* s_exit_pinned = nullptr;
		thread_local const u8* s_dispatch = nullptr;
		// Shared tails of the blocks' side exits (w0 = the pc to store).
		thread_local const u8* s_pc_dispatch = nullptr; // on through the dispatch
		thread_local const u8* s_pc_event = nullptr;    // the event test, then the dispatch
		thread_local const u8* s_pc_exit = nullptr;     // back to RunLoop
		thread_local const u8* s_taken_c = nullptr;     // the C taken-branch tail (w1 = target)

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
		constexpr s64 kCtxFn = static_cast<s64>(offsetof(Ee2Ctx, fn));
		constexpr s64 kCtxVmapP = static_cast<s64>(offsetof(Ee2Ctx, vmapp));
		constexpr s64 kCtxJump = static_cast<s64>(offsetof(Ee2Ctx, jump_to));
		constexpr s64 kCtxRsTop = static_cast<s64>(offsetof(Ee2Ctx, rs_top));
		constexpr s64 kCtxRs = static_cast<s64>(offsetof(Ee2Ctx, rs));
		static_assert((kCtxRs & 255) == 0);
		constexpr s64 kCtxRsPtr = static_cast<s64>(offsetof(Ee2Ctx, rs_ptr));
		constexpr s64 kCtxVShift = static_cast<s64>(offsetof(Ee2Ctx, vshift));
		constexpr s64 kCtxVEnMask = static_cast<s64>(offsetof(Ee2Ctx, venmask));
		constexpr s64 kCtxVtmp = static_cast<s64>(offsetof(Ee2Ctx, vtmp));
		constexpr s64 kCtxVsave = static_cast<s64>(offsetof(Ee2Ctx, vsave));
		constexpr s64 kCtxXsave = static_cast<s64>(offsetof(Ee2Ctx, xsave));
		a64::MemOperand Ctx(s64 off) { return a64::MemOperand(a64::x20, off); }

		// Loads and stores at a base plus a scaled unsigned offset, the most
		// emitted instructions: encoded here (A64 LDR/STR, unsigned offset)
		// rather than through the macro assembler's general path; anything
		// else goes through it.
		bool RawLdSt(const a64::CPURegister& rt, const a64::MemOperand& m, bool load)
		{
			if ((Off() & 0x40000) || m.GetAddrMode() != a64::Offset || !m.GetRegisterOffset().IsNone())
				return false;
			const a64::Register& b = m.GetBaseRegister();
			if (!b.IsX() || b.IsSP())
				return false;
			u32 op;
			unsigned scale;
			if (rt.IsX()) scale = 3, op = load ? 0xF9400000u : 0xF9000000u;
			else if (rt.IsW()) scale = 2, op = load ? 0xB9400000u : 0xB9000000u;
			else if (rt.IsQ()) scale = 4, op = load ? 0x3DC00000u : 0x3D800000u;
			else if (rt.IsS()) scale = 2, op = load ? 0xBD400000u : 0xBD000000u;
			else if (rt.IsD()) scale = 3, op = load ? 0xFD400000u : 0xFD000000u;
			else return false;
			const s64 off = m.GetOffset();
			if (off < 0 || (off & ((1 << scale) - 1)) != 0 || (off >> scale) > 4095)
				return false;
			armAsm->dci(op | (static_cast<u32>(off >> scale) << 10) | (b.GetCode() << 5) | rt.GetCode());
			return true;
		}
		// The commonest data-processing forms encoded straight (no macro
		// assembler: no pool check per instruction); anything else goes to vixl.
		bool RawOn() { return !(Off() & 0x40000) && !(Off2() & 1024); }
		bool RawRegOk(const a64::Register& r) { return !r.IsSP() && !r.IsZero(); }
		// A register's number in an instruction word: vixl keeps sp under an
		// internal code (not 31), so a raw word must not take GetCode() of sp.
		u32 RawNum(const a64::Register& r) { return r.IsSP() ? 31u : r.GetCode(); }
		// ADD/SUB/ADDS/SUBS (op 0..3); rd may be zr only for the S forms.
		bool RawAddSub(u32 op, const a64::Register& rd, const a64::Register& rn, const a64::Operand& o)
		{
			if (!RawOn() || rd.GetSizeInBits() != rn.GetSizeInBits())
				return false;
			const u32 sf = rd.Is64Bits() ? 1u << 31 : 0;
			const bool s = (op & 1) != 0;
			const u32 d = RawNum(rd), n = RawNum(rn);
			if (o.IsImmediate())
			{
				s64 v = o.GetImmediate();
				u32 o2 = op;
				if (v < 0)
				{
					v = -v;
					o2 ^= 2; // add <-> sub
				}
				if (rn.IsZero() || (rd.IsZero() && !s) || (rd.IsSP() && s))
					return false;
				u32 sh = 0;
				if (v > 4095)
				{
					if ((v & 0xFFF) != 0 || v > (s64{4095} << 12))
						return false;
					v >>= 12;
					sh = 1u << 22;
				}
				armAsm->dci(0x11000000u | sf | (o2 >> 1) << 30 | (o2 & 1) << 29 | sh | static_cast<u32>(v) << 10 | n << 5 | d);
				return true;
			}
			const u32 opb = (op >> 1) << 30 | (op & 1) << 29;
			if (o.IsPlainRegister() || o.IsShiftedRegister())
			{
				const a64::Register& m = o.GetRegister();
				if (rn.IsSP() || rd.IsSP() || m.IsSP() || m.GetSizeInBits() != rd.GetSizeInBits() || (rd.IsZero() && !s))
					return false;
				const a64::Shift sh = o.IsPlainRegister() ? a64::LSL : o.GetShift();
				const u32 amt = o.IsPlainRegister() ? 0 : o.GetShiftAmount();
				if (sh != a64::LSL && sh != a64::LSR && sh != a64::ASR)
					return false;
				const u32 shv = sh == a64::LSL ? 0 : sh == a64::LSR ? 1 : 2;
				armAsm->dci(0x0B000000u | sf | opb | shv << 22 | m.GetCode() << 16 | amt << 10 | n << 5 | d);
				return true;
			}
			if (o.IsExtendedRegister())
			{
				const a64::Register& m = o.GetRegister();
				const a64::Extend e = o.GetExtend();
				const u32 amt = o.GetShiftAmount();
				if (rn.IsZero() || (rd.IsZero() && !s) || (rd.IsSP() && s) || amt > 4 || m.IsSP())
					return false;
				u32 opt;
				switch (e)
				{
					case a64::UXTB: opt = 0; break;
					case a64::UXTH: opt = 1; break;
					case a64::UXTW: opt = 2; break;
					case a64::UXTX: opt = 3; break;
					case a64::SXTB: opt = 4; break;
					case a64::SXTH: opt = 5; break;
					case a64::SXTW: opt = 6; break;
					case a64::SXTX: opt = 7; break;
					default: return false;
				}
				armAsm->dci(0x0B200000u | sf | opb | m.GetCode() << 16 | opt << 13 | amt << 10 | n << 5 | d);
				return true;
			}
			return false;
		}
		void EAdd(const a64::Register& rd, const a64::Register& rn, const a64::Operand& o) { if (!RawAddSub(0, rd, rn, o)) armAsm->Add(rd, rn, o); }
		void ESub(const a64::Register& rd, const a64::Register& rn, const a64::Operand& o) { if (!RawAddSub(2, rd, rn, o)) armAsm->Sub(rd, rn, o); }
		void ECmp(const a64::Register& rn, const a64::Operand& o)
		{
			const a64::Register z = rn.Is64Bits() ? a64::Register(a64::xzr) : a64::Register(a64::wzr);
			if (!RawAddSub(3, z, rn, o))
				armAsm->Cmp(rn, o);
		}
		// AND/ORR/EOR (0/1/2) with a register operand (shifted or plain).
		bool RawLogic(u32 op, const a64::Register& rd, const a64::Register& rn, const a64::Operand& o)
		{
			if (!RawOn() || !(o.IsPlainRegister() || o.IsShiftedRegister()))
				return false;
			const a64::Register& m = o.GetRegister();
			if (rd.IsSP() || rn.IsSP() || m.IsSP() || rd.GetSizeInBits() != rn.GetSizeInBits() || m.GetSizeInBits() != rd.GetSizeInBits())
				return false;
			const a64::Shift sh = o.IsPlainRegister() ? a64::LSL : o.GetShift();
			const u32 amt = o.IsPlainRegister() ? 0 : o.GetShiftAmount();
			const u32 shv = sh == a64::LSL ? 0 : sh == a64::LSR ? 1 : sh == a64::ASR ? 2 : 3;
			const u32 sf = rd.Is64Bits() ? 1u << 31 : 0;
			static constexpr u32 base[3] = {0x0A000000u, 0x2A000000u, 0x4A000000u};
			armAsm->dci(base[op] | sf | shv << 22 | m.GetCode() << 16 | amt << 10 | rn.GetCode() << 5 | rd.GetCode());
			return true;
		}
		void EAnd(const a64::Register& rd, const a64::Register& rn, const a64::Operand& o) { if (!RawLogic(0, rd, rn, o)) armAsm->And(rd, rn, o); }
		void EOrr(const a64::Register& rd, const a64::Register& rn, const a64::Operand& o) { if (!RawLogic(1, rd, rn, o)) armAsm->Orr(rd, rn, o); }
		// The vector forms go to vixl as they were.
		void EAdd(const a64::VRegister& d, const a64::VRegister& a, const a64::VRegister& b) { armAsm->Add(d, a, b); }
		void ESub(const a64::VRegister& d, const a64::VRegister& a, const a64::VRegister& b) { armAsm->Sub(d, a, b); }
		void EAnd(const a64::VRegister& d, const a64::VRegister& a, const a64::VRegister& b) { armAsm->And(d, a, b); }
		void EOrr(const a64::VRegister& d, const a64::VRegister& a, const a64::VRegister& b) { armAsm->Orr(d, a, b); }
		void EOrr(const a64::VRegister& d, int imm, int shift = 0) { armAsm->Orr(d, imm, shift); }
		void EAnd(const a64::Register& rd, const a64::Register& rn, const a64::Operand& o, bool) = delete;
		// MOV between general registers (ORR with zr, or ADD #0 for sp).
		void EMovR(const a64::Register& rd, const a64::Register& rn)
		{
			if (RawOn() && rd.GetSizeInBits() == rn.GetSizeInBits() && !rd.IsZero())
			{
				const u32 sf = rd.Is64Bits() ? 1u << 31 : 0;
				if (rd.IsSP() || rn.IsSP())
				{
					if (!rn.IsZero())
					{
						armAsm->dci(0x11000000u | sf | RawNum(rn) << 5 | RawNum(rd));
						return;
					}
				}
				else
				{
					if (rd.GetCode() == rn.GetCode() && rd.Is64Bits())
						return; // mov x, x
					armAsm->dci(0x2A0003E0u | sf | rn.GetCode() << 16 | rd.GetCode());
					return;
				}
			}
			armAsm->Mov(rd, rn);
		}
		// Branches to the block's own labels as plain assembler branches: no
		// veneer-pool bookkeeping per branch and per bind (a block's code is
		// under the shortest range, 32 KB, else it is emitted again the vixl way).
		thread_local bool s_raw_br = false;
		bool RawBrOn() { return !(Off2() & 2048); }
		void EB(a64::Label* l) { if (s_raw_br) armAsm->b(l); else armAsm->B(l); }
		void EB(a64::Condition c, a64::Label* l) { if (s_raw_br) armAsm->b(l, c); else armAsm->B(c, l); }
		void ETbz(const a64::Register& r, unsigned bit, a64::Label* l) { if (s_raw_br) armAsm->tbz(r, bit, l); else armAsm->Tbz(r, bit, l); }
		void ETbnz(const a64::Register& r, unsigned bit, a64::Label* l) { if (s_raw_br) armAsm->tbnz(r, bit, l); else armAsm->Tbnz(r, bit, l); }
		// The event test into the cold part: "due" when the cycle count is not
		// negative. In the zone (FarColdOn), right after the add that set it and
		// with no label here, the add sets the flags and B.PL reaches +-1 MB.
		void ETbzDue(a64::Label* due);
		void ECbz(const a64::Register& r, a64::Label* l) { if (s_raw_br) armAsm->cbz(r, l); else armAsm->Cbz(r, l); }
		void ECbnz(const a64::Register& r, a64::Label* l) { if (s_raw_br) armAsm->cbnz(r, l); else armAsm->Cbnz(r, l); }
		// A bit test into the cold part with a +-1 MB reach in the zone (FarColdOn):
		// the bit into x17 (free between instructions), then CBZ/CBNZ.
		void ETbFar(bool nz, const a64::Register& r, unsigned bit, a64::Label* l)
		{
			if (FarColdOn() && s_zone_build)
			{
				const a64::Register t = r.Is64Bits() ? a64::x17 : a64::w17;
				armAsm->ubfx(t, r, bit, 1);
				if (nz)
					ECbnz(t, l);
				else
					ECbz(t, l);
				return;
			}
			if (nz)
				ETbnz(r, bit, l);
			else
				ETbz(r, bit, l);
		}
		thread_local const u8* s_last_bind = nullptr; // where the last label was bound (FarColdOn)
		void EBind(a64::Label* l)
		{
			if (s_raw_br)
				armAsm->bind(l);
			else
				armAsm->Bind(l);
			s_last_bind = armGetCurrentCodePointer();
		}
		// A 32-bit constant into a W register: MOVZ or MOVN alone, else MOVZ and
		// MOVK (guest pcs and instruction words rarely fit anything shorter).
		void EMovW(const a64::Register& rd, u32 v)
		{
			if (Off() & 0x40000)
			{
				armAsm->Mov(rd, v);
				return;
			}
			const u32 d = rd.GetCode();
			const u32 lo = v & 0xFFFF, hi = v >> 16;
			if (hi == 0)
				armAsm->dci(0x52800000u | (lo << 5) | d); // MOVZ
			else if (lo == 0)
				armAsm->dci(0x52A00000u | (hi << 5) | d); // MOVZ, LSL 16
			else if (hi == 0xFFFF)
				armAsm->dci(0x12800000u | ((~lo & 0xFFFF) << 5) | d); // MOVN
			else if (lo == 0xFFFF)
				armAsm->dci(0x12A00000u | ((~hi & 0xFFFF) << 5) | d); // MOVN, LSL 16
			else
			{
				armAsm->dci(0x52800000u | (lo << 5) | d);
				armAsm->dci(0x72A00000u | (hi << 5) | d); // MOVK, LSL 16
			}
		}
		void ELdr(const a64::CPURegister& rt, const a64::MemOperand& m)
		{
			if (!RawLdSt(rt, m, true))
				armAsm->Ldr(rt, m);
		}
		void EStr(const a64::CPURegister& rt, const a64::MemOperand& m)
		{
			if (!RawLdSt(rt, m, false))
				armAsm->Str(rt, m);
		}

		// A C function through the context's table: two instructions.
		std::unordered_map<const void*, u32> s_fn_slots;
		// VU0 known not running a micro program on the main line since the
		// last check: only a call (or a side path that calls) can start one.
		thread_local bool s_vbusy_ok = false;
		// The VU fast path checks inputs that are not known clean (A.vfin), not
		// every result: a result of clean lanes (chop rounding) has no exponent
		// 255. Off2 32768: the old way, every result checked.
		bool VFinOn() { return !(Off2() & 32768); }
		void VFinForget(int why = 3);
		thread_local bool s_in_slot = false; // emitting a delay slot (no exit after it)
		// What RCYC is known to be at least on the main line (0 after a
		// conversion or a call that may have consumed it).
		thread_local u32 s_rcyc_min = 0;
		// The in-line FMAC being emitted has dead flags (fast mode): a later FMAC
		// of the path sets them again before anything can read them.
		thread_local bool s_flags_dead = false;
		// What the main line knows of a guest register's low bits since it was
		// last written: value mod s_amod[r] (a power of two, 0 nothing) is
		// s_ares[r]. From the alignment checks of its memory accesses (a
		// misaligned one raises and leaves the block).
		thread_local u8 s_amod[32], s_ares[32];
		bool AlignOn() { return !(Off() & 0x100000); }
		void AlignForget() { std::memset(s_amod, 0, sizeof(s_amod)); }
		void EmitCall(const void* fn)
		{
			s_vbusy_ok = false;
			VFinForget(0);
			AlignForget();
			std::unique_lock<std::mutex> slk(s_slots_mu);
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
				slk.unlock();
				armEmitCall(fn);
				return;
			}
			slk.unlock();
			ELdr(a64::x16, Ctx(kCtxFn + 8 * static_cast<s64>(slot)));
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
		u32 Off2()
		{
			static const u32 v = [] {
				char b[PROP_VALUE_MAX] = {};
				return Ee2Prop("debug.armsx2.ee2off2", b) > 0 ? static_cast<u32>(strtoul(b, nullptr, 0)) : 0u;
			}();
			return v;
		}
		// More off bits (ee2off2 is full).
		u32 Off3()
		{
			static const u32 v = [] {
				char b[PROP_VALUE_MAX] = {};
				return Ee2Prop("debug.armsx2.ee2off3", b) > 0 ? static_cast<u32>(strtoul(b, nullptr, 0)) : 0u;
			}();
			return v;
		}
		u32 Off()
		{
			static const u32 v = [] {
				char b[PROP_VALUE_MAX] = {};
				return Ee2Prop("debug.armsx2.ee2off", b) > 0 ? static_cast<u32>(strtoul(b, nullptr, 0)) : 0u;
			}();
			return v;
		}

		// TEMP profiling aid (ee2off bit 0x10000): every compiled block appended to
		// ee2code.bin as {'E2BK', guest pc, guest count, host size, host addr (u64),
		// guest words, host bytes}, for disassembling the hot blocks off-device.
		// Profiling aid (with the dump): what each stretch of a block's code
		// is for, as {host offset, category (0x80: cold)} from that offset on.
		enum Cat : u8
		{
			kCatOther, kCatInt, kCatMem, kCatPure, kCatCop1, kCatHandler, kCatVuMacro, kCatVuSetup,
			kCatFmac, kCatFmacFast, kCatFlags, kCatTrial, kCatVuMove, kCatVuFlush, kCatWriteBack,
			kCatBranch, kCatTail, kCatLink, kCatReload, kCatVReload,
		};
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::vector<std::pair<u32, u8>>& s_marks_tls() { thread_local std::vector<std::pair<u32, u8>>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<std::pair<u32, u8>>(); return *p; }
#define s_marks (s_marks_tls())
		thread_local u8 s_cat = kCatOther;
		thread_local bool s_cold_now = false;
		void Mark(u8 c);
		struct CatScope
		{
			u8 prev;
			explicit CatScope(u8 c) : prev(s_cat) { Mark(c); }
			~CatScope() { Mark(prev); }
		};

		template <typename B>
		void DumpBlock(const B& b, const u8* host, u32 size, u32 from = 0)
		{
			static FILE* f = [] {
				const char* tag = std::getenv("DEBUG_ARMSX2_DUMPTAG"); // TEMP: a run's own dump
				const std::string path = std::string("/sdcard/Android/data/com.armsx2/files/ee2code") + (tag ? std::string("-") + tag : std::string()) + ".bin";
				return std::fopen(path.c_str(), "wb");
			}();
			if (!f)
				return;
			const u32 head[4] = {0x4B423245u, b.start, static_cast<u32>(b.insts.size()), size};
			const u64 addr = reinterpret_cast<uptr>(host);
			std::fwrite(head, sizeof(head), 1, f);
			std::fwrite(&addr, sizeof(addr), 1, f);
			for (const auto& in : b.insts)
				std::fwrite(&in.code, 4, 1, f);
			std::fwrite(host, 1, size, f);
			// The marks of [from, from + size), from the one in force at `from`.
			std::vector<std::pair<u32, u32>> ms;
			for (const auto& m : s_marks)
			{
				if (m.first >= from + size)
					break;
				if (m.first <= from)
					ms.assign(1, {0u, m.second});
				else
					ms.push_back({m.first - from, m.second});
			}
			const u32 nm = static_cast<u32>(ms.size());
			std::fwrite(&nm, 4, 1, f);
			for (const auto& m : ms)
			{
				const u32 rec[2] = {m.first, m.second};
				std::fwrite(rec, sizeof(rec), 1, f);
			}
			std::fflush(f);
		}

		void Mark(u8 c)
		{
			s_cat = c;
			if (!(Off() & 0x10000) || !s_block_start)
				return;
			s_marks.push_back({static_cast<u32>(armGetCurrentCodePointer() - s_block_start), static_cast<u8>(c | (s_cold_now ? 0x80 : 0))});
		}

		constexpr int kPool = 15;
		constexpr int kCalleePool = 4;
		constexpr int kKeepPool = 11; // [0, 11) survive an EE2_KEEPREGS call (x9-x15 too)
		const a64::Register kPoolRegs[kPool] = {a64::x21, a64::x26, a64::x27, a64::x28,
			a64::x9, a64::x10, a64::x11, a64::x12, a64::x13, a64::x14, a64::x15, a64::x5, a64::x6, a64::x7, a64::x8};

		// VU0 vector registers (VF0-31, 32 = ACC) cached in v16-v21 between
		// calls into C; see "VU0 FMAC in line" below.
		constexpr int kVPool = 6;
		constexpr u32 kVAcc = 32;

		struct Alloc
		{
			s8 host_of[32];
			s8 guest_of[kPool];
			bool dirty[kPool];
			bool lazy[kPool]; // only the low word is right: the value is its sign extension
			u32 last[kPool];
			u32 clock;
			s8 vhost_of[33];
			s8 vguest_of[kVPool];
			bool vdirty[kVPool];
			u32 vlast[kVPool];
			u8 vfin[kVPool]; // lanes (x=8 y=4 z=2 w=1) known not of exponent 255 (checked, or made from checked ones)
			bool vconst;  // v28-v31 hold the constants
			bool vflags;  // FMAC flags pending in v26/v27
			u32 vcode_vu; // the last in-line FMAC (VU0.code), 0 none since the last flush
			u32 vcode_cpu; // the last in-line COP2 instruction (cpuRegs.code)
			u8 gfin[40];     // the same for a VF evicted to memory (by VPick), taken back when it is loaded again
		};
		thread_local Alloc A;
		void VuFlush();
		void VuForget();
		void VuWriteBackOf(const Alloc& s);
		void VuReloadOf(const Alloc& s);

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

		// A page's extra registers: the guest registers its code uses most
		// (past the pinned four), in pool slots [kPinned, kPinned + n) on every
		// block of the page. A link inside the page keeps them in their
		// registers; a way out of the page stores them; a block's entry (from
		// anywhere else) loads them. Counted once from the page's words.
		constexpr int kMaxX = 4;
		struct PageX
		{
			u8 n = 0;
			u8 g[kMaxX] = {};
			u32 sig = 0;
			u8 written = 0; // bit i: the page's code may write g[i] (else cpuRegs always has it)
		};
		std::mutex s_px_mu;
		std::unordered_map<u32, PageX> s_pagex; // physical page -> its set
		bool PxOn() { return !(Off2() & 32); }
		int PxCount()
		{
			static const int v = [] {
				char b[PROP_VALUE_MAX] = {};
				const int n = Ee2Prop("debug.armsx2.ee2px", b) > 0 ? static_cast<int>(strtol(b, nullptr, 0)) : 0; // v1 lost on qemu (+0.2M): off unless asked
				return std::clamp(n, 0, kMaxX);
			}();
			return v;
		}
		PageX PageExtras(u32 pc)
		{
			const u32 key = (pc & 0x1FFFFFFF) >> 12;
			std::lock_guard<std::mutex> lk(s_px_mu);
			auto it = s_pagex.find(key);
			if (it != s_pagex.end())
				return it->second;
			u32 uses[32] = {};
			u32 wr = 0; // registers the page's code may write
			const u32 base = (pc & 0x1FFFFFFF) & ~0xFFFu;
			const u32* const words = reinterpret_cast<const u32*>(PSM(base));
			if (words)
				for (u32 i = 0; i < 1024; i++)
				{
					const u32 w = words[i];
					const u32 op = w >> 26, rs = (w >> 21) & 31, rt = (w >> 16) & 31, rd = (w >> 11) & 31;
					if (op == 0 || op == 0x1C) // SPECIAL, MMI
						uses[rs]++, uses[rt]++, uses[rd]++, wr |= 1u << rd;
					else if (op == 0x10 || op == 0x11 || op == 0x12) // COPn moves
						uses[rt]++, wr |= rs < 4 ? 1u << rt : 0; // MFC/DMFC/CFC write rt
					else if (op != 2 && op != 3) // not J/JAL
					{
						uses[rs]++, uses[rt]++;
						// Arithmetic immediates and loads write rt (stores, branches, cache: not).
						if ((op >= 0x08 && op <= 0x0F) || (op >= 0x18 && op <= 0x1B) || op == 0x1E || (op >= 0x20 && op <= 0x27) || op == 0x37)
							wr |= 1u << rt;
						if (op == 1 && (rt & 0x10)) // BxxZAL
							wr |= 1u << 31;
					}
					else if (op == 3)
						wr |= 1u << 31;
				}
			PageX x;
			uses[0] = 0;
			for (int i = 0; i < kPinned; i++)
				uses[kPinnedGuest[i]] = 0;
			for (int k = 0; k < PxCount(); k++)
			{
				int best = 0;
				for (int r = 1; r < 32; r++)
					if (uses[r] > uses[best])
						best = r;
				if (uses[best] < 8)
					break;
				if (wr & (1u << best))
					x.written |= 1u << x.n;
				x.g[x.n++] = static_cast<u8>(best);
				uses[best] = 0;
			}
			if (x.n)
				x.sig = 0x80000000u | (static_cast<u32>(x.written) << 24) | (x.n << 20) | (x.g[0] << 15) | (x.g[1] << 10) | (x.g[2] << 5) | x.g[3];
			s_pagex.emplace(key, x);
			return x;
		}
		// The set its signature names (a trap's rebuild keeps the old block's).
		PageX PageXOf(u32 sig)
		{
			PageX x;
			if (!sig)
				return x;
			x.n = static_cast<u8>((sig >> 20) & 7);
			const u8 g[kMaxX] = {static_cast<u8>((sig >> 15) & 31), static_cast<u8>((sig >> 10) & 31), static_cast<u8>((sig >> 5) & 31), static_cast<u8>(sig & 31)};
			std::memcpy(x.g, g, sizeof(g));
			x.written = static_cast<u8>((sig >> 24) & 15);
			x.sig = sig;
			return x;
		}
		thread_local s64 s_px_override = -1;
		thread_local PageX s_px;      // the block being emitted's page set
		thread_local u32 s_px_page = 0;
		// A link to `target` stays inside the page (its extras kept in registers).
		bool Internal(u32 target) { return s_px.n && ((target & 0x1FFFFFFF) >> 12) == s_px_page; }
		int PinSlot(u32 r)
		{
			if (!PinOn())
				return -1;
			for (int i = 0; i < kPinned; i++)
				if (kPinnedGuest[i] == r)
					return i;
			for (int i = 0; i < s_px.n; i++)
				if (s_px.g[i] == r)
					return kPinned + i;
			return -1;
		}
		int FirstFree() { return PinOn() ? kPinned + s_px.n : 0; }
		u32 SlotGuest(int h) { return h < kPinned ? kPinnedGuest[h] : s_px.g[h - kPinned]; }
		int Slots() { return PinOn() ? kPinned + s_px.n : 0; }
		// On a way out of the page that skipped the store (a cold path of an inside link).
		void StoreExtras(const PageX& x)
		{
			for (int i = 0; i < x.n; i++)
				if ((x.written >> i) & 1)
					EStr(kPoolRegs[kPinned + i], Gpr(x.g[i]));
		}

		// Memory accesses off one base register in a row: x3 = the fastmem
		// window + the base (zero-extended) after the first, the rest are one
		// instruction each, [x3, #imm]. Valid while nothing else was emitted
		// since s_hrun_end (every path that joins there restores x3).
		thread_local int s_hrun_rs = -1;
		thread_local const u8* s_hrun_end = nullptr;
		// Guest instructions emitted (a write may emit nothing: a lazy constant),
		// and the one that started the run's last access.
		thread_local u32 s_inst_seq = 0, s_hrun_seq = 0;
		void AllocReset()
		{
			s_hrun_rs = -1;
			std::memset(A.host_of, -1, sizeof(A.host_of));
			std::memset(A.guest_of, -1, sizeof(A.guest_of));
			std::memset(A.dirty, 0, sizeof(A.dirty));
			std::memset(A.lazy, 0, sizeof(A.lazy));
			std::memset(A.last, 0, sizeof(A.last));
			A.clock = 1;
			std::memset(A.vhost_of, -1, sizeof(A.vhost_of));
			std::memset(A.vguest_of, -1, sizeof(A.vguest_of));
			std::memset(A.vdirty, 0, sizeof(A.vdirty));
			std::memset(A.vlast, 0, sizeof(A.vlast));
			std::memset(A.vfin, 0, sizeof(A.vfin));
			std::memset(A.gfin, 0, sizeof(A.gfin));
			A.vconst = false;
			A.vflags = false;
			A.vcode_vu = 0;
			A.vcode_cpu = 0;
			s_vbusy_ok = false;
			AlignForget();
			s_rcyc_min = 0;
			for (int i = 0; i < Slots(); i++)
			{
				A.host_of[SlotGuest(i)] = static_cast<s8>(i);
				A.guest_of[i] = static_cast<s8>(SlotGuest(i));
				// cpuRegs may be behind: blocks pass them in registers only (an extra
				// the page never writes: cpuRegs always has it).
				A.dirty[i] = i < kPinned || (s_px.written >> (i - kPinned)) & 1;
			}
		}

		// Before going on to another block: the pinned ones the block dropped,
		// back from cpuRegs (which has them: every way out writes back first).
		void StoreBack(int h);
		void Unmap(int h);
		void RestorePinned()
		{
			for (int i = 0; i < Slots(); i++)
			{
				const u32 g = SlotGuest(i);
				if (A.host_of[g] != i)
				{
					if (A.guest_of[i] >= 0)
					{
						if (A.dirty[i])
							StoreBack(i);
						Unmap(i);
					}
					if (A.host_of[g] >= 0)
					{
						const int h = A.host_of[g];
						if (A.dirty[h])
							StoreBack(h);
						Unmap(h);
					}
					ELdr(kPoolRegs[i], Gpr(g));
					A.host_of[g] = static_cast<s8>(i);
					A.guest_of[i] = static_cast<s8>(g);
					A.dirty[i] = false;
				}
			}
		}
		// Into cpuRegs on a way out to C (the stubs): blocks pass them in
		// registers only.
		void StorePinnedAll()
		{
			if (!PinOn())
				return;
			for (int i = 0; i < kPinned; i++)
				EStr(kPoolRegs[i], Gpr(kPinnedGuest[i]));
		}
		// After a call into C on a way out to another block: all of them.
		void LoadPinnedAll()
		{
			if (!PinOn())
				return;
			for (int i = 0; i < kPinned; i++)
				ELdr(kPoolRegs[i], Gpr(kPinnedGuest[i]));
		}

		bool LazyOn() { return !(Off() & 0x20000); }
		// A lazily extended register made whole in place.
		void Whole(int h)
		{
			if (A.lazy[h])
			{
				armAsm->Sxtw(kPoolRegs[h], kPoolRegs[h].W());
				A.lazy[h] = false;
			}
		}
		void StoreBack(int h)
		{
			Whole(h);
			EStr(kPoolRegs[h], Gpr(static_cast<u32>(A.guest_of[h])));
		}

		void Unmap(int h)
		{
			if (A.guest_of[h] >= 0)
				A.host_of[A.guest_of[h]] = -1;
			A.guest_of[h] = -1;
			A.dirty[h] = false;
			A.lazy[h] = false;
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
		a64::Register ReadAny(u32 r, const a64::Register& zero_scratch, bool low_only)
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
				CatScope rl(kCatReload);
				ELdr(kPoolRegs[h], Gpr(r));
				A.host_of[r] = static_cast<s8>(h);
				A.guest_of[h] = static_cast<s8>(r);
			}
			if (!low_only)
				Whole(h);
			A.last[h] = A.clock++;
			return kPoolRegs[h];
		}
		a64::Register Read(u32 r, const a64::Register& zero_scratch) { return ReadAny(r, zero_scratch, false); }
		// For a use of the low word only (32-bit arithmetic, addresses, word stores).
		a64::Register ReadW(u32 r, const a64::Register& zero_scratch) { return ReadAny(r, zero_scratch, true); }

		// A host register that becomes the guest register's value (r != 0); its
		// old value stays if it was cached.
		a64::Register Write(u32 r)
		{
			s_amod[r & 31] = 0;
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
			A.lazy[h] = false;
			A.last[h] = A.clock++;
			return kPoolRegs[h];
		}
		// The result's low word goes in it; the sign extension is left for the
		// first full use (or the store back).
		void SetLazy(u32 r, const a64::Register& d)
		{
			if (LazyOn())
				A.lazy[A.host_of[r]] = true;
			else
				armAsm->Sxtw(d, d.W());
		}

		// Everything cached goes to its home (VU0 state too: the vector cache
		// is given up, as every caller is about to call C or leave).
		void WriteBackAll()
		{
			CatScope cat_scope(kCatWriteBack);
			for (int h = 0; h < kPool; h++)
				if (A.dirty[h])
				{
					StoreBack(h);
					A.dirty[h] = false;
				}
			VuFlush();
			VuForget();
		}

		// Before going on to another block: as WriteBackAll, except the pinned
		// ones, which go on in their registers (made whole); the stubs store
		// them on the way to C.
		void WriteBackLink(bool internal = false)
		{
			CatScope cat_scope(kCatWriteBack);
			for (int h = 0; h < kPool; h++)
			{
				if (!A.dirty[h])
					continue;
				if (PinOn() && h < kPinned && A.guest_of[h] == kPinnedGuest[h])
				{
					Whole(h);
					continue;
				}
				if (internal && h >= kPinned && h < Slots() && A.guest_of[h] == static_cast<s8>(SlotGuest(h)))
				{
					Whole(h); // the page's extra goes on in its register
					continue;
				}
				StoreBack(h);
				A.dirty[h] = false;
			}
			VuFlush();
			VuForget();
		}

		// On a side path: what `s` holds dirty to cpuRegs, state unchanged.
		void WriteBackOf(const Alloc& s)
		{
			for (int h = 0; h < kPool; h++)
				if (s.dirty[h])
				{
					if (s.lazy[h])
						armAsm->Sxtw(kPoolRegs[h], kPoolRegs[h].W()); // the same value, made whole
					EStr(kPoolRegs[h], Gpr(static_cast<u32>(s.guest_of[h])));
				}
			VuWriteBackOf(s);
		}

		// On a side path after a call: every register `s` caches, from cpuRegs.
		void ReloadOf(const Alloc& s)
		{
			for (int h = 0; h < kPool; h++)
				if (s.guest_of[h] >= 0)
					ELdr(kPoolRegs[h], Gpr(static_cast<u32>(s.guest_of[h])));
			VuReloadOf(s);
		}

		void InvalidateCallerSaved()
		{
			for (int h = kCalleePool; h < kPool; h++)
				Unmap(h);
			VuForget();
		}

		// Before a call to an EE2_KEEPREGS function: the pool registers it may
		// still clobber (x5-x8) go to cpuRegs, and the VU0 cache to VU0.
		void PrepareKeepCall()
		{
			VuFlush();
			VuForget();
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
			s_amod[r & 31] = 0;
			if (r != 0 && A.host_of[r] >= 0)
				Unmap(A.host_of[r]);
		}

		void InvalidateAll()
		{
			for (int h = 0; h < kPool; h++)
				Unmap(h);
			VuForget();
		}

		// MMI in line (MMI.cpp's semantics): the 128-bit registers in cpuRegs,
		// sources made clean first, the destination's cached low half dropped.
		bool EmitMmi(u32 code)
		{
			const u32 rs = (code >> 21) & 31, rt = (code >> 16) & 31, rd = (code >> 11) & 31;
			const u32 fn = code & 63, sub = (code >> 6) & 31;
			const a64::VRegister v0 = a64::v0, v1 = a64::v1, v2 = a64::v2;
			enum { kNone, kPpacw, kPpach, kPextlw, kProt3w, kPexew, kPceqw, kPor, kPand, kPxor, kPnor, kPaddw, kPsubw } k = kNone;
			if (fn == 0x08) // MMI0
				k = sub == 0x13 ? kPpacw : sub == 0x17 ? kPpach : sub == 0x12 ? kPextlw : sub == 0x00 ? kPaddw : sub == 0x01 ? kPsubw : kNone;
			else if (fn == 0x28) // MMI1
				k = sub == 0x02 ? kPceqw : kNone;
			else if (fn == 0x09) // MMI2
			{
				if (sub == 0x0E) // PCPYLD: hi = rs.lo, lo = rt.lo
				{
					if (rd == 0)
						return true;
					const a64::Register a = Read(rs, a64::x0);
					EStr(a, a64::MemOperand(RSTATE, GprOff(rd) + 8));
					const a64::Register t = Read(rt, a64::x1);
					const a64::Register d = Write(rd);
					if (!d.Is(t))
						armAsm->Mov(d, t);
					return true;
				}
				k = sub == 0x1F ? kProt3w : sub == 0x1E ? kPexew : sub == 0x12 ? kPand : sub == 0x13 ? kPxor : kNone;
			}
			else if (fn == 0x29) // MMI3
				k = sub == 0x12 ? kPor : sub == 0x13 ? kPnor : kNone;
			else if (fn == 0x04 && sub == 0) // PLZCW: the low two words' leading sign bits, less one
			{
				if (rd == 0)
					return true;
				const a64::Register t = Read(rs, a64::x2);
				armAsm->Cls(a64::w0, t.W());
				armAsm->Lsr(a64::x1, t, 32);
				armAsm->Cls(a64::w1, a64::w1);
				const a64::Register d = Write(rd);
				EOrr(d, a64::x0, a64::Operand(a64::x1, a64::LSL, 32));
				return true;
			}
			if (k == kNone)
				return false;
			if (rd == 0)
				return true;
			auto load = [](u32 r, const a64::VRegister& v) {
				if (r == 0)
					armAsm->Movi(v.V2D(), 0);
				else
				{
					CleanGuest(r);
					ELdr(v.Q(), Gpr(r));
				}
			};
			const bool two = k != kProt3w && k != kPexew;
			if (two)
				load(rs, v1);
			load(rt, v2);
			switch (k)
			{
				case kPpacw: armAsm->Uzp1(v0.V4S(), v2.V4S(), v1.V4S()); break;
				case kPpach: armAsm->Uzp1(v0.V8H(), v2.V8H(), v1.V8H()); break;
				case kPextlw: armAsm->Zip1(v0.V4S(), v2.V4S(), v1.V4S()); break;
				case kProt3w: // {t1, t2, t0, t3}
					armAsm->Ext(v0.V16B(), v2.V16B(), v2.V16B(), 4);
					armAsm->Ins(v0.V4S(), 2, v2.V4S(), 0);
					armAsm->Ins(v0.V4S(), 3, v2.V4S(), 3);
					break;
				case kPexew: // {t2, t1, t0, t3}
					armAsm->Mov(v0.V16B(), v2.V16B());
					armAsm->Ins(v0.V4S(), 0, v2.V4S(), 2);
					armAsm->Ins(v0.V4S(), 2, v2.V4S(), 0);
					break;
				case kPceqw: armAsm->Cmeq(v0.V4S(), v1.V4S(), v2.V4S()); break;
				case kPor: EOrr(v0.V16B(), v1.V16B(), v2.V16B()); break;
				case kPand: EAnd(v0.V16B(), v1.V16B(), v2.V16B()); break;
				case kPxor: armAsm->Eor(v0.V16B(), v1.V16B(), v2.V16B()); break;
				case kPnor:
					EOrr(v0.V16B(), v1.V16B(), v2.V16B());
					armAsm->Mvn(v0.V16B(), v0.V16B());
					break;
				case kPaddw: EAdd(v0.V4S(), v1.V4S(), v2.V4S()); break;
				case kPsubw: ESub(v0.V4S(), v1.V4S(), v2.V4S()); break;
				default: break;
			}
			InvalidateGuest(rd);
			EStr(v0.Q(), Gpr(rd));
			return true;
		}

		// The instructions with a native body: pure register arithmetic that
		// cannot raise, touch memory or read cpuRegs.code / pc. Each mirrors the
		// interpreter's implementation (R5900OpcodeImpl.cpp) bit for bit on the
		// low 64 bits of the destination, nothing for r0.
		bool EmitNative(u32 code)
		{
			CatScope cat_scope(kCatInt);
			const u32 op = code >> 26;
			const u32 rs = (code >> 21) & 31, rt = (code >> 16) & 31, rd = (code >> 11) & 31, sa = (code >> 6) & 31;
			const s64 imm = static_cast<s16>(code & 0xFFFF);
			const u64 immu = code & 0xFFFF;
			const a64::Register x0 = a64::x0, x1 = a64::x1;

			if (op == 0x1C)
				return EmitMmi(code);
			if (op == 0x33)
				return true; // PREF: nothing to do
			if (op == 0x2F && !CHECK_CACHE && !(Off() & 0x4000000))
				return true; // CACHE: no data cache is modelled (as the old EE); exact mode keeps the handler
			if (op == 0x10 && rs == 0 && rd != 9 && rd != 25)
			{
				// MFC0 of a plain register (not Count, not the performance
				// counters): COP0.cpp's MFC0, the word sign-extended (Status
				// masked); Debug (24) writes nothing.
				if (rt == 0 || rd == 24)
					return true;
				const a64::Register d = Write(rt);
				ELdr(d.W(), a64::MemOperand(RSTATE, static_cast<s64>(offsetof(cpuRegisters, CP0) + rd * 4)));
				if (rd == 12)
					EAnd(d.W(), d.W(), 0xf0c79c1fu);
				armAsm->Sxtw(d, d.W());
				return true;
			}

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
						const a64::Register t = ReadW(rt, x0);
						const a64::Register d = Write(rd);
						if (sa == 0)
							armAsm->Sxtw(d, t.W());
						else if (fn == 0x00)
							armAsm->Sbfiz(d, t, sa, 32 - sa);
						else if (fn == 0x02)
							armAsm->Ubfx(d, t, sa, 32 - sa);
						else
							armAsm->Sbfx(d, t, sa, 32 - sa);
						return true;
					}
					case 0x04: // SLLV
					case 0x06: // SRLV
					case 0x07: // SRAV
					{
						if (rd == 0)
							return true;
						const a64::Register t = ReadW(rt, x0);
						const a64::Register s = ReadW(rs, x1); // the w-form shifts use the low 5 bits, as & 0x1f does
						const a64::Register d = Write(rd);
						if (fn == 0x04)
							armAsm->Lsl(d.W(), t.W(), s.W());
						else if (fn == 0x06)
							armAsm->Lsr(d.W(), t.W(), s.W());
						else
							armAsm->Asr(d.W(), t.W(), s.W());
						SetLazy(rd, d);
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
						ECmp(t, 0);
						armAsm->Csel(d, s, d, fn == 0x0A ? a64::eq : a64::ne);
						return true;
					}
					case 0x10: // MFHI
					case 0x12: // MFLO
					{
						if (rd == 0)
							return true;
						const a64::Register d = Write(rd);
						ELdr(d, a64::MemOperand(RSTATE, fn == 0x10 ? kOffHI : kOffLO));
						return true;
					}
					case 0x18: // MULT
					case 0x19: // MULTU
					{
						// LO and HI = the product's words, sign-extended (MULTU's
						// too); rd = LO. The upper doublewords stay.
						const a64::Register s = ReadW(rs, x0);
						const a64::Register t = ReadW(rt, x1);
						if (fn == 0x18)
							armAsm->Smull(x0, s.W(), t.W());
						else
							armAsm->Umull(x0, s.W(), t.W());
						armAsm->Asr(x1, x0, 32);
						EStr(x1, a64::MemOperand(RSTATE, kOffHI));
						armAsm->Sxtw(x0, x0.W());
						EStr(x0, a64::MemOperand(RSTATE, kOffLO));
						if (rd != 0)
							armAsm->Mov(Write(rd), x0);
						return true;
					}
					case 0x11: // MTHI
					case 0x13: // MTLO
					{
						const a64::Register s = Read(rs, x0);
						EStr(s, a64::MemOperand(RSTATE, fn == 0x11 ? kOffHI : kOffLO));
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
						const a64::Register s = ReadW(rs, x0);
						const a64::Register t = ReadW(rt, x1);
						const a64::Register d = Write(rd);
						if (fn == 0x21)
							EAdd(d.W(), s.W(), t.W());
						else
							ESub(d.W(), s.W(), t.W());
						SetLazy(rd, d);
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
							case 0x24: EAnd(d, s, t); break;
							case 0x25: EOrr(d, s, t); break;
							case 0x26: armAsm->Eor(d, s, t); break;
							case 0x27: EOrr(d, s, t); armAsm->Mvn(d, d); break;
							case 0x2D: EAdd(d, s, t); break;
							case 0x2F: ESub(d, s, t); break;
							case 0x2A: ECmp(s, t); armAsm->Cset(d, a64::lt); break;
							case 0x2B: ECmp(s, t); armAsm->Cset(d, a64::lo); break;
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
					const a64::Register s = ReadW(rs, x0);
					const a64::Register d = Write(rt);
					EAdd(d.W(), s.W(), imm);
					SetLazy(rt, d);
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
					EAdd(d, s, imm);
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
					ECmp(s, x1);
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
						EAnd(d, s, immu);
					else if (op == 0x0D)
						EOrr(d, s, immu);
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
				EAdd(RCYC, RCYC, static_cast<u64>(eighths));
			s_rcyc_min = std::min<u32>(s_rcyc_min + eighths, 1u << 20);
		}

		// Charges the main line has not folded yet at a memory access or a VU
		// macro (set by EmitBlock around those emitters). Only their slow side
		// can reach C that reads the count, so it folds them there and takes
		// them back after (mod 2^32: right even when the callee consumed the
		// count, a counter read's intUpdateCPUCycles); the main line folds them
		// at its next flush, before any other call that reads the count.
		thread_local u32 s_defer = 0;
		void SlowEnter(u32 defer) { AddCycles(defer); }
		void SlowLeave(u32 defer)
		{
			if (defer != 0)
				ESub(RCYC, RCYC, static_cast<u64>(defer));
		}

		// A call into C: the cycle register goes to memory around it (the
		// callee may charge, convert or longjmp). Guest registers are the
		// caller's business.
		void CycleToMemory()
		{
			ELdr(a64::x1, a64::MemOperand(RSTATE, kOffNextEvent));
			EAdd(a64::x1, a64::x1, a64::Operand(RCYC, a64::ASR, 3));
			EStr(a64::x1, a64::MemOperand(RSTATE, kOffCycle));
			EAnd(a64::w1, RCYC.W(), 7);
			EStr(a64::w1, a64::MemOperand(RCYCLES));
		}
		void CycleFromMemory()
		{
			ELdr(a64::x1, a64::MemOperand(RSTATE, kOffCycle));
			ELdr(a64::x2, a64::MemOperand(RSTATE, kOffNextEvent));
			ESub(a64::x1, a64::x1, a64::x2);
			ELdr(a64::w2, a64::MemOperand(RCYCLES));
			EAdd(RCYC, a64::x2, a64::Operand(a64::x1, a64::LSL, 3));
		}
		void CallC(const void* fn)
		{
			CycleToMemory();
			EmitCall(fn);
			CycleFromMemory();
			s_rcyc_min = 0;
		}

		// Cold code: side paths (handler fallbacks) go after the block's main
		// line, so the hot path stays dense in the instruction cache. Their
		// labels must outlive the emitter's frame.
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::deque<a64::Label>& s_labels_tls() { thread_local std::deque<a64::Label>* p = nullptr; if (!p) [[unlikely]] p = new std::deque<a64::Label>(); return *p; }
#define s_labels (s_labels_tls())
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::vector<std::function<void()>>& s_cold_tls() { thread_local std::vector<std::function<void()>>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<std::function<void()>>(); return *p; }
#define s_cold (s_cold_tls())
		a64::Label* NewLabel() { return &s_labels.emplace_back(); }
		void Cold(std::function<void()> f, bool vu_safe = false)
		{
			if (!vu_safe)
			{
				s_vbusy_ok = false; // the side path may have started VU0 when it comes back
				VFinForget(1);
			}
			if (Off() & 1024)
				f(); // bisect: in line (the caller has branched round it)
			else
				{
					const u8 c = s_cat;
					s_cold.push_back([c, f = std::move(f)] {
						s_cold_now = true;
						Mark(c);
						f();
					});
				}
		}

		// Rare side paths built only once they are needed. In a lazy block each
		// entry is a three-word stub that calls the trap stub (with the block's
		// pc after it); the trap builds the block again in full, where the same
		// entry is a branch to the real path at the same offset, and goes on
		// there with every register as it was. Main line and stubs come out
		// the same size either way, so the offsets agree.
		struct LazyCold
		{
			std::vector<a64::Label*> entries;
			std::function<void()> f;
			u8 cat;
		};
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::vector<LazyCold>& s_lazy_tls() { thread_local std::vector<LazyCold>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<LazyCold>(); return *p; }
#define s_lazy (s_lazy_tls())
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::unordered_map<a64::Label*, a64::Label*>& s_inner_tls() { thread_local std::unordered_map<a64::Label*, a64::Label*>* p = nullptr; if (!p) [[unlikely]] p = new std::unordered_map<a64::Label*, a64::Label*>(); return *p; }
#define s_inner (s_inner_tls())
		thread_local const u8* s_trap = nullptr;
		void ColdLazy(std::vector<a64::Label*> entries, std::function<void()> f, bool vu_safe = false)
		{
			if (!vu_safe)
			{
				s_vbusy_ok = false;
				VFinForget(2);
			}
			if (Off() & 1024)
				f();
			else
				s_lazy.push_back({std::move(entries), std::move(f), s_cat});
		}
		void ColdEntry(a64::Label* l)
		{
			auto it = s_inner.find(l);
			EBind(it != s_inner.end() ? it->second : l);
		}

		void StorePC(u32 pc)
		{
			EMovW(a64::w0, pc);
			EStr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
		}

		void StoreCode(u32 code)
		{
			EMovW(a64::w0, code);
			EStr(a64::w0, a64::MemOperand(RSTATE, kOffCode));
		}

		void Arm(u32 charge)
		{
			armAsm->Mov(a64::w0, 1);
			EMovW(a64::w1, charge);
			armAsm->Stp(a64::w0, a64::w1, Ctx(kCtxBreak));
		}

		// After an armed call: to `consumed` if an exception broke the path, else disarm.
		void Disarm(a64::Label* consumed)
		{
			ELdr(a64::w0, Ctx(kCtxBreak));
			ECbz(a64::w0, consumed);
			EStr(a64::wzr, Ctx(kCtxBreak));
		}

		// The dispatch sequence (see EmitStubs), here or at the stub. Each block
		// exit carries its own copy, so each has its own indirect branch for the
		// host to predict instead of all of them sharing the stub's one.
		// Learning builds: a side's counter (x16, x17 scratch).
		thread_local bool s_learn_build = false;
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use.
		std::vector<Block::BLearn>& s_new_bl_tls() { thread_local std::vector<Block::BLearn>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<Block::BLearn>(); return *p; }
#define s_new_bl (s_new_bl_tls())
		void CountSide(u32 ci)
		{
			if (ci == ~0u)
				return;
			const u64 a = reinterpret_cast<u64>(&s_bcnt[ci]);
			if (s_bcnt != s_bcnt_static)
			{
				// The same size every time (a trap's rebuild gets another counter).
				const s64 pages = (static_cast<s64>(a & ~u64{0xFFF}) - static_cast<s64>(reinterpret_cast<u64>(armGetCurrentCodePointer()) & ~u64{0xFFF})) / 4096;
				armAsm->adrp(a64::x16, pages);
				armAsm->ldr(a64::w17, a64::MemOperand(a64::x16, static_cast<s64>(a & 0xFFF)));
				armAsm->add(a64::w17, a64::w17, 1);
				armAsm->str(a64::w17, a64::MemOperand(a64::x16, static_cast<s64>(a & 0xFFF)));
				return;
			}
			// Always four words (a trap's rebuild gets another counter: the same size).
			armAsm->movz(a64::x16, a & 0xFFFF, 0);
			armAsm->movk(a64::x16, (a >> 16) & 0xFFFF, 16);
			armAsm->movk(a64::x16, (a >> 32) & 0xFFFF, 32);
			armAsm->movk(a64::x16, (a >> 48) & 0xFFFF, 48);
			armAsm->Ldr(a64::w17, a64::MemOperand(a64::x16));
			EAdd(a64::w17, a64::w17, 1);
			armAsm->Str(a64::w17, a64::MemOperand(a64::x16));
		}
		void EmitDispatch()
		{
			CatScope cat_scope(kCatLink);
			a64::Label out;
			armAsm->Ldrb(a64::w0, Ctx(kCtxPending));
			ECbnz(a64::w0, &out);
			ELdr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			if (CompactCacheOn())
			{
				// One word: the pc low, the entry's offset high.
				armAsm->Ldp(a64::x2, a64::x4, Ctx(kCtxCache));
				armAsm->Ubfx(a64::x1, a64::x0, 2, kCacheBits);
				ELdr(a64::x3, a64::MemOperand(a64::x2, a64::x1, a64::LSL, 3));
				ECmp(a64::w3, a64::w0);
				EB(a64::ne, &out);
				armAsm->Lsr(a64::x3, a64::x3, 32);
				ECbz(a64::x3, &out);
				EAdd(a64::x3, a64::x4, a64::x3);
				armAsm->Br(a64::x3);
				EBind(&out);
				armEmitJmp(s_exit_pinned);
				return;
			}
			ELdr(a64::x2, Ctx(kCtxCache));
			armAsm->Ubfx(a64::x1, a64::x0, 2, kCacheBits);
			EAdd(a64::x1, a64::x2, a64::Operand(a64::x1, a64::LSL, 5));
			ELdr(a64::w2, a64::MemOperand(a64::x1));
			ECmp(a64::w2, a64::w0);
			EB(a64::ne, &out);
			ELdr(a64::x3, a64::MemOperand(a64::x1, 8));
			ECbz(a64::x3, &out);
			armAsm->Br(a64::x3);
			EBind(&out);
			armEmitJmp(s_exit_pinned); // reached only between blocks: the pinned ones are live
		}

		void JumpTo(const u8* stub)
		{
			if (stub == s_dispatch && (Off() & 16))
				stub = s_exit_pinned; // between blocks: the pinned ones are live
			if (stub == s_dispatch)
			{
				EmitDispatch();
				return;
			}
			armEmitJmp(stub);
		}

		void SetPendingFlag()
		{
			s_block_raises = true;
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

		bool EmitCop1Inline(u32 code, u32 pc, void (*fn)());

		// A pure handler: it reads guest registers from cpuRegs and may write
		// rd or rt (MMI, MULT, MFSA: rd; MFC1, CFC1: rt).
		bool SyncNoneOn() { return !(Off3() & 2); }
		void EmitPureCall(u32 code, void (*fn)(), u32 pc)
		{
			CatScope cat_scope(kCatPure);
			if (SyncNoneOn() && (code >> 26) == 0 && (code & 63) == 0x0F)
				return; // SYNC: the handler is empty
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
					armAsm->Ldrsw(Write(rt), a64::MemOperand(RFPU, off));
				}
				else
				{
					const a64::Register v = Read(rt, a64::x0);
					armAsm->Mov(a64::w0, v.W());
					EStr(a64::x0, a64::MemOperand(RFPU, off));
				}
				return;
			}
			if (EmitCop1Inline(code, pc, fn))
				return;
			// The VU0 cache first: its flush stores cpuRegs.code.
			VuFlush();
			VuForget();
			// A pure handler (registers only) cannot start VU0: the busy check
			// made before still holds after the call.
			const bool vbusy = s_vbusy_ok;
			if (const FpuFastFn fast = (Off() & 256) ? nullptr : LookupFpuFast(code))
			{
				// FPRs and FCR31 only: guest registers stay where they are.
				StoreCode(code);
				PrepareKeepCall();
				EmitCall(reinterpret_cast<const void*>(fast));
				s_vbusy_ok = vbusy;
				return;
			}
			WriteBackAll();
			StoreCode(code);
			EmitCall(reinterpret_cast<const void*>(fn));
			s_vbusy_ok = vbusy;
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
		// Set while a VU0 op of a taken branch's delay slot is emitted in line:
		// its side paths' handler calls are taken-slot calls.
		thread_local bool s_slot_taken = false;
		// cpuRegs.branch cleared right after the slot's handler (the only place
		// that sets it) instead of in every tail of a block whose slot may call one.
		bool BranchClearAtCall() { return !(Off2() & 256) && !(Off() & 8192); }
		void EmitHandlerCallRaw(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			CatScope cat_scope(kCatHandler);
			taken_slot = taken_slot || s_slot_taken;
			StorePC(pc + 4);
			StoreCode(in.code);
			if (taken_slot)
			{
				armAsm->Mov(a64::w0, 1);
				EStr(a64::w0, a64::MemOperand(RSTATE, kOffBranch));
			}
			Arm(in.end_none);
			CallC(reinterpret_cast<const void*>(in.fn));
			if (taken_slot)
			{
				a64::Label exc, ok;
				Disarm(&exc);
				EB(&ok);
				EBind(&exc);
				CallC(reinterpret_cast<const void*>(&intEE2UpdateAndEventTest));
				EB(&exit);
				EBind(&ok);
			}
			else
				Disarm(&exit);
			a64::Label next;
			ELdr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			EMovW(a64::w1, pc + 4);
			ECmp(a64::w0, a64::w1);
			EB(a64::eq, &next);
			const u32 keep_min = s_rcyc_min;
			AddCycles(in.end_none); // this side only
			s_rcyc_min = keep_min;
			EB(&exit);
			EBind(&next);
			if (taken_slot && BranchClearAtCall())
				EStr(a64::wzr, a64::MemOperand(RSTATE, kOffBranch)); // the slot is done: as the tail would clear it
			// COP0 writes may change the cycle scale (Config) or the interrupt
			// state: stop chaining after this block so RunLoop looks again.
			// A read (MFC0: the Count polls) changes neither.
			if ((in.code >> 26) == 0x10 && ((in.code >> 21) & 31) != 0)
				SetPendingFlag();
		}

		void VuConstants();
		// The handlers that read and write only rs/rt among the guest registers
		// and leave VU0 alone: they run behind KeepRun, the JIT's state kept
		// in place (the caller-saved part saved around the call).
		bool KeepEligible(u32 code, u32& r1, u32& r2, u32& w)
		{
			const u32 op = code >> 26, rs = (code >> 21) & 31, rt = (code >> 16) & 31;
			r1 = r2 = w = 0;
			switch (op)
			{
				case 0x1A: case 0x1B: case 0x22: case 0x26: // LDL LDR LWL LWR: merge into rt
					r1 = rs; r2 = rt; w = rt; return true;
				case 0x2C: case 0x2D: case 0x2A: case 0x2E: // SDL SDR SWL SWR
					r1 = rs; r2 = rt; return true;
				case 0x2F: // CACHE
					r1 = rs; return true;
				case 0x10: // COP0
					if (rs == 0x00) { w = rt; return true; }  // MFC0
					if (rs == 0x04) { r1 = rt; return true; } // MTC0
					return false;
			}
			return false;
		}
		void EmitHandlerCallKeep(const Inst& in, u32 pc, a64::Label& exit, u32 r1, u32 r2, u32 w)
		{
			CatScope cat_scope(kCatHandler);
			CleanGuest(r1);
			CleanGuest(r2);
			CleanGuest(w); // an exception leaves it as it was
			InvalidateGuest(w);
			// What a C call may clobber and holds state: pool x5-x8 (x9-x15
			// are KeepRun's to keep), v16-v31.
			std::vector<int> xs;
			for (int h = kKeepPool; h < kPool; h++)
				if (A.guest_of[h] >= 0)
					xs.push_back(h);
			std::vector<int> vs;
			for (int h = 0; h < kVPool; h++)
				if (A.vguest_of[h] >= 0)
					vs.push_back(16 + h);
			if (A.vflags)
			{
				vs.push_back(26); // VACC
				vs.push_back(27); // VLAST
			}
			for (size_t i = 0; i < xs.size(); i++)
				EStr(kPoolRegs[xs[i]], a64::MemOperand(RCYCLES, kCtxXsave + 8 * static_cast<s64>(i)));
			for (int v : vs)
				EStr(a64::VRegister(v).Q(), a64::MemOperand(RCYCLES, kCtxVsave + 16 * static_cast<s64>(v - 16)));
			StorePC(pc + 4);
			StoreCode(in.code);
			A.vcode_cpu = 0; // cpuRegs.code is this one now
			Arm(in.end_none);
			armMoveAddressToReg(a64::x0, reinterpret_cast<const void*>(in.fn));
			CallC(reinterpret_cast<const void*>(&KeepRun));
			for (size_t i = 0; i < xs.size(); i++)
				ELdr(kPoolRegs[xs[i]], a64::MemOperand(RCYCLES, kCtxXsave + 8 * static_cast<s64>(i)));
			for (int v : vs)
				ELdr(a64::VRegister(v).Q(), a64::MemOperand(RCYCLES, kCtxVsave + 16 * static_cast<s64>(v - 16)));
			if (A.vconst)
				VuConstants();
			const Alloc s = A;
			const u32 end_none = in.end_none;
			a64::Label* const exc = NewLabel();
			a64::Label* const redirect = NewLabel();
			Disarm(exc);
			ELdr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			EMovW(a64::w1, pc + 4);
			ECmp(a64::w0, a64::w1);
			EB(a64::ne, redirect);
			Cold([=, &exit] {
				EBind(exc);
				WriteBackOf(s);
				EB(&exit);
				EBind(redirect);
				const u32 keep_min = s_rcyc_min;
				AddCycles(end_none);
				s_rcyc_min = keep_min;
				WriteBackOf(s);
				EB(&exit);
			});
			if ((in.code >> 26) == 0x10 && ((in.code >> 21) & 31) != 0)
				SetPendingFlag(); // as above: not for a read
		}

		void EmitHandlerCall(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			u32 r1, r2, w;
			if (!taken_slot && KeepEligible(in.code, r1, r2, w))
			{
				EmitHandlerCallKeep(in, pc, exit, r1, r2, w);
				return;
			}
			WriteBackAll();
			EmitHandlerCallRaw(in, pc, exit, taken_slot);
			InvalidateAll();
		}

		// A VU0 macro FMAC: the whole-vector C++ op (Ee2Vu.cpp), which touches
		// only VU0 and cpuRegs.code; while VU0 is busy it declines and the
		// interpreter's handler runs (finishing VU0 moves the cycle count).
		void EmitVuMacro(const Inst& in, u32 pc, a64::Label& exit, VuMacroFn fn)
		{
			CatScope cat_scope(kCatVuMacro);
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
			EMovW(a64::w0, in.code);
			EmitCall(reinterpret_cast<const void*>(fn));
			if (op == 0x12 && gpr_side)
				InvalidateGuest((in.code >> 16) & 31); // QMFC2 CFC2 write rt (clean: dropped)
			// Declined: the handler, with every cached register written back
			// first and reloaded after, so both paths join as one.
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			const Alloc after = A;
			const u32 defer = s_defer;
			ECbz(a64::w0, slow);
			if (Off() & 1024)
				EB(done);
			ColdLazy({slow}, [=, &exit] {
				ColdEntry(slow);
				SlowEnter(defer);
				WriteBackOf(after);
				EmitHandlerCallRaw(in, pc, exit);
				ReloadOf(after);
				SlowLeave(defer);
				EB(done);
			});
			EBind(done);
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

		//////////////////////////////////////////////////////////////////////
		// VU0 FMAC in line
		//
		// COP2 ADD/SUB/MUL/MADD/MSUB (every form), LQC2/SQC2 and QMFC2/QMTC2
		// as host code instead of a call. The arithmetic is Ee2VuMath's
		// four-lane model step by step (bit for bit); VF registers and ACC stay
		// in v16-v21 between calls into C; the MAC and status flags stay
		// pending:
		//   v26: the OR of every pending FMAC's lane nibbles (Z at bit 0, S 4,
		//        U 8, O 12; the product sticky too), for the sticky bits;
		//   v27: the last FMAC's lane nibbles (MAC, status bits 0-3);
		//        all ones: nothing pending (a side path left VU0's flags final).
		// VuMaterialize turns them into what the interpreter's VU_MAC_UPDATE,
		// VU_STAT_UPDATE and SYNCMSFLAGS leave after the whole run (they
		// compose: the sticky bits only accumulate, the rest is the last op's),
		// before anything else can look: every call into C, every way out.
		// A lane the quick test cannot vouch for (the model's saturation,
		// exponent 255, flushes, the multiplier's short array) has the whole
		// operation redone by VuFmacFix (the model itself).
		// Scratch: v0-v7, v22-v25. Constants: v28 0x7FFFFFFF, v29 0x80000000,
		// v30 all ones, v31 0xFF.
		//////////////////////////////////////////////////////////////////////

		const a64::Register RVU = a64::x24; // &VU0 (pinned)
		const a64::VRegister VACC(26), VLAST(27), KABS(28), KSIGN(29), KONES(30), KFF(31);
		const a64::VRegister v0(0), v1(1), v2(2), v3(3), v4(4), v5(5), v6(6), v7(7);
		const a64::VRegister v22(22), v23(23), v24(24), v25(25);
		a64::VRegister VCache(int h) { return a64::VRegister(16 + h); }

		bool VuInline() { return !(Off() & 0x2000000); }
		s64 VuOff(const void* p) { return reinterpret_cast<const u8*>(p) - reinterpret_cast<const u8*>(&VU0); }
		s64 VfOff(u32 g) { return g == kVAcc ? VuOff(&VU0.ACC) : VuOff(&VU0.VF[g]); }
		void LoadVuBase() {}

		bool VuSpeculate();
		void VuConstants()
		{
			armAsm->Mvni(KABS.V4S(), 0x80, a64::LSL, 24);
			armAsm->Movi(KSIGN.V4S(), 0x80, a64::LSL, 24);
			armAsm->Movi(KONES.V2D(), 0xFFFFFFFFFFFFFFFFull);
			armAsm->Movi(KFF.V4S(), 0xFF);
			if (VuSpeculate())
				armAsm->Movi(v25.V4S(), 0xFF, a64::LSL, 24);
		}
		void VConst()
		{
			if (!A.vconst)
				VuConstants();
			A.vconst = true;
		}

		void VUnmap(int h)
		{
			if (A.vguest_of[h] >= 0)
				A.vhost_of[A.vguest_of[h]] = -1;
			A.vguest_of[h] = -1;
			A.vdirty[h] = false;
		}
		// RVU holds &VU0 for these.
		int VPick()
		{
			int best = -1;
			for (int h = 0; h < kVPool; h++)
			{
				if (A.vguest_of[h] < 0)
					return h;
				if (best < 0 || A.vlast[h] < A.vlast[best])
					best = h;
			}
			if (A.vdirty[best])
				EStr(VCache(best).Q(), a64::MemOperand(RVU, VfOff(static_cast<u32>(A.vguest_of[best]))));
			if (!(Off2() & 4194304)) // Off2 4194304: an evicted one forgets
				A.gfin[A.vguest_of[best]] = A.vfin[best];
			VUnmap(best);
			return best;
		}
		a64::VRegister VMap(u32 g, bool load)
		{
			int h = A.vhost_of[g];
			if (h < 0)
			{
				h = VPick();
				if (load)
				{
					CatScope rl(kCatVReload);
					ELdr(VCache(h).Q(), a64::MemOperand(RVU, VfOff(g)));
				}
				A.vhost_of[g] = static_cast<s8>(h);
				A.vguest_of[h] = static_cast<s8>(g);
				A.vfin[h] = load ? A.gfin[g] : 0;
				A.gfin[g] = 0;
			}
			A.vlast[h] = A.clock++;
			return VCache(h);
		}
		a64::VRegister VRead(u32 g) { return VMap(g, true); }
		a64::VRegister VWrite(u32 g, bool keep_old)
		{
			const a64::VRegister v = VMap(g, keep_old);
			A.vdirty[A.vhost_of[g]] = true;
			A.vfin[A.vhost_of[g]] = 0; // the writer says otherwise (EmitFmacInline)
			return v;
		}
		void VFinForget(int why)
		{
			std::memset(A.vfin, 0, sizeof(A.vfin));
			std::memset(A.gfin, 0, sizeof(A.gfin));
		}
		u8 VFin(u32 g) { return A.vhost_of[g] >= 0 ? A.vfin[A.vhost_of[g]] : 0; }
		void VFinSet(u32 g, u8 lanes) { if (A.vhost_of[g] >= 0) A.vfin[A.vhost_of[g]] |= lanes; }

		// The pending flags into VU0 (RVU = &VU0). Scratch x0-x3, v0-v1 (and
		// x30: one shared copy in the stubs, called).
		thread_local const u8* s_vu_mat = nullptr;
		void VuMaterializeBody();
		void VuMaterialize()
		{
			if (s_vu_mat)
				armEmitCall(s_vu_mat);
			else
				VuMaterializeBody();
		}
		void VuMaterializeBody()
		{
			a64::Label skip;
			armAsm->Umov(a64::w0, VLAST.V4S(), 0);
			armAsm->Cmn(a64::w0, 1);
			EB(a64::eq, &skip);
			// MAC: each lane's nibble at its position (x the highest).
			ELdr(v0.Q(), Ctx(kCtxVShift));
			armAsm->Ushl(v0.V4S(), VLAST.V4S(), v0.V4S());
			armAsm->Addv(a64::s0, v0.V4S());
			armAsm->Fmov(a64::w2, a64::s0);
			// The last op's lanes ORed (w3), and with every pending op's (w1).
			armAsm->Ext(v1.V16B(), VLAST.V16B(), VLAST.V16B(), 8);
			EOrr(v1.V16B(), v1.V16B(), VLAST.V16B());
			armAsm->Fmov(a64::x3, a64::d1);
			EOrr(a64::x3, a64::x3, a64::Operand(a64::x3, a64::LSR, 32));
			EOrr(v1.V16B(), VACC.V16B(), VLAST.V16B());
			armAsm->Ext(v0.V16B(), v1.V16B(), v1.V16B(), 8);
			EOrr(v1.V16B(), v1.V16B(), v0.V16B());
			armAsm->Fmov(a64::x1, a64::d1);
			EOrr(a64::x1, a64::x1, a64::Operand(a64::x1, a64::LSR, 32));
			// Bits 0 4 8 12 to 0 1 2 3: Z S U O.
			for (const a64::Register& w : {a64::w3, a64::w1})
			{
				EOrr(w, w, a64::Operand(w, a64::LSR, 3));
				EAnd(w, w, 0x03030303);
				EOrr(w, w, a64::Operand(w, a64::LSR, 6));
				EAnd(w, w, 0xF);
			}
			const s64 mac = VuOff(&VU0.macflag), stat = VuOff(&VU0.statusflag);
			armAsm->Strh(a64::w2, a64::MemOperand(RVU, mac)); // macflag's low half
			ELdr(a64::w0, a64::MemOperand(RVU, stat));
			EAnd(a64::w0, a64::w0, 0xFC0);
			EOrr(a64::w0, a64::w0, a64::w3);
			EOrr(a64::w0, a64::w0, a64::Operand(a64::w1, a64::LSL, 6));
			EStr(a64::w0, a64::MemOperand(RVU, stat));
			// SYNCMSFLAGS
			const s64 vi_stat = VuOff(&VU0.VI[REG_STATUS_FLAG]), vi_mac = VuOff(&VU0.VI[REG_MAC_FLAG]);
			ELdr(a64::w2, a64::MemOperand(RVU, vi_stat));
			EAnd(a64::w2, a64::w2, 0xFF0);
			EAnd(a64::w0, a64::w0, 0xFCF);
			EOrr(a64::w2, a64::w2, a64::w0);
			EStr(a64::w2, a64::MemOperand(RVU, vi_stat));
			ELdr(a64::w0, a64::MemOperand(RVU, mac));
			EStr(a64::w0, a64::MemOperand(RVU, vi_mac));
			EBind(&skip);
		}

		void VuStoreCodes(u32 vu, u32 cpu)
		{
			if (vu)
			{
				EMovW(a64::w0, vu);
				EStr(a64::w0, a64::MemOperand(RVU, VuOff(&VU0.code)));
			}
			if (cpu)
			{
				EMovW(a64::w0, cpu);
				EStr(a64::w0, a64::MemOperand(RSTATE, kOffCode));
			}
		}

		// Dirty vectors to VU0, pending flags and the op codes to their homes.
		void VuFlush()
		{
			CatScope cat_scope(kCatVuFlush);
			bool any = A.vflags || A.vcode_vu || A.vcode_cpu;
			for (int h = 0; h < kVPool; h++)
				any |= A.vdirty[h];
			if (!any)
				return;
			LoadVuBase();
			for (int h = 0; h < kVPool; h++)
				if (A.vdirty[h])
				{
					EStr(VCache(h).Q(), a64::MemOperand(RVU, VfOff(static_cast<u32>(A.vguest_of[h]))));
					A.vdirty[h] = false;
				}
			if (A.vflags)
				VuMaterialize();
			A.vflags = false;
			VuStoreCodes(A.vcode_vu, A.vcode_cpu);
			A.vcode_vu = 0;
			A.vcode_cpu = 0;
		}
		// The vector registers are about to be clobbered (VuFlush first).
		void VuForget()
		{
			std::memset(A.vhost_of, -1, sizeof(A.vhost_of));
			std::memset(A.vguest_of, -1, sizeof(A.vguest_of));
			std::memset(A.vdirty, 0, sizeof(A.vdirty));
			std::memset(A.gfin, 0, sizeof(A.gfin)); // other code may run before the next load
			A.vconst = false;
			A.vflags = false;
		}
		// A side path before its call: `s`'s state to VU0, `s` unchanged (the
		// call may leave the block through an exception).
		void VuWriteBackOf(const Alloc& s)
		{
			bool any = s.vflags || s.vcode_vu;
			for (int h = 0; h < kVPool; h++)
				any |= s.vdirty[h];
			if (!any)
				return;
			LoadVuBase();
			for (int h = 0; h < kVPool; h++)
				if (s.vdirty[h])
					EStr(VCache(h).Q(), a64::MemOperand(RVU, VfOff(static_cast<u32>(s.vguest_of[h]))));
			if (s.vflags)
				VuMaterialize();
			VuStoreCodes(s.vcode_vu, 0);
		}
		// After it: `s`'s registers back from VU0. VU0's flags are final now
		// (the call may even have run VU0): nothing pending.
		void VuReloadOf(const Alloc& s)
		{
			bool any = s.vconst || s.vflags;
			for (int h = 0; h < kVPool; h++)
				any |= s.vguest_of[h] >= 0;
			if (!any)
				return;
			LoadVuBase();
			for (int h = 0; h < kVPool; h++)
				if (s.vguest_of[h] >= 0)
					ELdr(VCache(h).Q(), a64::MemOperand(RVU, VfOff(static_cast<u32>(s.vguest_of[h]))));
			if (s.vconst)
				VuConstants();
			if (s.vflags)
			{
				armAsm->Movi(VLAST.V2D(), 0xFFFFFFFFFFFFFFFFull);
				armAsm->Movi(VACC.V2D(), 0);
			}
		}

		void VExp(const a64::VRegister& d, const a64::VRegister& s)
		{
			armAsm->Ushr(d.V4S(), s.V4S(), 23);
			armAsm->Bic(d.V4S(), 1, 8);
		}
		// Ee2VuMath::Normal(r): (Exp - 1) < 253 and not the smallest normal.
		void VNormal(const a64::VRegister& d, const a64::VRegister& r, const a64::VRegister& t1, const a64::VRegister& t2)
		{
			VExp(d, r);
			EAdd(d.V4S(), d.V4S(), KONES.V4S());
			armAsm->Movi(t1.V4S(), 253);
			armAsm->Cmhi(d.V4S(), t1.V4S(), d.V4S());
			armAsm->Bic(t1.V16B(), r.V16B(), KSIGN.V16B());
			armAsm->Movi(t2.V4S(), 0x80, a64::LSL, 16); // t2 = 0x800000 after
			armAsm->Cmeq(t1.V4S(), t1.V4S(), t2.V4S());
			armAsm->Bic(d.V16B(), d.V16B(), t1.V16B());
		}
		// Ee2VuMath::Clean(x) given e = Exp(x).
		void VClean(const a64::VRegister& d, const a64::VRegister& x, const a64::VRegister& e)
		{
			armAsm->Cmeq(d.V4S(), e.V4S(), 0);
			EAnd(d.V16B(), d.V16B(), KABS.V16B());
			armAsm->Bic(d.V16B(), x.V16B(), d.V16B());
		}

		// Mul4's common path: the product to v2; v3 = the lanes it cannot
		// vouch for (tight | not plain), before the dest mask. Scratch v4-v7,
		// v22-v25 (v0 and v1 untouched).
		void VMul(const a64::VRegister& a, const a64::VRegister& b)
		{
			VExp(v4, a);
			VExp(v5, b);
			VClean(v6, a, v4);
			VClean(v7, b, v5);
			armAsm->Fmul(v2.V4S(), v6.V4S(), v7.V4S());
			armAsm->Cmeq(v6.V4S(), v4.V4S(), KFF.V4S());
			armAsm->Cmeq(v7.V4S(), v5.V4S(), KFF.V4S());
			EOrr(v6.V16B(), v6.V16B(), v7.V16B()); // an exponent 255
			armAsm->Cmeq(v7.V4S(), v4.V4S(), 0);
			armAsm->Cmeq(v22.V4S(), v5.V4S(), 0);
			EOrr(v7.V16B(), v7.V16B(), v22.V16B()); // a zero operand
			VNormal(v22, v2, v23, v24);                    // v24 = 0x800000
			armAsm->Bic(v22.V16B(), v22.V16B(), v6.V16B()); // normal (in range)
			EOrr(v7.V16B(), v22.V16B(), v7.V16B());
			armAsm->Bic(v7.V16B(), v7.V16B(), v6.V16B()); // plain
			// cand: normal, ft's significand not ending in 16 zeros.
			armAsm->Movi(v23.V2D(), 0x0000FFFF0000FFFFull);
			armAsm->Cmtst(v23.V4S(), b.V4S(), v23.V4S());
			EAnd(v22.V16B(), v22.V16B(), v23.V16B());
			// LowTailSmall over the significands.
			armAsm->Movi(v23.V4S(), 0x7F, a64::MSL, 16); // 0x7FFFFF
			EAnd(v4.V16B(), a.V16B(), v23.V16B());
			EOrr(v4.V16B(), v4.V16B(), v24.V16B());
			EAnd(v5.V16B(), b.V16B(), v23.V16B());
			EOrr(v5.V16B(), v5.V16B(), v24.V16B());
			armAsm->Mul(v6.V4S(), v4.V4S(), v5.V4S());
			armAsm->Sqdmulh(v25.V4S(), v4.V4S(), v5.V4S());
			armAsm->Shl(v25.V4S(), v25.V4S(), 7);
			EAnd(v25.V16B(), v25.V16B(), v24.V16B());
			armAsm->Mov(a64::w0, 0x7F8000);
			armAsm->Dup(v23.V4S(), a64::w0);
			EOrr(v25.V16B(), v25.V16B(), v23.V16B());
			armAsm->Cmtst(v6.V4S(), v6.V4S(), v25.V4S());
			armAsm->Bic(v22.V16B(), v22.V16B(), v6.V16B()); // tight
			armAsm->Orn(v3.V16B(), v22.V16B(), v7.V16B());
		}

		// AddSub4's common path: the sum to v0; the lanes it cannot vouch for
		// into v3 (set, or ORed in when `more`). Scratch v4-v7, v22-v25.
		void VAddSub(const a64::VRegister& a, const a64::VRegister& b, bool sub, bool more)
		{
			VExp(v4, a);
			VExp(v5, b);
			ESub(v6.V4S(), v4.V4S(), v5.V4S()); // diff
			armAsm->Movi(v22.V2D(), 0);
			armAsm->Movi(v23.V4S(), 24);
			// GuardMask: b loses its low (diff - 1) bits, all but the sign past 24.
			EAdd(v7.V4S(), v6.V4S(), KONES.V4S());
			armAsm->Smax(v7.V4S(), v7.V4S(), v22.V4S());
			armAsm->Smin(v7.V4S(), v7.V4S(), v23.V4S());
			armAsm->Ushl(v7.V4S(), KONES.V4S(), v7.V4S());
			armAsm->Cmgt(v24.V4S(), v6.V4S(), v23.V4S());
			armAsm->Bit(v7.V16B(), KSIGN.V16B(), v24.V16B());
			EAnd(v7.V16B(), v7.V16B(), b.V16B());
			armAsm->Neg(v6.V4S(), v6.V4S());
			EAdd(v25.V4S(), v6.V4S(), KONES.V4S());
			armAsm->Smax(v25.V4S(), v25.V4S(), v22.V4S());
			armAsm->Smin(v25.V4S(), v25.V4S(), v23.V4S());
			armAsm->Ushl(v25.V4S(), KONES.V4S(), v25.V4S());
			armAsm->Cmgt(v24.V4S(), v6.V4S(), v23.V4S());
			armAsm->Bit(v25.V16B(), KSIGN.V16B(), v24.V16B());
			EAnd(v25.V16B(), v25.V16B(), a.V16B());
			// Clean (the masks leave a near operand's exponent as it was and a
			// far one's 0, so the original exponents serve).
			VClean(v6, v25, v4);
			armAsm->Mov(v25.V16B(), v6.V16B());
			VClean(v6, v7, v5);
			armAsm->Mov(v7.V16B(), v6.V16B());
			if (sub)
				armAsm->Eor(v7.V16B(), v7.V16B(), KSIGN.V16B());
			armAsm->Fadd(v0.V4S(), v25.V4S(), v7.V4S());
			// An exact zero.
			armAsm->Eor(v6.V16B(), v25.V16B(), v7.V16B());
			armAsm->Cmeq(v6.V4S(), v6.V4S(), KSIGN.V4S());
			EOrr(v24.V16B(), v25.V16B(), v7.V16B());
			EAnd(v24.V16B(), v24.V16B(), KABS.V16B());
			armAsm->Cmeq(v24.V4S(), v24.V4S(), 0);
			EOrr(v6.V16B(), v6.V16B(), v24.V16B());
			// Exponent 255 operands.
			armAsm->Cmeq(v4.V4S(), v4.V4S(), KFF.V4S());
			armAsm->Cmeq(v5.V4S(), v5.V4S(), KFF.V4S());
			EOrr(v4.V16B(), v4.V16B(), v5.V16B());
			VNormal(v5, v0, v24, v25);
			EOrr(v5.V16B(), v5.V16B(), v6.V16B());
			armAsm->Bic(v5.V16B(), v5.V16B(), v4.V16B()); // plain
			if (more)
				armAsm->Orn(v3.V16B(), v3.V16B(), v5.V16B());
			else
				armAsm->Mvn(v3.V16B(), v5.V16B());
		}

		void VEnMask(const a64::VRegister& d, u32 en)
		{
			ELdr(d.Q(), Ctx(kCtxVEnMask + 16 * static_cast<s64>(en)));
		}

		// While VU0 runs a micro program the interpreter's handler does it all
		// (it finishes VU0 first): `busy` gets there.
		void VuBusyCheck(a64::Label* busy)
		{
			if (s_vbusy_ok && !(Off() & 0x20000000))
				return;
			s_vbusy_ok = true;
			VFinForget(); // its side path runs VU0, which may write any VF
			ELdr(a64::w0, a64::MemOperand(RVU, VuOff(&VU0.VI[REG_VPU_STAT])));
			ETbFar(true, a64::w0, 0, busy);
		}

		// The FPU and VU0 arithmetic: the plain host operation (the FPCR is the
		// FPU's: chop, flush), checked for what the host does not do the PS2's
		// way (a result or operand of exponent 255, a denormal), which goes to
		// the model; ordinary results may differ from the PS2's in the last bit.
		// Exact: the model everywhere (bit for bit, the stepdiff oracle).
		constexpr u8 kSiteFast = 1, kSiteExact = 2;
		bool VuSpeculate() { return !(Off() & 0x4000000); }
		u8 ArithMode() { return VuSpeculate() ? kSiteFast : kSiteExact; }

		// The plain host arithmetic, the old recompiler's way: result to v0
		// (MUL's and MADD/MSUB's product to v2 too); v3 = the lanes a result (or
		// product) of exponent 255 (overflow, or an operand the host reads as an
		// infinity) or a denormal leaves to the model. Scratch v4-v6.
		void VFastCheck(const a64::VRegister& r, bool first)
		{
			VExp(v4, r);
			armAsm->Cmeq(v5.V4S(), v4.V4S(), KFF.V4S()); // exponent 255
			armAsm->Cmeq(v4.V4S(), v4.V4S(), 0);
			armAsm->Cmtst(v6.V4S(), r.V4S(), KABS.V4S());
			EAnd(v4.V16B(), v4.V16B(), v6.V16B()); // a denormal
			if (first)
				EOrr(v3.V16B(), v4.V16B(), v5.V16B());
			else
			{
				EOrr(v3.V16B(), v3.V16B(), v4.V16B());
				EOrr(v3.V16B(), v3.V16B(), v5.V16B());
			}
		}
		thread_local bool s_vfast_check = true; // VFast: the exponent-255 lanes into v3
		void VFast(int kind, const a64::VRegister& a, const a64::VRegister& b, const a64::VRegister& acc)
		{
			const bool mac = kind >= 3;
			if (kind == 2 || mac)
				armAsm->Fmul(v2.V4S(), a.V4S(), b.V4S());
			if (kind == 2)
				armAsm->Mov(v0.V16B(), v2.V16B());
			else
			{
				const a64::VRegister x = mac ? acc : a, y = mac ? v2 : b;
				if (kind == 1 || kind == 4)
					armAsm->Fsub(v0.V4S(), x.V4S(), y.V4S());
				else
					armAsm->Fadd(v0.V4S(), x.V4S(), y.V4S());
			}
			// Operands the host reads as infinities or NaNs (the PS2's exponent
			// 255) make one of the result too; chop rounding keeps an overflow
			// finite (the PS2's max) and the flush makes an underflow zero, as
			// on the PS2. So exponent 255 in the result is the one case for the
			// model. v6 = the result shifted left by one (for the flags).
			armAsm->Shl(v6.V4S(), v0.V4S(), 1);
			if (!(Off2() & 8192) && s_vfast_check)
				armAsm->Cmhs(v3.V4S(), v6.V4S(), v25.V4S()); // v25: 0xFF000000 (VuConstants, fast mode)
		}
		// The S and Z nibble of each lane of r (v6: r shifted left by one, or
		// any register to compute it in) into d. Scratch v5.
		void VNibbles(const a64::VRegister& d, const a64::VRegister& r, const a64::VRegister& shl, bool have_shl)
		{
			if (!have_shl)
				armAsm->Shl(shl.V4S(), r.V4S(), 1);
			armAsm->Cmeq(d.V4S(), shl.V4S(), 0);
			armAsm->Ushr(d.V4S(), d.V4S(), 31);
			armAsm->Ushr(v5.V4S(), r.V4S(), 31);
			armAsm->Sli(d.V4S(), v5.V4S(), 4);
		}

		// Around a call from the middle of an in-line FMAC: every vector
		// register it may hold (v0-v2: its results; v16-v31: the cache, the
		// pending flags, constants) and x5-x8, in g_ee2Ctx. x0-x4 are lost.
		void VuSpillForCall()
		{
			EAdd(a64::x0, RCYCLES, kCtxVsave);
			for (int i = 0; i < 8; i++)
				armAsm->Stp(a64::VRegister(16 + 2 * i).Q(), a64::VRegister(17 + 2 * i).Q(), a64::MemOperand(a64::x0, 32 * i));
			EAdd(a64::x1, RCYCLES, kCtxXsave);
			armAsm->Stp(a64::x5, a64::x6, a64::MemOperand(a64::x1));
			armAsm->Stp(a64::x7, a64::x8, a64::MemOperand(a64::x1, 16));
		}
		void VuRestoreAfterCall()
		{
			EAdd(a64::x0, RCYCLES, kCtxVsave);
			for (int i = 0; i < 8; i++)
				armAsm->Ldp(a64::VRegister(16 + 2 * i).Q(), a64::VRegister(17 + 2 * i).Q(), a64::MemOperand(a64::x0, 32 * i));
			EAdd(a64::x1, RCYCLES, kCtxXsave);
			armAsm->Ldp(a64::x5, a64::x6, a64::MemOperand(a64::x1));
			armAsm->Ldp(a64::x7, a64::x8, a64::MemOperand(a64::x1, 16));
			LoadVuBase();
		}

		bool EmitFmacInline(const Inst& in, u32 pc, a64::Label& exit)
		{
			CatScope cat_scope(kCatVuSetup);
			int kind = 0, src = 0;
			bool to_acc = false;
			if (!DecodeFmac(in.code, kind, src, to_acc))
				return false;
			if (src == 7 && ArithMode() == kSiteExact)
				return false; // the exact path's scratch has no room for the rotated operands
			const u32 code = in.code;
			const u32 fs = (code >> 11) & 31, ft = (code >> 16) & 31, fd = (code >> 6) & 31;
			const u32 en = (code >> 21) & 15;
			const bool write = to_acc || fd != 0; // fd 0 is never written
			const u32 dest = to_acc ? kVAcc : fd;
			const bool mac = kind >= 3;
			const Alloc before = A;
			const u32 defer = s_defer;
			a64::Label* const busy = NewLabel();
			a64::Label* const fix = NewLabel();
			a64::Label* const merge = NewLabel();
			a64::Label* const done = NewLabel();

			LoadVuBase();
			const u8* const busy_at = armGetCurrentCodePointer();
			VuBusyCheck(busy);
			// The busy side path runs the handler on unchecked registers and
			// joins after: nothing is known clean from this instruction then.
			const bool busy_live = armGetCurrentCodePointer() != busy_at;
			VConst();
			const a64::VRegister vs = VRead(fs);
			const a64::VRegister va = src == 7 ? v7 : vs;
			a64::VRegister vb = v1;
			if (src == 7)
			{
				// OPMULA/OPMSUB: (fs.y fs.z fs.x fs.w) by (ft.z ft.x ft.y +0), in
				// v7 and v1 (the fast path leaves both for its side path).
				const a64::VRegister f = VRead(ft);
				armAsm->Ext(v7.V16B(), vs.V16B(), vs.V16B(), 4);
				armAsm->Ins(v7.V4S(), 2, vs.V4S(), 0);
				armAsm->Ins(v7.V4S(), 3, vs.V4S(), 3);
				armAsm->Ext(v1.V16B(), f.V16B(), f.V16B(), 8);
				armAsm->Ins(v1.V4S(), 1, f.V4S(), 0);
				armAsm->Ins(v1.V4S(), 2, f.V4S(), 1);
				armAsm->Ins(v1.V4S(), 3, a64::wzr);
			}
			else if (src == 4)
				vb = VRead(ft);
			else if (src < 4)
				armAsm->Dup(v1.V4S(), VRead(ft).V4S(), src);
			else
			{
				EAdd(a64::x0, RVU, VuOff(&VU0.VI[src == 5 ? REG_I : REG_Q]));
				armAsm->Ld1r(v1.V4S(), a64::MemOperand(a64::x0));
			}
			const a64::VRegister vacc = mac ? VRead(kVAcc) : v0;
			const u8 mode = ArithMode();
			// Clean inputs (A.vfin: no exponent 255 in the lanes used) make a
			// clean result: no check. Otherwise the result's check, whose side
			// path finishes the instruction by the model and leaves the block,
			// so the main line goes on knowing the lanes clean.
			const bool fin_on = VFinOn() && mode == kSiteFast && !s_in_slot && !busy_live;
			const u8 l_en = static_cast<u8>(en);
			const u8 l_fs = src == 7 ? 15 : l_en;
			const u8 l_ft = src == 7 ? 15 : src == 4 ? l_en : src < 4 ? static_cast<u8>(8u >> src) : 0;
			auto fin_of = [&](u32 g) -> u8 { return g == 0 ? 15 : VFin(g); }; // VF0 is (0, 0, 0, 1)
			const bool clean = fin_on && !(Off2() & 65536) && src <= 7 && src != 5 && src != 6 && (fin_of(fs) & l_fs) == l_fs &&
				(l_ft == 0 || (fin_of(ft) & l_ft) == l_ft) && (!mac || (VFin(kVAcc) & l_en) == l_en);
			const u8 old_dest_fin = write ? (dest == 0 ? 0 : VFin(dest)) : 0;

			Mark(kCatFmac);
			if (mode == kSiteFast)
			{
				Mark(kCatFmacFast);
				s_vfast_check = !clean;
				VFast(kind, va, vb, vacc);
				s_vfast_check = true;
			}
			else
			{
				if (kind == 2)
				{
					VMul(va, vb);
					armAsm->Mov(v0.V16B(), v2.V16B());
				}
				else if (mac)
				{
					VMul(va, vb);
					VAddSub(vacc, v2, kind == 4, true);
				}
				else
					VAddSub(va, vb, kind == 1, false);
			}
			// Fast mode without the exponent-255 check (Off2 8192 on: the
			// old recompiler's way, the host's result as it is).
			const bool vcheck = !(mode == kSiteFast && (Off2() & 8192)) && !clean;
			if (vcheck && en != 15)
			{
				VEnMask(v4, en);
				EAnd(v3.V16B(), v3.V16B(), v4.V16B());
			}
			if (vcheck)
			{
				armAsm->Umaxv(a64::s4, v3.V4S());
				armAsm->Fmov(a64::w0, a64::s4);
				ECbnz(a64::w0, fix);
			}
			if (fin_on && !(Off2() & 8192))
			{
				// Past the check (or none needed): the inputs' lanes are clean.
				if (fs != 0) VFinSet(fs, l_fs);
				if (l_ft && ft != 0) VFinSet(ft, l_ft);
				if (mac) VFinSet(kVAcc, l_en);
			}
			Mark(kCatFlags);
			const bool dead = mode == kSiteFast && s_flags_dead;
			if (dead)
			{
			}
			else if (mode == kSiteFast)
			{
				if (mac)
					VNibbles(v1, v2, v4, false); // the product's sticky
				VNibbles(v2, v0, v6, true);
			}
			else
			{
			if (mac)
			{
				// The product's sticky (no O/U here): S and Z.
				armAsm->Bic(v1.V16B(), v2.V16B(), KSIGN.V16B());
				armAsm->Cmeq(v1.V4S(), v1.V4S(), 0);
				armAsm->Movi(v4.V4S(), 1);
				EAnd(v1.V16B(), v1.V16B(), v4.V16B());
				armAsm->Ushr(v4.V4S(), v2.V4S(), 27);
				armAsm->Movi(v5.V4S(), 0x10);
				EAnd(v4.V16B(), v4.V16B(), v5.V16B());
				EOrr(v1.V16B(), v1.V16B(), v4.V16B());
			}
			// The result's nibbles (no O/U here): S and Z.
			armAsm->Bic(v4.V16B(), v0.V16B(), KSIGN.V16B());
			armAsm->Cmeq(v4.V4S(), v4.V4S(), 0);
			armAsm->Movi(v5.V4S(), 1);
			EAnd(v4.V16B(), v4.V16B(), v5.V16B());
			armAsm->Ushr(v5.V4S(), v0.V4S(), 27);
			armAsm->Movi(v6.V4S(), 0x10);
			EAnd(v5.V16B(), v5.V16B(), v6.V16B());
			EOrr(v2.V16B(), v4.V16B(), v5.V16B());
			}
			EBind(merge);
			const Alloc at_merge = A;
			auto tail = [=] {

			// v0 the words, v2 the nibbles, v1 the product sticky (MADD/MSUB).
			if (write)
			{
				const a64::VRegister d = VWrite(dest, en != 15);
				if (en == 15)
					armAsm->Mov(d.V16B(), v0.V16B());
				else
				{
					VEnMask(v4, en);
					armAsm->Bit(d.V16B(), v0.V16B(), v4.V16B());
				}
			}
			if (dead)
			{
			}
			else
			{
			if (en != 15)
			{
				VEnMask(v4, en);
				EAnd(v2.V16B(), v2.V16B(), v4.V16B());
				if (mac)
					EAnd(v1.V16B(), v1.V16B(), v4.V16B());
			}
			if (!A.vflags)
			{
				if (mac)
					EOrr(VACC.V16B(), v2.V16B(), v1.V16B());
				else
					armAsm->Mov(VACC.V16B(), v2.V16B());
			}
			else
			{
				EOrr(VACC.V16B(), VACC.V16B(), v2.V16B());
				if (mac)
					EOrr(VACC.V16B(), VACC.V16B(), v1.V16B());
			}
			armAsm->Mov(VLAST.V16B(), v2.V16B());
			A.vflags = true;
			}
				if (write)
				if (write && fin_on && !(Off2() & 8192))
					VFinSet(dest, static_cast<u8>((en != 15 ? old_dest_fin & ~l_en : 0) | l_en));
			};
			tail();
			A.vcode_vu = code;
			A.vcode_cpu = code;
			EBind(done);
			const Alloc after = A;

			ColdLazy({fix}, [=, &exit] {
				// The rare lanes: the model redoes the operation. Everything in
				// a vector register (the cache, the pending flags, constants)
				// and x5-x8 survive the call in g_ee2Ctx.
				ColdEntry(fix);
				VuSpillForCall();
				EAdd(a64::x0, RCYCLES, kCtxVtmp);
				EStr(va.Q(), a64::MemOperand(a64::x0));
				EStr(vb.Q(), a64::MemOperand(a64::x0, 16));
				if (mac)
					EStr(vacc.Q(), a64::MemOperand(a64::x0, 32));
				EMovW(a64::w0, code);
				EmitCall(reinterpret_cast<const void*>(&VuFmacFix));
				VuRestoreAfterCall();
				EAdd(a64::x0, RCYCLES, kCtxVtmp);
				ELdr(v0.Q(), a64::MemOperand(a64::x0, 48));
				ELdr(v2.Q(), a64::MemOperand(a64::x0, 64));
				if (mac)
					ELdr(v1.Q(), a64::MemOperand(a64::x0, 80));
				if (fin_on && !(Off2() & 8192))
				{
					// Finish the instruction here and leave: the main line goes
					// on with clean lanes only.
					const Alloc keep = A;
					const u32 keep_min = s_rcyc_min;
					A = at_merge;
					tail();
					WriteBackOf(A);
					StorePC(pc + 4);
					AddCycles(defer + in.end_none); // as the busy path's redirect: the deferred charges, then the path's end
					EB(&exit);
					A = keep;
					s_rcyc_min = keep_min;
				}
				else
					EB(merge);
			}, true);
			ColdLazy({busy}, [=, &exit] {
				ColdEntry(busy);
				SlowEnter(defer);
				WriteBackOf(before);
				EmitHandlerCallRaw(in, pc, exit);
				ReloadOf(after);
				SlowLeave(defer);
				EB(done);
			}, true);
			return true;
		}

		// The page-table side of an LQC2/SQC2 (w2 = the address).
		void EmitVmapQ(bool store, const a64::VRegister& v, a64::Label* slow)
		{
			armAsm->Lsr(a64::w4, a64::w2, 12);
			ELdr(a64::x3, Ctx(kCtxVmapP));
			ELdr(a64::x3, a64::MemOperand(a64::x3));
			ELdr(a64::x3, a64::MemOperand(a64::x3, a64::x4, a64::LSL, 3));
			EAdd(a64::x3, a64::x3, a64::Operand(a64::w2, a64::UXTW));
			ETbnz(a64::x3, 63, slow);
			if (store)
				EStr(v.Q(), a64::MemOperand(a64::x3));
			else
				ELdr(v.Q(), a64::MemOperand(a64::x3));
		}

		bool UseFastmem();

		// LQC2/SQC2 between memory and a cached VF (Xqc2's cases); the handler
		// for anything else (VU0 busy, MMIO, TLB misses).
		bool EmitXqc2Inline(const Inst& in, u32 pc, a64::Label& exit)
		{
			CatScope cat_scope(kCatVuMove);
			const u32 code = in.code, op = code >> 26;
			const u32 rs = (code >> 21) & 31, ft = (code >> 16) & 31;
			if (op != 0x36 && op != 0x3E)
				return false;
			const bool store = op == 0x3E;
			if ((!store && ft == 0) || (Off() & 2) || (!CHECK_EEREC && CHECK_CACHE))
				return false;
			const s32 imm = static_cast<s16>(code & 0xFFFF);
			const a64::Register base = Read(rs, a64::x2);
			// Unaligned as given: vtlb_memRead128/Write128 do not mask it either.
			if (imm != 0)
				EAdd(a64::w2, base.W(), static_cast<s64>(imm));
			else
				armAsm->Mov(a64::w2, base.W());
			LoadVuBase();
			// SQC2's source before the side paths' state (it is only read);
			// LQC2's destination after (its old value stays until the load).
			a64::VRegister v = store ? VRead(ft) : a64::VRegister(0);
			const Alloc before = A;
			const u32 defer = s_defer;
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			// VU0 busy: catch it up to the EE (what the handler's vu0Sync does)
			// and go on in line, the state as it was.
			a64::Label* const busy = NewLabel();
			a64::Label* const go = NewLabel();
			const u8* const check_at = armGetCurrentCodePointer();
			VuBusyCheck(busy);
			if (armGetCurrentCodePointer() != check_at)
			{
				ColdLazy({busy}, [=] {
					ColdEntry(busy);
					SlowEnter(defer);
					WriteBackOf(before);
					CallC(reinterpret_cast<const void*>(&VuCatchUp));
					ReloadOf(before);
					SlowLeave(defer);
					EB(go);
				}, true); // VU0 caught up: it is not running after
			}
			EBind(go);
			if (!store)
				v = VWrite(ft, false);
			const bool fast = UseFastmem();
			a64::Label* const vm = fast ? NewLabel() : slow;
			if (fast)
			{
				const ptrdiff_t site = armGetCurrentCodePointer() - s_block_start;
				if (store)
					EStr(v.Q(), a64::MemOperand(RFASTMEM, a64::w2, a64::UXTW));
				else
					ELdr(v.Q(), a64::MemOperand(RFASTMEM, a64::w2, a64::UXTW));
				s_new_faults.push_back({site, vm});
			}
			else
				EmitVmapQ(store, v, slow);
			A.vcode_cpu = code;
			const Alloc after = A;
			if (Off() & 1024)
				EB(done);
			// SQC2 to the hardware (the handler) may start VU0: that path ends
			// the block after the store, so the main line keeps what it knows
			// (VU0 idle, the clean lanes). Off2 2097152: it joins back.
			const bool store_exit = store && !s_in_slot && !(Off2() & 2097152);
			ColdLazy(fast ? std::vector<a64::Label*>{vm, slow} : std::vector<a64::Label*>{slow}, [=, &exit] {
				if (fast)
				{
					ColdEntry(vm);
					EmitVmapQ(store, v, slow);
					EB(done);
				}
				ColdEntry(slow);
				if (store_exit)
				{
					const u32 keep_min = s_rcyc_min;
					SlowEnter(defer);
					WriteBackOf(before);
					EmitHandlerCallRaw(in, pc, exit);
					AddCycles(in.end_none);
					EB(&exit);
					s_rcyc_min = keep_min;
					return;
				}
				EmitSlowPath(in, pc, before, after, exit, false, defer);
				EB(done);
			}, !store || store_exit); // a load cannot start VU0 (a store may: VIF0, FBRST)
			EBind(done);
			if (!store && VFinOn() && !(Off2() & 524288) && !s_in_slot && ArithMode() == kSiteFast)
			{
				// The loaded word's lanes checked once (Off2 524288: not): none of
				// exponent 255, the main line goes on with them known clean; else
				// the block ends here and the next starts with them unknown.
				VConst();
				const a64::VRegister lv = VRead(ft);
				a64::Label* const lfire = NewLabel();
				armAsm->Shl(v6.V4S(), lv.V4S(), 1);
				armAsm->Cmhs(v3.V4S(), v6.V4S(), v25.V4S());
				armAsm->Umaxv(a64::s4, v3.V4S());
				armAsm->Fmov(a64::w0, a64::s4);
				ECbnz(a64::w0, lfire);
				const Alloc at = A;
				ColdLazy({lfire}, [=, &exit] {
					ColdEntry(lfire);
					const u32 keep_min = s_rcyc_min;
					WriteBackOf(at);
					StorePC(pc + 4);
					AddCycles(defer + in.end_none);
					EB(&exit);
					s_rcyc_min = keep_min;
				}, true);
				VFinSet(ft, 15);
			}
			return true;
		}

		// VU0 macro moves and integer-like ops (VUops.cpp's semantics, no flags):
		// MOVE MR32 ABS, FTOI0/4/12/15 ITOF0/4/12/15, MAX MINI (and their
		// broadcasts and I forms, on the float words as integers).
		bool EmitVuSimple(const Inst& in, u32 pc, a64::Label& exit)
		{
			CatScope cat_scope(kCatVuMove);
			const u32 code = in.code;
			if ((code >> 26) != 0x12 || !((code >> 25) & 1) || (Off() & 0x40000000))
				return false;
			const u32 fs = (code >> 11) & 31, ft = (code >> 16) & 31, fd = (code >> 6) & 31;
			const u32 en = (code >> 21) & 15;
			const u32 funct = code & 63;
			enum { kMove, kMr32, kAbs, kFtoi, kItof, kMax, kMin, kNop, kRsqrt } op;
			static constexpr int kShifts[4] = {0, 4, 12, 15};
			int shift = 0, src = 4; // src: 0-3 a lane of ft, 4 ft, 5 I
			u32 dest;
			if (funct >= 0x3C)
			{
				const u32 idx = (code & 3) | ((code >> 4) & 0x7C);
				dest = ft;
				if (idx == 0x30) op = kMove;
				else if (idx == 0x31) op = kMr32;
				else if (idx == 0x1D) op = kAbs;
				else if (idx >= 0x14 && idx <= 0x17) op = kFtoi, shift = kShifts[idx - 0x14];
				else if (idx >= 0x10 && idx <= 0x13) op = kItof, shift = kShifts[idx - 0x10];
				else if (idx == 0x2F || idx == 0x3B) op = kNop; // VNOP VWAITQ: nothing beyond the VU0 wait
				else if (idx == 0x3A && ArithMode() != kSiteExact) op = kRsqrt;
				else return false;
			}
			else
			{
				dest = fd;
				if (funct >= 0x10 && funct <= 0x13) op = kMax, src = static_cast<int>(funct - 0x10);
				else if (funct >= 0x14 && funct <= 0x17) op = kMin, src = static_cast<int>(funct - 0x14);
				else if (funct == 0x1D) op = kMax, src = 5;
				else if (funct == 0x1F) op = kMin, src = 5;
				else if (funct == 0x2B) op = kMax;
				else if (funct == 0x2F) op = kMin;
				else return false;
			}
			if (op == kRsqrt && A.vflags)
			{
				// Pending FMAC flags first: RSQRT writes STATUS's I and D.
				LoadVuBase();
				VuMaterialize();
				A.vflags = false;
			}
			const Alloc before = A;
			const u32 defer = s_defer;
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			LoadVuBase();
			const u8* const sbusy_at = armGetCurrentCodePointer();
			VuBusyCheck(slow);
			// Clean lanes carried through (Off2 1048576: not): a move, a
			// rotation, ABS, MAX/MIN of clean ones stay clean; ITOF's are
			// integers' floats. Not when the side path (busy) joins after.
			const bool s_prop = VFinOn() && !(Off2() & 1048576) && armGetCurrentCodePointer() == sbusy_at && dest != 0;
			u8 s_res = 0;
			if (s_prop && op != kNop && op != kRsqrt)
			{
				auto fin_of = [&](u32 g) -> u8 { return g == 0 ? 15 : VFin(g); };
				const u8 f = fin_of(fs);
				if (op == kMove || op == kAbs) s_res = f;
				else if (op == kMr32) s_res = static_cast<u8>(((f << 1) & 0xE) | ((f >> 3) & 1));
				else if (op == kItof) s_res = 15;
				else if (op == kMax || op == kMin)
				{
					const u8 g = fin_of(ft);
					const u8 b = src == 4 ? g : src < 4 ? (((g >> (3 - src)) & 1) ? 15 : 0) : 0;
					s_res = f & b;
				}
			}
			const u8 s_old = dest != 0 ? VFin(dest) : 0;
			if (op == kRsqrt)
			{
				// Q = Fs.fsf / sqrt(Ft.ftf), the host's fsqrt and fdiv (the old
				// recompiler's), for a positive ordinary Ft, an ordinary Fs
				// and an ordinary result: no I, no D (both cleared, nothing
				// sticky). The rest is the handler's (the model).
				const u32 fsf = (code >> 21) & 3, ftf = (code >> 23) & 3;
				armAsm->Mov(a64::w0, VRead(fs).V4S(), fsf);
				armAsm->Mov(a64::w2, VRead(ft).V4S(), ftf);
				ETbFar(true, a64::w2, 31, slow);
				for (const a64::Register& w : {a64::w2, a64::w0})
				{
					armAsm->Ubfx(a64::w4, w, 23, 8);
					ECbz(a64::w4, slow);
					ECmp(a64::w4, 255);
					EB(a64::eq, slow);
				}
				armAsm->Fmov(a64::s0, a64::w2);
				armAsm->Fmov(a64::s1, a64::w0);
				armAsm->Fsqrt(a64::s0, a64::s0);
				armAsm->Fdiv(a64::s4, a64::s1, a64::s0);
				armAsm->Fmov(a64::w3, a64::s4);
				armAsm->Ubfx(a64::w4, a64::w3, 23, 8);
				ECbz(a64::w4, slow);
				ECmp(a64::w4, 255);
				EB(a64::eq, slow);
				EStr(a64::w3, a64::MemOperand(RVU, VuOff(&VU0.q)));
				EStr(a64::w3, a64::MemOperand(RVU, VuOff(&VU0.VI[REG_Q]))); // SYNCFDIV
				ELdr(a64::w0, a64::MemOperand(RVU, VuOff(&VU0.statusflag)));
				EAnd(a64::w0, a64::w0, ~0x30u);
				EStr(a64::w0, a64::MemOperand(RVU, VuOff(&VU0.statusflag)));
				ELdr(a64::w0, a64::MemOperand(RVU, VuOff(&VU0.VI[REG_STATUS_FLAG])));
				EAnd(a64::w0, a64::w0, ~0x30u);
				EStr(a64::w0, a64::MemOperand(RVU, VuOff(&VU0.VI[REG_STATUS_FLAG])));
			}
			else if (op != kNop && dest != 0 && en != 0)
			{
				VConst();
				const a64::VRegister a = VRead(fs);
				switch (op)
				{
					case kMove: armAsm->Mov(v0.V16B(), a.V16B()); break;
					case kMr32: armAsm->Ext(v0.V16B(), a.V16B(), a.V16B(), 4); break;
					case kAbs: EAnd(v0.V16B(), a.V16B(), KABS.V16B()); break;
					case kFtoi:
						if (shift)
						{
							const u32 m = 0x3F800000u + (static_cast<u32>(shift) << 23); // 2^shift
							armAsm->Movi(v1.V4S(), static_cast<u64>(m >> 24), a64::LSL, 24);
							if ((m >> 16) & 0xFF)
								EOrr(v1.V4S(), static_cast<u64>((m >> 16) & 0xFF), 16);
							armAsm->Fmul(v1.V4S(), a.V4S(), v1.V4S());
						}
						else
							armAsm->Mov(v1.V16B(), a.V16B());
						armAsm->Fcvtzs(v0.V4S(), v1.V4S());
						// A NaN's word saturates by its sign as every exponent-255 one does.
						armAsm->Fcmeq(v2.V4S(), v1.V4S(), v1.V4S());
						armAsm->Sshr(v3.V4S(), v1.V4S(), 31);
						armAsm->Eor(v3.V16B(), v3.V16B(), KABS.V16B());
						armAsm->Bif(v0.V16B(), v3.V16B(), v2.V16B());
						break;
					case kItof:
						armAsm->Scvtf(v0.V4S(), a.V4S());
						if (shift)
						{
							const u32 m = 0x3F800000u - (static_cast<u32>(shift) << 23);
							armAsm->Movi(v1.V4S(), static_cast<u64>(m >> 24), a64::LSL, 24);
							if ((m >> 16) & 0xFF)
								EOrr(v1.V4S(), static_cast<u64>((m >> 16) & 0xFF), 16);
							armAsm->Fmul(v0.V4S(), v0.V4S(), v1.V4S());
						}
						break;
					case kMax:
					case kMin:
					{
						a64::VRegister b = v1;
						if (src == 4)
							b = VRead(ft);
						else if (src < 4)
							armAsm->Dup(v1.V4S(), VRead(ft).V4S(), src);
						else
						{
							EAdd(a64::x0, RVU, VuOff(&VU0.VI[REG_I]));
							armAsm->Ld1r(v1.V4S(), a64::MemOperand(a64::x0));
						}
						// Both negative: the other way round (sign-magnitude order).
						EAnd(v2.V16B(), a.V16B(), b.V16B());
						armAsm->Cmlt(v2.V4S(), v2.V4S(), 0);
						armAsm->Smax(v3.V4S(), a.V4S(), b.V4S());
						armAsm->Smin(v4.V4S(), a.V4S(), b.V4S());
						if (op == kMax)
							armAsm->Bsl(v2.V16B(), v4.V16B(), v3.V16B());
						else
							armAsm->Bsl(v2.V16B(), v3.V16B(), v4.V16B());
						armAsm->Mov(v0.V16B(), v2.V16B());
						break;
					}
				}
				const a64::VRegister d = VWrite(dest, en != 15);
				if (en == 15)
					armAsm->Mov(d.V16B(), v0.V16B());
				else
				{
					VEnMask(v4, en);
					armAsm->Bit(d.V16B(), v0.V16B(), v4.V16B());
				}
				if (s_prop)
				{
					VFinSet(dest, static_cast<u8>((s_old & ~en) | (s_res & en)));
				}
			}
			A.vcode_vu = code;
			A.vcode_cpu = code;
			const Alloc after = A;
			ColdLazy({slow}, [=, &exit] {
				ColdEntry(slow);
				EmitSlowPath(in, pc, before, after, exit, false, defer);
				EB(done);
			}, true);
			EBind(done);
			return true;
		}

		// QMFC2/QMTC2 between a GPR's 128 bits in cpuRegs and a cached VF.
		bool EmitQmc2Inline(const Inst& in, u32 pc, a64::Label& exit)
		{
			CatScope cat_scope(kCatVuMove);
			const u32 code = in.code;
			if ((code >> 26) != 0x12 || ((code >> 25) & 1))
				return false;
			const u32 rs = (code >> 21) & 31, rt = (code >> 16) & 31, fs = (code >> 11) & 31;
			const bool to_vf = rs == 5;
			if (!(rs == 1 && rt != 0) && !(to_vf && fs != 0))
				return false;
			if (to_vf)
				CleanGuest(rt); // all 128 bits from cpuRegs
			const Alloc before = A;
			const u32 defer = s_defer;
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			LoadVuBase();
			VuBusyCheck(slow);
			if (to_vf)
			{
				const a64::VRegister d = VWrite(fs, false);
				ELdr(d.Q(), Gpr(rt));
			}
			else
			{
				const a64::VRegister v = VRead(fs);
				EStr(v.Q(), Gpr(rt));
				armAsm->Fmov(Write(rt), v.D());
			}
			A.vcode_cpu = code;
			const Alloc after = A;
			ColdLazy({slow}, [=, &exit] {
				ColdEntry(slow);
				EmitSlowPath(in, pc, before, after, exit, false, defer);
				EB(done);
			}, true); // QMFC2/QMTC2's handler finishes VU0 at most, never starts it
			EBind(done);
			return true;
		}

		// COP1 in line: the moves, ABS NEG, compares, conversions, and ADD SUB
		// MUL through the FMAC lanes' common path on lane 0 (the FPU's
		// arithmetic is the same model's; FpuAddSub/FpuMul for the rest).
		// Mirrors FPU.cpp: every result through SetWord (the word, zero-
		// extended into the slot), O and U cleared where the handler clears or
		// raiseOrClearOU finds neither.
		bool Cop1Inline() { return !(Off() & 0x8000000) && !g_eeFprSlotsRelocated; }
		s64 FprOff(u32 r) { return reinterpret_cast<u8*>(&fpuRegs.fpr[r]) - reinterpret_cast<u8*>(&fpuRegs); }
		s64 Fcr31Off() { return reinterpret_cast<u8*>(&fpuRegs.fprc[31]) - reinterpret_cast<u8*>(&fpuRegs); }

		// FpuKey: exponent 0 is a zero; else sign-magnitude as a signed integer.
		void EmitFpuKey(const a64::Register& w, const a64::Register& t)
		{
			EAnd(t, w, 0x7FFFFFFF);
			armAsm->Tst(w, 0x80000000);
			armAsm->Cneg(t, t, a64::ne);
			armAsm->Tst(w, 0x7F800000);
			armAsm->Csel(w, t, a64::wzr, a64::ne);
		}

		void EmitClearOU()
		{
			ELdr(a64::w2, a64::MemOperand(RFPU, Fcr31Off()));
			EAnd(a64::w2, a64::w2, ~0x0000C000u);
			EStr(a64::w2, a64::MemOperand(RFPU, Fcr31Off()));
		}

		// w3 = a plain host result: to `bad` for exponent 255 or a denormal.
		void EmitScalarCheck(a64::Label* bad)
		{
			a64::Label ok;
			armAsm->Ubfx(a64::w2, a64::w3, 23, 8);
			ECmp(a64::w2, 255);
			EB(a64::eq, bad);
			ECbnz(a64::w2, &ok);
			armAsm->Tst(a64::w3, 0x7FFFFFFF);
			EB(a64::ne, bad);
			EBind(&ok);
		}
		bool EmitCop1Inline(u32 code, u32 pc, void (*handler)())
		{
			CatScope cat_scope(kCatCop1);
			if (!Cop1Inline() || (code >> 26) != 0x11)
				return false;
			const u32 rs = (code >> 21) & 31, fn = code & 63;
			const u32 ft = (code >> 16) & 31, fs = (code >> 11) & 31, fd = (code >> 6) & 31;
			const a64::Register w0 = a64::w0, w2 = a64::w2, w3 = a64::w3, w4 = a64::w4, x0 = a64::x0, x1 = RFPU;
			auto base = [] {}; // RFPU holds &fpuRegs
			if (rs == 0x14 && fn == 0x20) // CVT.S.W
			{
				base();
				ELdr(a64::s0, a64::MemOperand(x1, FprOff(fs)));
				armAsm->Scvtf(a64::s0, a64::s0);
				armAsm->Fmov(w0, a64::s0);
				EStr(x0, a64::MemOperand(x1, FprOff(fd)));
				return true;
			}
			if (rs != 0x10)
				return false;
			switch (fn)
			{
				case 0x06: // MOV.S
					base();
					ELdr(w0, a64::MemOperand(x1, FprOff(fs)));
					EStr(x0, a64::MemOperand(x1, FprOff(fd)));
					return true;
				case 0x05: // ABS.S
				case 0x07: // NEG.S
					base();
					ELdr(w0, a64::MemOperand(x1, FprOff(fs)));
					if (fn == 0x05)
						EAnd(w0, w0, 0x7FFFFFFF);
					else
						armAsm->Eor(w0, w0, 0x80000000);
					EStr(x0, a64::MemOperand(x1, FprOff(fd)));
					EmitClearOU();
					return true;
				case 0x24: // CVT.W.S
					base();
					ELdr(w0, a64::MemOperand(x1, FprOff(fs)));
					armAsm->Fmov(a64::s0, w0);
					armAsm->Fcvtzs(w3, a64::s0);
					armAsm->Asr(w2, w0, 31);
					armAsm->Eor(w2, w2, 0x7FFFFFFF); // the saturation by sign
					EAnd(w4, w0, 0x7F800000);
					armAsm->Mov(w0, 0x4E800000);
					ECmp(w4, w0);
					armAsm->Csel(w0, w3, w2, a64::ls);
					EStr(x0, a64::MemOperand(x1, FprOff(fd)));
					return true;
				case 0x30: // C.F
					base();
					ELdr(w2, a64::MemOperand(x1, Fcr31Off()));
					EAnd(w2, w2, ~0x00800000u);
					EStr(w2, a64::MemOperand(x1, Fcr31Off()));
					return true;
				case 0x32: // C.EQ.S
				case 0x34: // C.LT.S
				case 0x36: // C.LE.S
					base();
					ELdr(w0, a64::MemOperand(x1, FprOff(fs)));
					ELdr(w2, a64::MemOperand(x1, FprOff(ft)));
					EmitFpuKey(w0, w3);
					EmitFpuKey(w2, w3);
					ECmp(w0, w2);
					armAsm->Cset(w3, fn == 0x32 ? a64::eq : fn == 0x34 ? a64::lt : a64::le);
					ELdr(w4, a64::MemOperand(x1, Fcr31Off()));
					armAsm->Bfi(w4, w3, 23, 1);
					EStr(w4, a64::MemOperand(x1, Fcr31Off()));
					return true;
				case 0x00: // ADD.S
				case 0x01: // SUB.S
				case 0x02: // MUL.S
				{
					const FpuFastFn slow_fn = LookupFpuFast(code);
					if (!slow_fn)
						return false;
					const u8 mode = ArithMode();
					a64::Label* const slow = NewLabel();
					a64::Label* const done = NewLabel();
					base();
					ELdr(a64::s1, a64::MemOperand(x1, FprOff(fs))); // lanes 1-3: zero
					ELdr(a64::s0, a64::MemOperand(x1, FprOff(ft)));
					if (mode != kSiteExact)
					{
						// The plain host operation (the FPCR is the FPU's: chop, flush).
						if (fn == 0x00)
							armAsm->Fadd(a64::s4, a64::s1, a64::s0);
						else if (fn == 0x01)
							armAsm->Fsub(a64::s4, a64::s1, a64::s0);
						else
							armAsm->Fmul(a64::s4, a64::s1, a64::s0);
						armAsm->Fmov(w3, a64::s4);
					}
					if (mode == kSiteFast)
					{
						if (!(Off2() & 16384))
							EmitScalarCheck(slow);
						EStr(a64::x3, a64::MemOperand(x1, FprOff(fd)));
						EmitClearOU();
					}
					else
					{
						VConst();
						if (fn == 0x02)
						{
							VMul(v1, v0);
							armAsm->Mov(v0.V16B(), v2.V16B());
						}
						else
							VAddSub(v1, v0, fn == 0x01, false);
						armAsm->Fmov(w2, a64::s3);
						ECbnz(w2, slow);
						armAsm->Fmov(w0, a64::s0);
						EStr(x0, a64::MemOperand(x1, FprOff(fd)));
						EmitClearOU();
					}
					EBind(done);
					ColdLazy({slow}, [=] {
						ColdEntry(slow);
						VuSpillForCall();
						StoreCode(code);
						EmitCall(reinterpret_cast<const void*>(slow_fn));
						VuRestoreAfterCall();
						EB(done);
					}, true); // the FPU model: VU0 untouched
					return true;
				}
				case 0x03: // DIV.S
				case 0x04: // SQRT.S
				case 0x16: // RSQRT.S
				{
					// The model is the handler (FPU.cpp); fast: the host's
					// fdiv/fsqrt, where the operands are ordinary.
					if (ArithMode() == kSiteExact || !handler)
						return false;
					a64::Label* const bad = NewLabel();
					a64::Label* const done = NewLabel();
					a64::Label* const by_zero = NewLabel();
					base();
					ELdr(a64::s0, a64::MemOperand(x1, FprOff(ft)));
					armAsm->Fmov(w2, a64::s0);
					armAsm->Ubfx(w4, w2, 23, 8);
					ECmp(w4, 255);
					EB(a64::eq, bad); // the model's operands
					if (fn == 0x03)
					{
						ECbz(w4, by_zero); // a zero or denormal divisor
						ELdr(a64::s1, a64::MemOperand(x1, FprOff(fs)));
						armAsm->Fdiv(a64::s4, a64::s1, a64::s0); // a denormal dividend flushes to 0, as on the EE
					}
					else if (fn == 0x16)
					{
						// Fs / sqrt(Ft) (RSQRT_S: eeDivide over eeSqrtBits), for
						// a positive ordinary Ft and an ordinary nonzero Fs; the
						// rest (flags I/D, saturation) is the model's.
						ECbz(w4, bad);
						ETbnz(w2, 31, bad);
						ELdr(a64::s1, a64::MemOperand(x1, FprOff(fs)));
						armAsm->Fmov(w0, a64::s1);
						armAsm->Ubfx(w0, w0, 23, 8);
						ECbz(w0, bad);
						ECmp(w0, 255);
						EB(a64::eq, bad);
						armAsm->Fsqrt(a64::s0, a64::s0);
						armAsm->Fdiv(a64::s4, a64::s1, a64::s0);
					}
					else
					{
						// |Ft| (a zero or denormal flushes to +0, as eeSqrtBits);
						// a set sign bit raises I.
						EAnd(w0, w2, 0x7FFFFFFF);
						armAsm->Fmov(a64::s0, w0);
						armAsm->Fsqrt(a64::s4, a64::s0);
						armAsm->Lsr(w0, w2, 31); // the sign (EmitScalarCheck takes w2)
					}
					armAsm->Fmov(w3, a64::s4);
					EmitScalarCheck(bad);
					EStr(a64::x3, a64::MemOperand(x1, FprOff(fd)));
					ELdr(w4, a64::MemOperand(x1, Fcr31Off()));
					EAnd(w4, w4, ~0x00030000u); // I and D cleared
					if (fn == 0x04)
					{
						EOrr(w4, w4, a64::Operand(w0, a64::LSL, 17)); // I
						EOrr(w4, w4, a64::Operand(w0, a64::LSL, 6));  // SI
					}
					EStr(w4, a64::MemOperand(x1, Fcr31Off()));
					if (fn == 0x03)
					{
						ColdLazy({by_zero}, [=] {
							// checkDivideByZero: the EE maximum signed with the
							// xor of the operands; I for 0/0, else D.
							ColdEntry(by_zero);
							ELdr(w0, a64::MemOperand(x1, FprOff(fs)));
							armAsm->Eor(w3, w0, w2);
							EAnd(w3, w3, 0x80000000u);
							EOrr(w3, w3, 0x7FFFFFFFu);
							EStr(a64::x3, a64::MemOperand(x1, FprOff(fd)));
							ELdr(w4, a64::MemOperand(x1, Fcr31Off()));
							EAnd(w4, w4, ~0x00030000u);
							armAsm->Mov(w2, 0x00010020u); // D | SD
							armAsm->Mov(w3, 0x00020040u); // I | SI
							armAsm->Tst(w0, 0x7F800000);
							armAsm->Csel(w2, w3, w2, a64::eq);
							EOrr(w4, w4, w2);
							EStr(w4, a64::MemOperand(x1, Fcr31Off()));
							EB(done);
						}, true); // VU0 untouched
					}
					EBind(done);
					const Alloc s = A;
					ColdLazy({bad}, [=] {
						ColdEntry(bad);
						WriteBackOf(s);
						StoreCode(code);
						EmitCall(reinterpret_cast<const void*>(handler));
						ReloadOf(s);
						EB(done);
					}, true); // the FPU handler: VU0 untouched
					return true;
				}
				case 0x28: // MAX.S
				case 0x29: // MIN.S
					// fp_max/fp_min: the words as signed integers, the other way
					// round when both are negative; O and U cleared.
					base();
					ELdr(w0, a64::MemOperand(x1, FprOff(fs)));
					ELdr(w2, a64::MemOperand(x1, FprOff(ft)));
					EAnd(w4, w0, w2);
					ECmp(w0, w2);
					armAsm->Csel(w3, w0, w2, a64::gt); // the signed max
					armAsm->Csel(w2, w0, w2, a64::lt); // the signed min
					armAsm->Tst(w4, 0x80000000);
					if (fn == 0x28)
						armAsm->Csel(w3, w2, w3, a64::ne);
					else
						armAsm->Csel(w3, w3, w2, a64::ne);
					EStr(a64::x3, a64::MemOperand(x1, FprOff(fd)));
					EmitClearOU();
					return true;
				case 0x18: // ADDA.S
				case 0x19: // SUBA.S
				case 0x1A: // MULA.S
				case 0x1C: // MADD.S
				case 0x1D: // MSUB.S
				case 0x1E: // MADDA.S
				case 0x1F: // MSUBA.S
				{
					// Fast: the host's operations (a multiply-accumulate rounds
					// twice, as the PS2's does); the handler where the result's
					// exponent is 255 (an operand the host reads as an infinity).
					if (ArithMode() == kSiteExact || !handler)
						return false;
					const s64 acc = reinterpret_cast<u8*>(&fpuRegs.ACC) - reinterpret_cast<u8*>(&fpuRegs);
					a64::Label* const bad = NewLabel();
					a64::Label* const done = NewLabel();
					base();
					ELdr(a64::s1, a64::MemOperand(x1, FprOff(fs)));
					ELdr(a64::s0, a64::MemOperand(x1, FprOff(ft)));
					if (fn == 0x18)
						armAsm->Fadd(a64::s4, a64::s1, a64::s0);
					else if (fn == 0x19)
						armAsm->Fsub(a64::s4, a64::s1, a64::s0);
					else if (fn == 0x1A)
						armAsm->Fmul(a64::s4, a64::s1, a64::s0);
					else
					{
						armAsm->Fmul(a64::s2, a64::s1, a64::s0);
						ELdr(a64::s5, a64::MemOperand(x1, acc));
						if (fn == 0x1C || fn == 0x1E)
							armAsm->Fadd(a64::s4, a64::s5, a64::s2);
						else
							armAsm->Fsub(a64::s4, a64::s5, a64::s2);
					}
					armAsm->Fmov(w3, a64::s4);
					EmitScalarCheck(bad);
					EStr(a64::x3, a64::MemOperand(x1, (fn == 0x1C || fn == 0x1D) ? FprOff(fd) : acc));
					EmitClearOU();
					EBind(done);
					const Alloc s = A;
					ColdLazy({bad}, [=] {
						ColdEntry(bad);
						WriteBackOf(s);
						StoreCode(code);
						EmitCall(reinterpret_cast<const void*>(handler));
						ReloadOf(s);
						EB(done);
					}, true); // the FPU handler: VU0 untouched
					return true;
				}
				default:
					return false;
			}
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
		bool FprDirect() { return false; } // Off: direct FPR operands gave wrong addresses (unaligned LWC1 storm); kept for later
		ptrdiff_t EmitAccess(const Access& a, const a64::MemOperand& mem)
		{
			ptrdiff_t site;
			auto here = [] { return armGetCurrentCodePointer() - s_block_start; };
			if (a.fpr)
			{
				// The FPR straight off fpuRegs (or x1 = its address, the old way).
				const a64::MemOperand f = FprDirect() ?
					a64::MemOperand(RFPU, static_cast<s64>(reinterpret_cast<u8*>(&fpuRegs.fpr[a.rt]) - reinterpret_cast<u8*>(&fpuRegs))) :
					a64::MemOperand(a64::x1);
				if (a.store)
				{
					ELdr(a64::w0, f);
					site = here();
					EStr(a64::w0, mem);
				}
				else
				{
					site = here();
					ELdr(a64::w0, mem);
					EStr(a64::x0, f); // SetWord: the word, zero-extended
				}
				return site;
			}
			if (a.store)
			{
				if (a.size == 16)
					ELdr(a64::q0, Gpr(a.rt));
				site = here();
				switch (a.size)
				{
					case 1: armAsm->Strb(a.val.W(), mem); break;
					case 2: armAsm->Strh(a.val.W(), mem); break;
					case 4: EStr(a.val.W(), mem); break;
					case 8: EStr(a.val, mem); break;
					case 16: EStr(a64::q0, mem); break;
				}
				return site;
			}
			site = here();
			switch (a.size)
			{
				case 1: if (a.sign) armAsm->Ldrsb(a.d, mem); else armAsm->Ldrb(a.d.W(), mem); break;
				case 2: if (a.sign) armAsm->Ldrsh(a.d, mem); else armAsm->Ldrh(a.d.W(), mem); break;
				case 4: if (a.sign) armAsm->Ldrsw(a.d, mem); else ELdr(a.d.W(), mem); break;
				case 8: ELdr(a.d, mem); break;
				case 16:
					ELdr(a64::q0, mem);
					EStr(a64::q0, Gpr(a.rt));
					break;
			}
			return site;
		}
		// Through the vtlb's page table (a handler page goes to `slow`).
		void EmitVmapAccess(const Access& a, a64::Label* slow)
		{
			armAsm->Lsr(a64::w4, a64::w2, 12);
			ELdr(a64::x3, Ctx(kCtxVmapP));
			ELdr(a64::x3, a64::MemOperand(a64::x3));
			ELdr(a64::x3, a64::MemOperand(a64::x3, a64::x4, a64::LSL, 3));
			EAdd(a64::x3, a64::x3, a64::Operand(a64::w2, a64::UXTW));
			ETbnz(a64::x3, 63, slow);
			EmitAccess(a, a64::MemOperand(a64::x3));
		}
		bool UseFastmem() { return CHECK_FASTMEM && vtlb_private::vtlbdata.fastmem_base != 0 && !(Off() & 0x400000); }

		// Loads and stores of GPRs: straight to host memory when the vtlb maps
		// the page to memory and the address is aligned, else the handler
		// (MMIO, TLB misses, address errors, all through the interpreter's code).
		bool EmitMemory(const Inst& in, u32 pc, a64::Label& exit, bool taken_slot = false)
		{
			CatScope cat_scope(kCatMem);
			const u32 code = in.code;
			const u32 op = code >> 26, rs = (code >> 21) & 31, rt = (code >> 16) & 31;
			u32 size = 0;
			bool store = false, sign = false, fpr = false;
			int merge = 0; // LDL 1, LDR 2: the aligned doubleword merged into rt
			if (Off() & 2)
				return false;
			switch (op)
			{
				case 0x1A: size = 8; merge = 1; break; // LDL
				case 0x1B: size = 8; merge = 2; break; // LDR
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

			const a64::Register addr = a64::w2;
			const s32 imm = static_cast<s16>(code & 0xFFFF);
			// x3-relative (see s_hrun_rs): a plain GPR access whose offset
			// encodes as a scaled unsigned immediate.
			const bool rel = UseFastmem() && !fpr && !merge && size <= 8 && rs != 0 && !(Off() & (0x8000 | 1024 | 0x80000)) &&
				imm >= 0 && (imm % static_cast<s32>(size)) == 0 && imm / static_cast<s32>(size) < 4096;
			const u32 seq = s_inst_seq;
			const bool in_run = rel && s_hrun_rs == static_cast<int>(rs) && armGetCurrentCodePointer() == s_hrun_end && seq == s_hrun_seq + 1;
			s_hrun_rs = -1;
			const a64::Register base = in_run ? a64::x2 : ReadW(rs, a64::x2);
			a64::Register val = a64::x0;
			if (store && size <= 8 && !fpr)
				val = size <= 4 ? ReadW(rt, a64::x0) : Read(rt, a64::x0);
			if (store && size == 16 && A.host_of[rt] >= 0 && A.dirty[A.host_of[rt]])
			{
				StoreBack(A.host_of[rt]); // SQ stores all 128 bits from cpuRegs
				A.dirty[A.host_of[rt]] = false;
			}
			if (merge)
				Read(rt, a64::x0); // the old value stays in its host register
			if (rel)
			{
				if (!in_run)
					EAdd(a64::x3, RFASTMEM, a64::Operand(base.W(), a64::UXTW));
			}
			else if (imm != 0)
				EAdd(addr, base.W(), static_cast<s64>(imm));
			else
				armAsm->Mov(addr, base.W());
			const Alloc before = A;

			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			a64::Label* const joined = NewLabel();
			if (merge)
			{
				EAnd(a64::w1, addr, 7); // the byte within the doubleword
				EAnd(addr, addr, ~7u);
			}
			else if (size == 16)
				EAnd(addr, addr, ~15u);
			else if (size > 1)
			{
				const bool known = AlignOn() && rs != 0 && s_amod[rs] >= size && ((s_ares[rs] + static_cast<u32>(imm)) & (size - 1)) == 0;
				// No check (the old recompiler's way: the host takes a misaligned
				// access as it is) unless asked for.
				if ((Off() & 0x8000) && (rs == 0 ? (imm & (size - 1)) != 0 : !known))
				{
					armAsm->Tst(addr, size - 1);
					EB(a64::ne, slow);
				}
				if (rs != 0 && s_amod[rs] < size)
				{
					s_amod[rs] = static_cast<u8>(size);
					s_ares[rs] = static_cast<u8>((0u - static_cast<u32>(imm)) & (size - 1));
				}
			}
			// The access itself, the same on both maps; returns where the
			// instruction that touches guest memory starts.
			Access acc{size, store, sign, fpr, rt, val, a64::x0};
			if (fpr && !FprDirect())
			{
				EAdd(a64::x1, RFPU, static_cast<s64>(reinterpret_cast<u8*>(&fpuRegs.fpr[rt]) - reinterpret_cast<u8*>(&fpuRegs)));
			}
			else if (!store && size < 16 && !merge)
				acc.d = Write(rt);
			const bool fast = UseFastmem();
			a64::Label* const vm = fast ? NewLabel() : slow;
			if (fast)
			{
				// Through the fastmem window: one instruction. A page that is not
				// plain memory there faults once, and the site is patched to the
				// page-table path below for good.
				const ptrdiff_t site = EmitAccess(acc, rel ? a64::MemOperand(a64::x3, imm) : a64::MemOperand(RFASTMEM, addr, a64::UXTW));
				s_new_faults.push_back({site, vm});
			}
			else
				EmitVmapAccess(acc, slow);
			if (!store && size == 16 && !fpr)
				InvalidateGuest(rt); // clean or stale: cpuRegs has all 128 bits now
			EBind(joined);
			if (merge)
			{
				// R5900OpcodeImpl's LDL/LDR: x0 the doubleword, w1 the byte.
				const a64::Register d = Write(rt); // holds the old value (read above)
				armAsm->Lsl(a64::w1, a64::w1, 3);
				if (merge == 1)
				{
					armAsm->Mov(a64::w3, 56);
					ESub(a64::w1, a64::w3, a64::w1);
					armAsm->Lsl(a64::x0, a64::x0, a64::x1);
					armAsm->Mov(a64::x3, ~0ull);
					armAsm->Lsl(a64::x3, a64::x3, a64::x1);
				}
				else
				{
					armAsm->Lsr(a64::x0, a64::x0, a64::x1);
					armAsm->Mov(a64::x3, ~0ull);
					armAsm->Lsr(a64::x3, a64::x3, a64::x1);
				}
				armAsm->Bic(d, d, a64::x3);
				EOrr(d, d, a64::x0);
			}
			const Alloc after = A;
			const u32 defer = s_defer;
			if (Off() & 1024)
				EB(done);
			ColdLazy(fast ? std::vector<a64::Label*>{vm, slow} : std::vector<a64::Label*>{slow}, [=, &exit] {
				// x3-relative: the guest address from x3 for the page-table
				// path, and x3 back for the accesses after (from the base's
				// value in cpuRegs after the handler), unless rt was the base.
				const bool keep_x3 = rel && (store || rt != rs);
				if (fast)
				{
					ColdEntry(vm);
					if (rel)
					{
						ESub(addr, a64::w3, RFASTMEM.W());
						if (imm != 0)
							EAdd(addr, addr, static_cast<s64>(imm));
					}
					EmitVmapAccess(acc, slow);
					if (keep_x3)
					{
						ESub(a64::w4, addr, static_cast<s64>(imm));
						EAdd(a64::x3, RFASTMEM, a64::Operand(a64::w4, a64::UXTW));
					}
					EB(merge ? joined : done);
				}
				ColdEntry(slow);
				EmitSlowPath(in, pc, before, after, exit, taken_slot, defer);
				if (keep_x3)
				{
					ELdr(a64::w4, a64::MemOperand(RSTATE, GprOff(rs)));
					EAdd(a64::x3, RFASTMEM, a64::Operand(a64::w4, a64::UXTW));
				}
				EB(done);
			}, !store); // as above
			EBind(done);
			if (rel && (store || rt != rs))
			{
				s_hrun_rs = static_cast<int>(rs);
				s_hrun_end = armGetCurrentCodePointer();
				s_hrun_seq = seq;
			}
			return true;
		}

		// SDL at a+7 and SDR at a (either order, the same rt and base): together
		// they store rt's eight bytes at a, aligned or not, so one 64-bit store
		// there (the host takes it unaligned) in place of two handler calls,
		// each a read and a write of the aligned doubleword through the page
		// table (2026-12-14, PC model: 780 such pairs a frame in GoW2, the old
		// recompiler compiles them). A pair across a page boundary, or a page
		// that is not plain memory (the access faults once, the site is patched
		// there), takes both handlers as before.
		bool PairStoreOn() { return !(Off3() & 4); }
		bool EmitStorePair(const Inst& a, const Inst& b, u32 pc, a64::Label& exit)
		{
			const u32 oa = a.code >> 26, ob = b.code >> 26;
			if (!PairStoreOn() || (Off() & 2) || !UseFastmem() || (!CHECK_EEREC && CHECK_CACHE))
				return false;
			if (!((oa == 0x2C && ob == 0x2D) || (oa == 0x2D && ob == 0x2C)))
				return false;
			const u32 rs = (a.code >> 21) & 31, rt = (a.code >> 16) & 31;
			if (((b.code >> 21) & 31) != rs || ((b.code >> 16) & 31) != rt)
				return false;
			const s32 ia = static_cast<s16>(a.code & 0xFFFF), ib = static_cast<s16>(b.code & 0xFFFF);
			const s32 left = oa == 0x2C ? ia : ib, right = oa == 0x2C ? ib : ia;
			if (left != right + 7)
				return false;
			CatScope cat_scope(kCatMem);
			s_hrun_rs = -1;
			const a64::Register addr = a64::w2;
			const a64::Register base = ReadW(rs, a64::x2);
			const a64::Register val = Read(rt, a64::x0);
			if (right != 0)
				EAdd(addr, base.W(), static_cast<s64>(right));
			else
				armAsm->Mov(addr, base.W());
			a64::Label* const slow = NewLabel();
			a64::Label* const done = NewLabel();
			EAnd(a64::w3, addr, 0xFFF);
			ECmp(a64::w3, 0xFF8);
			EB(a64::hi, slow);
			const Alloc before = A;
			Access acc{8, true, false, false, rt, val, a64::x0};
			const ptrdiff_t site = EmitAccess(acc, a64::MemOperand(RFASTMEM, addr, a64::UXTW));
			s_new_faults.push_back({site, slow});
			const Alloc after = A;
			const u32 defer = s_defer;
			const Inst ca = a, cb = b;
			ColdLazy(std::vector<a64::Label*>{slow}, [=, &exit] {
				ColdEntry(slow);
				SlowEnter(defer);
				WriteBackOf(before);
				EmitHandlerCallRaw(ca, pc, exit, false);
				EmitHandlerCallRaw(cb, pc + 4, exit, false);
				ReloadOf(after);
				SlowLeave(defer);
				EB(done);
			}, false);
			EBind(done);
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
			EB(a64::vs, slow);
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
				EB(done);
			ColdLazy({slow}, [=, &exit] {
				ColdEntry(slow);
				EmitSlowPath(in, pc, before, after, exit, taken_slot);
				EB(done);
			}, true); // the overflow exception: VU0 untouched
			EBind(done);
			return true;
		}

		// The delay slot, as the interpreter runs it: in a taken branch with
		// cpuRegs.branch set (an exception clears it and doBranch still updates
		// the cycle count and tests events), otherwise as a plain instruction.
		// Returns the charges (`carry` and the slot's) still to add: all of them
		// when the slot ran in line, none when it went where the count is read.
		u32 EmitSlot(const Block::Plan& p, u32 spc, bool taken, a64::Label& exit, u32 carry = 0)
		{
			s_inst_seq++;
			if (!(Off() & 0x8000) && EmitNative(p.slot_code))
				return carry + p.slot_eighths;
			AddCycles(carry + p.slot_eighths);
			if (EmitNative(p.slot_code))
				return 0;
			if (IsPureHandler(p.slot_code))
			{
				EmitPureCall(p.slot_code, p.slot_fn, spc);
				return 0;
			}
			Inst in;
			in.code = p.slot_code;
			in.fn = p.slot_fn;
			in.end_none = p.slot_break;
			if (taken)
				s_slot_handler = true; // a handler may run with cpuRegs.branch set: the tail clears it
			// VU0 macro ops and LQC2/SQC2 in line, as in the body (no flag
			// liveness here: the flags are kept).
			if (VuInline() && !(Off() & 128))
			{
				const u32 op = in.code >> 26;
				bool done = false;
				s_slot_taken = taken;
				s_in_slot = true;
				if (op == 0x12 || op == 0x36 || op == 0x3E)
					done = EmitFmacInline(in, spc, exit) || EmitXqc2Inline(in, spc, exit) || EmitQmc2Inline(in, spc, exit) || EmitVuSimple(in, spc, exit);
				s_in_slot = false;
				if (!done)
				{
					if (const VuMacroFn vfn = LookupVuMacro(in.code))
					{
						EmitVuMacro(in, spc, exit, vfn);
						done = true;
					}
				}
				s_slot_taken = false;
				if (done)
					return 0;
			}
			if (!EmitMemory(in, spc, exit, taken) && !EmitTrapArith(in, spc, exit, taken))
				EmitHandlerCall(in, spc, exit, taken);
			return 0;
		}

		// cpuRegs.cycle += the block's cycles as intUpdateCPUCycles converts them
		// at the default cycle rate (the caller has checked it is 0): eighths >> 3,
		// at least 1, the remainder kept. Leaves the new cycle in x2.
		// intUpdateCPUCycles at rate 0: cycle += max(1, c >> 3), c &= 7; plus
		// `extra` (w3, 0 or 1) for a second conversion right behind the first,
		// which finds c below 8 and so adds exactly 1. x2 = the new cycle.
		// The taken branch's cycles are already in RCYC (no conversion: the
		// count runs in eighths). The wait-loop repeat adds one cycle: w3 (0 or
		// 1) with `extra`, or last target w4 == this one w1 with `repeat_w4`.
		void EmitUpdateCycles(bool extra = false, bool repeat_w4 = false)
		{
			if (extra)
				EAdd(RCYC, RCYC, a64::Operand(a64::x3, a64::LSL, 3));
			if (repeat_w4)
			{
				ECmp(a64::w4, a64::w1);
				EAdd(a64::x0, RCYC, 8);
				armAsm->Csel(RCYC, a64::x0, RCYC, a64::eq);
			}
		}

		// To `skip` unless an event is due.
		void EmitEventDueCheck(a64::Label& skip) { ETbnz(RCYC, 63, &skip); }
		void ETbzDue(a64::Label* due)
		{
			const u8* const here = armGetCurrentCodePointer();
			if (FarColdOn() && s_zone_build && s_block_start && here - s_block_start >= 4 && s_last_bind != here)
			{
				u32* const prev = reinterpret_cast<u32*>(armGetWritableCodePtr(const_cast<u8*>(here) - 4));
				const u32 w = *prev;
				const u32 top = w >> 24;
				// ADD/SUB (immediate or shifted/extended register), 64-bit, S clear, Rd = x25.
				if ((top == 0x91 || top == 0xD1 || top == 0x8B || top == 0xCB) && (w & 31) == static_cast<u32>(RCYC.GetCode()))
				{
					*prev = w | (1u << 29); // ADDS / SUBS
					EB(a64::pl, due);
					return;
				}
			}
			ETbFar(false, RCYC, 63, due);
		}

		// Is the idle-loop skip in intTakenBranchTail possible for this static
		// target? Only for the BIOS idle loop or a short loop over unmapped words.
		bool IdleNativeOn() { return !(Off3() & 8); }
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
		thread_local a64::Label* s_entry = nullptr;
		thread_local u32 s_entry_pc = 0;
		// A countdown loop onto itself (ADDIU r, r, -1, NOPs, BNE r, zero with
		// a NOP slot): its register, else -1, and the cycles one turn adds.
		thread_local int s_spin_reg = -1;
		thread_local u32 s_spin_cycles = 0;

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
			s_spin_cycles = e + (EmuConfig.Speedhacks.WaitLoop && (Off() & 0x8000) ? 8u : 0u); // eighths a turn
		}

		// After a turn of the spin loop that found no event due (x2 = cycle):
		// the turns before the next due check or the last turn, done at once,
		// so the next turn runs exactly as the k-th one would have.
		void EmitSpinSkip()
		{
			const u32 r = static_cast<u32>(s_spin_reg);
			a64::Label none;
			armAsm->Neg(a64::x3, RCYC);
			ESub(a64::x3, a64::x3, 1);          // turn j is safe while RCYC + j * T < 0
			armAsm->Mov(a64::x4, s_spin_cycles);
			armAsm->Udiv(a64::x3, a64::x3, a64::x4);   // turns before one could be due
			if (PinSlot(r) >= 0)
				armAsm->Mov(a64::w5, kPoolRegs[PinSlot(r)].W()); // passed in its register (cpuRegs may be behind)
			else
				ELdr(a64::w5, Gpr(r));
			ESub(a64::w6, a64::w5, 1);          // turns before the last (r != 0 here)
			ECmp(a64::x3, a64::x6);
			armAsm->Csel(a64::x3, a64::x3, a64::x6, a64::lo);
			ECbz(a64::x3, &none);
			ESub(a64::w5, a64::w5, a64::w3);
			armAsm->Sxtw(a64::x5, a64::w5);
			EStr(a64::x5, Gpr(r));
			if (PinSlot(r) >= 0)
				armAsm->Mov(kPoolRegs[PinSlot(r)], a64::x5);
			armAsm->Madd(RCYC, a64::x3, a64::x4, RCYC);
			EBind(&none);
		}

		// Block linking. A static exit jumps straight to its target's code with
		// one patched B; until the target exists (or after it is dropped, or
		// the cache is cleared) the B goes to the exit's own cold dispatch.
		// pc is stored only on the way out: the blocks do not read it.
		struct LinkSite
		{
			u8* site;
			const u8* cold;
			u32 sig; // a link inside the page (extras kept in registers): its page's; 0 otherwise
		};
		std::unordered_map<u32, std::vector<LinkSite>> s_links; // target pc -> sites
		// Blocks built with counters (EE thread): looked at every so often; once
		// their branches have a verdict, built again without them (see HotOn).
		struct BLearning
		{
			u32 start;
			const void* code;
			u32 age;
			std::vector<Block::BLearn> br;
		};
		std::vector<BLearning> s_blearning;
		std::vector<u32> s_relearn; // starts to build again (RunLoop)
		struct PendingLink
		{
			ptrdiff_t site;
			a64::Label* cold;
			u32 target;
			u32 sig;
		};
		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use. // of the block being emitted
		std::vector<PendingLink>& s_new_links_tls() { thread_local std::vector<PendingLink>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<PendingLink>(); return *p; }
#define s_new_links (s_new_links_tls())

		bool Linkable(const Block& t)
		{
			return !t.manual && t.code && t.eighths_per_cycle == EighthsPerCycle();
		}
		void Patch(u8* site, const void* dest)
		{
			// A call's link stays a BL (the return predictor's push).
			if ((*reinterpret_cast<const u32*>(site) & 0xFC000000u) == 0x94000000u)
			{
				const intptr_t off = (reinterpret_cast<intptr_t>(dest) - reinterpret_cast<intptr_t>(site)) >> 2;
				armPatchCodeWord(site, 0x94000000u | (static_cast<u32>(off) & 0x03FFFFFFu));
				HostSys::FlushInstructionCache(site, 4);
				return;
			}
			armEmitJmpPtr(site, dest, true);
		}
		// A link's destination in `t`: its entry (which loads the page's extra
		// registers), or past it for a link inside the page with the same set;
		// null if the sets differ (the link stays on its cold path, which stores).
		const void* LinkDest(u32 sig, const Block& t)
		{
			if (sig == 0)
				return t.code;
			if (sig != t.px_sig)
				return nullptr;
			return static_cast<const u8*>(t.code) + t.thunk;
		}
		void LinkIncoming(const Block& b)
		{
			if (!Linkable(b))
				return;
			auto it = s_links.find(b.start);
			if (it != s_links.end())
				for (const LinkSite& l : it->second)
					if (const void* d = LinkDest(l.sig, b))
						Patch(l.site, d);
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
		bool RetOn() { return !(Off2() & 16); }
		void LinkTo(u32 target, bool call = false, bool internal = false)
		{
			CatScope cat_scope(kCatLink);
			RestorePinned();
			if (Off() & 4096)
			{
				StorePC(target);
				JumpTo(s_dispatch);
				return;
			}
			a64::Label* const cold = NewLabel();
			const PageX px = internal ? s_px : PageX{};
			// The pending clears: a clear on the EE thread unlinks the blocks it
			// hits at once (Clear), so a link tests the flag only where the
			// block raised it itself, or where builders on other threads could
			// be registering links at that moment (Clear cannot unlink then).
			if (s_block_raises || BgMode() == 1)
			{
				armAsm->Ldrb(a64::w0, Ctx(kCtxPending));
				ECbnz(a64::w0, cold);
			}
			s_new_links.push_back({armGetCurrentCodePointer() - s_block_start, cold, target, px.sig});
			if (call)
				armAsm->Bl(cold);
			else
				EB(cold);
			Cold([cold, target, px] {
				EBind(cold);
				StoreExtras(px); // the target's entry loads them
				EMovW(a64::w0, target);
				armEmitJmp(s_pc_dispatch);
			});
		}

		// x2 = cpuRegs.cycle: the event test if one is due, then on to `target`.
		void ExitTo(u32 target, bool test_event, bool call = false, bool internal = false)
		{
			RestorePinned(); // in their registers for the stubs as for the target
			if (test_event)
			{
				a64::Label* const due = NewLabel();
				ETbzDue(due);
				const PageX px = internal ? s_px : PageX{};
				Cold([due, target, px] {
					EBind(due);
					StoreExtras(px);
					EMovW(a64::w0, target);
					armEmitJmp(s_pc_event);
				});
			}
			LinkTo(target, call, internal);
		}
		// The taken side links inside the page (the plain tail: no C on the way).
		bool TakenInternal(const Block::Plan& p, u32 bpc)
		{
			if (p.reg_jump || p.link != 0 || !Internal(p.target))
				return false;
			if ((Off() & 0x4000) || g_ee2Ctx.cycle_rate != 0)
				return false;
			return !(EmuConfig.Speedhacks.WaitLoop && WaitLoopMaySkip(p.target, bpc + 8));
		}

		// A call's return on the return stack: `ret` goes on at `cont` (x16, x17, w0 scratch).
		void PushRet(u32 ret, a64::Label* cont)
		{
			// x29: the top entry; the ring is 256-aligned, so its low byte wraps.
			EAdd(a64::x16, a64::x29, 16);
			armAsm->Bfxil(a64::x29, a64::x16, 0, 8);
			EMovW(a64::w0, ret);
			armAsm->Adr(a64::x17, cont);
			armAsm->Stp(a64::x0, a64::x17, a64::MemOperand(a64::x29));
		}
		// w1 = the return pc: RET to the code the call left if it is the top's.
		void PopRet(a64::Label* miss)
		{
			armAsm->Ldp(a64::x0, a64::x30, a64::MemOperand(a64::x29));
			ESub(a64::x16, a64::x29, 16);
			armAsm->Bfxil(a64::x29, a64::x16, 0, 8);
			ECmp(a64::w0, a64::w1);
			EB(a64::ne, miss);
			armAsm->Ret();
		}

		void EmitTakenTail(const Block::Plan& p, u32 bpc)
		{
			CatScope cat_scope(kCatTail);
			const u32 pc_after = bpc + 8;
			const bool waitloop = EmuConfig.Speedhacks.WaitLoop;
			RestorePinned();
			// No last-branch record, as the old recompiler (no wait-loop repeat
			// cycle) for static targets and register jumps alike; the exact
			// mode (0x8000) and the C tail still keep it.
			const bool keep_last = (Off() & 0x8000) || (!p.reg_jump && waitloop && WaitLoopMaySkip(p.target, pc_after));
			if (p.reg_jump)
				ELdr(a64::w1, Ctx(kCtxJump));
			else if (keep_last)
				EMovW(a64::w1, p.target);

			// The BIOS idle loop in line (IdleNativeOn): its repeat skips the
			// clock to the next event here instead of through the C tail
			// (2026-12-14, PC model: 1.7k C tails a frame in GoW2, each a call
			// with the pinned registers and the clock out and back).
			// Also a branch to just past its delay slot: the interpreter's check
			// looks at no words there, so a repeat of it always skips (2026-12-14,
			// PC model: those were GoW2's 1.7k C tails a frame).
			const bool idle_native = IdleNativeOn() && !p.reg_jump && waitloop && (p.target == 0x81fc0 || p.target == pc_after) && !(Off() & 0x8000);
			if (!idle_native && !p.reg_jump && waitloop && WaitLoopMaySkip(p.target, pc_after))
			{
				StorePC(pc_after); // the idle-loop check measures from here
				StorePinnedAll();
				armAsm->Mov(a64::w0, a64::w1);
				CallC(reinterpret_cast<const void*>(&intEE2TakenBranch));
				LoadPinnedAll();
				JumpTo(s_dispatch);
				return;
			}
			a64::Label* const slow = NewLabel();
			if (Off() & 0x4000)
			{
				armAsm->Ldrsb(a64::w0, Ctx(kCtxRate));
				ECbnz(a64::w0, slow);
			}
			else if (g_ee2Ctx.cycle_rate != 0)
				EB(slow); // compiled for the rate in force: RunLoop drops the code when it changes
			const bool late_repeat = keep_last && waitloop && !p.reg_jump;
			if (keep_last && waitloop && !late_repeat)
			{
				// A repeat of the last target gets the wait-loop check's own
				// conversion first; it is folded into the one below (w3 = 1).
				ELdr(a64::w0, Ctx(kCtxLastBranch));
				ECmp(a64::w0, a64::w1);
				armAsm->Cset(a64::w3, a64::eq);
				if (p.reg_jump)
				{
					// A short backward register jump might be an idle loop over
					// unmapped words, or the BIOS one: the C tail decides.
					a64::Label not_repeat;
					EB(a64::ne, &not_repeat);
					EMovW(a64::w0, pc_after);
					ESub(a64::w0, a64::w0, a64::w1);
					ECmp(a64::w0, 4 * 10);
					EB(a64::lo, slow);
					armAsm->Mov(a64::w0, 0x81fc0);
					ECmp(a64::w1, a64::w0);
					EB(a64::eq, slow);
					EBind(&not_repeat);
				}
			}
			if (late_repeat)
				ELdr(a64::w4, Ctx(kCtxLastBranch)); // compared in the conversion (a static target)
			if (keep_last)
				EStr(a64::w1, Ctx(kCtxLastBranch));
			if ((s_slot_handler && !BranchClearAtCall()) || (Off() & 8192))
				EStr(a64::wzr, a64::MemOperand(RSTATE, kOffBranch));
			EmitUpdateCycles(keep_last && waitloop && !late_repeat, late_repeat);
			if (idle_native)
			{
				// intTakenBranchTail's skip on a repeat (w4 the last target, w1
				// this one): the clock to the next event, or the next event to
				// the clock if it is due already; the eighths kept. The event
				// test below then finds it due.
				a64::Label no;
				ECmp(a64::w4, a64::w1);
				EB(a64::ne, &no);
				armAsm->Asr(a64::x16, RCYC, 3);
				armAsm->Cmp(a64::x16, 0);
				armAsm->Csel(a64::x16, a64::x16, a64::xzr, a64::gt);
				ELdr(a64::x17, a64::MemOperand(RSTATE, kOffNextEvent));
				EAdd(a64::x17, a64::x17, a64::x16);
				EStr(a64::x17, a64::MemOperand(RSTATE, kOffNextEvent));
				EAnd(RCYC, RCYC, 7);
				armMoveAddressToReg(a64::x16, &eeFastForwardKind);
				armAsm->Ldrb(a64::w17, a64::MemOperand(a64::x16));
				armAsm->Orr(a64::w17, a64::w17, IopThread::FastForward::Interpreter);
				armAsm->Strb(a64::w17, a64::MemOperand(a64::x16));
				EBind(&no);
			}
			if (p.reg_jump)
			{
				// The event test out of line (the shared stub: pc in w0).
				a64::Label* const due = NewLabel();
				const bool ret_try = RetOn() && p.rs == 31 && p.link == 0;
				if (!ret_try)
					EStr(a64::w1, a64::MemOperand(RSTATE, kOffPC));
				ETbzDue(due);
				if (RetOn() && p.link == 31)
				{
					// A call through a register: BL to the dispatch (the predictor's
					// push), its return comes back here by RET.
					a64::Label* const cont = NewLabel();
					PushRet(pc_after, cont);
					armEmitCall(s_dispatch, true);
					EBind(cont);
					LinkTo(pc_after);
					Cold([due] {
						EBind(due);
						armAsm->Mov(a64::w0, a64::w1);
						armEmitJmp(s_pc_event);
					});
				}
				else
				{
					if (ret_try)
					{
						a64::Label miss;
						PopRet(&miss);
						EBind(&miss);
						EStr(a64::w1, a64::MemOperand(RSTATE, kOffPC)); // the dispatch reads it
					}
					JumpTo(s_dispatch);
					Cold([due] {
						EBind(due);
						armAsm->Mov(a64::w0, a64::w1);
						armEmitJmp(s_pc_event);
					});
				}
			}
			else if (p.target == s_entry_pc && s_entry)
			{
				// A loop onto this block's own start: straight back to it while
				// no event is due and nothing is pending.
				const u32 target = p.target;
				a64::Label* const due = NewLabel();
				a64::Label* const out = NewLabel();
				ETbzDue(due);
				if (s_spin_reg >= 0)
					EmitSpinSkip();
				armAsm->Ldrb(a64::w0, Ctx(kCtxPending));
				ECbnz(a64::w0, out);
				EB(s_entry);
				const PageX px = TakenInternal(p, bpc) ? s_px : PageX{};
				Cold([due, out, target, px] {
					EBind(due);
					StoreExtras(px);
					EMovW(a64::w0, target);
					armEmitJmp(s_pc_event);
					EBind(out);
					StoreExtras(px);
					EMovW(a64::w0, target);
					armEmitJmp(s_pc_exit);
				});
			}
			else if (RetOn() && p.link == 31 && p.cond == 0xFF && !keep_last)
			{
				// A call: BL into the callee (the predictor's push), its return
				// comes back here by RET and goes on to the return pc's block.
				a64::Label* const cont = NewLabel();
				PushRet(pc_after, cont);
				ExitTo(p.target, true, true);
				EBind(cont);
				LinkTo(pc_after);
			}
			else
				ExitTo(p.target, true, false, TakenInternal(p, bpc));

			const bool set_w1 = !keep_last && !p.reg_jump; // a register jump's target is in w1 already
			const u32 target = p.target;
			Cold([slow, pc_after, set_w1, target] {
				EBind(slow);
				if (set_w1)
					EMovW(a64::w1, target);
				EMovW(a64::w0, pc_after); // the idle-loop check measures from here (w1 = target)
				armEmitJmp(s_taken_c);
			});
		}

		// The path's branch and delay slot with the interpreter's semantics
		// (Interpreter.cpp's handlers and doBranch, FPU.cpp's BC1), every charge
		// precomputed. Leaves through the dispatcher.
		void EmitBody(const Block& b, a64::Label& exit, u32 carry_in = 0);
		bool CarryOn() { return !(Off2() & 128); }
		bool FlagNeutral(u32 code);
		bool FlagsDeadFrom(u32 pc);
		void EmitNotTaken(const Block& b, const Block::Plan& p, u32 bpc, u32 carry, a64::Label& exit, u32 ci_nt);
		void EmitBranch(const Block& b, u32 bpc, u32 pending, a64::Label& exit)
		{
			CatScope cat_scope(kCatBranch);
			const Block::Plan& p = b.plan;
			// No VU0 state across the event test's side path (it may run VU0); a
			// superblock keeps it for its next segment (the side paths write back
			// and reload, the taken path writes back).
			if (!b.cont)
			{
				// Flags no successor can read before an FMAC sets them again
				// stay unwritten (the slot must not read them either).
				if (A.vflags && !p.reg_jump && FlagNeutral(p.slot_code) && FlagsDeadFrom(p.target) &&
					(p.cond == 0xFF || FlagsDeadFrom(bpc + 8)))
					A.vflags = false;
				VuFlush();
				VuForget();
			}
			// The path's charges go in once on each side (nothing reads the
			// count before them).
			u32 carry = pending;
			if (Off() & 0x8000)
			{
				AddCycles(pending);
				carry = 0;
			}
			if (p.reg_jump)
				EStr(Read(p.rs, a64::x0).W(), Ctx(kCtxJump)); // JALR reads rs before the link (rd may be rs)
			else if (p.link != 0)
			{
				// BLTZAL & co. link first and then compare (rs may be ra).
				armAsm->Mov(Write(p.link), static_cast<u64>(bpc + 8));
			}
			// To nt when the branch is not taken: straight on the compare (the
			// flags, or a test of rs against zero).
			a64::Label& nt = *NewLabel(); // a side path may bind it after this returns
			a64::Label& tk = *NewLabel();
			std::function<void()> to_nt, to_tk;
			if (p.fcc)
			{
				ELdr(a64::w0, a64::MemOperand(RFPU, reinterpret_cast<u8*>(&fpuRegs.fprc[31]) - reinterpret_cast<u8*>(&fpuRegs)));
				armAsm->Tst(a64::w0, 0x00800000);
				const a64::Condition c = static_cast<a64::Condition>(p.cond);
				to_nt = [c, &nt] { EB(a64::InvertCondition(c), &nt); };
				to_tk = [c, &tk] { EB(c, &tk); };
			}
			else if (p.cond != 0xFF)
			{
				const bool vs_zero = p.cmp_rt && (p.rt == 0 || p.rs == 0) && !(Off() & 0x8000); // BEQ/BNE against r0
				const a64::Register s = Read(vs_zero && p.rs == 0 ? p.rt : p.rs, a64::x0);
				const a64::Condition c = static_cast<a64::Condition>(p.cond);
				if (p.cmp_rt && !vs_zero)
				{
					ECmp(s, Read(p.rt, a64::x1));
					to_nt = [c, &nt] { EB(a64::InvertCondition(c), &nt); };
					to_tk = [c, &tk] { EB(c, &tk); };
				}
				else if (c == a64::eq)
					to_nt = [s, &nt] { ECbnz(s, &nt); }, to_tk = [s, &tk] { ECbz(s, &tk); };
				else if (c == a64::ne)
					to_nt = [s, &nt] { ECbz(s, &nt); }, to_tk = [s, &tk] { ECbnz(s, &tk); };
				else if (c == a64::lt)
					to_nt = [s, &nt] { ETbz(s, 63, &nt); }, to_tk = [s, &tk] { ETbnz(s, 63, &tk); };
				else if (c == a64::ge)
					to_nt = [s, &nt] { ETbnz(s, 63, &nt); }, to_tk = [s, &tk] { ETbz(s, 63, &tk); };
				else
				{
					ECmp(s, 0);
					to_nt = [c, &nt] { EB(a64::InvertCondition(c), &nt); };
					to_tk = [c, &tk] { EB(c, &tk); };
				}
			}
			if (p.reg_jump && p.link != 0)
				armAsm->Mov(Write(p.link), static_cast<u64>(bpc + 8));
			const Alloc split = A;
			const bool split_vbusy = s_vbusy_ok;
			const u32 split_rcyc = s_rcyc_min;
			u8 split_amod[32], split_ares[32];
			std::memcpy(split_amod, s_amod, sizeof(s_amod));
			std::memcpy(split_ares, s_ares, sizeof(s_ares));
			u32 ci_tk = ~0u, ci_nt = ~0u;
			if (s_learn_build && p.cond != 0xFF && !p.likely && !p.slot_ends)
			{
				ci_tk = NewCounter();
				ci_nt = NewCounter();
				s_new_bl.push_back({bpc, ci_tk, ci_nt});
			}
			// The learned rare side out of line: the hot side runs straight on.
			const bool cold_tk = p.cond != 0xFF && !p.likely && !p.slot_ends && p.hot == 1 && HotOn();
			const bool cold_nt = p.cond != 0xFF && !p.likely && !p.slot_ends && p.hot == 2 && (!b.cont || b.cont_tk) && HotOn();
			if (cold_tk)
			{
				to_tk();
				Cold([=, &tk, &exit] {
					const Alloc keep_a = A;
					const bool keep_vb = s_vbusy_ok;
					const u32 keep_rc = s_rcyc_min;
					u8 keep_amod[32], keep_ares[32];
					std::memcpy(keep_amod, s_amod, sizeof(s_amod));
					std::memcpy(keep_ares, s_ares, sizeof(s_ares));
					EBind(&tk);
					A = split;
					s_vbusy_ok = split_vbusy;
					s_rcyc_min = split_rcyc;
					std::memcpy(s_amod, split_amod, sizeof(s_amod));
					std::memcpy(s_ares, split_ares, sizeof(s_ares));
					CountSide(ci_tk);
					const u32 left = EmitSlot(p, bpc + 4, true, exit, carry);
					WriteBackLink(TakenInternal(p, bpc));
					AddCycles(left + p.taken_end);
					EmitTakenTail(p, bpc);
					A = keep_a;
					s_vbusy_ok = keep_vb;
					s_rcyc_min = keep_rc;
					std::memcpy(s_amod, keep_amod, sizeof(s_amod));
					std::memcpy(s_ares, keep_ares, sizeof(s_ares));
				});
			}
			else if (p.cond != 0xFF)
				to_nt();

			// Taken.
			if (!cold_tk)
				CountSide(ci_tk);
			if (cold_tk)
			{
			}
			else if (p.slot_ends)
			{
				// The interpreter's branch handler runs the slot (its exception),
				// as for a branch EE2 does not run; the branch's charge is in
				// `carry` (or already added).
				WriteBackAll();
				AddCycles(carry);
				armMoveAddressToReg(a64::x0, &b);
				CallC(reinterpret_cast<const void*>(&RunBranchCharged));
				EB(&exit);
			}
			else if (b.cont && b.cont_ret)
			{
				// The return of a call the trace went into: on here while ra is
				// that return, else the register jump's own tail.
				const u32 left = EmitSlot(p, bpc + 4, true, exit, carry);
				AddCycles(left + p.taken_end);
				if ((s_slot_handler && !BranchClearAtCall()) || (Off() & 8192))
					EStr(a64::wzr, a64::MemOperand(RSTATE, kOffBranch));
				a64::Label* const other = NewLabel();
				ELdr(a64::w0, Ctx(kCtxJump));
				EMovW(a64::w1, b.cont_ret);
				ECmp(a64::w0, a64::w1);
				EB(a64::ne, other);
				const Alloc keep_r = A;
				const Block::Plan pc_plan = p;
				Cold([=] {
					const Alloc keep_a = A;
					const bool keep_vb = s_vbusy_ok;
					const u32 keep_rc = s_rcyc_min;
					EBind(other);
					A = keep_r;
					WriteBackLink();
					EmitTakenTail(pc_plan, bpc);
					A = keep_a;
					s_vbusy_ok = keep_vb;
					s_rcyc_min = keep_rc;
				});
				a64::Label* const due = NewLabel();
				ETbzDue(due);
				const Alloc keep = A;
				const u32 target = b.cont_ret;
				Cold([=] {
					EBind(due);
					WriteBackOf(keep);
					if (PinOn())
						for (int i = 0; i < kPinned; i++)
							if (keep.host_of[kPinnedGuest[i]] != i)
								ELdr(kPoolRegs[i], Gpr(kPinnedGuest[i]));
					EMovW(a64::w0, target);
					armEmitJmp(s_pc_event);
				});
				CatScope seg(kCatOther);
				EmitBody(*b.cont, exit);
			}
			else if (b.cont && b.cont_tk)
			{
				// The trace: on to the target's code here, the caches as they are.
				const u32 left = EmitSlot(p, bpc + 4, true, exit, carry);
				AddCycles(left + p.taken_end);
				if ((s_slot_handler && !BranchClearAtCall()) || (Off() & 8192))
					EStr(a64::wzr, a64::MemOperand(RSTATE, kOffBranch));
				// The taken tail's event test: due, out to the event stub as the exit would.
				a64::Label* const due = NewLabel();
				ETbzDue(due);
				const Alloc keep = A;
				const u32 target = p.target;
				Cold([=] {
					EBind(due);
					WriteBackOf(keep);
					if (PinOn())
						for (int i = 0; i < kPinned; i++)
							if (keep.host_of[kPinnedGuest[i]] != i)
								ELdr(kPoolRegs[i], Gpr(kPinnedGuest[i]));
					EMovW(a64::w0, target);
					armEmitJmp(s_pc_event);
				});
				CatScope seg(kCatOther);
				EmitBody(*b.cont, exit);
			}
			else
			{
				const u32 left = EmitSlot(p, bpc + 4, true, exit, carry);
				WriteBackLink(TakenInternal(p, bpc));
				AddCycles(left + p.taken_end);
				EmitTakenTail(p, bpc);
			}
			if (p.cond == 0xFF)
				return;
			if (cold_nt)
			{
				const Block* const bp = &b;
				Cold([=, &nt, &exit] {
					const Alloc keep_a = A;
					const bool keep_vb = s_vbusy_ok;
					const u32 keep_rc = s_rcyc_min;
					u8 keep_amod[32], keep_ares[32];
					std::memcpy(keep_amod, s_amod, sizeof(s_amod));
					std::memcpy(keep_ares, s_ares, sizeof(s_ares));
					EBind(&nt);
					A = split;
					s_vbusy_ok = split_vbusy;
					s_rcyc_min = split_rcyc;
					std::memcpy(s_amod, split_amod, sizeof(s_amod));
					std::memcpy(s_ares, split_ares, sizeof(s_ares));
					EmitNotTaken(*bp, p, bpc, carry, exit, ci_nt);
					A = keep_a;
					s_vbusy_ok = keep_vb;
					s_rcyc_min = keep_rc;
					std::memcpy(s_amod, keep_amod, sizeof(s_amod));
					std::memcpy(s_ares, keep_ares, sizeof(s_ares));
				});
				return;
			}
			if (!cold_tk)
				EBind(&nt);
			A = split;
			s_vbusy_ok = split_vbusy; // the taken path's checks did not run here
			s_rcyc_min = split_rcyc;
			std::memcpy(s_amod, split_amod, sizeof(s_amod));
			std::memcpy(s_ares, split_ares, sizeof(s_ares));
			EmitNotTaken(b, p, bpc, carry, exit, ci_nt);
		}
		void EmitNotTaken(const Block& b, const Block::Plan& p, u32 bpc, u32 carry, a64::Label& exit, u32 ci_nt)
		{
			CountSide(ci_nt);
			if (p.likely)
			{
				WriteBackLink(Internal(bpc + 8));
				AddCycles(carry + p.likely_nt_end);
				ExitTo(bpc + 8, p.test_likely_nt, false, Internal(bpc + 8));
				return;
			}
			if (p.test_nt)
			{
				// Only when an event is due; the cache stays as it is otherwise.
				a64::Label* const due = NewLabel();
				a64::Label* const back = NewLabel();
				const Alloc keep = A;
				const u32 brk = p.branch_break;
				AddCycles(carry);
				carry = 0;
				ETbzDue(due);
				Cold([=, &exit] {
					EBind(due);
					WriteBackOf(keep);
					StorePC(bpc + 4);
					Arm(brk);
					CallC(reinterpret_cast<const void*>(&intEE2EventTest));
					Disarm(&exit);
					ReloadOf(keep);
					EB(back);
				});
				EBind(back);
			}
			const u32 left_nt = EmitSlot(p, bpc + 4, false, exit, carry);
			if (b.cont && !b.cont_tk && !b.cont_ret)
			{
				CatScope seg(kCatOther); // the next segment is its own code, not the branch's
				if (CarryOn())
				{
					EmitBody(*b.cont, exit, left_nt + p.nt_end); // nothing reads the count before its next charge
					return;
				}
				AddCycles(left_nt + p.nt_end);
				EmitBody(*b.cont, exit);
				return;
			}
			WriteBackLink(Internal(bpc + 8));
			AddCycles(left_nt + p.nt_end);
			ExitTo(bpc + 8, false, false, Internal(bpc + 8));
		}

		// The shared stubs at the head of the code region: enter (from RunLoop,
		// x0 = block code), exit (back to RunLoop) and dispatch (to the block at
		// cpuRegs.pc if the cache has an enterable one and nothing is pending,
		// else exit). Blocks have no frame of their own and jump between each
		// other through dispatch; guest registers are in cpuRegs at every jump.
		// From the trap stub: `data` follows the BL of a lazy entry (the block's
		// pc). Builds the block again in full and returns the same entry there.
		// A trap rebuild's mismatch: both blocks, segment by segment, and their
		// main lines' bytes up to the prefix, to EmuFolders::Cache/ee2/mismatch.txt.
		std::string DescribeBlock(const Block& b)
		{
			std::string o = fmt::format("start={:08x} prefix={} code={} cold={} zone={} heat={:x} learn={} budget={} cut={} up={} px={:x} thunk={} manual={}\n",
				b.start, b.prefix, b.code_size, b.cold_size, b.zone, b.heat, b.learn_build, b.budget, b.cut, b.upgrade, b.px_sig, b.thunk, b.manual);
			int k = 0;
			for (const Block* sg = &b; sg; sg = sg->cont.get(), k++)
				o += fmt::format("  seg{} start={:08x} insts={} end={} hot={} native={} tk={} ret={:08x} xslot={:08x}\n", k, sg->start,
					sg->insts.size(), static_cast<int>(sg->end), sg->plan.hot, sg->plan.native, sg->cont_tk, sg->cont_ret, sg->xslot);
			return o;
		}
		std::string HexOf(const void* p, u32 n)
		{
			std::string o;
			const u32* w = static_cast<const u32*>(p);
			for (u32 i = 0; p && i < n / 4; i++)
				o += fmt::format("{:08x}{}", w[i], (i % 8) == 7 ? "\n" : " ");
			return o + "\n";
		}

		const u8* TrapBuild(const u32* data)
		{
			const u32 pc = data[0];
			// The block the trap is in: the one in the table, or one replaced
			// (an upgrade) while this code ran on - in the graveyard until RunLoop.
			const u8* const at = reinterpret_cast<const u8*>(data);
			auto inside = [at](const Block* b) {
				const u8* const c = static_cast<const u8*>(b->code);
				const u8* const k = static_cast<const u8*>(b->cold);
				return (c && at > c && at < c + b->code_size) || (k && at > k && at < k + b->cold_size);
			};
			const Block* found = nullptr;
			auto it = s_blocks.find(pc);
			if (it != s_blocks.end() && inside(it->second.get()))
				found = it->second.get();
			else
				for (const auto& g : s_graveyard)
					if (g && g->start == pc && inside(g.get()))
						found = g.get();
			if (!found)
				pxFailRel("EE2: lazy side path of an unknown block");
			const Block& old = *found;
			// The entry's offset in the block (main line, then the cold part).
			const u8* const oc = static_cast<const u8*>(old.code);
			const ptrdiff_t off = (at > oc && at < oc + old.code_size) ? at - 4 - oc :
			                                                                 static_cast<ptrdiff_t>(old.code_size) + (at - 4 - static_cast<const u8*>(old.cold));
			const u32 prefix = old.prefix;
			const u32 budget = old.budget ? old.budget : kMaxSuperInsts;
			{
				std::lock_guard<std::mutex> lk(s_need_mu);
				if (const u32 k = data[1]; k != 0)
				{
					std::vector<bool>& v = s_need_paths[pc];
					if (v.size() < k)
						v.resize(k, false);
					v[k - 1] = true;
				}
				else
					s_need_full.insert(pc);
			}
			std::unordered_map<u32, u8> hots;
			for (const Block* sg = &old; sg; sg = sg->cont.get())
				if (sg->end == End::Branch)
					hots[sg->start + static_cast<u32>(sg->insts.size()) * 4] = sg->plan.hot;
			const int learn = old.learn_build ? 1 : 0;
			std::vector<WalkStep> walk;
			for (const Block* sg = &old; sg->cont; sg = sg->cont.get())
				walk.push_back({sg->cont->start, sg->cont_tk, sg->cont_ret});
			const u32 old_code = old.code_size, old_segs = static_cast<u32>(walk.size());
			const u32 old_sig = old.px_sig;
			const bool old_zone = old.zone;
			const std::string old_desc = DescribeBlock(old) + HexOf(old.code, std::min(old.code_size, old.prefix));
			s_heat_override = old.heat != ~0u ? 1 : 0;
			Drop(pc);
			s_hot_override = &hots;
			s_learn_override = learn;
			s_walk_override = &walk;
			s_px_override = old_sig;
			s_freeze = &old; // its words, page mode and rate, not memory's now
			Block* const nb = RebuildFrozen(pc, budget, old_zone); // the same layout as the lazy one
			s_freeze = nullptr;
			s_heat_override = -1;
			s_hot_override = nullptr;
			s_learn_override = -1;
			s_walk_override = nullptr;
			s_px_override = -1;
			if (!nb || nb->prefix != prefix || off < 0 || static_cast<u32>(off) >= prefix)
			{
				u32 nsegs = 0;
				if (nb)
					for (const Block* sg = nb; sg->cont; sg = sg->cont.get())
						nsegs++;
				Console.Error(fmt::format("EE2 trap mismatch pc={:08x} off={} prefix {} -> {} code {} -> {} segs {} -> {} built={}",
					pc, off, prefix, nb ? nb->prefix : 0, old_code, nb ? nb->code_size : 0, old_segs, nsegs, nb != nullptr));
				{
					const std::string dir = Path::Combine(EmuFolders::Cache, "ee2");
					FileSystem::EnsureDirectoryExists(dir.c_str(), false);
					if (std::FILE* f = FileSystem::OpenCFile(Path::Combine(dir, "mismatch.txt").c_str(), "w"))
					{
						const std::string nd = nb ? DescribeBlock(*nb) + HexOf(nb->code, std::min(nb->code_size, nb->prefix)) : std::string("none\n");
						std::fprintf(f, "pc=%08x off=%td frame=%u\nOLD %s\nNEW %s", pc, off, g_FrameCount, old_desc.c_str(), nd.c_str());
						std::fclose(f);
					}
				}
				pxFailRel("EE2: the full block does not match its lazy one");
			}
			return At(*nb, static_cast<u32>(off));
		}

		void EmitStubs(u8* at = nullptr)
		{
			const bool region_start = !at;
			if (!at)
				at = SysMemory::GetEE2Rec();
			armSetAsmPtr(at, kStubBytes, nullptr);
			armStartBlock();

			s_exit = armGetCurrentCodePointer();
			CycleToMemory();
			EStr(a64::x29, Ctx(kCtxRsPtr)); // the return stack's top, for the next entry
			armAsm->Ldp(a64::x27, a64::x28, a64::MemOperand(a64::sp, 80));
			armAsm->Ldp(a64::x25, a64::x26, a64::MemOperand(a64::sp, 64));
			armAsm->Ldp(a64::x23, a64::x24, a64::MemOperand(a64::sp, 48));
			armAsm->Ldp(a64::x21, a64::x22, a64::MemOperand(a64::sp, 32));
			armAsm->Ldp(a64::x19, a64::x20, a64::MemOperand(a64::sp, 16));
			armAsm->Ldp(a64::x29, a64::x30, a64::MemOperand(a64::sp, 96, a64::PostIndex));
			armAsm->Ret();

			// Out from a way between blocks: the pinned ones first.
			s_exit_pinned = armGetCurrentCodePointer();
			StorePinnedAll();
			armEmitJmp(s_exit);

			if (region_start)
				s_enter = armGetCurrentCodePointer();
			armAsm->Stp(a64::x29, a64::x30, a64::MemOperand(a64::sp, -96, a64::PreIndex));
			armAsm->Stp(a64::x19, a64::x20, a64::MemOperand(a64::sp, 16));
			armAsm->Stp(a64::x21, a64::x22, a64::MemOperand(a64::sp, 32));
			armAsm->Stp(a64::x23, a64::x24, a64::MemOperand(a64::sp, 48));
			armAsm->Stp(a64::x25, a64::x26, a64::MemOperand(a64::sp, 64));
			armAsm->Stp(a64::x27, a64::x28, a64::MemOperand(a64::sp, 80));
			armMoveAddressToReg(RSTATE, &cpuRegs);
			g_ee2Ctx.cache = CompactCacheOn() ? static_cast<void*>(s_cache8) : static_cast<void*>(s_cache);
			g_ee2Ctx.code_base = SysMemory::GetEE2Rec();
			g_ee2Ctx.fpu = &fpuRegs;
			g_ee2Ctx.vu0 = &VU0;
			for (int i = 0; i < 4; i++)
				g_ee2Ctx.vshift[i] = 3 - i;
			for (u32 en = 0; en < 16; en++)
				for (int lane = 0; lane < 4; lane++)
					g_ee2Ctx.venmask[en][lane] = ((en >> (3 - lane)) & 1) ? 0xFFFFFFFFu : 0u;
			armMoveAddressToReg(RCYCLES, &g_ee2Ctx); // block_cycles first
			g_ee2Ctx.vmapp = &vtlb_private::vtlbdata.vmap;
			armMoveAddressToReg(RVU0, &VU0);
			armMoveAddressToReg(RFPU, &fpuRegs);
			armMoveAddressToReg(RFASTMEM, &vtlb_private::vtlbdata.fastmem_base);
			ELdr(RFASTMEM, a64::MemOperand(RFASTMEM));
			CycleFromMemory();
			LoadPinnedAll();
			if (!g_ee2Ctx.rs_ptr)
				g_ee2Ctx.rs_ptr = &g_ee2Ctx.rs[0];
			ELdr(a64::x29, Ctx(kCtxRsPtr)); // the return stack's top
			armAsm->Br(a64::x0);

			s_vu_mat = nullptr;
			const u8* const vu_mat = armGetCurrentCodePointer();
			VuMaterializeBody();
			armAsm->Ret();
			s_vu_mat = vu_mat;

			s_dispatch = armGetCurrentCodePointer();
			EmitDispatch();

			s_pc_dispatch = armGetCurrentCodePointer();
			EStr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			EmitDispatch();
			s_pc_event = armGetCurrentCodePointer();
			EStr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			StorePinnedAll();
			CycleToMemory();
			EmitCall(reinterpret_cast<const void*>(&intEE2EventTest));
			CycleFromMemory();
			LoadPinnedAll();
			EmitDispatch();
			s_pc_exit = armGetCurrentCodePointer();
			EStr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			armEmitJmp(s_exit_pinned);
			s_taken_c = armGetCurrentCodePointer();
			EStr(a64::w0, a64::MemOperand(RSTATE, kOffPC));
			StorePinnedAll();
			armAsm->Mov(a64::w0, a64::w1);
			CycleToMemory();
			EmitCall(reinterpret_cast<const void*>(&intEE2TakenBranch));
			CycleFromMemory();
			LoadPinnedAll();
			EmitDispatch();

			// The trap: every register kept (x16 aside) across TrapBuild, then on
			// to the side path it returns.
			s_trap = armGetCurrentCodePointer();
			{
				constexpr int kFrame = 32 * 8 + 32 * 16 + 16;
				ESub(a64::sp, a64::sp, kFrame);
				for (int i = 0; i < 30; i += 2)
					armAsm->Stp(a64::XRegister(i), a64::XRegister(i + 1), a64::MemOperand(a64::sp, i * 8));
				armAsm->Str(a64::x30, a64::MemOperand(a64::sp, 240));
				armAsm->Mrs(a64::x0, a64::NZCV);
				armAsm->Str(a64::x0, a64::MemOperand(a64::sp, 248));
				for (int i = 0; i < 32; i += 2)
					armAsm->Stp(a64::QRegister(i), a64::QRegister(i + 1), a64::MemOperand(a64::sp, 256 + i * 16));
				armAsm->Mov(a64::x0, a64::x30);
				armEmitCall(reinterpret_cast<const void*>(&TrapBuild));
				armAsm->Str(a64::x0, a64::MemOperand(a64::sp, 768));
				for (int i = 0; i < 32; i += 2)
					armAsm->Ldp(a64::QRegister(i), a64::QRegister(i + 1), a64::MemOperand(a64::sp, 256 + i * 16));
				armAsm->Ldr(a64::x0, a64::MemOperand(a64::sp, 248));
				armAsm->Msr(a64::NZCV, a64::x0);
				for (int i = 0; i < 30; i += 2)
					armAsm->Ldp(a64::XRegister(i), a64::XRegister(i + 1), a64::MemOperand(a64::sp, i * 8));
				armAsm->Ldr(a64::x30, a64::MemOperand(a64::sp, 240));
				armAsm->Ldr(a64::x16, a64::MemOperand(a64::sp, 768));
				EAdd(a64::sp, a64::sp, kFrame);
				armAsm->Br(a64::x16);
			}

			u8* const end = armEndBlock();
			armSetAsmPtr(nullptr, 0, nullptr);
			Perf::ee.Register(s_exit, static_cast<size_t>(end - s_exit), "EE2_stubs");
		}

		// A block as frameless host code entered through the stubs. Native
		// instructions run in place on cached guest registers, pure handlers
		// are plain calls, memory goes straight to host memory when it can,
		// everything else calls its interpreter handler with execI's bookkeeping.
		// Instructions that neither read VU0's MAC and status flags nor leave the
		// path: between two FMACs they leave the first one's flags dead.
		bool FlagNeutral(u32 code)
		{
			const u32 op = code >> 26;
			if (op == 0)
			{
				const u32 fn = code & 63;
				return fn <= 0x07 || fn == 0x0A || fn == 0x0B || fn == 0x0F || (fn >= 0x10 && fn <= 0x19) || (fn >= 0x20 && fn <= 0x2F) || fn >= 0x38;
			}
			if ((op >= 0x08 && op <= 0x0F) || op == 0x18 || op == 0x19 || op == 0x1C)
				return true; // immediate ALU, MMI
			if ((op >= 0x1A && op <= 0x1F) || (op >= 0x20 && op <= 0x2E) || op == 0x31 || op == 0x36 || op == 0x37 || op == 0x39 || op == 0x3E || op == 0x3F)
				return true; // loads and stores
			if (op == 0x11)
				return ((code >> 21) & 31) != 8; // COP1 but BC1
			if (op == 0x12)
			{
				if (!((code >> 25) & 1))
				{
					const u32 rs = (code >> 21) & 31;
					return rs == 1 || rs == 5; // QMFC2 QMTC2
				}
				const u32 funct = code & 63;
				if (funct >= 0x3C)
				{
					const u32 idx = (code & 3) | ((code >> 4) & 0x7C);
					return idx == 0x30 || idx == 0x31 || idx == 0x1D || (idx >= 0x10 && idx <= 0x17); // MOVE MR32 ABS ITOF FTOI
				}
				return (funct >= 0x10 && funct <= 0x17) || funct == 0x1D || funct == 0x1F || funct == 0x2B || funct == 0x2F; // MAX MINI
			}
			return false;
		}
		// From a guest pc on: an FMAC comes before anything that reads VU0's
		// flags, on every way the code can go (static branches followed, both
		// sides; a register jump or the budget's end: they may be read). The
		// code as it is now in memory.
		bool FlagsFlowOn() { return !(Off2() & 64); }
		bool FlagsDeadWalk(u32 pc, int& budget, int depth)
		{
			for (; budget > 0; budget--, pc += 4)
			{
				const u32* const w = reinterpret_cast<const u32*>(PSM(pc));
				if (!w)
					return false;
				const u32 code = *w;
				int kind, src;
				bool to_acc;
				if (DecodeFmac(code, kind, src, to_acc))
					return true;
				if (FlagNeutral(code))
					continue;
				if (!FlagsFlowOn() || depth >= 4)
					return false;
				// A branch: its slot, then every way on.
				const u32 op = code >> 26, rt = (code >> 16) & 31;
				const s32 off = static_cast<s16>(code & 0xFFFF) * 4;
				bool cond = false, likely = false, jump = false;
				u32 target = 0;
				if (op == 2 || op == 3)
					jump = true, target = ((pc + 4) & 0xF0000000u) | ((code & 0x03FFFFFFu) << 2);
				else if ((op >= 4 && op <= 7) || (op == 1 && (rt & 0x0E) == 0))
					cond = true, likely = op == 1 ? (rt & 2) != 0 : false, target = pc + 4 + off;
				else if (op >= 0x14 && op <= 0x17)
					cond = true, likely = true, target = pc + 4 + off;
				else if (op == 1 && (rt == 0x10 || rt == 0x11 || rt == 0x12 || rt == 0x13))
					cond = true, likely = (rt & 2) != 0, target = pc + 4 + off;
				else
					return false; // a reader, a register jump, anything else
				const u32* const sw = reinterpret_cast<const u32*>(PSM(pc + 4));
				if (!sw)
					return false;
				const bool slot_fmac = DecodeFmac(*sw, kind, src, to_acc);
				if (!slot_fmac && !FlagNeutral(*sw))
					return false;
				budget -= 2;
				// Taken: the slot ran (an FMAC there settles it).
				if (!slot_fmac && !FlagsDeadWalk(target, budget, depth + 1))
					return false;
				if (jump)
					return true;
				// Not taken: past the slot (a likely branch skips it).
				if (!likely && slot_fmac)
					return true;
				return FlagsDeadWalk(pc + 8, budget, depth + 1);
			}
			return false;
		}
		bool FlagsDeadFrom(u32 pc)
		{
			if (!VuSpeculate() || (Off() & 0x8000) || (Off() & 0x200000))
				return false;
			int budget = FlagsFlowOn() ? 96 : 32;
			return FlagsDeadWalk(pc, budget, FlagsFlowOn() ? 0 : 4);
		}
		bool FlagsDeadAt(const Block& b, size_t i)
		{
			if (!VuSpeculate() || (Off() & 0x200000))
				return false;
			for (size_t j = i + 1; j < b.insts.size(); j++)
			{
				int kind, src;
				bool to_acc;
				if (DecodeFmac(b.insts[j].code, kind, src, to_acc))
					return true;
				if (!FlagNeutral(b.insts[j].code))
					return false;
			}
			// The path's end: on from there (its branch, or where it was cut).
			return FlagsFlowOn() && FlagsDeadFrom(b.start + static_cast<u32>(b.insts.size()) * 4);
		}

		// A path's instructions and its end (Emit; a superblock's next segment
		// from EmitBranch).
		void EmitBody(const Block& b, a64::Label& exit, u32 carry_in)
		{
			u32 pending = carry_in; // the previous segment's charge, added with this one's
			u32 pc = b.start;
			for (size_t ii = 0; ii < b.insts.size(); ii++)
			{
				const Inst& in = b.insts[ii];
				s_inst_seq++;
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
					EmitPureCall(in.code, in.fn, pc);
					pc += 4;
					continue;
				}
				const bool defer = !(Off() & 0x800000);
				if (VuInline() && !(Off() & 128) && (in.code >> 26 == 0x12 || in.code >> 26 == 0x36 || in.code >> 26 == 0x3E))
				{
					if (!defer)
					{
						AddCycles(pending);
						pending = 0;
					}
					s_defer = pending;
					s_flags_dead = FlagsDeadAt(b, ii);
					const bool done = EmitFmacInline(in, pc, exit) || EmitXqc2Inline(in, pc, exit) || EmitQmc2Inline(in, pc, exit) || EmitVuSimple(in, pc, exit);
					s_defer = 0;
					s_flags_dead = false;
					if (done)
					{
						pc += 4;
						continue;
					}
				}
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
				if (ii + 1 < b.insts.size() && EmitStorePair(in, b.insts[ii + 1], pc, exit))
				{
					s_defer = 0;
					ii++;
					s_inst_seq++;
					pending += b.insts[ii].eighths;
					pc += 8;
					continue;
				}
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
				WriteBackLink(Internal(pc));
				AddCycles(pending + b.insts.back().end_none);
				ExitTo(pc, false, false, Internal(pc));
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
		}

		// One heap object per thread behind a plain pointer: no TLS wrapper call (__tls_init) on each use. // offsets of the trap entries' data words (not code)
		std::vector<u32>& s_data_words_tls() { thread_local std::vector<u32>* p = nullptr; if (!p) [[unlikely]] p = new std::vector<u32>(); return *p; }
#define s_data_words (s_data_words_tls())

		thread_local u8* s_chunk_stubs = nullptr; // this builder's chunk's stubs (emitted by Emit)
		thread_local u8* s_stubs_at = nullptr;    // where this thread's stub pointers point
		bool NewChunk()
		{
			std::lock_guard<std::mutex> lk(s_region_mu);
			// Chunks on 2 MB boundaries: a chunk's branches stay inside one 4 MB region.
			u8* const base = reinterpret_cast<u8*>((reinterpret_cast<uptr>(s_region_next) + kCodeChunk - 1) & ~static_cast<uptr>(kCodeChunk - 1));
			if (base > SysMemory::GetEE2RecEnd() || static_cast<size_t>(SysMemory::GetEE2RecEnd() - base) < kCodeChunk)
				return false;
			s_chunk_stubs = base;
			s_scratch = base + kStubBytes;
			s_chunk_end = base + kCodeChunk;
			s_win_lo = s_scratch + kScratch;
			s_win_end = s_win_hi = s_win_lo + WinSize();
			s_region_next = base + kCodeChunk;
			s_chunk_epoch = s_epoch.load(std::memory_order_relaxed);
			return true;
		}

		// A PC-relative instruction's displacement field: bits, shift, position.
		struct PcRel
		{
			u32 mask, bits, lsb;
			s64 scale;
		};
		bool DecodePcRel(u32 w, PcRel& f)
		{
			if ((w & 0x7C000000u) == 0x14000000u) { f = {0x03FFFFFFu, 26, 0, 4}; return true; }              // B, BL
			if ((w & 0xFF000010u) == 0x54000000u) { f = {0x00FFFFE0u, 19, 5, 4}; return true; }              // B.cond
			if ((w & 0x7E000000u) == 0x34000000u) { f = {0x00FFFFE0u, 19, 5, 4}; return true; }              // CBZ, CBNZ
			if ((w & 0x7E000000u) == 0x36000000u) { f = {0x0007FFE0u, 14, 5, 4}; return true; }              // TBZ, TBNZ
			if ((w & 0x3B000000u) == 0x18000000u && (w >> 30) != 3) { f = {0x00FFFFE0u, 19, 5, 4}; return true; } // LDR literal
			return false;
		}
		u32 LiteralBytes(u32 w)
		{
			const u32 opc = w >> 30;
			if (w & (1u << 26))
				return opc == 0 ? 4 : opc == 1 ? 8 : 16;
			return opc == 1 ? 8 : 4;
		}

		// Copies the block emitted at src (main line [0, main_end), cold part
		// after) to main_dst and cold_dst, every PC-relative field made right for
		// the new places. False if one no longer reaches.
		bool RelocateSlow(const u8* src, u32 total, u32 main_end, u8* main_dst, u8* cold_dst);
		// One pass: both parts copied whole, then only the PC-relative words
		// rewritten. A literal load's pool lies after it (vixl's), so its
		// words are known as data before they are reached; a load whose pool
		// does not (none so far) takes the two-pass copy.
		bool Relocate(const u8* src, u32 total, u32 main_end, u8* main_dst, u8* cold_dst)
		{
			const u32 n = total / 4;
			thread_local std::vector<u64> data;
			data.assign((n + 63) / 64 + 1, 0);
			auto set = [](u32 i) { data[i >> 6] |= u64{1} << (i & 63); };
			for (u32 off : s_data_words)
				for (u32 k = 0; k < 2; k++)
					if (off / 4 + k < n)
						set(off / 4 + k);
			const u32 hot = std::min(main_end, total);
			u8* const wmain = armGetWritableCodePtr(main_dst);
			u8* const wcold = total > main_end ? armGetWritableCodePtr(cold_dst) : nullptr;
			std::memcpy(wmain, src, hot);
			if (wcold)
				std::memcpy(wcold, src + main_end, total - main_end);
			const u32* in = reinterpret_cast<const u32*>(src);
			auto map = [&](s64 off) -> u8* { return off < main_end ? main_dst + off : cold_dst + (off - main_end); };
			auto wr = [&](u32 i) -> u32* { return reinterpret_cast<u32*>(i * 4 < main_end ? wmain + i * 4 : wcold + (i * 4 - main_end)); };
			const bool vscan = !(Off2() & 4096);
			for (u32 i = 0; i < n; i++)
			{
				// Four words at a time past the ones with no PC-relative form
				// (most of them): one NEON test instead of three per word.
				if (vscan && (i & 3) == 0)
				{
					while (i + 4 <= n)
					{
						const uint32x4_t v = vld1q_u32(in + i);
						const uint32x4_t a = vceqq_u32(vandq_u32(v, vdupq_n_u32(0x1C000000u)), vdupq_n_u32(0x14000000u));
						const uint32x4_t b = vceqq_u32(vandq_u32(v, vdupq_n_u32(0x3B000000u)), vdupq_n_u32(0x18000000u));
						const uint32x4_t c = vceqq_u32(vandq_u32(v, vdupq_n_u32(0x1F000000u)), vdupq_n_u32(0x10000000u));
						if (vmaxvq_u32(vorrq_u32(vorrq_u32(a, b), c)) != 0)
							break;
						i += 4;
					}
					if (i >= n)
						break;
				}
				if (data[i >> 6] & (u64{1} << (i & 63)))
					continue;
				u32 w = in[i];
				// The PC-relative forms: bits 28-26 101 (B, BL, B.cond, CBZ,
				// TBZ), a literal load, ADR/ADRP; anything else is copied.
				if (((w >> 26) & 7) != 5 && (w & 0x3B000000u) != 0x18000000u && (w & 0x1F000000u) != 0x10000000u)
					continue;
				PcRel f;
				if ((w & 0x9F000000u) == 0x90000000u) // ADRP
				{
					const s64 imm = static_cast<s64>(static_cast<s32>((((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)) << 11) >> 11);
					const s64 page = static_cast<s64>((reinterpret_cast<uptr>(src) + i * 4) & ~uptr{0xFFF}) + imm * 4096;
					const s64 nimm = (page - static_cast<s64>(reinterpret_cast<uptr>(map(i * 4)) & ~uptr{0xFFF})) / 4096;
					if (nimm < -(s64{1} << 20) || nimm >= (s64{1} << 20))
						return false;
					w = (w & 0x9F00001Fu) | ((static_cast<u32>(nimm) & 3) << 29) | (((static_cast<u32>(nimm) >> 2) & 0x7FFFF) << 5);
				}
				else if ((w & 0x9F000000u) == 0x10000000u) // ADR
				{
					const s64 imm = static_cast<s64>(static_cast<s32>((((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)) << 11) >> 11);
					const s64 t = static_cast<s64>(i) * 4 + imm;
					const s64 dest = (t >= 0 && t < total) ? static_cast<s64>(reinterpret_cast<uptr>(map(t))) : static_cast<s64>(reinterpret_cast<uptr>(src)) + t;
					const s64 nimm = dest - static_cast<s64>(reinterpret_cast<uptr>(map(i * 4)));
					if (nimm < -(s64{1} << 20) || nimm >= (s64{1} << 20))
						return false;
					w = (w & 0x9F00001Fu) | ((static_cast<u32>(nimm) & 3) << 29) | (((static_cast<u32>(nimm) >> 2) & 0x7FFFF) << 5);
				}
				else if (DecodePcRel(w, f))
				{
					const s64 disp = (static_cast<s64>(static_cast<s32>(((w & f.mask) >> f.lsb) << (32 - f.bits))) >> (32 - f.bits)) * f.scale;
					const s64 t = static_cast<s64>(i) * 4 + disp;
					if ((w & 0x3B000000u) == 0x18000000u) // a literal load: its pool words are data
					{
						if (t <= static_cast<s64>(i) * 4)
							return RelocateSlow(src, total, main_end, main_dst, cold_dst);
						for (s64 k = 0; k < LiteralBytes(w); k += 4)
							if (t + k < total)
								set(static_cast<u32>((t + k) / 4));
					}
					const s64 dest = (t >= 0 && t < total) ? static_cast<s64>(reinterpret_cast<uptr>(map(t))) : static_cast<s64>(reinterpret_cast<uptr>(src)) + t;
					const s64 nd = (dest - static_cast<s64>(reinterpret_cast<uptr>(map(i * 4)))) / 4;
					if (nd < -(s64{1} << (f.bits - 1)) || nd >= (s64{1} << (f.bits - 1)))
						return false;
					w = (w & ~f.mask) | ((static_cast<u32>(nd) << f.lsb) & f.mask);
				}
				else
					continue;
				*wr(i) = w;
			}
			HostSys::FlushInstructionCache(main_dst, main_end);
			if (total > main_end)
				HostSys::FlushInstructionCache(cold_dst, total - main_end);
			return true;
		}
		bool RelocateSlow(const u8* src, u32 total, u32 main_end, u8* main_dst, u8* cold_dst)
		{
			const u32 n = total / 4;
			std::vector<bool> data(n, false);
			for (u32 off : s_data_words)
				for (u32 k = 0; k < 2; k++)
					if (off / 4 + k < n)
						data[off / 4 + k] = true;
			const u32* in = reinterpret_cast<const u32*>(src);
			for (u32 i = 0; i < n; i++)
			{
				PcRel f;
				const u32 w = in[i];
				if (data[i] || !DecodePcRel(w, f) || (w & 0x3B000000u) != 0x18000000u)
					continue;
				const s64 disp = (static_cast<s64>(static_cast<s32>(((w & f.mask) >> f.lsb) << (32 - f.bits))) >> (32 - f.bits)) * f.scale;
				const s64 t = static_cast<s64>(i) * 4 + disp;
				for (s64 k = 0; k < LiteralBytes(w); k += 4)
					if (t >= 0 && t + k < total)
						data[static_cast<size_t>((t + k) / 4)] = true; // a literal pool word
			}
			auto map = [&](s64 off) -> u8* { return off < main_end ? main_dst + off : cold_dst + (off - main_end); };
			for (u32 i = 0; i < n; i++)
			{
				u32 w = in[i];
				PcRel f;
				if (!data[i])
				{
					if ((w & 0x9F000000u) == 0x90000000u) // ADRP: the same page from the new place
					{
						const s64 imm = static_cast<s64>(static_cast<s32>((((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)) << 11) >> 11);
						const s64 page = static_cast<s64>((reinterpret_cast<uptr>(src) + i * 4) & ~uptr{0xFFF}) + imm * 4096;
						const s64 nimm = (page - static_cast<s64>(reinterpret_cast<uptr>(map(i * 4)) & ~uptr{0xFFF})) / 4096;
						if (nimm < -(s64{1} << 20) || nimm >= (s64{1} << 20))
							return false;
						w = (w & 0x9F00001Fu) | ((static_cast<u32>(nimm) & 3) << 29) | (((static_cast<u32>(nimm) >> 2) & 0x7FFFF) << 5);
					}
					else if ((w & 0x9F000000u) == 0x10000000u) // ADR
					{
						const s64 imm = static_cast<s64>(static_cast<s32>((((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)) << 11) >> 11);
						const s64 t = static_cast<s64>(i) * 4 + imm;
						const s64 dest = (t >= 0 && t < total) ? static_cast<s64>(reinterpret_cast<uptr>(map(t))) : static_cast<s64>(reinterpret_cast<uptr>(src)) + t;
						const s64 nimm = dest - static_cast<s64>(reinterpret_cast<uptr>(map(i * 4)));
						if (nimm < -(s64{1} << 20) || nimm >= (s64{1} << 20))
							return false;
						w = (w & 0x9F00001Fu) | ((static_cast<u32>(nimm) & 3) << 29) | (((static_cast<u32>(nimm) >> 2) & 0x7FFFF) << 5);
					}
					else if (DecodePcRel(w, f))
					{
						const s64 disp = (static_cast<s64>(static_cast<s32>(((w & f.mask) >> f.lsb) << (32 - f.bits))) >> (32 - f.bits)) * f.scale;
						const s64 t = static_cast<s64>(i) * 4 + disp;
						const s64 dest = (t >= 0 && t < total) ? static_cast<s64>(reinterpret_cast<uptr>(map(t))) : static_cast<s64>(reinterpret_cast<uptr>(src)) + t;
						const s64 nd = (dest - static_cast<s64>(reinterpret_cast<uptr>(map(i * 4)))) / 4;
						if (nd < -(s64{1} << (f.bits - 1)) || nd >= (s64{1} << (f.bits - 1)))
							return false;
						w = (w & ~f.mask) | ((static_cast<u32>(nd) << f.lsb) & f.mask);
					}
				}
				*reinterpret_cast<u32*>(armGetWritableCodePtr(map(i * 4))) = w;
			}
			HostSys::FlushInstructionCache(main_dst, main_end);
			if (total > main_end)
				HostSys::FlushInstructionCache(cold_dst, total - main_end);
			return true;
		}

		// The emitted block into a window: split when the two parts fit the
		// current window's gap (else the next window), whole in fresh windows
		// when it is longer than a window.
		size_t WinSize() { return FarColdOn() && s_zone_build ? kFarWindow : kWindow; }
		bool Place(Block& b, const u8* start, u32 total, u32 main_end)
		{
			auto align = [](u32 v) { return (v + 15u) & ~15u; };
			const u32 cold = total - main_end;
			const size_t W = WinSize();
			u8* main_dst = nullptr;
			u8* cold_dst = nullptr;
			// The scratch the block is in stays as it is while a new chunk is
			// taken (the copy reads it after).
			auto next_window = [&]() -> bool {
				if (static_cast<size_t>(s_chunk_end - s_win_end) < W)
					return NewChunk();
				s_win_lo = s_win_end;
				s_win_end = s_win_hi = s_win_lo + W;
				return true;
			};
			if (align(main_end) + align(cold) + 16 <= W)
			{
				if (static_cast<size_t>(s_win_hi - s_win_lo) < align(main_end) + align(cold))
					if (!next_window())
						return false;
				main_dst = s_win_lo;
				cold_dst = s_win_hi - align(cold);
				if (Relocate(start, total, main_end, main_dst, cold_dst))
				{
					s_win_lo += align(main_end);
					s_win_hi = cold_dst;
				}
				else
					main_dst = nullptr;
			}
			if (!main_dst && W != kWindow && align(total) + 16 <= W)
			{
				// A wide window, a part out of reach (a short TBZ): whole, with the main lines.
				if (static_cast<size_t>(s_win_hi - s_win_lo) < align(total))
					if (!next_window())
						return false;
				main_dst = s_win_lo;
				cold_dst = main_dst + main_end;
				if (Relocate(start, total, main_end, main_dst, cold_dst))
				{
					s_win_lo += align(total);
				}
				else
					main_dst = nullptr;
			}
			if (!main_dst)
			{
				// Whole, in windows of its own: the current one if untouched, else from the next.
				const size_t need = (align(total) + W - 1) / W * W;
				u8* at = (s_win_lo == s_win_end - W && s_win_hi == s_win_end) ? s_win_lo : s_win_end;
				if (static_cast<size_t>(s_chunk_end - at) < need)
				{
					if (!NewChunk())
						return false;
					at = s_win_lo;
				}
				main_dst = at;
				cold_dst = at + main_end;
				if (!Relocate(start, total, main_end, main_dst, cold_dst))
					pxFailRel("EE2: a block's code does not reach from its new place");
				s_win_lo = at + need;
				s_win_end = s_win_hi = s_win_lo + W;
				if (s_win_end > s_chunk_end)
					s_win_lo = s_win_hi = s_win_end = s_chunk_end;
			}
			b.code = main_dst;
			b.code_size = main_end;
			b.cold = cold_dst;
			b.cold_size = cold;
			return true;
		}

		// A block's code offset (the main line, then the cold part) to its address.
		u8* At(const Block& b, u32 off)
		{
			return off < b.code_size ? const_cast<u8*>(static_cast<const u8*>(b.code)) + off :
			                           const_cast<u8*>(static_cast<const u8*>(b.cold)) + (off - b.code_size);
		}

		bool EmitOnce(Block& b);
		bool Emit(Block& b)
		{
			s_raw_br = RawBrOn();
			return EmitOnce(b);
		}
		bool EmitOnce(Block& b)
		{
			// Each builder emits into its own chunk of the region.
			if (s_chunk_epoch != s_epoch.load(std::memory_order_relaxed) || !s_scratch)
				if (!NewChunk())
					return false;
			if (s_stubs_at != s_chunk_stubs)
			{
				EmitStubs(s_chunk_stubs);
				s_stubs_at = s_chunk_stubs;
			}
			armSetAsmPtr(s_scratch, kScratch, nullptr);
			u8* const start = armStartBlock();
			s_block_start = start;
			s_marks.clear();
			s_cold_now = false;
			Mark(kCatOther);
			s_new_links.clear();
			s_new_faults.clear();
			s_new_bl.clear();
			s_learn_build = s_learn_override >= 0 ? s_learn_override != 0 : HotOn() && !b.manual && !Learned(b.start);
			b.learn_build = s_learn_build;
			s_slot_handler = false;
			s_block_raises = false;
			s_px = s_px_override >= 0 ? PageXOf(static_cast<u32>(s_px_override)) :
			       (PxOn() && PinOn() && !b.manual && PxCount() > 0) ? PageExtras(b.start) : PageX{};
			s_px_page = (b.start & 0x1FFFFFFF) >> 12;
			b.px_sig = s_px.sig;
			AllocReset();
			// The entry from anywhere but a link inside the page: the extras in.
			for (int i = 0; i < s_px.n; i++)
				ELdr(kPoolRegs[kPinned + i], Gpr(s_px.g[i]));
			b.thunk = static_cast<u32>(armGetCurrentCodePointer() - start);
			a64::Label entry;
			EBind(&entry);
			s_entry = (Off() & 512) || b.manual ? nullptr : &entry; // manual: words checked at every entry
			b.heat = ~0u;
			if (s_heat_override >= 0 ? s_heat_override != 0 : (ZoneOn() && !s_zone_build && !b.manual))
			{
				b.heat = NewCounter(); // its entries, loops back to the entry included
				CountSide(b.heat);
			}
			s_entry_pc = b.start;
			FindSpin(b);

			a64::Label exit;
			EmitBody(b, exit);
			EBind(&exit);
			JumpTo(s_exit);
			const u32 main_end = static_cast<u32>(armGetCurrentCodePointer() - start);
			s_data_words.clear();
			for (size_t i = 0; i < s_cold.size(); i++) // a side path may add more
			{
				std::function<void()> f = std::move(s_cold[i]);
				f();
			}
			s_cold.clear();
			// The lazy side paths' entries: a call of the trap (lazy) or a branch
			// to the path (full), three words each.
			auto full_path = [](size_t k) { return s_emit_full || (k < s_full_paths.size() && s_full_paths[k]); };
			for (size_t k = 0; k < s_lazy.size(); k++)
			{
				const LazyCold& c = s_lazy[k];
				s_cold_now = true;
				Mark(c.cat);
				for (a64::Label* e : c.entries)
				{
					EBind(e);
					if (full_path(k))
					{
						a64::Label* const inner = NewLabel();
						s_inner[e] = inner;
						EB(inner);
						armAsm->dci(0xD503201Fu);
						armAsm->dci(0xD503201Fu);
					}
					else
					{
						armAsm->bl((s_trap - armGetCurrentCodePointer()) / 4);
						s_data_words.push_back(static_cast<u32>(armGetCurrentCodePointer() - start));
						armAsm->dci(b.start);
						armAsm->dci(PathFullOn() ? static_cast<u32>(k + 1) : 0u); // which side path (0: all)
					}
				}
			}
			b.prefix = static_cast<u32>(armGetCurrentCodePointer() - start);
			for (size_t k = 0; k < s_lazy.size(); k++)
				if (full_path(k))
				{
					s_cold_now = true;
					Mark(s_lazy[k].cat);
					s_lazy[k].f();
				}
			s_lazy.clear();
			s_inner.clear();
			s_cold_now = false;

			const u32 total = static_cast<u32>(armEndBlock() - start);
			if (s_raw_br && total > 32 * 1024 - 64)
			{
				// Too long for the plain branches' range: the vixl way.
				s_new_links.clear();
				s_new_bl.clear();
				s_new_faults.clear();
				s_labels.clear();
				armSetAsmPtr(nullptr, 0, nullptr);
				s_entry = nullptr;
				s_raw_br = false;
				const bool ok = EmitOnce(b);
				s_raw_br = RawBrOn();
				return ok;
			}
			// The tables are the EE thread's: Install registers these.
			b.plinks.clear();
			for (const PendingLink& l : s_new_links)
				b.plinks.push_back({static_cast<u32>(l.site), static_cast<u32>(l.cold->GetLocation()), l.target, l.sig});
			s_new_links.clear();
			b.blearn = std::move(s_new_bl);
			s_new_bl.clear();
			b.pfaults.clear();
			for (const PendingFault& f : s_new_faults)
				b.pfaults.push_back({static_cast<u32>(f.site), static_cast<u32>(f.vm->GetLocation())});
			s_new_faults.clear();
			s_labels.clear();
			armSetAsmPtr(nullptr, 0, nullptr);
			s_entry = nullptr;
			return Place(b, start, total, main_end);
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
			return Ee2Prop("debug.armsx2.ee2", v) > 0 && v[0] == '1';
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
			return Ee2Prop("debug.armsx2.eeint", v) > 0 && (v[0] == '1' || v[0] == '2');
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
			return Enabled() || (Ee2Prop("debug.armsx2.eeint", v) > 0 && v[0] == '2');
		}();
		return s_on;
#else
		return Enabled();
#endif
	}

	namespace
	{
		// On the EE thread: the built block into the tables, its links made,
		// unless the code was dropped meanwhile or its words have changed.
		// Whether Install takes the block: built in this code epoch, its pages not
		// gone manual and its words as in memory (`mark`: the pages it lies on are
		// counted from now on, as Install's own look does).
		bool Installable(const Block* b, bool mark)
		{
			if (!b || b->epoch != s_epoch)
				return false;
			if (!b->manual)
			{
				const vtlb_ProtectionMode mode = mmap_GetRamPageInfo(b->phys);
				if (mode == ProtMode_Manual)
					return false; // the page went manual meanwhile: build it again
				if (mark && (mode == ProtMode_None || mode == ProtMode_Write))
					mmap_MarkCountedRamPage(b->phys);
				for (const Block* s = b; s; s = s->cont.get())
				{
					if ((s->start >> 12) != (b->start >> 12))
					{
						const u32 sphys = s->start & 0x1FFFFFFF;
						const vtlb_ProtectionMode smode = mmap_GetRamPageInfo(sphys);
						if (smode == ProtMode_Manual)
							return false;
						if (mark && (smode == ProtMode_None || smode == ProtMode_Write))
							mmap_MarkCountedRamPage(sphys);
					}
					if (!s->xslot)
						continue;
					const u32 xphys = s->xslot & 0x1FFFFFFF;
					const vtlb_ProtectionMode xmode = mmap_GetRamPageInfo(xphys);
					if (xmode == ProtMode_Manual)
						return false;
					if (mark && (xmode == ProtMode_None || xmode == ProtMode_Write))
						mmap_MarkCountedRamPage(xphys);
				}
				size_t at = 0;
				for (const auto& r : b->check_at)
				{
					if (vtlb_memSafeCmpBytes(r.first, b->check.data() + at, r.second * 4) != 0)
						return false; // written since the scan (the page is watched from now on)
					at += r.second;
				}
			}
			return true;
		}
		// A trap's rebuild that Install would not take (its page changed since the
		// old block was built): the code for the old block's side path all the same,
		// with its fault sites, out of the tables, freed with the graveyard at
		// RunLoop like the block it stands in for. Its links go through the dispatch.
		Block* Detach(std::unique_ptr<Block> b)
		{
			for (const auto& f : b->pfaults)
				s_fault_sites[reinterpret_cast<uptr>(At(*b, f.first))] = reinterpret_cast<uptr>(At(*b, f.second));
			b->plinks.clear();
			b->pfaults.clear();
			b->blearn.clear();
			Block* const raw = b.get();
			s_graveyard.push_back(std::move(b));
			return raw;
		}
		Block* Install(std::unique_ptr<Block> b)
		{
			if (!Installable(b.get(), true))
				return nullptr;
			const u32 start = b->start;
			const bool replaces = s_blocks.count(start) != 0; // an upgrade or a trap's rebuild: indexed already
			if (replaces)
				Drop(start);
			b->succ.clear();
			for (const Block::PLink& l : b->plinks)
				if (std::find(b->succ.begin(), b->succ.end(), l.target) == b->succ.end())
					b->succ.push_back(l.target);
			for (const Block::PLink& l : b->plinks)
			{
				u8* const site = At(*b, l.site);
				s_links[l.target].push_back({site, At(*b, l.cold), l.sig});
				auto it = s_blocks.find(l.target);
				if (it != s_blocks.end() && Linkable(*it->second))
					if (const void* d = LinkDest(l.sig, *it->second))
						Patch(site, d);
			}
			for (const auto& f : b->pfaults)
				s_fault_sites[reinterpret_cast<uptr>(At(*b, f.first))] = reinterpret_cast<uptr>(At(*b, f.second));
			Perf::ee.RegisterKey(b->code, b->code_size, "EE2_", start);
			if (b->cold_size)
				Perf::ee.RegisterKey(b->cold, b->cold_size, "EE2c_", start);
			if (Off() & 0x10000)
			{
				DumpBlock(*b, static_cast<const u8*>(b->code), b->code_size);
				if (b->cold_size)
					DumpBlock(*b, static_cast<const u8*>(b->cold), b->cold_size, b->code_size);
			}
			b->plinks.clear();
			b->pfaults.clear();
			if (!b->blearn.empty())
				s_blearning.push_back({b->start, b->code, 0, std::move(b->blearn)});
			b->blearn.clear();
			Block* raw = b.get();
			s_first_seq.try_emplace(start, static_cast<u32>(s_first_seq.size())); // the EE thread's
			if (auto old = s_blocks.find(start); old != s_blocks.end() && old->second)
				HeatRecDrop(old->second.get());
			if (HeatListOn() && raw->heat != ~0u && !raw->zone && raw->code)
			{
				raw->heat_rec = static_cast<u32>(s_heat_recs.size());
				s_heat_recs.push_back({start, raw->heat, raw->heat_seen, raw});
			}
			s_blocks[start] = std::move(b);
			LinkIncoming(*raw);
			{
				// Every page the block's words lie on (a replacement may cover others).
				auto index = [start](u32 pc) {
					auto add = [start](std::vector<u32>& v) {
						if (std::find(v.begin(), v.end(), start) == v.end())
							v.push_back(start);
					};
					add(s_by_vpage[pc >> 12]);
					add(s_by_ppage[(pc & 0x1FFFFFFF) >> 12]);
				};
				if (!replaces)
				{
					s_by_vpage[start >> 12].push_back(start);
					s_by_ppage[raw->phys >> 12].push_back(start);
				}
				for (const Block* s = raw; s; s = s->cont.get())
				{
					if ((s->start >> 12) != (start >> 12))
						index(s->start);
					if (s->xslot)
						index(s->xslot);
				}
			}
			return raw;
		}

		// Built and installed here, on the EE thread.
		Block* Build(u32 start, u32 budget)
		{
			std::unique_ptr<Block> b;
			{
				std::shared_lock<std::shared_mutex> lk(s_code_mu);
				b = BuildCode(start, budget);
			}
			if (!b && s_region_full)
			{
				DropAllCode(); // code cache full: start over (the trap's own block is never returned to)
				std::shared_lock<std::shared_mutex> lk(s_code_mu);
				b = BuildCode(start, budget);
			}
			return Install(std::move(b));
		}

		// The hot zone's placement state: the EE thread's own chunk state is
		// swapped for it while zone blocks are emitted (its own chunk, with its
		// own stubs next to the hot code).
		struct PlaceState
		{
			u8 *scratch = nullptr, *win_lo = nullptr, *win_hi = nullptr, *win_end = nullptr, *chunk_end = nullptr;
			u8 *chunk_stubs = nullptr, *stubs_at = nullptr;
			u32 chunk_epoch = ~0u;
			const u8 *exit = nullptr, *exit_pinned = nullptr, *dispatch = nullptr, *pc_dispatch = nullptr, *pc_event = nullptr;
			const u8 *pc_exit = nullptr, *taken_c = nullptr, *trap = nullptr, *vu_mat = nullptr;
		};
		PlaceState s_zone_state;
		void SwapPlace(PlaceState& z)
		{
			std::swap(z.scratch, s_scratch);
			std::swap(z.win_lo, s_win_lo);
			std::swap(z.win_hi, s_win_hi);
			std::swap(z.win_end, s_win_end);
			std::swap(z.chunk_end, s_chunk_end);
			std::swap(z.chunk_stubs, s_chunk_stubs);
			std::swap(z.stubs_at, s_stubs_at);
			std::swap(z.chunk_epoch, s_chunk_epoch);
			std::swap(z.exit, s_exit);
			std::swap(z.exit_pinned, s_exit_pinned);
			std::swap(z.dispatch, s_dispatch);
			std::swap(z.pc_dispatch, s_pc_dispatch);
			std::swap(z.pc_event, s_pc_event);
			std::swap(z.pc_exit, s_pc_exit);
			std::swap(z.taken_c, s_taken_c);
			std::swap(z.trap, s_trap);
			std::swap(z.vu_mat, s_vu_mat);
		}
		// Built into the zone, on the EE thread.
		// The zone's place (s_zone_state) is one thread's at a time: the zone
		// job's builder, or the EE thread's trap rebuild of a zone block.
		std::mutex s_zone_mu;
		bool ZoneAwayOn() { return !(Off3() & 16); }
		void ZoneJobRun(std::vector<std::pair<u32, u32>> job)
		{
			for (const auto& [start, budget] : job)
			{
				std::unique_ptr<Block> blk;
				{
					std::lock_guard<std::mutex> zl(s_zone_mu);
					SwapPlace(s_zone_state);
					s_zone_build = true;
					blk = BuildShared(start, nullptr, budget);
					s_zone_build = false;
					SwapPlace(s_zone_state);
				}
				if (!blk)
					continue; // the region full (the EE thread starts over) or nothing there
				blk->zone = true;
				blk->upgrade = true; // in place of the counted one
				std::lock_guard<std::mutex> lk(s_ready_mu);
				s_ready.push_back(std::move(blk));
				s_ready_any.store(true, std::memory_order_release);
			}
			s_zone_busy.store(false, std::memory_order_release);
		}
		Block* BuildZone(u32 start, u32 budget)
		{
			std::lock_guard<std::mutex> zl(s_zone_mu);
			SwapPlace(s_zone_state);
			s_zone_build = true;
			Block* const nb = Build(start, budget);
			s_zone_build = false;
			SwapPlace(s_zone_state);
			if (nb)
				nb->zone = true;
			return nb;
		}

		// A trap's rebuild (s_freeze set): built from the old block's words, then
		// installed if its pages are as they were, else kept out of the tables
		// (Detach) for the one run that needs its side path.
		Block* RebuildFrozen(u32 pc, u32 budget, bool zone)
		{
			std::unique_lock<std::mutex> zl(s_zone_mu, std::defer_lock);
			if (zone)
				zl.lock();
			if (zone)
			{
				SwapPlace(s_zone_state);
				s_zone_build = true;
			}
			std::unique_ptr<Block> b;
			{
				std::shared_lock<std::shared_mutex> lk(s_code_mu);
				b = BuildCode(pc, budget);
			}
			if (!b && s_region_full)
			{
				DropAllCode(); // code cache full: start over (the trap's own block is never returned to)
				std::shared_lock<std::shared_mutex> lk(s_code_mu);
				b = BuildCode(pc, budget);
			}
			Block* nb = nullptr;
			if (b)
				nb = Installable(b.get(), false) ? Install(std::move(b)) : Detach(std::move(b));
			if (zone)
			{
				s_zone_build = false;
				SwapPlace(s_zone_state);
				if (nb)
					nb->zone = true;
			}
			return nb;
		}


		// The arbiter's order, built a few at a time from RunLoop.
		std::vector<u32> s_zone_q;
		size_t s_zone_pos = 0;
		uint s_zone_at = 0; // g_FrameCount of the last look
		u32 s_zone_rounds = 0;
		void ZoneBuildSome()
		{
			for (int n = 0; n < 48 && s_zone_pos < s_zone_q.size(); n++)
			{
				const u32 start = s_zone_q[s_zone_pos++];
				auto it = s_blocks.find(start);
				if (it == s_blocks.end() || it->second->zone || it->second->manual)
					continue;
				const u32 budget = it->second->budget ? it->second->budget : kMaxSuperInsts;
				BuildZone(start, budget);
			}
			if (s_zone_pos >= s_zone_q.size())
			{
				s_zone_q.clear();
				s_zone_pos = 0;
			}
		}

		// On the EE thread: the queue as one job for the garland.
		bool ZoneHandOff()
		{
			if (!ZoneAwayOn() || !BgOn() || !s_bg_started || s_bg_count < 2)
				return false;
			std::vector<std::pair<u32, u32>> job;
			job.reserve(s_zone_q.size() - s_zone_pos);
			for (; s_zone_pos < s_zone_q.size(); s_zone_pos++)
			{
				const u32 start = s_zone_q[s_zone_pos];
				auto it = s_blocks.find(start);
				if (it == s_blocks.end() || it->second->zone || it->second->manual)
					continue;
				job.push_back({start, it->second->budget ? it->second->budget : kMaxSuperInsts});
			}
			s_zone_q.clear();
			s_zone_pos = 0;
			if (job.empty())
				return true;
			s_zone_busy.store(true, std::memory_order_relaxed);
			{
				std::lock_guard<std::mutex> lk(s_q_mu);
				QueueEpoch();
				s_zone_job = std::move(job);
				s_ahead.push_back({0, 0, 0, 3});
			}
			s_bg.seq.fetch_add(1, std::memory_order_seq_cst);
			WakeBuilders(true);
			return true;
		}


		// Every 15 emulated frames (EE thread, from LearnTickWork: the same on
		// every host, however fast it runs): the blocks outside
		// the zone that ran most since the last look go into it, chained so a
		// block is followed by the hottest one it passes to.
		void ZoneTick()
		{
			const uint now = g_FrameCount;
			if (!ZoneOn() || !s_zone_q.empty() || s_zone_busy.load(std::memory_order_acquire) || (now - s_zone_at < 15 && now >= s_zone_at))
				return;
			s_zone_at = now;
			std::unordered_set<u32> learning;
			for (const BLearning& l : s_blearning)
				learning.insert(l.start);
			struct Cand
			{
				u32 start, d;
				const Block* b;
			};
			std::vector<Cand> c;
			u64 total = 0;
			if (HeatListOn())
				for (HeatRec& h : s_heat_recs)
				{
					const u32 v = s_bcnt[h.heat];
					const u32 d = v - h.seen;
					h.seen = v;
					if (!d || learning.count(h.start))
						continue;
					total += d;
					c.push_back({h.start, d, h.b});
				}
			else
			for (auto& kv : s_blocks)
			{
				Block* const b = kv.second.get();
				if (b->heat == ~0u || b->zone || !b->code)
					continue;
				const u32 v = s_bcnt[b->heat];
				const u32 d = v - b->heat_seen;
				b->heat_seen = v;
				if (!d || learning.count(kv.first))
					continue;
				total += d;
				c.push_back({kv.first, d, b});
			}
			std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.d > b.d; });
			std::unordered_map<u32, size_t> pick; // start -> index in c
			u64 cum = 0;
			const size_t max_pick = WideZoneOn() ? 12000 : 3000;
			const u64 share = WideZoneOn() ? 999 : 980;
			for (size_t i = 0; i < c.size() && i < max_pick; i++)
			{
				if (c[i].d < 8 || cum * 1000 >= total * share)
					break;
				cum += c[i].d;
				pick[c[i].start] = i;
			}
			if (pick.empty())
				return;
			std::vector<bool> placed(c.size(), false);
			std::vector<u32> chain_of; // the chain each queued block is in
			u32 chains = 0;
			size_t next_hot = 0;
			for (;;)
			{
				while (next_hot < c.size() && (placed[next_hot] || !pick.count(c[next_hot].start)))
					next_hot++;
				if (next_hot >= c.size())
					break;
				size_t cur = next_hot;
				chains++;
				for (;;)
				{
					placed[cur] = true;
					s_zone_q.push_back(c[cur].start);
					chain_of.push_back(chains);
					if (ZoneByHeatOnly())
						break;
					size_t best = ~size_t{0};
					for (u32 t : c[cur].b->succ)
					{
						auto it = pick.find(t);
						if (it != pick.end() && !placed[it->second] && (best == ~size_t{0} || c[it->second].d > c[best].d))
							best = it->second;
					}
					if (best == ~size_t{0})
						break;
					cur = best;
				}
			}
			if (FirstBuildOrderOn())
			{
				// Whole chains in the order of each chain's first built block (the heat
				// counter's index, given at first build): blocks that run in the same
				// part of a frame were first built close in time, so they end up on the
				// same pages. Hottest-first scattered them over many pages: the iTLB
				// missed 1.6x more than the old EE on the device (2026-12-14).
				std::unordered_map<u32, u32> heat_of;
				for (const Cand& x : c)
					heat_of[x.start] = FirstSeqOn() ? FirstSeq(x.start) : x.b->heat;
				std::vector<u32> chain_key(chains + 1, ~0u);
				for (size_t i = 0; i < s_zone_q.size(); i++)
					chain_key[chain_of[i]] = std::min(chain_key[chain_of[i]], heat_of[s_zone_q[i]]);
				std::vector<size_t> idx(s_zone_q.size());
				for (size_t i = 0; i < idx.size(); i++)
					idx[i] = i;
				std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return chain_key[chain_of[a]] < chain_key[chain_of[b]]; });
				std::vector<u32> q;
				for (size_t i : idx)
					q.push_back(s_zone_q[i]);
				s_zone_q.assign(q.begin(), q.end());
			}
			s_zone_pos = 0;
			s_zone_rounds++;
			if (s_zone_rounds <= 8 || (s_zone_rounds & 63) == 0)
				Console.WriteLn(fmt::format("EE2 zone: round {} frame {}: {} of {} counted blocks in ({} of {} entries)",
					s_zone_rounds, now, s_zone_q.size(), c.size(), cum, total));
		}

		void DropAllCode()
		{
			std::unique_lock<std::shared_mutex> lk(s_code_mu); // not while a builder emits
			s_zone_q.clear();
			s_zone_pos = 0;
			for (auto& kv : s_blocks)
				s_graveyard.push_back(std::move(kv.second));
			s_blocks.clear();
			s_heat_recs.clear();
			s_links.clear(); // the code they patch is gone
			ClearRet();
			{
				std::lock_guard<std::mutex> lk(s_px_mu);
				s_pagex.clear();
			}
			s_blearning.clear(); // the verdicts and the learned starts stay: built again with them, no counters
			s_fault_sites.clear();
			ClearCache();
			s_by_vpage.clear();
			s_by_ppage.clear();
			s_region_next = RegionStart();
			s_epoch++;
		}
	} // namespace

	void Reset()
	{
		std::unique_lock<std::shared_mutex> lk(s_code_mu);
		EmitStubs();
		if (CountNearOn() && s_bcnt == s_bcnt_static)
			s_bcnt = reinterpret_cast<u32*>(SysMemory::GetEE2Rec() + kStubBytes); // before any build: the code holds its address
		s_region_next = RegionStart();
		s_epoch++;
		for (auto& kv : s_blocks)
			s_graveyard.push_back(std::move(kv.second));
		s_blocks.clear();
		s_heat_recs.clear();
		s_links.clear(); // the code is gone: nothing may be patched there again
		ClearRet();
		s_blearning.clear();
		s_relearn.clear();
		{
			std::lock_guard<std::mutex> lk(s_hot_mu);
			s_hot.clear();
			s_learned.clear();
		}
		s_hot_crc = 0; // the game's verdicts in again before its first block (RunLoop)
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
			std::lock_guard<std::mutex> lk(s_px_mu);
			s_pagex.erase(p & 0x1FFFF); // counted again from the new words
		}
	}

	static thread_local bool t_ee_thread = false;
	static void UnlinkPageIndex(const std::unordered_map<u32, std::vector<u32>>& index, u32 page)
	{
		const auto it = index.find(page);
		if (it != index.end())
			for (const u32 start : it->second)
				Unlink(start);
	}

	void Clear(u32 addr, u32 size_words)
	{
		// On the EE thread with no builder elsewhere: the blocks on those pages
		// unlinked now (links do not test the pending flag); dropped in RunLoop.
		if (t_ee_thread && size_words && BgMode() != 1)
		{
			const u32 first = addr >> 12, last = (addr + size_words * 4 - 1) >> 12;
			for (u32 p = first; p <= last; p++)
			{
				UnlinkPageIndex(s_by_vpage, p);
				UnlinkPageIndex(s_by_ppage, p);
			}
		}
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

	s8 s_compiled_rate = 0;

	// The branch sides' verdicts, every 256th event test: a block whose first
	// branch has been through 64 times (or that has waited 64 looks) has each of
	// its branches judged (99 in 100 one way: that side hot) and is built again.
	// The work behind LearnTick: its own function, so the every-event-test
	// call is a counter and a return (no frame, no stack guard).
	__attribute__((noinline)) static void LearnTickWork();
	void LearnTick()
	{
		static u32 tick = 0;
		if (++tick & 255) [[likely]]
			return;
		LearnTickWork();
	}
	static void LearnTickWork()
	{
		ZoneTick();
		if (s_blearning.empty())
			return;
		for (size_t i = 0; i < s_blearning.size();)
		{
			BLearning& l = s_blearning[i];
			auto it = s_blocks.find(l.start);
			const bool live = it != s_blocks.end() && it->second->code == l.code;
			const u32 n0 = s_bcnt[l.br[0].tk] + s_bcnt[l.br[0].nt];
			l.age++;
			if (live && n0 < 64 && l.age < 64)
			{
				i++;
				continue;
			}

			if (live)
			{
				// Built again only when it is hot; a cold block keeps its
				// counters (it hardly runs).
				bool change = false;
				{
					std::lock_guard<std::mutex> lk(s_hot_mu);
					for (const Block::BLearn& k : l.br)
					{
						const u64 tk = s_bcnt[k.tk], nt = s_bcnt[k.nt];
						if (tk + nt < 32)
							continue; // too few to tell
						const u8 h = tk * 100 >= (tk + nt) * 99 ? 2 : nt * 100 >= (tk + nt) * 99 ? 1 : 0;
						s_hot[k.bpc] = h;
						change |= h != 0;
					}
					s_learned.insert(l.start);
				}
				s_hot_unsaved++;
				(void)change;
				if (n0 >= 32) // warm or hot: without the counters (branches judged where there were enough runs)
				{
					s_relearn.push_back(l.start);
				}
			}
			l = std::move(s_blearning.back());
			s_blearning.pop_back();
		}
		u64 now, freq;
		__asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
		__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
		SaveHotSoon(now, freq);
	}

	void RunLoop()
	{
		t_ee_thread = true;
		for (;;)
		{
			if (s_pending_any.load(std::memory_order_acquire))
				ApplyPendingClears();
			if (!s_graveyard.empty())
				s_graveyard.clear();
			InstallReady();
			if (!s_relearn.empty())
			{
				std::vector<u32> again;
				again.swap(s_relearn);
				if (BgMode() == 2)
				{
					{
						std::lock_guard<std::mutex> lk(s_q_mu);
						QueueEpoch();
						for (u32 pc : again)
							s_ahead.push_front({pc, kAheadDepth, kMaxSuperInsts, 2});
					}
					s_bg.seq.fetch_add(1, std::memory_order_seq_cst);
					WakeBuilders(true);
				}
				else
					for (u32 pc : again)
						if (s_blocks.count(pc))
						{
							Build(pc);
						}
			}
			if (!s_zone_q.empty())
			{
				if (!ZoneHandOff())
					ZoneBuildSome();
			}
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
			if (g_ee2Ctx.cycle_rate != s_compiled_rate)
			{
				s_compiled_rate = g_ee2Ctx.cycle_rate; // compiled into the branch tails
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
			if (CompactCacheOn())
			{
				// The dispatcher's word first: no Block read (the cache holds only
				// entries good for the scale in force: ClearCache above).
				const CacheEntry8 e = s_cache8[CacheIndex(cpuRegs.pc)];
				if (e.pc == cpuRegs.pc && e.off)
				{
					reinterpret_cast<void (*)(const void*)>(const_cast<u8*>(s_enter))(SysMemory::GetEE2Rec() + e.off);
					continue;
				}
			}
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
