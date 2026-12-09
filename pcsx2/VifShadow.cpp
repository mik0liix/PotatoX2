// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Bench, step 1 of the VIF1 "garland" stage (debug.armsx2.vifshadow=1).
// At the start of a VIF1 DMA the whole transfer is parsed ahead: the DMA tag chain is walked exactly as
// hwDmacSrcChainWithStack does it and the VIF code stream (TTE words and data chunks, in order) is split into
// commands with the same size rules the handlers use. This is what a separate stage would do on its own core.
// While the real transfer runs, EE checks every VIF1 code it reads against this list. Nothing is changed.

#include "Common.h"
#include "Vif.h"
#include "Vif_Dma.h"
#include "Vif_Unpack.h"
#include "VifShadow.h"
#include "MTVU.h"

#include "GS/GSLittleStage.h"
#include "common/Threading.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#ifdef __ANDROID__
#include <sched.h>
#include <sys/system_properties.h>
#endif

namespace
{
	struct Rec
	{
		const u32* p; // nullptr: a TTE word (EE reads it from a copy of the tag)
		u32 code;
	};

	std::vector<Rec> s_recs;
	size_t s_pos = 0;
	bool s_live = false;
	int s_on = -1;

	// Stage: the DMA's data chunks in stream order (main RAM ones only) and where their copy goes.
	struct Chunk
	{
		const u8* src; // nullptr: TTE words (tte[]) or a piece that is not staged (gap)
		u32 bytes;
		u32 off;
		u32 tte[2];
		bool gap;
	};
	std::vector<Chunk> s_chunks;
	u32 s_stage_bytes = 0;
	size_t s_cursor = 0;
	bool s_stage_live = false;
	int s_stage_on = -1;
	constexpr u32 kSlots = 8;
	constexpr u32 kSlotBytes = 4u << 20;
	std::unique_ptr<u8[]> s_arena;
	u8* s_slot = nullptr;
	u32 s_gen = 0;           // last DMA given a slot
	bool s_gen_open = false; // its release not yet sent
	std::atomic<u32> s_released{0};
	std::atomic<const u8*> s_ready_slot{nullptr}; // slot of the newest gen
	std::atomic<const u8*> s_ready_end{nullptr};  // stage has written [slot, ready_end) of it

	// Pre-unpack: per slot, the unpacks the stage has already turned into VU vectors (one qword per VU write),
	// in stream order. Only unmasked unpacks; MTVU checks every parameter before using one.
	struct Entry
	{
		const u8* raw; // the unpack's data in the slot (= the address EE sends to MTVU)
		u32 out_off;   // its vectors in the slot's conv buffer
		u16 num;
		u8 upk, usn, cl, wl;
	};
	constexpr u32 kMaxEntries = 32768;
	constexpr u32 kConvBytes = 8u << 20;
	struct SlotInfo
	{
		std::unique_ptr<Entry[]> e;
		std::unique_ptr<u8[]> conv;
		std::atomic<u32> ready{0}; // entries [0, ready) are written
		u32 cursor = 0;            // MTVU's position
	};
	SlotInfo s_si[kSlots];
	bool s_convert = false; // this DMA starts on a command boundary: its stream can be parsed from the start
	u8 s_conv_cl = 0, s_conv_wl = 0;
	int s_preunpack = -1;

	void NoteChunk(const u32* p, u32 words)
	{
		const u8* b = reinterpret_cast<const u8*>(p);
		if (b < eeMem->Main || b + words * 4 > eeMem->Main + Ps2MemSize::ExposedRam)
		{
			s_chunks.push_back({nullptr, words * 4, 0, {}, true}); // scratchpad / zero page: normal copy path
			return;
		}
		s_chunks.push_back({b, words * 4, s_stage_bytes, {}, false});
		s_stage_bytes += words * 4;
	}
	void NoteTte(const u32* tag)
	{
		s_chunks.push_back({nullptr, 8, 0, {tag[2], tag[3]}, false});
	}

	// Parser state.
	u32 s_left = 0; // payload words still to skip
	u8 s_cl = 0, s_wl = 0;
	bool s_bad = false;

	const u32* ShAddr(u32 addr)
	{
		if (DMA_TAG(addr).SPR)
			return reinterpret_cast<const u32*>(&eeMem->Scratch[addr & 0x3ff0]);
		const u32 raw = addr;
		addr &= 0x1ffffff0;
		if (addr < Ps2MemSize::ExposedRam)
			return reinterpret_cast<const u32*>(&eeMem->Main[addr]);
		if (addr < 0x10000000)
			return reinterpret_cast<const u32*>(eeMem->ZeroRead); // same as dmaGetAddr
		if (addr < 0x10004000)
			return reinterpret_cast<const u32*>(&eeMem->Scratch[addr & 0x3ff0]);
		static int logged = 0;
		if (logged++ < 4)
			Console.Warning("VifShadow: unknown DMA address %08x", raw);
		return nullptr;
	}

	u32 PayloadOf(u32 code, u8& s_cl, u8& s_wl, bool& s_bad);
	u32 Payload(u32 code) { return PayloadOf(code, s_cl, s_wl, s_bad); }
	u32 PayloadOf(u32 code, u8& s_cl, u8& s_wl, bool& s_bad)
	{
		const u32 c = (code >> 24) & 0x7f;
		switch (c)
		{
			case 0x00: case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07:
			case 0x10: case 0x11: case 0x13: case 0x14: case 0x15: case 0x17:
				return 0;
			case 0x01:
				s_cl = static_cast<u8>(code);
				s_wl = static_cast<u8>(code >> 8);
				return 0;
			case 0x20: return 1;
			case 0x30: case 0x31: return 4;
			case 0x4a:
			{
				const u32 num = (code >> 16) & 0xff;
				return num ? num * 2 : 512;
			}
			case 0x50: case 0x51:
			{
				const u32 imm = code & 0xffff;
				return imm ? imm * 4 : 65536 * 4;
			}
			default: break;
		}
		if (c < 0x60 || c == 0x67 || c == 0x77 || c == 0x7b)
		{
			s_bad = true; // unknown code: error stall in the real path
			return 0;
		}
		const u32 gsize = nVifT[c & 0x0f];
		u32 num = (code >> 16) & 0xff;
		if (num == 0)
			num = 256;
		const u32 wl = s_wl ? s_wl : 256;
		if (wl <= s_cl)
			return (num * gsize + 3) / 4;
		const u32 n = s_cl * (num / wl) + std::min<u32>(num % wl, s_cl);
		return (n * gsize + 3) >> 2;
	}

	void Feed(const u32* p, u32 n, bool tte)
	{
		u32 i = 0;
		while (i < n && !s_bad)
		{
			if (s_left)
			{
				const u32 k = std::min(s_left, n - i);
				i += k;
				s_left -= k;
				continue;
			}
			const u32 code = p[i];
			s_recs.push_back({tte ? nullptr : p + i, code});
			if (code >> 31)
			{
				s_bad = true; // VIF IRQ: the transfer stops there
				return;
			}
			s_left = Payload(code);
			i++;
		}
	}

	bool Parse(bool codes)
	{
		if (dmacRegs.ctrl.is_mfifo(true))
			return BenchVifAdd(BV_SHB_MFIFO), false;
		if (!vif1ch.chcr.DIR)
			return BenchVifAdd(BV_SHB_DIR), false;
		if (codes && (vif1.cmd || vif1.irqoffset.enabled))
		{
			BenchVifAdd(BV_SH_CARRY);
			return false;
		}
		s_cl = vif1Regs.cycle.cl;
		s_wl = vif1Regs.cycle.wl;
		s_left = 0;
		s_bad = false;

		u32 qwc = vif1ch.qwc, madr = vif1ch.madr, tadr = vif1ch.tadr, asr0 = vif1ch.asr0, asr1 = vif1ch.asr1;
		u32 asp = vif1ch.chcr.ASP;
		const bool tte = vif1ch.chcr.TTE, tie = vif1ch.chcr.TIE;
		bool done = false;
		if (qwc > 0)
		{
			if (vif1ch.chcr.MOD == CHAIN_MODE)
			{
				const tDMA_TAG t = vif1ch.chcr.tag();
				done = t.ID == TAG_REFE || t.ID == TAG_END || (t.IRQ && tie);
				if (t.ID == TAG_CNT)
					tadr = madr + (qwc << 4); // hwDmacSrcTadrInc
			}
			else
				done = true;
			const u32* p = ShAddr(madr);
			if (!p)
				return BenchVifAdd(BV_SHB_ADDR), false;
			NoteChunk(p, qwc * 4);
			if (codes)
				Feed(p, qwc * 4, false);
		}
		for (int guard = 0; !done && !s_bad; guard++)
		{
			if (guard > 200000)
				return BenchVifAdd(BV_SHB_GUARD), false;
			const u32* tag = ShAddr(tadr);
			if (!tag)
				return BenchVifAdd(BV_SHB_ADDR), false;
			const u32 id = (tag[0] >> 28) & 7, irq = tag[0] >> 31;
			qwc = tag[0] & 0xffff;
			madr = tag[1];
			if (dmacRegs.ctrl.STD == STD_VIF1 && id == TAG_REFS)
				return BenchVifAdd(BV_SHB_REFS), false; // stall control: data follows a producer, not fixed at start
			if (tte)
			{
				NoteTte(tag);
				if (codes)
					Feed(tag + 2, 2, true);
			}
			switch (id)
			{
				case TAG_REFE: tadr += 16; done = true; break;
				case TAG_CNT: tadr += 16; madr = tadr; tadr += qwc << 4; break; // hwDmacSrcTadrInc after the data
				case TAG_NEXT: { const u32 t = madr; madr = tadr + 16; tadr = t; break; }
				case TAG_REF: case TAG_REFS: tadr += 16; break;
				case TAG_CALL:
				{
					const u32 t = madr;
					madr = tadr + 16;
					if (asp == 0) { asr0 = madr + (qwc << 4); asp = 1; }
					else if (asp == 1) { asr1 = madr + (qwc << 4); asp = 2; }
					else done = true;
					tadr = t;
					break;
				}
				case TAG_RET:
					madr = tadr + 16;
					if (asp == 2) { tadr = asr1; asp = 1; }
					else if (asp == 1) { tadr = asr0; asp = 0; }
					else done = true;
					break;
				case TAG_END: madr = tadr + 16; done = true; break;
			}
			if (qwc && !s_bad)
			{
				const u32* p = ShAddr(madr);
				if (!p)
					return BenchVifAdd(BV_SHB_ADDR), false;
				NoteChunk(p, qwc * 4);
				if (codes)
					Feed(p, qwc * 4, false);
			}
			if (tie && irq)
				done = true;
		}
		return true; // s_bad: the list is valid up to and including the code that stops the stream
	}
} // namespace

// The copier: one thread on the little cores (the "garland", GSLittleStage.h), copying each DMA's chunks in order.
static std::mutex s_job_mutex;
static std::condition_variable s_job_cv;
static u32 s_job_post = 0;
static std::atomic<u32> s_job_done{0};
static std::thread s_worker;

// Walks the staged stream like the VIF does and turns each unmasked UNPACK into its VU vectors, with the same
// per-format functions and write loop as the interpreter unpack (_nVifUnpackLoop, mode 0).
static void Convert(u32 si_idx, u8* slot, const std::vector<Chunk>& chunks, u8 cl, u8 wl)
{
	SlotInfo& si = s_si[si_idx];
	u8* const conv = si.conv.get();
	u32 out = 0, n_entries = 0, left = 0;
	bool bad = false;
	for (const Chunk& c : chunks)
	{
		if (c.gap)
			break; // data not staged: the stream cannot be followed past it
		const u32* w = c.src ? reinterpret_cast<const u32*>(slot + c.off) : c.tte;
		const u32 n = c.bytes / 4;
		u32 i = 0;
		while (i < n)
		{
			if (left)
			{
				const u32 k = std::min(left, n - i);
				i += k;
				left -= k;
				continue;
			}
			const u32 code = w[i];
			if (code >> 31)
				return;
			const u32 cmd = (code >> 24) & 0x7f;
			const u8 cur_cl = cl, cur_wl = wl;
			const u32 payload = PayloadOf(code, cl, wl, bad);
			if (bad)
				return;
			// V2-32 and V3-*: the NEON unpack zeroes W depending on where the data sits in its quadword (tested on
			// PS2 hardware, see Vif_UnpackNEON.cpp), which the table functions do not model: left to MTVU.
			const u32 vf = cmd & 0x0f;
			const bool quirky = vf == 0x4 || vf == 0x8 || vf == 0x9 || vf == 0xa;
			if (cmd >= 0x60 && !(cmd & 0x10) && !quirky && c.src && i + 1 + payload <= n && n_entries < kMaxEntries)
			{
				const u32 upk = cmd & 0x1f;
				const u32 usn = (code >> 14) & 1;
				u32 num = (code >> 16) & 0xff;
				if (num == 0)
					num = 256;
				if (out + num * 16 > kConvBytes)
					return;
				const u8* data = reinterpret_cast<const u8*>(w + i + 1);
				const UNPACKFUNCTYPE ft = VIFfuncTable[1][0][usn * 2 * 16 + upk];
				const u32 vsize = nVifT[upk & 0x0f];
				const u32 rwl = cur_wl ? cur_wl : 256;
				const bool fill = cur_cl < rwl;
				u8* dst = conv + out;
				u32 vcl = 0;
				for (u32 k = 0; k < num; k++)
				{
					ft(dst, data);
					dst += 16;
					++vcl;
					if (fill)
					{
						if (vcl <= cur_cl)
							data += vsize;
						else if (vcl == cur_wl)
							vcl = 0;
					}
					else
					{
						data += vsize;
						if (vcl >= cur_wl)
							vcl = 0;
					}
				}
				si.e[n_entries] = {reinterpret_cast<const u8*>(w + i + 1), out, static_cast<u16>(num), static_cast<u8>(upk),
					static_cast<u8>(usn), cur_cl, cur_wl};
				out += num * 16;
				n_entries++;
				si.ready.store(n_entries, std::memory_order_release);
				BenchVifAdd(BV_PU_ENTRY);
				BenchVifAdd(BV_PU_KB, num * 16);
			}
			left = payload;
			i++;
		}
	}
}

static void StageWorker()
{
	Threading::SetNameOfCurrentThread("VIF stage");
#ifdef __ANDROID__
	if (const u64 mask = GSLittleStage::Mask())
	{
		cpu_set_t set;
		CPU_ZERO(&set);
		for (int i = 0; i < 64; i++)
			if (mask & (u64{1} << i))
				CPU_SET(i, &set);
		sched_setaffinity(0, sizeof(set), &set);
	}
#endif
	u32 taken = 0;
	for (;;)
	{
		std::vector<Chunk> chunks;
		u8* slot;
		bool convert;
		u8 cl, wl;
		{
			std::unique_lock lk(s_job_mutex);
			s_job_cv.wait(lk, [&] { return s_job_post != taken; });
			taken = s_job_post;
			// EE does not change these until s_job_done says the raw copy of this job is finished.
			chunks = s_chunks;
			slot = s_slot;
			convert = s_convert;
			cl = s_conv_cl;
			wl = s_conv_wl;
		}
		for (const Chunk& c : chunks)
		{
			if (!c.src)
				continue;
			std::memcpy(slot + c.off, c.src, c.bytes);
			s_ready_end.store(slot + c.off + c.bytes, std::memory_order_release);
		}
		s_job_done.store(taken, std::memory_order_release);
		// The game may now rewrite its memory: everything below reads only the slot.
		if (convert)
			Convert(static_cast<u32>((slot - s_arena.get()) / kSlotBytes), slot, chunks, cl, wl);
	}
}

static void StageClose()
{
	s_stage_live = false;
	if (s_gen_open)
	{
		s_gen_open = false;
		// The game may write the DMA's memory once it ends: the copy has to be complete by then.
		if (s_job_done.load(std::memory_order_acquire) != s_gen)
		{
			const auto t0 = std::chrono::steady_clock::now();
			BenchVifAdd(BV_ST_WAIT);
			while (s_job_done.load(std::memory_order_acquire) != s_gen)
				std::this_thread::yield();
			BenchVifAdd(BV_ST_ENDWAIT_NS, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
											  std::chrono::steady_clock::now() - t0).count()));
		}
		vu1Thread.StageRelease(s_gen);
	}
}

static void StageOpen()
{
	if (!THREAD_VU1 || s_stage_bytes == 0 || s_stage_bytes > kSlotBytes)
		return;
	if (!s_arena)
	{
		s_arena = std::make_unique<u8[]>(static_cast<size_t>(kSlots) * kSlotBytes + 64);
		for (SlotInfo& si : s_si)
		{
			si.e = std::make_unique<Entry[]>(kMaxEntries);
			si.conv = std::make_unique<u8[]>(kConvBytes + 64);
		}
	}
	const auto t0 = std::chrono::steady_clock::now();
	const u32 gen = s_gen + 1;
	// The slot was last used by gen - kSlots: MTVU must be past all of its unpacks.
	if (gen > kSlots && s_released.load(std::memory_order_acquire) < gen - kSlots)
	{
		BenchVifAdd(BV_ST_SLOTWAIT);
		while (s_released.load(std::memory_order_acquire) < gen - kSlots)
			std::this_thread::yield();
	}
	s_gen = gen;
	s_gen_open = true;
	s_slot = s_arena.get() + static_cast<size_t>(gen % kSlots) * kSlotBytes;
	s_ready_end.store(s_slot, std::memory_order_release);
	s_ready_slot.store(s_slot, std::memory_order_release);
	{
		// MTVU is past every unpack of the slot's previous DMA (released above).
		SlotInfo& si = s_si[gen % kSlots];
		si.ready.store(0, std::memory_order_relaxed);
		si.cursor = 0;
	}
	if (s_preunpack < 0)
	{
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		s_preunpack = __system_property_get("debug.armsx2.vifpreunpack", v) > 0 && v[0] == '1';
#else
		s_preunpack = 0;
#endif
	}
	s_convert = s_preunpack > 0 && !vif1.cmd && !vif1.irqoffset.enabled;
	s_conv_cl = vif1Regs.cycle.cl;
	s_conv_wl = vif1Regs.cycle.wl;
	if (!s_worker.joinable())
		s_worker = std::thread(StageWorker);
	{
		std::lock_guard lk(s_job_mutex);
		s_job_post = gen;
	}
	s_job_cv.notify_one();
	s_cursor = 0;
	s_stage_live = true;
	BenchVifAdd(BV_ST_DMA);
	BenchVifAdd(BV_ST_KB, s_stage_bytes);
	BenchVifAdd(BV_ST_NS, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
							  std::chrono::steady_clock::now() - t0).count()));
}

void VifShadowStart()
{
	if (s_on < 0)
	{
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		s_on = __system_property_get("debug.armsx2.vifshadow", v) > 0 && v[0] == '1';
#else
		s_on = 0;
#endif
	}
	if (s_stage_on < 0)
	{
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		s_stage_on = __system_property_get("debug.armsx2.vifstage", v) > 0 && v[0] == '1';
#else
		s_stage_on = 0;
#endif
	}
	StageClose();
	s_live = false;
	if (!s_on && !s_stage_on)
		return;
	const auto t0 = std::chrono::steady_clock::now();
	s_recs.clear();
	s_pos = 0;
	s_chunks.clear();
	s_stage_bytes = 0;
	if (Parse(s_on > 0))
	{
		s_live = s_on > 0;
		BenchVifAdd(BV_SH_DMA);
		BenchVifAdd(BV_SH_CODES, s_recs.size());
		if (s_stage_on)
			StageOpen();
	}
	else
		BenchVifAdd(BV_SH_BAIL);
	BenchVifAdd(BV_SH_NS, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
							  std::chrono::steady_clock::now() - t0).count()));
}

void VifShadowCheck(const u32* p)
{
	if (!s_live || !vif1ch.chcr.STR)
		return;
	if (s_pos < s_recs.size())
	{
		const Rec& r = s_recs[s_pos];
		if ((r.p == nullptr || r.p == p) && r.code == p[0])
		{
			s_pos++;
			BenchVifAdd(BV_SH_MATCH);
			return;
		}
	}
	BenchVifAdd(BV_SH_MISS);
	s_live = false;
	static int logged = 0;
	if (logged++ < 3)
	{
		auto rel = [](const u32* q) -> long { return q ? static_cast<long>(reinterpret_cast<const u8*>(q) - eeMem->Main) : -1; };
		Console.Warning("VifShadow miss at %zu/%zu: EE p=%lx code=%08x bad=%d left=%u chcr=%08x madr=%08x qwc=%x tadr=%08x",
			s_pos, s_recs.size(), rel(p), p[0], s_bad, s_left, vif1ch.chcr._u32, vif1ch.madr, vif1ch.qwc, vif1ch.tadr);
		for (size_t i = 0; i < s_recs.size() && i < 12; i++)
			Console.Warning("VifShadow   rec %zu p=%lx code=%08x", i, rel(s_recs[i].p), s_recs[i].code);
	}
}

void VifShadowEnd()
{
	if (s_live)
	{
		s_live = false;
		BenchVifAdd(s_pos == s_recs.size() ? BV_SH_DONE : BV_SH_SHORT);
	}
	StageClose();
}

static int s_check = -1;
u32 VifStageCheckSum(const u8* p, u32 size)
{
	if (s_check <= 0)
		return 0;
	u32 h = 2166136261u;
	for (u32 i = 0; i < size; i++)
		h = (h ^ p[i]) * 16777619u;
	return h | 1;
}

const u8* VifStageLookup(const u8* data, u32 size)
{
	if (s_check < 0)
	{
#ifdef __ANDROID__
		char v[PROP_VALUE_MAX] = {};
		s_check = __system_property_get("debug.armsx2.vifstagecheck", v) > 0 && v[0] == '1';
#else
		s_check = 0;
#endif
	}
	if (!s_stage_live || (s_on > 0 && !s_live))
		return nullptr;
	for (size_t i = s_cursor; i < s_chunks.size(); i++)
	{
		const Chunk& c = s_chunks[i];
		if (c.src && data >= c.src && data + size <= c.src + c.bytes)
		{
			s_cursor = i;
			const u8* st = s_slot + c.off + (data - c.src);
			if (s_check > 0 && s_ready_end.load(std::memory_order_acquire) >= st + size)
				BenchVifAdd(std::memcmp(st, data, size) == 0 ? BV_STC_EMIT_OK : BV_STC_EMIT_BAD);
			return st;
		}
	}
	BenchVifAdd(BV_ST_MISS);
	return nullptr;
}

void VifStageWaitReady(const u8* p)
{
	// Only the newest slot can still be in the making; older slots were finished before their release.
	const u8* slot = s_ready_slot.load(std::memory_order_acquire);
	if (!slot || p < slot || p >= slot + kSlotBytes)
		return;
	if (s_ready_end.load(std::memory_order_acquire) > p)
		return;
	const auto t0 = std::chrono::steady_clock::now();
	BenchVifAdd(BV_ST_VUWAIT);
	while (s_ready_end.load(std::memory_order_acquire) <= p)
		std::this_thread::yield();
	BenchVifAdd(BV_ST_VUWAIT_NS, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
									 std::chrono::steady_clock::now() - t0).count()));
}

// MTVU: the stage's vectors for the unpack whose data EE sent as p, if it has them and every parameter matches.
static const Entry* FindEntry(const u8* p, const vifStruct& vif, const VIFregisters& regs)
{
	if (!s_arena || p < s_arena.get() || p >= s_arena.get() + static_cast<size_t>(kSlots) * kSlotBytes)
		return nullptr;
	SlotInfo& si = s_si[(p - s_arena.get()) / kSlotBytes];
	const u32 ready = si.ready.load(std::memory_order_acquire);
	// Entries are in stream order, and the stage lays a DMA's data out in stream order: raw only grows.
	while (si.cursor < ready && si.e[si.cursor].raw < p)
		si.cursor++;
	if (si.cursor < ready && si.e[si.cursor].raw == p)
	{
		const Entry& e = si.e[si.cursor];
		si.cursor++;
		if ((static_cast<u32>(vif.cmd) & 0x1f) != e.upk || (vif.cmd & 0x10) || vif.usn != e.usn || vif.cl != 0 || regs.mode != 0 ||
			regs.num != e.num || regs.cycle.cl != e.cl || regs.cycle.wl != e.wl)
		{
			BenchVifAdd(BV_PU_NOMATCH);
			return nullptr;
		}
		return &e;
	}
	BenchVifAdd(si.cursor >= ready ? BV_PU_NOTREADY : BV_PU_NOENTRY);
	return nullptr;
}

// The write loop of _nVifUnpackLoop (addresses, skipping and filling), with the vectors already made.
// compare: check VU memory holds them instead of writing. Returns the address after the last write.
template <bool compare>
static u32 PlaceEntry(const u8* conv, u32 addr, u32 num, const VIFregisters& regs, int& cl, bool& same)
{
	const int skip = (regs.cycle.cl - regs.cycle.wl) * 16;
	const u32 rwl = regs.cycle.wl ? regs.cycle.wl : 256;
	const bool fill = regs.cycle.cl < rwl;
	cl = 0;
	same = true;
	do
	{
		u8* dest = reinterpret_cast<u8*>(VU1.Mem + (addr & 0x3ff0));
		if constexpr (compare)
			same &= std::memcmp(dest, conv, 16) == 0;
		else
			std::memcpy(dest, conv, 16);
		conv += 16;
		addr += 16;
		--num;
		++cl;
		if (fill)
		{
			if (cl > regs.cycle.cl && cl == regs.cycle.wl)
				cl = 0;
		}
		else if (cl >= regs.cycle.wl)
		{
			addr += skip;
			cl = 0;
		}
	} while (num);
	return addr;
}

bool VifStageUnpack(const u8* p, vifStruct& vif, VIFregisters& regs, void (*real_unpack)(void*, VIFregisters&))
{
	const Entry* e = FindEntry(p, vif, regs);
	if (!e)
		return false;
	const u8* conv = s_si[(p - s_arena.get()) / kSlotBytes].conv.get() + e->out_off;
	int cl;
	bool same;
	if (s_check > 0)
	{
		// Bench check: the real unpack, then VU memory must hold exactly the stage's vectors.
		const u32 addr = vif.tag.addr, num = regs.num;
		const VIFregisters before = regs;
		real_unpack(const_cast<u8*>(p), regs);
		PlaceEntry<true>(conv, addr, num, before, cl, same);
		BenchVifAdd(same ? BV_PUC_OK : BV_PUC_BAD);
		static std::atomic<int> logged{0};
		if (!same && logged.fetch_add(1) < 12)
		{
			// First differing qword, in write order.
			const int skip = (before.cycle.cl - before.cycle.wl) * 16;
			const u32 rwl = before.cycle.wl ? before.cycle.wl : 256;
			const bool fill = before.cycle.cl < rwl;
			u32 a2 = addr;
			int c2 = 0;
			for (u32 k = 0; k < num; k++)
			{
				const u32* d = reinterpret_cast<const u32*>(VU1.Mem + (a2 & 0x3ff0));
				const u32* c = reinterpret_cast<const u32*>(conv + k * 16);
				if (std::memcmp(d, c, 16))
				{
					Console.Warning("PU bad upk=%02x usn=%u cl=%u wl=%u num=%u addr=%x k=%u mem=%08x %08x %08x %08x conv=%08x %08x %08x %08x",
						e->upk, e->usn, e->cl, e->wl, num, addr, k, d[0], d[1], d[2], d[3], c[0], c[1], c[2], c[3]);
					break;
				}
				a2 += 16;
				++c2;
				if (fill) { if (c2 > before.cycle.cl && c2 == before.cycle.wl) c2 = 0; }
				else if (c2 >= before.cycle.wl) { a2 += skip; c2 = 0; }
			}
		}
		return true;
	}
	vif.tag.addr = PlaceEntry<false>(conv, vif.tag.addr, regs.num, regs, cl, same);
	vif.cl = cl;
	regs.num = 0;
	BenchVifAdd(BV_PU_PLACE);
	return true;
}

void VifStageReleased(u32 gen)
{
	s_released.store(gen, std::memory_order_release);
}
