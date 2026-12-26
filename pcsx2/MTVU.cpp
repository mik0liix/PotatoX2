// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "EECycleRateSampler.h"
#include "Gif_Unit.h"
#include "MTVU.h"
#include "PerformanceMetrics.h"
#include "VMManager.h"
#include "Vif_Dynarec.h"
#include "common/WaitMap.h"

#include <chrono>

#include <thread>

VU_Thread vu1Thread;

#define MTVU_ALWAYS_KICK 0
#define MTVU_SYNC_MODE 0

// Rounds up a size in bytes for size in u32's
static __fi u32 size_u32(u32 x) { return (x + 3) >> 2; }

#define XXH_INLINE_ALL
#include "xxhash.h"
#include <cstdlib>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
bool vtlb_ZcPin(const void* data, u32 bytes, u64 pin); // vtlb.cpp
static u32 ZcRead(const char* env, const char* prop, u32 dflt)
{
	if (const char* e = std::getenv(env))
		return static_cast<u32>(std::strtoul(e, nullptr, 0));
#ifdef __ANDROID__
	char v[PROP_VALUE_MAX] = {};
	if (__system_property_get(prop, v) > 0)
		return static_cast<u32>(std::strtoul(v, nullptr, 0));
#endif
	return dflt;
}
const bool g_zcOn = ZcRead("DEBUG_ARMSX2_ZC", "debug.armsx2.zc", 1) != 0;
const u32 g_zcMin = ZcRead("DEBUG_ARMSX2_ZCMIN", "debug.armsx2.zcmin", 128); // smaller: copied
// DEBUG_ARMSX2_ZCCHECK: the data's hash when queued, checked when the VU thread reads it.
static const bool s_zcCheck = std::getenv("DEBUG_ARMSX2_ZCCHECK") != nullptr;
static const bool s_zcStat = std::getenv("DEBUG_ARMSX2_ZCSTAT") != nullptr;
const bool VU_Thread::s_zcCheckPublic = s_zcCheck || s_zcStat;
static std::atomic<u64> s_zcChecked, s_zcBad;
static __noinline void ZcCheck(const u32* tail, const void* data, u32 size)
{
	const u64 want = tail[2] | (static_cast<u64>(tail[3]) << 32);
	const bool bad = XXH3_64bits(data, size) != want;
	const u64 n = ++s_zcChecked, b = bad ? ++s_zcBad : s_zcBad.load();
	if ((n & 0xffff) == 0 || (bad && b < 8))
		std::fprintf(stderr, "ZCCHECK checked=%llu bad=%llu\n", (unsigned long long)n, (unsigned long long)b);
}

enum MTVU_EVENT
{
	MTVU_VU_EXECUTE,     // Execute VU program
	MTVU_VU_WRITE_MICRO, // Write to VU micro-mem
	MTVU_VU_WRITE_DATA,  // Write to VU data-mem
	MTVU_VIF_WRITE_COL,  // Write to Vif col reg
	MTVU_VIF_WRITE_ROW,  // Write to Vif row reg
	MTVU_VIF_UNPACK,     // Execute Vif Unpack
	MTVU_NULL_PACKET,    // Go back to beginning of buffer
	MTVU_RESET,
	MTVU_VIF_UNPACK_PTR, // Vif Unpack whose data is in EE RAM (zero copy): [header][ptr lo][ptr hi][hash lo][hash hi]
};
static constexpr u32 kZcTailWords = 4;
static_assert(MTVU_VIF_UNPACK_PTR == VU_Thread::kUnpackPtrPacket);
static_assert(MTVU_VIF_UNPACK == VU_Thread::kUnpackPacket);

// Calls the vif unpack functions from the MTVU thread
static void MTVU_Unpack(void* data, VIFregisters& vifRegs)
{
	u16 wl = vifRegs.cycle.wl > 0 ? vifRegs.cycle.wl : 256;
	bool isFill = vifRegs.cycle.cl < wl;
	if (CanUseVifDynarec())
		dVifUnpack<1>((u8*)data, isFill);
	else
		_nVifUnpack(1, (u8*)data, vifRegs.mode, isFill);
}

#if defined(__aarch64__) || defined(_M_ARM64)
// An UNPACK as it lies in the ring: the fields a VIF1 unpack routine is chosen by, straight from the
// packet, find it in a table of the VU thread's own; the header is then never copied to vif / vifRegs
// (the next packet that needs them brings its own). Anything else (a fill, a routine not seen yet, a
// write past the end of VU1's memory) takes the full path, which fills the table. vifoff bit 4096: off.
namespace
{
	struct UnpackRoutine
	{
		u64 regs = 0; // CYCLE and MODE
		u64 code = 0; // NUM, the command, USN and the packet's alignment; never 0 for an UNPACK
		u32 mask = 0; // only of a masked UNPACK
		u32 length = 0;
		nVifrecCall fn = nullptr;
	};
	constexpr u32 kUnpackBits = 10;
	UnpackRoutine s_unpack[1u << kUnpackBits];
	u32 s_unpackResets = 0;

	// What the packet at the read position would be in the table: where (null: nowhere) and as what.
	struct UnpackMiss
	{
		UnpackRoutine* slot;
		u64 regs, code;
		u32 mask;
	};

	constexpr size_t kTagBytes = offsetof(vifStruct, StructEnd) - offsetof(vifStruct, tag);
	constexpr u32 kTagWords = (kTagBytes + 3) / 4;
	constexpr u32 kUnpackHeaderWords = kTagWords + sizeof(VIFregistersMTVU) / 4 + 1;
	static_assert(offsetof(VIFregistersMTVU, cycle) == 0 && offsetof(VIFregistersMTVU, mode) == 4);

	template <typename T>
	__fi T PacketField(const u32* p, size_t off)
	{
		T v;
		std::memcpy(&v, reinterpret_cast<const u8*>(p) + off, sizeof(T));
		return v;
	}

	void DropUnpackRoutines()
	{
		for (UnpackRoutine& u : s_unpack)
			u = {};
		s_unpackResets = g_dVif1Last.resets;
	}
} // namespace

#ifdef PCSX2_RECOMPILER_TESTS
// DEBUG_ARMSX2_UNPACKCHECK: every unpack the table answers is done a second time by the full path,
// from the same memory, and the two results are compared.
static const bool s_unpackCheck = std::getenv("DEBUG_ARMSX2_UNPACKCHECK") != nullptr;
static __noinline void CheckUnpack(const u32* p, const UnpackRoutine& u, u32 at)
{
	static u8 before[0x4000], fast[0x4000];
	static u64 s_count, s_bad;
	const u128 row = vu1Thread.vif.MaskRow;
	std::memcpy(before, VU1.Mem, sizeof(before));
	u.fn(reinterpret_cast<uptr>(VU1.Mem) + at, reinterpret_cast<uptr>(p + kUnpackHeaderWords));
	std::memcpy(fast, VU1.Mem, sizeof(fast));
	const u128 fastRow = vu1Thread.vif.MaskRow;
	std::memcpy(VU1.Mem, before, sizeof(before));
	vu1Thread.vif.MaskRow = row;
	std::memcpy(&vu1Thread.vif.tag, p, kTagBytes);
	const VIFregistersMTVU* r = reinterpret_cast<const VIFregistersMTVU*>(p + kTagWords);
	vu1Thread.vifRegs.cycle = r->cycle;
	vu1Thread.vifRegs.mode = r->mode;
	vu1Thread.vifRegs.num = r->num;
	vu1Thread.vifRegs.mask = r->mask;
	MTVU_Unpack(const_cast<u32*>(p + kUnpackHeaderWords), vu1Thread.vifRegs);
	const bool bad = std::memcmp(fast, VU1.Mem, sizeof(fast)) != 0 || std::memcmp(&fastRow, &vu1Thread.vif.MaskRow, 16) != 0;
	s_bad += bad;
	if ((++s_count & 0xffff) == 0 || (bad && s_bad < 8))
		Console.WriteLn("UNPACKCHECK count=%llu bad=%llu", (unsigned long long)s_count, (unsigned long long)s_bad);
}
#endif

// Runs the UNPACK at pos (past its event word) and every one that follows it directly, up to the
// write position `end` the caller has seen, handing each back to the writer as it is done. False:
// pos is at the next packet's event word, or at `end`. True: the packet at pos (past its event
// word) is one for the full path.
static __noinline bool RunUnpacks(const u32* ring, s32& rpos, s32 end, std::atomic<int>& done, UnpackMiss& miss)
{
	miss.slot = nullptr;
	if (g_vifoff & 4096) [[unlikely]]
		return true;
	// (other threads reset the routines only while the ring is empty)
	if (s_unpackResets != g_dVif1Last.resets) [[unlikely]]
		DropUnpackRoutines();
	s32 pos = rpos;
	for (;;)
	{
		const u32* const p = ring + pos;
		const u64 regs = PacketField<u64>(p, kTagWords * 4);
		const u32 cl = regs & 0xff, wl = (regs >> 8) & 0xff;
		if (cl < wl || !wl) [[unlikely]] // a fill
		{
			miss.slot = nullptr;
			break;
		}
		const u32 cmd = PacketField<u32>(p, offsetof(vifStruct, cmd) - offsetof(vifStruct, tag));
		const u32 sign = PacketField<u16>(p, offsetof(vifStruct, usn) - offsetof(vifStruct, tag)); // usn, start_aligned
		const u64 code = PacketField<u32>(p, kTagWords * 4 + offsetof(VIFregistersMTVU, num)) |
						 (static_cast<u64>((sign << 16) | (cmd & 0xffff)) << 32);
		const u32 mask = (cmd & 0x10) ? PacketField<u32>(p, kTagWords * 4 + offsetof(VIFregistersMTVU, mask)) : 0;
		const u64 h = (regs ^ ((code >> 23) | (code << 41)) ^ (static_cast<u64>(mask) << 20)) * 0x9E3779B97F4A7C15ull;
		UnpackRoutine& u = s_unpack[h >> (64 - kUnpackBits)];
		const u32 at = PacketField<u32>(p, offsetof(vifStruct, tag.addr) - offsetof(vifStruct, tag)) & 0x3ff0;
		if (u.regs != regs || u.code != code || u.mask != mask) [[unlikely]]
		{
			miss = {&u, regs, code, mask};
			break;
		}
		if (at + u.length > 0x4000) [[unlikely]]
		{
			miss.slot = nullptr;
			break;
		}
		const bool zc = ring[pos - 1] == MTVU_VIF_UNPACK_PTR;
		const u32* const tail = p + kUnpackHeaderWords;
		const u32* const data = zc ? reinterpret_cast<const u32*>(tail[0] | (static_cast<uptr>(tail[1]) << 32)) : tail;
		if (zc && s_zcCheck) [[unlikely]]
			ZcCheck(tail, data, p[kUnpackHeaderWords - 1]);
#ifdef PCSX2_RECOMPILER_TESTS
		if (s_unpackCheck && !zc) [[unlikely]]
			CheckUnpack(p, u, at);
		else
#endif
			u.fn(reinterpret_cast<uptr>(VU1.Mem) + at, reinterpret_cast<uptr>(data));
		pos += kUnpackHeaderWords + (zc ? kZcTailWords : size_u32(p[kUnpackHeaderWords - 1]));
		done.store(pos, std::memory_order_release);
		if (pos == end || (ring[pos] != MTVU_VIF_UNPACK && ring[pos] != MTVU_VIF_UNPACK_PTR))
		{
			rpos = pos;
			return false;
		}
		pos++;
	}
	rpos = pos;
	return true;
}

// After the full path: the routine it ran, if any, for the packet RunUnpacks stopped at.
static __noinline void NoteUnpackRoutine(const UnpackMiss& miss)
{
	if (s_unpackResets != g_dVif1Last.resets)
		DropUnpackRoutines();
	if (miss.slot && g_dVif1Last.startPtr)
		*miss.slot = {miss.regs, miss.code, miss.mask, g_dVif1Last.length, reinterpret_cast<nVifrecCall>(g_dVif1Last.startPtr)};
}
#endif

// Called on Saving/Loading states...
bool SaveStateBase::mtvuFreeze()
{
	if (!FreezeTag("MTVU"))
		return false;

	pxAssert(vu1Thread.IsDone());
	if (!IsSaving())
	{
		// The VU thread is idle here, so set its state directly instead of queueing it.
		// VU1's micro and data memory are separate entries of the save state
		// (vu1MicroMem.bin, vu1Memory.bin), read after this function straight into VU1.Micro
		// and VU1.Mem. Queued copies would hold the memory as it was BEFORE the load, and the
		// VU thread would write them back over the loaded data whenever it got to the ring.
		//
		// The registers were already restored (vuMicroFreeze), the microVU caches were
		// cleared before the load began (PreLoadPrep), and the VU thread sees all of it once
		// the next ring write publishes its position with release ordering.
		vu1Thread.Reset();
		vu1Thread.vif.MaskRow = vif1.MaskRow;
		vu1Thread.vif.MaskCol = vif1.MaskCol;
	}
	for (size_t i = 0; i < 4; ++i)
	{
		unsigned int v = vu1Thread.vuCycles[i].load();
		Freeze(v);
	}

	u32 gsInterrupts = vu1Thread.mtvuInterrupts.load();
	Freeze(gsInterrupts);
	vu1Thread.mtvuInterrupts.store(gsInterrupts);
	u64 gsSignal = vu1Thread.gsSignal.load();
	Freeze(gsSignal);
	vu1Thread.gsSignal.store(gsSignal);
	u64 gsLabel = vu1Thread.gsLabel.load();
	Freeze(gsLabel);
	vu1Thread.gsLabel.store(gsLabel);

	Freeze(vu1Thread.vuCycleIdx);
	return IsOkay();
}

VU_Thread::VU_Thread()
{
	Reset();
}

VU_Thread::~VU_Thread()
{
	Close();
}

void VU_Thread::Open()
{
	if (IsOpen())
		return;

	Reset();
	semaEvent.Reset();
	m_shutdown_flag.store(false, std::memory_order_release);
	m_thread.SetStackSize(VMManager::EMU_THREAD_STACK_SIZE);
	m_thread.Start([this]() { ExecuteRingBuffer(); });
}

void VU_Thread::Close()
{
	if (!IsOpen())
		return;

	m_shutdown_flag.store(true, std::memory_order_release);
	semaEvent.NotifyOfWork();
	m_thread.Join();
}

void VU_Thread::Reset()
{
	vuCycleIdx = 0;
	m_ato_write_pos = 0;
	m_write_pos = 0;
	m_ato_read_pos = 0;
	m_read_pos = 0;
	// (laps go on counting: a zero-copy pin from before the reset is passed already)
	m_write_lap = std::max(m_write_lap, m_read_lap.load()) + 1;
	m_read_lap.store(m_write_lap);
	m_read_seen = 0;
	m_defer = m_commit_pending = m_kick_pending = m_pending = false;
	std::memset(&vif, 0, sizeof(vif));
	std::memset(&vifRegs, 0, sizeof(vifRegs));
	for (size_t i = 0; i < 4; ++i)
		vu1Thread.vuCycles[i] = 0;
	vu1Thread.mtvuInterrupts = 0;
}

std::atomic<u32> g_every_particle{0}; // Potato mode: over 1, only every n-th particle is computed

namespace
{
	// For one run of God of War II's particle program: it walks its list from TOP+21.x to TOP+21.y by the step in
	// TOP+22.w, so a longer step leaves particles out. Both words are put back after the run: the list may be used again.
	class FewerParticles
	{
	public:
		FewerParticles(u32 every, u32 top)
		{
			// the loads of the end, the start and the step, and the loop's end
			const u32* const code = reinterpret_cast<const u32*>(VU1.Micro);
			if (code[0x20 / 4] != 0x090a6015u || code[0x28 / 4] != 0x08896015u || code[0x30 / 4] != 0x08286016u ||
				code[0x498 / 4] != 0x800852b0u || code[0x4a8 / 4] != 0x520a4f7bu)
				return;
			const auto at = [](u32 quad, u32 comp) { return reinterpret_cast<u16*>(VU1.Mem + (quad & 0x3ff) * 16 + comp * 4); };
			const u32 from = *at(top + 21, 0), to = *at(top + 21, 1), step = *at(top + 22, 3);
			const u32 count = (step && to > from && (to - from) % step == 0) ? (to - from) / step : 0;
			if (count < 4)
				return; // a few are likely one large thing each
			m_cell[0] = at(top + 21, 1);
			m_cell[1] = at(top + 22, 3);
			m_put[1] = static_cast<u16>(step * every);
			m_put[0] = static_cast<u16>(from + (count + every - 1) / every * m_put[1]);
			for (int i = 0; i < 2; i++)
			{
				m_was[i] = *m_cell[i];
				*m_cell[i] = m_put[i];
			}
		}
		~FewerParticles()
		{
			for (int i = 0; i < 2; i++)
				if (m_cell[i] && *m_cell[i] == m_put[i])
					*m_cell[i] = m_was[i];
		}
		FewerParticles(const FewerParticles&) = delete;
		FewerParticles& operator=(const FewerParticles&) = delete;

	private:
		u16* m_cell[2] = {};
		u16 m_was[2] = {}, m_put[2] = {};
	};
} // namespace

void VU_Thread::ExecuteRingBuffer()
{
	Threading::SetNameOfCurrentThread("MTVU");
	PerformanceMetrics::AdpfRegisterCallingThread(); // ADPF: MTVU is often the limiting CPU thread (Android)

	for (;;)
	{
		semaEvent.WaitForWorkWithSpin();
		if (m_shutdown_flag.load(std::memory_order_acquire))
			break;

		// The EE thread stores m_ato_write_pos after every packet it adds, so loading it here
		// once per packet missed in cache almost every time (profiled: ~45% of this loop on GoW2,
		// Dimensity). Everything up to a write position seen once is published (acquire), so drain
		// to that snapshot and only then look again.
		s32 write_snapshot = GetWritePos();
		// The published queue's lines asked for at once (vifoff 32768 off, 2026-12-21): the EE core wrote them, so
		// each is a miss here; asked together they arrive in parallel instead of one after another as the
		// commands are read. At most 32 KB ahead of the read position.
		s32 pf_end = m_ato_read_pos.load(std::memory_order_relaxed);
		const auto prefetch_to = [&](s32 end) {
			if (g_vifoff & 32768)
				return;
			const s32 rd = m_ato_read_pos.load(std::memory_order_relaxed);
			const s32 ahead = (end - rd) & (buffer_size - 1);
			const s32 cap = std::min<s32>(ahead, 8192); // words
			s32 from = (pf_end - rd) & (buffer_size - 1); // already asked for
			if (from > cap)
				from = 0;
			for (s32 i = from & ~15; i < cap; i += 16)
				__builtin_prefetch(&buffer[(rd + i) & (buffer_size - 1)], 0, 0);
			pf_end = (rd + cap) & (buffer_size - 1);
		};
		prefetch_to(write_snapshot);
		while (m_ato_read_pos.load(std::memory_order_relaxed) != write_snapshot ||
			   (m_ato_read_pos.load(std::memory_order_relaxed) != (write_snapshot = GetWritePos()) &&
				   (prefetch_to(write_snapshot), true)))
		{
			u32 tag = Read();
			switch (tag)
			{
				case MTVU_VU_EXECUTE:
				{
					VU1.cycle = 0;
					s32 addr = Read();
					vifRegs.top = Read();
					vifRegs.itop = Read();
					vuFBRST = Read();
					if (addr != -1)
						VU1.VI[REG_TPC].UL = addr & 0x7FF;
					if (vuFBRST & (1u << 31)) [[unlikely]] // a dropped frame's: nothing sent, the time it took as the last one
					{
						vuFBRST &= ~(1u << 31);
						gifUnit.gifPath[GIF_PATH_1].FinishGSPacketMTVU();
						semaXGkick.Post();
						vuCycles[vuCycleIdx].store(vuCycles[(vuCycleIdx + 3) & 3].load(std::memory_order_relaxed), std::memory_order_release);
						vuCycleIdx = (vuCycleIdx + 1) & 3;
						break;
					}
					CpuVU1->SetStartPC(VU1.VI[REG_TPC].UL << 3);
					if (const u32 every = g_every_particle.load(std::memory_order_relaxed); every > 1) [[unlikely]]
					{
						const FewerParticles fewer(every, vifRegs.top);
						CpuVU1->Execute(vu1RunCycles);
					}
					else
						CpuVU1->Execute(vu1RunCycles);
					gifUnit.gifPath[GIF_PATH_1].FinishGSPacketMTVU();
					semaXGkick.Post(); // Tell MTGS a path1 packet is complete
					vuCycles[vuCycleIdx].store(VU1.cycle, std::memory_order_release);
					vuCycleIdx = (vuCycleIdx + 1) & 3;
					break;
				}
				case MTVU_VU_WRITE_MICRO:
				{
					u32 vu_micro_addr = Read();
					u32 size = Read();
					CpuVU1->Clear(vu_micro_addr, size);
					Read(&VU1.Micro[vu_micro_addr], size);
					break;
				}
				case MTVU_VU_WRITE_DATA:
				{
					u32 vu_data_addr = Read();
					u32 size = Read();
					Read(&VU1.Mem[vu_data_addr], size);
					break;
				}
				case MTVU_VIF_WRITE_COL:
					Read(&vif.MaskCol, sizeof(vif.MaskCol));
					break;
				case MTVU_VIF_WRITE_ROW:
					Read(&vif.MaskRow, sizeof(vif.MaskRow));
					break;
				case MTVU_VIF_UNPACK:
				case MTVU_VIF_UNPACK_PTR:
				{
#if defined(__aarch64__) || defined(_M_ARM64)
					UnpackMiss miss;
					s32 pos = m_read_pos;
					const bool full = RunUnpacks(buffer, pos, write_snapshot, m_ato_read_pos, miss);
					m_read_pos = pos;
					if (!full) [[likely]]
						continue; // the read position is committed
					g_dVif1Last.startPtr = 0;
#endif
					// (RunUnpacks may have gone on to later packets: this one's own kind)
					const bool zc_packet = buffer[m_read_pos - 1] == MTVU_VIF_UNPACK_PTR;
					u32 vif_copy_size = static_cast<u32>((uptr)&vif.StructEnd - (uptr)&vif.tag);
					Read(&vif.tag, vif_copy_size);
					ReadRegs(&vifRegs);
					u32 size = Read();
					if (zc_packet)
					{
						const u32* const tail = &buffer[m_read_pos];
						void* const data = reinterpret_cast<void*>(tail[0] | (static_cast<uptr>(tail[1]) << 32));
						if (s_zcCheck) [[unlikely]]
							ZcCheck(tail, data, size);
						MTVU_Unpack(data, vifRegs);
						m_read_pos += kZcTailWords;
					}
					else
					{
						MTVU_Unpack(&buffer[m_read_pos], vifRegs);
						m_read_pos += size_u32(size);
					}
#if defined(__aarch64__) || defined(_M_ARM64)
					NoteUnpackRoutine(miss);
#endif
					break;
				}
				case MTVU_NULL_PACKET:
					m_read_lap.store(m_read_lap.load(std::memory_order_relaxed) + 1, std::memory_order_release);
					m_read_pos = 0;
					break;
					jNO_DEFAULT;
			}

			CommitReadPos();
		}
	}

	semaEvent.Kill();
}


// Should only be called by ReserveSpace()
__ri void VU_Thread::WaitOnSize(s32 size, bool before_wrap)
{
	// Hit on every VIF1 push, and almost always answered by one of the two breaks below,
	// so the clock is not read until the first yield actually happens.
	u64 wait_begin = 0;
	std::chrono::steady_clock::time_point waitmap_t0{};

	const bool seen = !(g_vifoff & 4);
	for (bool fresh = !seen;; fresh = true)
	{
		// First the position seen last time (no load of the VU thread's line);
		// only if that leaves no room, the current one.
		s32 readPos = fresh ? GetReadPos() : m_read_seen;
		m_read_seen = readPos;
		// A reader still at 0 hasn't started this lap; once the writer wraps to 0 it would look caught up.
		if (readPos <= m_write_pos && (readPos != 0 || !before_wrap))
			break; // MTVU is reading in back of write_pos
		// FIXME greg: there is a bug somewhere in the queue pointer
		// management. It creates a deadlock/corruption in SotC intro (before
		// the first menu). I added a 4KB safety net which seem to avoid to
		// trigger the bug.
		// Note: a wait lock instead of a yield also helps to avoid the bug.
		if (readPos > m_write_pos + size + _4kb)
			break; // Enough free front space
		if (!fresh)
			continue; // look at the current position before waiting
		FlushDeferred(); // what this waits for must be in the VU thread's hands
		{          // Let MTVU run to free up buffer space
			if (wait_begin == 0)
			{
				wait_begin = EECycleRateSampler::BeginWait();
				if (WaitMap::Enabled())
					waitmap_t0 = std::chrono::steady_clock::now();
			}
			semaEvent.NotifyOfWork(); // not KickStart: inside a transfer that would only note it
			// Locking might trigger a full flush of the ring buffer. Yield
			// will be more aggressive, and only flush the minimal size.
			// Performance will be smoother but it will consume extra CPU cycle
			// on the EE thread (not an issue on 4 cores).
			std::this_thread::yield();
		}
	}

	if (wait_begin != 0)
	{
		EECycleRateSampler::EndVU1Wait(wait_begin);
		if (WaitMap::Enabled())
			WaitMap::Note(__builtin_return_address(0), nullptr,
				static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitmap_t0).count()));
	}
}

// ReserveSpace's answer without its calls, from the read position seen last
// time (it only moves on): true when that already gives room and no wrap is due.
__fi bool VU_Thread::RoomSeen(s32 size) const
{
	if (m_write_pos + size > (buffer_size - 1))
		return false;
	const s32 readPos = m_read_seen;
	return readPos <= m_write_pos || readPos > m_write_pos + size + _4kb;
}

// Makes sure theres enough room in the ring buffer
// to write a continuous 'size * sizeof(u32)' bytes
void VU_Thread::ReserveSpace(s32 size)
{
	pxAssert(m_write_pos < buffer_size);
	pxAssert(size < buffer_size);
	pxAssert(size > 0);

	if (m_write_pos + size > (buffer_size - 1))
	{
		WaitOnSize(1, true); // Size of MTVU_NULL_PACKET
		Write(MTVU_NULL_PACKET);
		// Reset local write pointer/position
		m_write_pos = 0;
		m_write_lap++;
		CommitWritePos();
	}

	WaitOnSize(size);
}

// Use this when reading read_pos from ee thread
__fi s32 VU_Thread::GetReadPos()
{
	return m_ato_read_pos.load(std::memory_order_acquire);
}

// Use this when reading write_pos from vu thread
__fi s32 VU_Thread::GetWritePos()
{
	return m_ato_write_pos.load(std::memory_order_acquire);
}

// Gets the effective write pointer after
__fi u32* VU_Thread::GetWritePtr()
{
	pxAssert(m_write_pos < buffer_size);
	return &buffer[m_write_pos];
}

void VU_Thread::FlushDeferredNow()
{
	m_pending = false;
	if (m_commit_pending)
	{
		m_commit_pending = false;
		m_ato_write_pos.store(m_write_pos, std::memory_order_release);
	}
	if (m_kick_pending)
	{
		m_kick_pending = false;
		semaEvent.NotifyOfWork();
	}
}

__fi void VU_Thread::CommitWritePos()
{
	if (m_defer && !MTVU_ALWAYS_KICK && !MTVU_SYNC_MODE)
	{
		m_commit_pending = m_pending = true;
		return;
	}
	m_ato_write_pos.store(m_write_pos, std::memory_order_release);

	if (MTVU_ALWAYS_KICK)
		KickStart();
	if (MTVU_SYNC_MODE)
		WaitVU();
}

__fi void VU_Thread::CommitReadPos()
{
	m_ato_read_pos.store(m_read_pos, std::memory_order_release);
}

__fi u32 VU_Thread::Read()
{
	u32 ret = buffer[m_read_pos];
	m_read_pos++;
	return ret;
}

__fi void VU_Thread::Read(void* dest, u32 size)
{
	memcpy(dest, &buffer[m_read_pos], size);
	m_read_pos += size_u32(size);
}

__fi void VU_Thread::ReadRegs(VIFregisters* dest)
{
	VIFregistersMTVU* src = (VIFregistersMTVU*)&buffer[m_read_pos];
	dest->cycle = src->cycle;
	dest->mode = src->mode;
	dest->num = src->num;
	dest->mask = src->mask;
	dest->itop = src->itop;
	dest->top = src->top;
	m_read_pos += size_u32(sizeof(VIFregistersMTVU));
}

__fi void VU_Thread::Write(u32 val)
{
	GetWritePtr()[0] = val;
	m_write_pos += 1;
}

__fi void VU_Thread::Write(const void* src, u32 size)
{
	memcpy(GetWritePtr(), src, size);
	m_write_pos += size_u32(size);
}

__fi void VU_Thread::WriteRegs(VIFregisters* src)
{
	VIFregistersMTVU* dest = (VIFregistersMTVU*)GetWritePtr();
	dest->cycle = src->cycle;
	dest->mode = src->mode;
	dest->num = src->num;
	dest->mask = src->mask;
	dest->top = src->top;
	dest->itop = src->itop;
	m_write_pos += size_u32(sizeof(VIFregistersMTVU));
}

// Returns Average number of vu Cycles from last 4 runs
// Used for vu cycle stealing hack
u32 VU_Thread::Get_vuCycles()
{
	return (vuCycles[0].load(std::memory_order_acquire) +
			vuCycles[1].load(std::memory_order_acquire) +
			vuCycles[2].load(std::memory_order_acquire) +
			vuCycles[3].load(std::memory_order_acquire)) >>
		   2;
}

void VU_Thread::Apply_MTVUChanges(u32 interrupts)
{
	if (interrupts & InterruptFlagSignal)
	{
		std::atomic_thread_fence(std::memory_order_acquire);
		const u64 signal = gsSignal.load(std::memory_order_relaxed);
		// If load of signal was moved after clearing the flag, the other thread could write a new value before we load without noticing the double signal
		// Prevent that with release semantics
		mtvuInterrupts.fetch_and(~InterruptFlagSignal, std::memory_order_release);
		GUNIT_WARN("SIGNAL firing");
		const u32 signalMsk = (u32)(signal >> 32);
		const u32 signalData = (u32)signal;
		if (CSRreg.SIGNAL)
		{
			GUNIT_WARN("Queue SIGNAL");
			gifUnit.gsSIGNAL.queued = true;
			//DevCon.Warning("Firing pending signal");
			gifUnit.gsSIGNAL.data[0] = signalData;
			gifUnit.gsSIGNAL.data[1] = signalMsk;
		}
		else
		{
			CSRreg.SIGNAL = true;
			GSSIGLBLID.SIGID = (GSSIGLBLID.SIGID & ~signalMsk) | (signalData & signalMsk);

			if (!GSIMR.SIGMSK)
				gsIrq();
		}
	}
	if (interrupts & InterruptFlagFinish)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagFinish, std::memory_order_relaxed);
		GUNIT_WARN("Finish firing");
		gifUnit.gsFINISH.gsFINISHFired = false;
		gifUnit.gsFINISH.gsFINISHPending = true;

		if (!gifUnit.checkPaths(false, true, true, true))
			Gif_FinishIRQ();
	}
	if (interrupts & InterruptFlagLabel)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagLabel, std::memory_order_acquire);
		// If other thread updates gsLabel for a second interrupt, that's okay.  Worst case we think there's a label interrupt but gsLabel is 0
		// We do not want the exchange of gsLabel to move ahead of clearing the flag, or the other thread could add more work before we clear the flag, resulting in an update with the flag unset
		// acquire semantics should supply that guarantee
		const u64 label = gsLabel.exchange(0, std::memory_order_relaxed);
		GUNIT_WARN("LABEL firing");
		const u32 labelMsk = (u32)(label >> 32);
		const u32 labelData = (u32)label;
		GSSIGLBLID.LBLID = (GSSIGLBLID.LBLID & ~labelMsk) | (labelData & labelMsk);
	}
	if (interrupts & InterruptFlagVUEBit)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagVUEBit, std::memory_order_relaxed);

		if(INSTANT_VU1)
			VU0.VI[REG_VPU_STAT].UL &= ~0xFF00;
		//DevCon.Warning("E-Bit registered %x", VU0.VI[REG_VPU_STAT].UL);
	}
	if (interrupts & InterruptFlagVUTBit)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagVUTBit, std::memory_order_relaxed);
		VU0.VI[REG_VPU_STAT].UL &= ~0xFF00;
		VU0.VI[REG_VPU_STAT].UL |= 0x0400;
		//DevCon.Warning("T-Bit registered %x", VU0.VI[REG_VPU_STAT].UL);
		hwIntcIrq(7);
	}
}

bool VU_Thread::VifUnpackZcSlow(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data, u32 size)
{
	const u32 vif_copy_size = (u32)((uptr)&_vif.StructEnd - (uptr)&_vif.tag);
	const s32 total = 1 + size_u32(vif_copy_size) + size_u32(sizeof(VIFregistersMTVU)) + 1 + kZcTailWords;
	if (!RoomSeen(total))
		ReserveSpace(total);
	const u64 pin = (static_cast<u64>(m_write_lap) << 32) | static_cast<u32>(m_write_pos + total);
	const bool pinned = vtlb_ZcPin(data, size, pin);
	if (s_zcStat) [[unlikely]]
	{
		static u64 taken, declined, takenBytes, declinedBytes;
		(pinned ? taken : declined)++;
		(pinned ? takenBytes : declinedBytes) += size;
		if (((taken + declined) & 0x3ffff) == 0)
		{
			extern std::atomic<u64> g_zcFaults;
			std::fprintf(stderr, "ZCSTAT taken=%llu declined=%llu takenBytes=%llu declinedBytes=%llu faults=%llu\n", (unsigned long long)taken,
				(unsigned long long)declined, (unsigned long long)takenBytes, (unsigned long long)declinedBytes, (unsigned long long)g_zcFaults.load());
		}
	}
	if (!pinned)
		return false;
	u32* p = GetWritePtr();
	p[0] = MTVU_VIF_UNPACK_PTR;
	std::memcpy(p + 1, &_vif.tag, vif_copy_size);
	p += 1 + size_u32(vif_copy_size);
	VIFregistersMTVU* r = reinterpret_cast<VIFregistersMTVU*>(p);
	r->cycle = _vifRegs.cycle;
	r->mode = _vifRegs.mode;
	r->num = _vifRegs.num;
	r->mask = _vifRegs.mask;
	r->top = _vifRegs.top;
	r->itop = _vifRegs.itop;
	p += size_u32(sizeof(VIFregistersMTVU));
	p[0] = size;
	const uptr ptr = reinterpret_cast<uptr>(data);
	p[1] = static_cast<u32>(ptr);
	p[2] = static_cast<u32>(ptr >> 32);
	const u64 h = s_zcCheck ? XXH3_64bits(data, size) : 0;
	p[3] = static_cast<u32>(h);
	p[4] = static_cast<u32>(h >> 32);
	m_write_pos += total;
	// Published at once (a writer on another thread may wait for this packet), woken as usual.
	m_ato_write_pos.store(m_write_pos, std::memory_order_release);
	if (m_defer)
		m_kick_pending = m_pending = true;
	else
		KickStart();
	return true;
}

void VU_Thread::ZcWait(u64 pin, bool ee_thread)
{
	if (!IsOpen())
		return;
	if (ee_thread)
		FlushDeferred();
	if (pin == ~0ull)
	{
		if (ee_thread)
			WaitVU();
		return;
	}
	for (;;)
	{
		const u32 l1 = m_read_lap.load(std::memory_order_acquire);
		const u32 pos = static_cast<u32>(m_ato_read_pos.load(std::memory_order_acquire));
		if (m_read_lap.load(std::memory_order_acquire) != l1)
			continue;
		if (((static_cast<u64>(l1) << 32) | pos) >= pin)
			return;
		semaEvent.NotifyOfWork();
		std::this_thread::yield();
	}
}

bool vtlb_ZcWaitPin(u64 pin, bool ee_thread)
{
	vu1Thread.ZcWait(pin, ee_thread);
	return true;
}

void VU_Thread::KickStart()
{
	if (m_defer)
	{
		m_kick_pending = m_pending = true;
		return;
	}
	FlushDeferred();
	semaEvent.NotifyOfWork();
}

bool VU_Thread::IsDone()
{
	return GetReadPos() == GetWritePos();
}

void VU_Thread::WaitVU()
{
	MTVU_LOG("MTVU - WaitVU!");
	FlushDeferred(); // all of it to the VU thread first, or the wait ends before it is done
	const u64 wait_begin = EECycleRateSampler::BeginWait();
	semaEvent.WaitForEmpty();
	EECycleRateSampler::EndVU1Wait(wait_begin);
}

extern bool g_drop_vu; // MTGS.cpp
u32 g_vu1_programs = 0; // EE thread: started so far, a measure of how many frames the game made
static constexpr u32 kDropProgram = 1u << 31; // in the FBRST word: a program of a dropped frame

void VU_Thread::ExecuteVU(u32 vu_addr, u32 vif_top, u32 vif_itop, u32 fbrst)
{
	MTVU_LOG("MTVU - ExecuteVU!");
	Get_MTVUChanges(); // Clear any pending interrupts
	const bool held = m_defer;
	if (!(g_vifoff & 32))
		m_defer = false; // VU1 is the long pole: its program must start now, not at the transfer's end
	ReserveSpace(5);
	Write(MTVU_VU_EXECUTE);
	Write(vu_addr);
	Write(vif_top);
	Write(vif_itop);
	g_vu1_programs++;
	Write((fbrst & ~kDropProgram) | (g_drop_vu ? kDropProgram : 0));
	CommitWritePos();
	gifUnit.TransferGSPacketData(GIF_TRANS_MTVU, NULL, 0);
	KickStart();
	m_defer = held;
	u32 cycles = std::max(Get_vuCycles(), 4u);
	u32 skip_cycles = std::min(cycles, 3000u);
	cpuRegs.cycle += skip_cycles * EmuConfig.Speedhacks.EECycleSkip;
	VU0.cycle += skip_cycles * EmuConfig.Speedhacks.EECycleSkip;
	Get_MTVUChanges();

	if (!INSTANT_VU1)
	{
		VU0.VI[REG_VPU_STAT].UL |= 0x100;
		CPU_INT(VU_MTVU_BUSY, cycles);
	}
}

void VU_Thread::VifUnpack(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data, u32 size)
{
	MTVU_LOG("MTVU - VifUnpack!");
	const u32 vif_copy_size = (u32)((uptr)&_vif.StructEnd - (uptr)&_vif.tag);
	const s32 total = 1 + size_u32(vif_copy_size) + size_u32(sizeof(VIFregistersMTVU)) + 1 + size_u32(size);
	if (!(g_vifoff & 16))
	{
		// The usual case in one go: room by the read position seen last time,
		// the header stored straight, no ring checks per field.
		if (!RoomSeen(total))
			ReserveSpace(total);
		u32* p = GetWritePtr();
		p[0] = MTVU_VIF_UNPACK;
		std::memcpy(p + 1, &_vif.tag, vif_copy_size);
		p += 1 + size_u32(vif_copy_size);
		VIFregistersMTVU* r = reinterpret_cast<VIFregistersMTVU*>(p);
		r->cycle = _vifRegs.cycle;
		r->mode = _vifRegs.mode;
		r->num = _vifRegs.num;
		r->mask = _vifRegs.mask;
		r->top = _vifRegs.top;
		r->itop = _vifRegs.itop;
		p += size_u32(sizeof(VIFregistersMTVU));
		p[0] = size;
		std::memcpy(p + 1, data, size);
		m_write_pos += total;
		CommitWritePos();
		KickStart();
		return;
	}
	ReserveSpace(1 + size_u32(vif_copy_size) + size_u32(sizeof(VIFregistersMTVU)) + 1 + size_u32(size));
	Write(MTVU_VIF_UNPACK);
	Write(&_vif.tag, vif_copy_size);
	WriteRegs(&_vifRegs);
	Write(size);
	Write(data, size);
	CommitWritePos();
	KickStart();
}

void VU_Thread::WriteMicroMem(u32 vu_micro_addr, const void* data, u32 size)
{
	MTVU_LOG("MTVU - WriteMicroMem!");
	ReserveSpace(3 + size_u32(size));
	Write(MTVU_VU_WRITE_MICRO);
	Write(vu_micro_addr);
	Write(size);
	Write(data, size);
	CommitWritePos();
	KickStart();
}

void VU_Thread::WriteDataMem(u32 vu_data_addr, const void* data, u32 size)
{
	MTVU_LOG("MTVU - WriteDataMem!");
	ReserveSpace(3 + size_u32(size));
	Write(MTVU_VU_WRITE_DATA);
	Write(vu_data_addr);
	Write(size);
	Write(data, size);
	CommitWritePos();
	KickStart();
}

void VU_Thread::WriteCol(vifStruct& _vif)
{
	MTVU_LOG("MTVU - WriteCol!");
	ReserveSpace(1 + size_u32(sizeof(_vif.MaskCol)));
	Write(MTVU_VIF_WRITE_COL);
	Write(&_vif.MaskCol, sizeof(_vif.MaskCol));
	CommitWritePos();
	KickStart();
}

void VU_Thread::WriteRow(vifStruct& _vif)
{
	MTVU_LOG("MTVU - WriteRow!");
	ReserveSpace(1 + size_u32(sizeof(_vif.MaskRow)));
	Write(MTVU_VIF_WRITE_ROW);
	Write(&_vif.MaskRow, sizeof(_vif.MaskRow));
	CommitWritePos();
	KickStart();
}
