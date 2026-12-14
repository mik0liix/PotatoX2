// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once
#include "common/Threading.h"
#include "Vif.h"
#include "Vif_Dma.h"
#include "VUmicro.h"

#include <cstring>
#include <thread>

#define MTVU_LOG(...) do{} while(0)
//#define MTVU_LOG DevCon.WriteLn

// Notes:
// - This class should only be accessed from the EE thread...
// - buffer_size must be power of 2
// - ring-buffer has no complete pending packets when read_pos==write_pos
class VU_Thread final {
	static const s32 buffer_size = (_1mb * 16) / sizeof(s32);

	u32 buffer[buffer_size];
	// Note: keep atomic on separate cache line to avoid CPU conflict
	alignas(__cachelinesize) std::atomic<int> m_ato_read_pos; // Only modified by VU thread
	alignas(__cachelinesize) std::atomic<int> m_ato_write_pos;    // Only modified by EE thread
	alignas(__cachelinesize) int  m_read_pos; // temporary read pos (local to the VU thread)
	int  m_write_pos; // temporary write pos (local to the EE thread)
	// EE thread only (VIF1 fast path, debug.armsx2.vifoff bit 4): the VU
	// thread's read position as last seen (it only moves on, so an old one is
	// a safe answer to "is there room"), and inside a VIF1 transfer the commit
	// and the wake held back to its end.
	int  m_read_seen = 0;
	bool m_defer = false;
	bool m_commit_pending = false;
	bool m_kick_pending = false;
	bool m_pending = false; // either of the two above
	Threading::WorkSema semaEvent;
	std::atomic_bool m_shutdown_flag{false};

	Threading::Thread m_thread;

public:
	alignas(16)  vifStruct        vif;
	alignas(16)  VIFregisters     vifRegs;
	Threading::UserspaceSemaphore semaXGkick;
	std::atomic<unsigned int> vuCycles[4]; // Used for VU cycle stealing hack
	u32 vuCycleIdx;  // Used for VU cycle stealing hack
	u32 vuFBRST;

	enum InterruptFlag {
		InterruptFlagFinish = 1 << 0,
		InterruptFlagSignal = 1 << 1,
		InterruptFlagLabel  = 1 << 2,
		InterruptFlagVUEBit = 1 << 3,
		InterruptFlagVUTBit = 1 << 4,
	};

	std::atomic<u32> mtvuInterrupts; // Used for GS Signal, Finish etc, plus VU End/T-Bit
	std::atomic<u64> gsLabel; // Used for GS Label command
	std::atomic<u64> gsSignal; // Used for GS Signal command

	VU_Thread();
	~VU_Thread();

	__fi const Threading::ThreadHandle& GetThreadHandle() const { return m_thread; }

	/// Returns true if the VU thread has been started.
	__fi bool IsOpen() const { return m_thread.Joinable(); }

	/// Ensures the VU thread is started.
	void Open();

	/// Shuts down the VU thread if it is currently running.
	void Close();

	void Reset();

	// Get MTVU to start processing its packets if it isn't already
	void KickStart();

	// A VIF1 transfer: its packets are committed and the VU thread woken once,
	// at DeferEnd (or before anything waits on the VU thread).
	void DeferBegin() { m_defer = true; }
	void DeferEnd() { m_defer = false; FlushDeferred(); }
	__fi void FlushDeferred()
	{
		if (m_pending)
			FlushDeferredNow();
	}
	void FlushDeferredNow();

	// Used for assertions...
	bool IsDone();

	// Waits till MTVU is done processing
	void WaitVU();

	// Applies what the VU thread has flagged (GS signal/finish/label, VU1
	// E-bit and T-bit stops) on the EE thread. Called on every EE event test
	// and almost always finds nothing, so the flag test is inline and only
	// the handling is a call.
	__fi void Get_MTVUChanges()
	{
		// Note: Atomic communication is with Gif_Unit.cpp Gif_HandlerAD_MTVU
		const u32 interrupts = mtvuInterrupts.load(std::memory_order_relaxed);
		if (interrupts)
			Apply_MTVUChanges(interrupts);
	}

	// The out-of-line half of Get_MTVUChanges: `interrupts` is the flag word
	// it just loaded.
	void Apply_MTVUChanges(u32 interrupts);

	void ExecuteVU(u32 vu_addr, u32 vif_top, u32 vif_itop, u32 fbrst);

	void VifUnpack(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data, u32 size);

	static constexpr u32 kUnpackPacket = 5; // MTVU_VIF_UNPACK (MTVU.cpp checks)

	// VifUnpack inside a VIF1 transfer (DeferBegin held), in line in the VIF1
	// express decoder (vifoff bit 2048 off): the same packet, the commit and
	// the wake noted for DeferEnd as CommitWritePos and KickStart note them.
	__fi void VifUnpackHeld(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data, u32 size)
	{
		const u32 vif_copy_size = (u32)((uptr)&_vif.StructEnd - (uptr)&_vif.tag);
		const s32 total = 1 + ((vif_copy_size + 3) >> 2) + ((sizeof(VIFregistersMTVU) + 3) >> 2) + 1 + ((size + 3) >> 2);
		if (!m_defer || (g_vifoff & (16 | 2048)) || m_write_pos + total > (buffer_size - 1) ||
			!(m_read_seen <= m_write_pos || m_read_seen > m_write_pos + total + _4kb))
		{
			VifUnpack(_vif, _vifRegs, data, size);
			return;
		}
		u32* p = &buffer[m_write_pos];
		p[0] = kUnpackPacket;
		std::memcpy(p + 1, &_vif.tag, vif_copy_size);
		p += 1 + ((vif_copy_size + 3) >> 2);
		VIFregistersMTVU* r = reinterpret_cast<VIFregistersMTVU*>(p);
		r->cycle = _vifRegs.cycle;
		r->mode = _vifRegs.mode;
		r->num = _vifRegs.num;
		r->mask = _vifRegs.mask;
		r->top = _vifRegs.top;
		r->itop = _vifRegs.itop;
		p += (sizeof(VIFregistersMTVU) + 3) >> 2;
		p[0] = size;
		std::memcpy(p + 1, data, size);
		m_write_pos += total;
		m_commit_pending = m_kick_pending = m_pending = true;
	}

	// Writes to VU's Micro Memory (size in bytes)
	void WriteMicroMem(u32 vu_micro_addr, const void* data, u32 size);

	// Writes to VU's Data Memory (size in bytes)
	void WriteDataMem(u32 vu_data_addr, const void* data, u32 size);

	void WriteCol(vifStruct& _vif);

	void WriteRow(vifStruct& _vif);

private:
	void ExecuteRingBuffer();

	void WaitOnSize(s32 size, bool before_wrap = false);
	void ReserveSpace(s32 size);
	bool RoomSeen(s32 size) const;

	s32 GetReadPos();
	s32 GetWritePos();

	u32* GetWritePtr();

	void CommitWritePos();
	void CommitReadPos();

	u32 Read();
	void Read(void* dest, u32 size);
	void ReadRegs(VIFregisters* dest);

	void Write(u32 val);
	void Write(const void* src, u32 size);
	void WriteRegs(VIFregisters* src);

	u32 Get_vuCycles();
};

extern VU_Thread vu1Thread;
