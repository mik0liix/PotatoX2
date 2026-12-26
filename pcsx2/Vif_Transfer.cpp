// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "Vif_Dma.h"
#include "Vif_Dynarec.h"
#include "MTVU.h"

//------------------------------------------------------------------
// VifCode Transfer Interpreter (Vif0/Vif1)
//------------------------------------------------------------------

// VIF1 fast paths (2026-12-13), each with its own off bit in debug.armsx2.vifoff
// (environment DEBUG_ARMSX2_VIFOFF in the headless runner): 1 the one-word
// codes done in the loop, 2 an UNPACK's setup and data in one step, 4 the
// MTVU queue (EE-side read position, one commit and wake per transfer),
// 8 a DMA chain's next step in the same vif1Interrupt call when nothing else
// is pending, 16 the unpack packet written to the MTVU queue in one go,
// 32 a VU1 program start not held back to the end of the transfer, 128 an
// UNPACK whose data is all in the packet in one step (vif1UnpackWhole),
// 256 the express decoder (vif1Express), 512 a DMA chain walked on in one
// event (vif1Interrupt, Vif1_Dma.cpp), 1024 its plain steps on a short path
// (vif1ChainFast), 2048 the express decoder's unpack packet written in line
// (VU_Thread::VifUnpackHeld), 4096 the VU thread runs an unpack straight from
// the queue through its own table of routines (RunUnpacks, MTVU.cpp), 8192 the unpack
// routines widen V4-8, V4-16 and V2-16 rows several at a time (EmitWidenRows).
#include <cstdio>
#include <cstdlib>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
static u32 VifOffRead()
{
	char b[96] = {};
	if (const char* e = std::getenv("DEBUG_ARMSX2_VIFOFF"))
		std::snprintf(b, sizeof(b), "%s", e);
#ifdef __ANDROID__
	else
		__system_property_get("debug.armsx2.vifoff", b);
#endif
	return static_cast<u32>(std::strtoul(b, nullptr, 0));
}
const u32 g_vifoff = VifOffRead();

// A VIF1 code of one word that only sets registers (and NOP): done here as its
// handler's first pass would. False: not one of them.
static __fi bool vif1OneWordCode(const u32* data)
{
	vifStruct& vifX = vif1;
	VIFregisters& regs = vif1Regs;
	switch (vifX.cmd & 0x7f)
	{
		case 0x00: // NOP
			vifX.cmd = 0;
			vifX.pass = 0;
			vifExecQueue(1);
			if (vifX.vifpacketsize > 1 && ((data[1] >> 24) & 0x7f) == 0x6 && (data[1] & 0x1)) // MSKPATH3 next
			{
				vifX.vifstalled.enabled = VifStallEnable(vif1ch);
				vifX.vifstalled.value = VIF_TIMING_BREAK;
			}
			return true;
		case 0x01: // STCYCL
			regs.cycle.cl = static_cast<u8>(regs.code);
			regs.cycle.wl = static_cast<u8>(regs.code >> 8);
			break;
		case 0x02: // OFFSET
			regs.stat.DBF = false;
			regs.ofst = regs.code & 0x3ff;
			regs.tops = regs.base;
			break;
		case 0x03: // BASE
			regs.base = regs.code & 0x3ff;
			break;
		case 0x04: // ITOP
			regs.itops = regs.code & 0x3ff;
			break;
		case 0x05: // STMOD
			regs.mode = regs.code & 0x3;
			break;
		case 0x07: // MARK
			regs.mark = static_cast<u16>(regs.code);
			regs.stat.MRK = true;
			break;
		default:
			return false;
	}
	vifX.cmd = 0;
	vifX.pass = 0;
	return true;
}

// vifoff bit 128 off: an UNPACK whose data is all in this packet, under MTVU,
// with no partial transfer pending: its setup, its packet to the VU thread and
// the state after it in one step (what vifUnpackSetup, nVifUnpack and
// VU_Thread::VifUnpack do in that case). False: not that case, nothing done.
static __fi bool vif1UnpackWhole(u32*& data, u32& pSize)
{
	vifStruct& vif = vif1;
	VIFregisters& regs = vif1Regs;
	if (!THREAD_VU1 || nVif[1].bSize)
		return false;
	const u32 code = regs.code;
	u32 num = (code >> 16) & 0xff;
	if (num == 0)
		num = 256;
	const u32 gsize = nVifT[vif.cmd & 0x0f];
	const u32 cl = regs.cycle.cl;
	const u32 wl = regs.cycle.wl ? regs.cycle.wl : 256;
	u32 size;
	if (wl <= cl)
		size = (num * gsize + 3) / 4;
	else
	{
		const u32 n = cl * (num / wl) + std::min(num % wl, cl);
		size = (n * gsize + 3) >> 2;
	}
	if (size == 0 || size + 1 > pSize)
		return false; // no data, or its data goes on in the next packet: the usual way
	// vifUnpackSetup
	if (++vif.unpackcalls > 3 && vif.queued_program)
		vifExecQueue(1);
	vif.usn = (code >> 14) & 0x01;
	regs.num = num;
	vif.tag.size = size;
	u32 addr = code;
	if ((addr >> 15) & 1)
		addr += regs.tops;
	vif.tag.addr = (addr << 4) & 0x3ff0;
	vif.cl = 0;
	vif.tag.cmd = vif.cmd;
	vif.pass = 1;
	vif.start_aligned = 4 - ((pSize - 1) & 0x3);
	data++;
	pSize--;
	if (vif.vifstalled.enabled)
		return true; // the data part after the stall, the usual way (pass 1)
	// nVifUnpack, whole transfer
	vu1Thread.VifUnpack(vif, regs, reinterpret_cast<const u8*>(data), size * 4);
	vif.pass = 0;
	vif.tag.size = 0;
	vif.cmd = 0;
	regs.num = 0;
	data += size;
	pSize -= size;
	return true;
}

// Set while vif1Interrupt walks a DMA chain on ahead of its time (vifoff bit
// 512): a code the EE could see the effect of then (one that reaches the GIF,
// or an unknown one) stops the transfer before it, as a VIF stall would, so it
// is done when the next step comes at its own time.
bool g_vif1Early = false;
static __fi bool vif1EarlyUnsafe(u32 w)
{
	const u32 c = (w >> 24) & 0x7f;
	if (c >= 0x60)
		return vifCmdHandler[1][c] != vifCmdHandler[1][0x6c];
	switch (c)
	{
		case 0x00: case 0x01: case 0x02: case 0x03: case 0x04: case 0x05: case 0x07: // register codes
		case 0x10: case 0x11: case 0x13: // FLUSHE, FLUSH, FLUSHA: they read the GIF, which waits on events
		case 0x14: case 0x17: // MSCAL, MSCNT
		case 0x20: case 0x30: case 0x31: // STMASK, STROW, STCOL
		case 0x4a: // MPG
			return false;
		default: // MSKPATH3, MSCALF, DIRECT, DIRECTHL, unknown codes
			return true;
	}
}

// vifoff bit 256 off: the VIF1 express decoder. Under MTVU, it does the codes
// of a packet that only set registers, start VU1 programs, set ROW/COL or
// unpack data that is all in the packet, with what it works on held in locals
// (the general loop reads its data pointer and state from memory again after
// every store). Each code has the effect its handler's passes have in that
// case, in the same order with the VU thread; it stops at the first code it
// does not take (an interrupt bit, a code that can wait or stall, data that
// goes on in the next packet), which the general loop then does.
// True: it took at least one code.
static __ri bool vif1Express(u32*& data_ref, u32& size_ref)
{
	vifStruct& vif = vif1;
	VIFregisters& regs = vif1Regs;
	const bool mii = regs.err.MII;
	if (!mii && vif.irq && !CHECK_VIF1STALLHACK)
		return false; // the general loop ends the transfer here
	const u32* p = data_ref;
	u32 n = size_ref;
	const u32* const start = p;
	while (n)
	{
		const u32 w = p[0];
		if (!mii && (w >> 31))
			break; // interrupt bit: the general loop
		const u32 c = (w >> 24) & 0x7f;
		switch (c)
		{
			case 0x00: // NOP
				if (n > 1 && ((p[1] >> 24) & 0x7f) == 0x6 && (p[1] & 0x1))
					goto out; // MSKPATH3 next: the NOP stalls the transfer
				regs.code = w;
				if (vif.queued_program)
					vifExecQueue(1);
				break;
			case 0x01: // STCYCL
				regs.code = w;
				regs.cycle.cl = static_cast<u8>(w);
				regs.cycle.wl = static_cast<u8>(w >> 8);
				break;
			case 0x02: // OFFSET
				regs.code = w;
				regs.stat.DBF = false;
				regs.ofst = w & 0x3ff;
				regs.tops = regs.base;
				break;
			case 0x03: // BASE
				regs.code = w;
				regs.base = w & 0x3ff;
				break;
			case 0x04: // ITOP
				regs.code = w;
				regs.itops = w & 0x3ff;
				break;
			case 0x05: // STMOD
				regs.code = w;
				regs.mode = w & 0x3;
				break;
			case 0x07: // MARK
				regs.code = w;
				regs.mark = static_cast<u16>(w);
				regs.stat.MRK = true;
				break;
			case 0x14: // MSCAL
			case 0x17: // MSCNT
			{
				if (vif.waitforvu || regs.itops > 0x3ffu)
					goto out;
				regs.code = w;
				// vifFlush: a queued program first, then VU1 must be idle
				if (vif.queued_program)
					vifExecQueue(1);
				if (VU0.VI[REG_VPU_STAT].UL & 0x500)
					goto out; // the general handler waits for VU1 (its flush finds nothing left to start)
				// vuExecMicro under MTVU: queued, started later
				regs.itop = regs.itops;
				regs.top = regs.tops & 0x3ff;
				if (regs.stat.DBF)
				{
					regs.tops = regs.base;
					regs.stat.DBF = false;
				}
				else
				{
					regs.tops = regs.base + regs.ofst;
					regs.stat.DBF = true;
				}
				vif.queued_program = true;
				vif.queued_pc = (c == 0x17) ? ~0u : (w & 0x7ffu);
				vif.unpackcalls = 0;
				vif.queued_gif_wait = false;
				if (n > 1 && ((p[1] >> 24) & 0x60) == 0x60) // an UNPACK right after
					vifExecQueue(1);
				break;
			}
			case 0x30: // STROW
			case 0x31: // STCOL
			{
				if (n < 5)
					goto out;
				regs.code = w;
				u128& dst = (c == 0x30) ? vif.MaskRow : vif.MaskCol;
				std::memcpy(&dst, p + 1, 16);
				vif.tag.addr = 4;
				vif.tag.size = 0;
				if (c == 0x30)
					vu1Thread.WriteRow(vif);
				else
					vu1Thread.WriteCol(vif);
				p += 5;
				n -= 5;
				continue;
			}
			default:
			{
				if (c < 0x60 || vifCmdHandler[1][c] != vifCmdHandler[1][0x6c] || nVif[1].bSize)
					goto out;
				// UNPACK whose data is all here: vifUnpackSetup, nVifUnpack, VU_Thread::VifUnpack
				u32 num = (w >> 16) & 0xff;
				if (num == 0)
					num = 256;
				const u32 gsize = nVifT[c & 0x0f];
				const u32 cl = regs.cycle.cl;
				const u32 wl = regs.cycle.wl ? regs.cycle.wl : 256;
				u32 size;
				if (wl <= cl)
					size = (num * gsize + 3) / 4;
				else
				{
					const u32 k = cl * (num / wl) + std::min(num % wl, cl);
					size = (k * gsize + 3) >> 2;
				}
				if (size == 0 || size + 1 > n)
					goto out;
				regs.code = w;
				if (++vif.unpackcalls > 3 && vif.queued_program)
					vifExecQueue(1);
				vif.usn = (w >> 14) & 0x01;
				regs.num = num;
				vif.tag.size = size;
				u32 addr = w;
				if ((addr >> 15) & 1)
					addr += regs.tops;
				vif.tag.addr = (addr << 4) & 0x3ff0;
				vif.cl = 0;
				vif.cmd = w >> 24;
				vif.tag.cmd = vif.cmd;
				vif.pass = 1;
				vif.start_aligned = 4 - ((n - 1) & 0x3);
				if (!vu1Thread.VifUnpackZc(vif, regs, reinterpret_cast<const u8*>(p + 1), size * 4))
					vu1Thread.VifUnpackHeld(vif, regs, reinterpret_cast<const u8*>(p + 1), size * 4);
				vif.pass = 0;
				vif.tag.size = 0;
				vif.cmd = 0;
				regs.num = 0;
				p += 1 + size;
				n -= 1 + size;
				continue;
			}
		}
		p++;
		n--;
	}
out:
	data_ref = const_cast<u32*>(p);
	size_ref = n;
	return p != start;
}

// vifoff bit 1048576 off: the same decoder, with an UNPACK's packet made straight from registers. What vif1Express
// stores for every code and reads back at once in wider pieces is written once here, when the decoder stops or hands over.
static __ri bool vif1ExpressDirect(u32*& data_ref, u32& size_ref)
{
	vifStruct& vif = vif1;
	VIFregisters& regs = vif1Regs;
	const bool mii = regs.err.MII;
	if (!mii && vif.irq && !CHECK_VIF1STALLHACK)
		return false; // the general loop ends the transfer here
	const u32* p = data_ref;
	u32 n = size_ref;
	const u32* const start = p;
	// Held here and written once, when somebody may look: the last code, the write cycle, and what the last UNPACK
	// leaves in vif1 (each code wrote them all over again).
	u32 code = regs.code, cycle;
	std::memcpy(&cycle, &regs.cycle, 4);
	bool unpacked = false;
	VU_Thread::UnpackHead h;
	std::memcpy(&h.tag_wlcl, &vif.tag.wl, 4);
	const auto settle = [&]() {
		regs.code = code;
		std::memcpy(&regs.cycle, &cycle, 4);
		if (unpacked)
		{
			vif.usn = (h.code >> 14) & 1;
			vif.tag.addr = h.addr;
			vif.tag.cmd = h.code >> 24;
			vif.start_aligned = static_cast<u8>(h.start_aligned);
			vif.tag.size = 0;
			vif.cl = 0;
			vif.pass = 0;
			vif.cmd = 0;
			regs.num = 0;
			unpacked = false;
		}
	};
	while (n)
	{
		const u32 w = p[0];
		if (!mii && (w >> 31))
			break; // interrupt bit: the general loop
		const u32 c = (w >> 24) & 0x7f;
		switch (c)
		{
			case 0x00: // NOP
				if (n > 1 && ((p[1] >> 24) & 0x7f) == 0x6 && (p[1] & 0x1))
					goto out; // MSKPATH3 next: the NOP stalls the transfer
				code = w;
				if (vif.queued_program)
					vifExecQueue(1);
				break;
			case 0x01: // STCYCL
				code = w;
				cycle = (cycle & 0xffff0000u) | (w & 0xffffu);
				break;
			case 0x02: // OFFSET
				code = w;
				regs.stat.DBF = false;
				regs.ofst = w & 0x3ff;
				regs.tops = regs.base;
				break;
			case 0x03: // BASE
				code = w;
				regs.base = w & 0x3ff;
				break;
			case 0x04: // ITOP
				code = w;
				regs.itops = w & 0x3ff;
				break;
			case 0x05: // STMOD
				code = w;
				regs.mode = w & 0x3;
				break;
			case 0x07: // MARK
				code = w;
				regs.mark = static_cast<u16>(w);
				regs.stat.MRK = true;
				break;
			case 0x14: // MSCAL
			case 0x17: // MSCNT
			{
				if (vif.waitforvu || regs.itops > 0x3ffu)
					goto out;
				code = w;
				// vifFlush: a queued program first, then VU1 must be idle
				if (vif.queued_program)
					vifExecQueue(1);
				if (VU0.VI[REG_VPU_STAT].UL & 0x500)
					goto out; // the general handler waits for VU1 (its flush finds nothing left to start)
				// vuExecMicro under MTVU: queued, started later
				regs.itop = regs.itops;
				regs.top = regs.tops & 0x3ff;
				if (regs.stat.DBF)
				{
					regs.tops = regs.base;
					regs.stat.DBF = false;
				}
				else
				{
					regs.tops = regs.base + regs.ofst;
					regs.stat.DBF = true;
				}
				vif.queued_program = true;
				vif.queued_pc = (c == 0x17) ? ~0u : (w & 0x7ffu);
				vif.unpackcalls = 0;
				vif.queued_gif_wait = false;
				if (n > 1 && ((p[1] >> 24) & 0x60) == 0x60) // an UNPACK right after
					vifExecQueue(1);
				break;
			}
			case 0x30: // STROW
			case 0x31: // STCOL
			{
				if (n < 5)
					goto out;
				code = w;
				settle(); // (they send on what vif1 holds)
				u128& dst = (c == 0x30) ? vif.MaskRow : vif.MaskCol;
				std::memcpy(&dst, p + 1, 16);
				vif.tag.addr = 4;
				vif.tag.size = 0;
				if (c == 0x30)
					vu1Thread.WriteRow(vif);
				else
					vu1Thread.WriteCol(vif);
				p += 5;
				n -= 5;
				continue;
			}
			default:
			{
				if (c < 0x60 || vifCmdHandler[1][c] != vifCmdHandler[1][0x6c] || nVif[1].bSize)
					goto out;
				// UNPACK whose data is all here: vifUnpackSetup, nVifUnpack, VU_Thread::VifUnpack
				u32 num = (w >> 16) & 0xff;
				if (num == 0)
					num = 256;
				const u32 gsize = nVifT[c & 0x0f];
				const u32 cl = cycle & 0xff;
				const u32 wl = ((cycle >> 8) & 0xff) ? ((cycle >> 8) & 0xff) : 256;
				u32 size;
				if (wl <= cl)
					size = (num * gsize + 3) / 4;
				else
				{
					const u32 k = cl * (num / wl) + std::min(num % wl, cl);
					size = (k * gsize + 3) >> 2;
				}
				if (size == 0 || size + 1 > n)
					goto out;
				code = w;
				if (++vif.unpackcalls > 3 && vif.queued_program)
					vifExecQueue(1);
				u32 addr = w;
				if ((addr >> 15) & 1)
					addr += regs.tops;
				h.addr = (addr << 4) & 0x3ff0;
				h.words = size;
				h.code = w;
				h.cycle = cycle;
				h.num = num;
				h.start_aligned = 4 - ((n - 1) & 0x3);
				if (vu1Thread.VifUnpackDirect(h, regs, reinterpret_cast<const u8*>(p + 1)))
				{
					unpacked = true;
					p += 1 + size;
					n -= 1 + size;
					continue;
				}
				unpacked = false; // (all of it is written now)
				settle();
				vif.usn = (w >> 14) & 0x01;
				regs.num = num;
				vif.tag.size = size;
				vif.tag.addr = (addr << 4) & 0x3ff0;
				vif.cl = 0;
				vif.cmd = w >> 24;
				vif.tag.cmd = vif.cmd;
				vif.pass = 1;
				vif.start_aligned = 4 - ((n - 1) & 0x3);
				if (!vu1Thread.VifUnpackZc(vif, regs, reinterpret_cast<const u8*>(p + 1), size * 4))
					vu1Thread.VifUnpackHeld(vif, regs, reinterpret_cast<const u8*>(p + 1), size * 4);
				vif.pass = 0;
				vif.tag.size = 0;
				vif.cmd = 0;
				regs.num = 0;
				p += 1 + size;
				n -= 1 + size;
				continue;
			}
		}
		p++;
		n--;
	}
out:
	settle();
	data_ref = const_cast<u32*>(p);
	size_ref = n;
	return p != start;
}

// Interprets packet
_vifT void vifTransferLoop(u32* &data) {
	vifStruct& vifX = GetVifX;

	u32& pSize = vifX.vifpacketsize;

	int ret = 0;

	vifXRegs.stat.VPS |= VPS_TRANSFERRING;
	vifXRegs.stat.ER1  = false;
	//VIF_LOG("Starting VIF%d loop, pSize = %x, stalled = %x", idx, pSize, vifX.vifstalled.enabled );
	const bool express = idx && THREAD_VU1 && !(g_vifoff & 256);
	const bool direct = !(g_vifoff & 1048576) && vu1Thread.MayUnpackDirect();
	while (pSize > 0 && !vifX.vifstalled.enabled) {

		if (express && !vifX.cmd && (direct ? vif1ExpressDirect(data, pSize) : vif1Express(data, pSize)))
			continue;

		if (idx && g_vif1Early && vif1EarlyUnsafe(vifX.cmd ? (static_cast<u32>(vifX.cmd) << 24) : data[0]))
		{
			vifX.vifstalled.enabled = VifStallEnable(vif1ch);
			vifX.vifstalled.value = VIF_TIMING_BREAK;
			break;
		}

		if(!vifX.cmd) { // Get new VifCode

			if(!vifXRegs.err.MII)
			{
				if(vifX.irq && !CHECK_VIF1STALLHACK)
					break;

				vifX.irq      |= data[0] >> 31;
			}

			vifXRegs.code = data[0];
			vifX.cmd	  = data[0] >> 24;


			VIF_LOG("New VifCMD %x tagsize %x irq %d", vifX.cmd, vifX.tag.size, vifX.irq);
			if (IsDevBuild && TraceLogging.EE.VIFcode.IsActive()) {
				// Pass 2 means "log it"
				vifCmdHandler[idx][vifX.cmd & 0x7f](2, data);
			}
		}

		if (idx && vifX.pass == 0 && !(g_vifoff & 1) && vif1OneWordCode(data))
		{
			data++;
			pSize--;
			continue; // a register write: no stall can have come of it but NOP's (tested at the top)
		}
		if (idx && vifX.pass == 0 && !(g_vifoff & 128) && vifCmdHandler[1][vifX.cmd & 0x7f] == vifCmdHandler[1][0x6c] &&
			vif1UnpackWhole(data, pSize))
			continue;
		if (idx && vifX.pass == 0 && !(g_vifoff & 2) && vifCmdHandler[1][vifX.cmd & 0x7f] == vifCmdHandler[1][0x6c])
		{
			// UNPACK: the setup pass, then (as the next turn of the loop would) its data.
			vifUnpackSetup<1>(data);
			data++;
			pSize--;
			if (pSize > 0 && !vifX.vifstalled.enabled)
			{
				ret = nVifUnpack<1>(reinterpret_cast<const u8*>(data));
				data += ret;
				pSize -= ret;
			}
			continue;
		}
		if (idx)
		{
			vu1Thread.FlushDeferred(); // the other codes may wait on the GS or the VU thread: what is queued goes first
		}
		ret = vifCmdHandler[idx][vifX.cmd & 0x7f](vifX.pass, data);
		data   += ret;
		pSize  -= ret;
		if (vifX.vifstalled.enabled)
		{
			int current_STR = idx ? vif1ch.chcr.STR : vif0ch.chcr.STR;
			if (!current_STR)
				DevCon.Warning("Warning! VIF%d stalled during FIFO transfer!", idx);
		}
	}
}

_vifT static __fi bool vifTransfer(u32 *data, int size, bool TTE) {
	vifStruct& vifX = GetVifX;

	// irqoffset necessary to add up the right qws, or else will spin (spiderman)
	int transferred = vifX.irqoffset.enabled ? vifX.irqoffset.value : 0;

	vifX.vifpacketsize = size;
	// The packet's lines asked for at once (vifoff 16384 off, 2026-12-21): the DMA source sits in EE memory, mostly
	// not in this core's cache (device: vifTransferLoop and the copy to the VU queue ~15% of all DRAM misses). Asked
	// together they arrive in parallel while the first codes are decoded, instead of one miss after another.
	if (idx && !(g_vifoff & 16384))
	{
		const u8* p = reinterpret_cast<const u8*>(data);
		const u8* const e = p + std::min<u32>(static_cast<u32>(size) * 4u, 16384u);
		for (p = reinterpret_cast<const u8*>(reinterpret_cast<uptr>(p) & ~static_cast<uptr>(63)); p < e; p += 64)
			__builtin_prefetch(p, 0, 0);
	}
	const bool defer = idx && THREAD_VU1 && !(g_vifoff & 4);
	if (defer)
		vu1Thread.DeferBegin();
	vifTransferLoop<idx>(data);
	if (defer)
		vu1Thread.DeferEnd();

	transferred += size - vifX.vifpacketsize;

	//Make this a minimum of 1 cycle so if it's the end of the packet it doesnt just fall through.
	//Metal Saga can do this, just to be safe :)
	if (!idx) g_vif0Cycles += std::max(1, (int)((transferred * BIAS) >> 2));
	else	  g_vif1Cycles += std::max(1, (int)((transferred * BIAS) >> 2));

	vifX.irqoffset.value = transferred % 4; // cannot lose the offset

	if (vifX.irq && vifX.cmd == 0) {
		VIF_LOG("Vif%d IRQ Triggering", idx);
		//Always needs to be set to return to the correct offset if there is data left.
		vifX.vifstalled.enabled = VifStallEnable(vifXch);
		vifX.vifstalled.value = VIF_IRQ_STALL;
	}

	if (!TTE) // *WARNING* - Tags CAN have interrupts! so lets just ignore the dma modifying stuffs (GT4)
	{
		transferred  = transferred >> 2;
		transferred = std::min((int)vifXch.qwc, transferred);
		vifXch.madr +=(transferred << 4);
		vifXch.qwc  -= transferred;

		hwDmacSrcTadrInc(vifXch);

		vifX.irqoffset.enabled = false;

		if(!vifXch.qwc)
			vifX.inprogress &= ~0x1;
		else if (vifX.irqoffset.value != 0)
			vifX.irqoffset.enabled = true;
	}
	else
	{
		if(vifX.irqoffset.value != 0){
			vifX.irqoffset.enabled = true;
		}else
			vifX.irqoffset.enabled = false;
	}

	vifExecQueue(idx);

	return !vifX.vifstalled.enabled;
}

// When TTE is set to 1, MADR and QWC are not updated as part of the transfer.
bool VIF0transfer(u32 *data, int size, bool TTE) {
	return vifTransfer<0>(data, size, TTE);
}
bool VIF1transfer(u32 *data, int size, bool TTE) {
	return vifTransfer<1>(data, size, TTE);
}
