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
// UNPACK whose data is all in the packet in one step (vif1UnpackWhole).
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

// Interprets packet
_vifT void vifTransferLoop(u32* &data) {
	vifStruct& vifX = GetVifX;

	u32& pSize = vifX.vifpacketsize;

	int ret = 0;

	vifXRegs.stat.VPS |= VPS_TRANSFERRING;
	vifXRegs.stat.ER1  = false;
	//VIF_LOG("Starting VIF%d loop, pSize = %x, stalled = %x", idx, pSize, vifX.vifstalled.enabled );
	while (pSize > 0 && !vifX.vifstalled.enabled) {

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
			vu1Thread.FlushDeferred(); // the other codes may wait on the GS or the VU thread: what is queued goes first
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
