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
// 32 a VU1 program start not held back to the end of the transfer.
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
