// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once
#include "common/Pcsx2Types.h"

// Bench (debug.armsx2.vifshadow=1): parse a VIF1 DMA ahead at its start and check EE's reads against it.
void VifShadowStart();
void VifShadowCheck(const u32* p);
void VifShadowEnd();

// Bench (debug.armsx2.vifstage=1, needs vifshadow): the data of a parsed DMA is copied to a stage buffer, EE passes
// unpacks to MTVU as addresses into it instead of copying the data into the ring.
const u8* VifStageLookup(const u8* data, u32 size); // EE: stage copy of [data, data+size) or nullptr
void VifStageWaitReady(const u8* p);                // MTVU: wait until the stage has written p
void VifStageReleased(u32 gen);                     // MTVU: DMA gen consumed
u32 VifStageCheckSum(const u8* p, u32 size);
struct vifStruct;
struct VIFregisters;
// MTVU (debug.armsx2.vifpreunpack=1): put the stage's ready-made vectors for this unpack into VU memory; false: not
// available, do the unpack. With vifstagecheck=1 it does the real unpack itself and compares.
bool VifStageUnpack(const u8* p, vifStruct& vif, VIFregisters& regs, void (*real_unpack)(void*, VIFregisters&));         // bench check (debug.armsx2.vifstagecheck=1), else 0
