// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// The key-on and key-off registers: what a read gives, and what two writes before the same sample leave for it.

#include "SPU2/defs.h"
#include "SPU2/regs.h"
#include "SPU2/spu2.h"

#include <gtest/gtest.h>

namespace
{
	class Spu2Keys : public ::testing::TestWithParam<int>
	{
	protected:
		void SetUp() override { Cores[GetParam()].KeyOn = Cores[GetParam()].KeyOff = 0; }
		void TearDown() override { SetUp(); }
		static u32 Addr(u32 reg) { return reg | (static_cast<u32>(GetParam()) << 10); }
		static u16 Read(u32 reg) { return *regtable[Addr(reg) >> 1]; }
	};
} // namespace

TEST_P(Spu2Keys, TwoWritesBeforeASampleStartBothVoices)
{
	V_Core& core = Cores[GetParam()];
	SPU2_FastWrite(Addr(REG_S_KON), 0x0001);
	SPU2_FastWrite(Addr(REG_S_KON), 0x0100);
	SPU2_FastWrite(Addr(REG_S_KON + 2), 0xff81);
	EXPECT_EQ(core.KeyOn, 0x810101u) << "24 voices, so the high half has 8 bits";
	EXPECT_EQ(core.KeyOff, 0u);

	SPU2_FastWrite(Addr(REG_S_KOFF), 0x0002);
	SPU2_FastWrite(Addr(REG_S_KOFF), 0x8000);
	SPU2_FastWrite(Addr(REG_S_KOFF + 2), 0x0004);
	EXPECT_EQ(core.KeyOff, 0x048002u);
}

TEST_P(Spu2Keys, AReadGivesTheLastWriteAlsoAfterTheSample)
{
	V_Core& core = Cores[GetParam()];
	SPU2_FastWrite(Addr(REG_S_KON), 0x0001);
	SPU2_FastWrite(Addr(REG_S_KON), 0x0100);
	SPU2_FastWrite(Addr(REG_S_KOFF + 2), 0x0004);
	core.KeyOn = core.KeyOff = 0; // the sample took them
	EXPECT_EQ(Read(REG_S_KON), 0x0100);
	EXPECT_EQ(Read(REG_S_KOFF + 2), 0x0004);
}

INSTANTIATE_TEST_SUITE_P(BothCores, Spu2Keys, ::testing::Values(0, 1));
