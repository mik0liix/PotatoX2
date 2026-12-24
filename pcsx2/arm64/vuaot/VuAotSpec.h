// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

// vu-aot: a program specialised on the list it interprets.
//
// Some VU1 programs are interpreters: a header in VU memory holds a list of what to do (which value to load, which
// routine to jump through, where to store), and the program decodes that same list again for every element it draws.
// God of War II's particles do: about 2100 host instructions a particle, half of them decoding and register jumps.
//
// Specialise() runs such a program ahead of time over the list's words and writes the same program without the
// interpreting: a VU program again, for the ordinary compiler. Every slot the original executes keeps its slot (a
// resolved instruction becomes a NOP), so latencies, Q, P and the flags are what they were; loads and stores at known
// addresses become absolute; what only fed resolved instructions goes.
//
// The new program stands for the original exactly while, at entry,
//   - the program memory holds what it held here (the caller knows it by program identity),
//   - TOP and ITOP are the ones given, and the list's cells (Spec::cells) hold the same words,
//   - the integer registers that bound its store addresses hold one of the values they were followed from (Spec::regs),
// and with the registers of Spec::endVi / endVf written after it: values known in advance, which it no longer computes.
// No store of the original can change a cell of the list unseen: every store address is known or one of a few known
// values, or the program is declined.

#include "common/Pcsx2Defs.h"

#include <string>
#include <vector>

namespace vuaot
{
	struct Spec
	{
		struct Cell
		{
			u16 word; // index of the 32-bit word in VU memory
			u32 value;
		};
		struct Reg
		{
			u8 reg;
			std::vector<u16> values; // the register holds one of these at entry
		};
		struct End
		{
			u8 reg, comp; // comp: 0-3 of a VF register (unused for VI)
			u32 value;
		};
		struct Exit
		{
			u16 from, to; // TPC (in pairs) this program ends with, and the original's
		};
		std::vector<u8> micro; // 16 KB: the new program, entered at the same address
		std::vector<Cell> cells;
		std::vector<Reg> regs;
		std::vector<End> endVi, endVf;
		std::vector<Exit> exits;
		u64 code = 0; // the 256-byte blocks of program memory it was made from (bit n: block n)
		u32 top = 0, itop = 0;
		u32 slots = 0; // executed slots it holds
		u32 work = 0; // ... of them, not empty
		u32 jumps = 0; // register jumps resolved
		u32 passes = 0;
	};

	// `micro`: 16 KB of program memory; `mem`: 16 KB of data memory; `vi`: the integer registers at entry.
	bool Specialise(const u8* micro, const u8* mem, const u16* vi, u32 startPC, u32 top, u32 itop, Spec& out, std::string* why);
} // namespace vuaot
