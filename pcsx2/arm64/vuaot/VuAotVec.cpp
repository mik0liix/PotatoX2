// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// vu-aot loop vectorization across iterations (prototype): analysis helpers.

#include "VuAotIR.h"

#include <cstdio>
#include <string>

namespace vuaot
{
	// Prints a node-local IR function, one instruction per line (analysis only).
	void VecDumpNodeFn(const ir::Function& f, FILE* out)
	{
		using namespace ir;
		for (size_t b = 0; b < f.blocks.size(); b++)
		{
			const Block& bl = f.blocks[b];
			std::fprintf(out, "  b%zu node=%d cycles=%u term=%d cond=%%%u succs=", b, bl.node, bl.cycles, static_cast<int>(bl.term), bl.cond);
			for (int s : bl.succs)
				std::fprintf(out, "b%d ", s);
			std::fprintf(out, "\n");
			for (ValueId p : bl.phis)
				std::fprintf(out, "    %%%u = phi %s\n", p, var::Name(f.insts[p].var).c_str());
			for (ValueId v : bl.insts)
			{
				const Inst& in = f.insts[v];
				std::string a;
				if (in.op == Op::Leave || in.op == Op::Exit)
				{
					for (size_t k = 0; k < in.args.size(); k++)
						if (in.args[k])
							a += " " + (k < var::Count ? var::Name(static_cast<u32>(k)) : "x" + std::to_string(k)) + "=%" + std::to_string(in.args[k]);
				}
				else
					for (size_t k = 0; k < in.args.size(); k++)
						a += in.args[k] ? " %" + std::to_string(in.args[k]) : " -";
				std::fprintf(out, "    %%%u = %s%s sub=%u mask=%x lane=%u imm=%d pc=%04x word=%08x var=%s type=%d |%s\n", v,
					OpName(in.op), in.dead ? "(dead)" : "", in.sub, in.mask, in.lane, in.imm, in.pc, in.word,
					in.var < var::Count ? var::Name(in.var).c_str() : "-", static_cast<int>(in.type), a.c_str());
			}
		}
	}
} // namespace vuaot
