// SPDX-FileCopyrightText: 2026 ARMSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include <cstdlib>
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "common/Pcsx2Defs.h"

// Off bits for the VU code-generation changes of the 2026-12-17 VU1 batch (microVU and vu-aot alike),
// read once: debug.armsx2.vuoff, or the env DEBUG_ARMSX2_VUOFF for the headless runners under qemu,
// where there are no properties. Every change is on by default; a set bit puts the old code back.
//   1  ITOF4/12/15 and FTOI4/12/15 as a scale load + FMUL around the conversion again, not one
//      fixed-point SCVTF / FCVTZS (#4 / #12 / #15 fraction bits).
//   2  vu-aot regions keep at most 14 vector and 6 general homes again, not 16 / 8 (a region whose
//      nodes 16 / 8 would not fit falls back to 14 / 6 by itself).
//   4  vu-aot clamps every clamped operand again in clamp mode 1, not skipping clean values (finite,
//      not NaN: results of ADD / SUB / MUL / MADD / MSUB of clamped or clean operands under RZ, ITOF,
//      ABS / MAX / MINI of clean values, finite constants), which the clamp leaves unchanged.
//   8  vu-aot gives clamped homes (a register or slot holding a VF's clamped copy) only to VFs the
//      region never writes, not also to written ones refreshed at the ends of the nodes writing them.
//  16  vu-aot's CLIP judgement as before (four constant loads per CLIP), not the shorter sequence
//      with the node's CLIPs sharing two constants.
//  32  vu-aot's MAX / MINI take the one-instruction signed form only against VF0, not also against
//      sign-clear constants and VFs the region checks non-negative at its entries.
//  64  vu-aot makes every broadcast where it is used, not once per node for an FMAC's scalar Ft or
//      a CLIP's |w| that several ops use.
// 128  vu-aot's FTOI always fixes NaN lanes, also for a clamped or clean operand (which has none).
// 256  vu-aot stores x, y, z to a computed address as D, lane move, S, not D post-increment + ST1.
// 512  vu-aot loop checkpoints as CMP, branch, SUB, not SUBS + branch when their cycles cover `need`.
// 1024 vu-aot puts constants into homes and FMAND / FMOR / FMEQ masks through a register, not
//      as immediates.
// 2048 vu-aot's FTOIs each load their saturation constant, not one shared by the node.
// 4096 vu-aot's JR and program-end exits store every home, not only those of variables some path
//      from the region's entries to that exit changes.
// 8192 vu-aot's home choice counts a renamed variable's destination only, not also its source's read.
// 16384 vu-aot keeps at least 8 general registers out of the homes for a node's temporaries, not 6.
// 32768 vu-aot gives the xyzw MAC pack weights no register home (each node loads them).
// 65536 vu-aot keeps the VI backup, kick address and divide flags at every exit, not only where the next block's pipeline state has them pending.
// 131072 vu-aot keeps all twelve flag-ring instances at an exit, not only those the next block's pipeline state can read.
// 262144 vu-aot's XGKICK keeps the register homes in the spill slots one by one, not in pairs in a stack frame.
// 524288 vu-aot's XGKICK keeps every register home, not only those something still reads.
// 1048576 vu-aot takes each node's cycles off the counter in the node, not a whole stretch's at its checkpoint.
// 2097152 vu-aot wraps every memory address on its own, instead of one pointer per VI value and node (VU1 memory mirrored).
// 4194304 an XGKICK under MTVU measures its packet, copies it and walks its tags again, not one walk and the copy.
// 8388608 vu-aot runs its loops one trip at a time only, not four trips at once in NEON lanes (VuAotVec.inl) where a
//      loop of whole trips allows it.
// 16777216 vu-aot's four-trip loops carry every written variable from group to group, also one each trip computes anew
//      from values the loop never changes.
// 33554432 vu-aot's four-trip loops ask the C++ helper at every entry how many groups may run, also where the
//      loop's own code can tell.
// 268435456 vu-aot leaves strip loops as the program has them (VuAotGlue.inl).
// 0x80000000 vu-aot sends the last two strips of a glued run the program's own way.
inline u32 vuOffBits()
{
	static const u32 s_bits = [] {
		if (const char* e = std::getenv("DEBUG_ARMSX2_VUOFF"))
			return static_cast<u32>(std::strtoul(e, nullptr, 0));
#if defined(__ANDROID__)
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.vuoff", v) > 0)
			return static_cast<u32>(std::strtoul(v, nullptr, 0));
#endif
		return 0u;
	}();
	return s_bits;
}

// debug.armsx2.kicklight 0 (env DEBUG_ARMSX2_KICKLIGHT): every XGKICK the full C call again, not mVU_XGKICK_light,
// which keeps the caller's registers and asks for room in the GS buffer once for many packets.
inline bool vuKickLight()
{
	static const bool s_on = [] {
		if (const char* e = std::getenv("DEBUG_ARMSX2_KICKLIGHT"))
			return std::atoi(e) != 0;
#if defined(__ANDROID__)
		char v[PROP_VALUE_MAX] = {};
		if (__system_property_get("debug.armsx2.kicklight", v) > 0)
			return std::atoi(v) != 0;
#endif
		return true;
	}();
	return s_on;
}

// The fraction bits of ITOFn / FTOIn (n = 0, 4, 12, 15 for k = 0..3), or 0 when the fixed-point
// conversions are off (bit 1) or k is 0.
inline int vuFixedPointBits(int k)
{
	static constexpr int bits[4] = {0, 4, 12, 15};
	return (vuOffBits() & 1) ? 0 : bits[k & 3];
}
