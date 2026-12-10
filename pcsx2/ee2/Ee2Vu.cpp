// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

// EE2: the VU0 macro FMAC instructions (COP2 ADD/SUB/MUL/MADD/MSUB in all
// their broadcast, I, Q and accumulator forms) as whole-vector C++.
//
// Each replaces the interpreter's VADD()... (VUops.cpp) for one EE
// instruction: the same reads, the same lane words, the same MAC and status
// flags and the same SYNCMSFLAGS. The arithmetic is Ee2VuMath's, checked
// against the scalar model by tests/ee2vumath.
//
// The interpreter first runs a busy VU0 to its end (COP2_SPECIAL ->
// _vu0FinishMicro), which moves the EE's cycle count. That case is left to
// it: the function returns false and the JIT calls the interpreter's handler.

#include "../VUmicro.h"
#include "ee2/Ee2.h"

#include "Common.h"
#include "R5900.h"
#include "VU.h"
#include "EeFpuModel.h"
#include "vtlb.h"
#include "Config.h"

#include "ee2/Ee2VuMath.h"

#include <cstring>

namespace ee2
{
	namespace
	{
		using namespace Ee2VuMath;

		enum Kind { kAdd, kSub, kMul, kMAdd, kMSub };
		enum Src { kX, kY, kZ, kW, kVec, kI, kQ, kOp }; // kOp: OPMULA/OPMSUB's rotated operands

		template <Kind K, Src S, bool ToAcc>
		EE2_KEEPREGS bool VuMacro(u32 code)
		{
			if (VU0.VI[REG_VPU_STAT].UL & 1)
				return false;

			cpuRegs.code = code;
			VU0.code = code;
			const u32 fs = (code >> 11) & 31, ft = (code >> 16) & 31, fd = (code >> 6) & 31;

			v4u a, b;
			std::memcpy(&a, VU0.VF[fs].UL, 16);
			if constexpr (S == kVec)
				std::memcpy(&b, VU0.VF[ft].UL, 16);
			else if constexpr (S == kI)
				b = Splat(VU0.VI[REG_I].UL);
			else if constexpr (S == kQ)
				b = Splat(VU0.VI[REG_Q].UL);
			else
				b = Splat(VU0.VF[ft].UL[S]);

			const v4u en = (v4u)((Splat((code >> 21) & 15) & v4u{8, 4, 2, 1}) != 0u);
			v4u sticky = Splat(0);
			Res r;
			if constexpr (K == kAdd || K == kSub)
				r = AddSub4(a, b, K == kSub, en);
			else if constexpr (K == kMul)
				r = Mul4(a, b, en);
			else
			{
				v4u acc;
				std::memcpy(&acc, VU0.ACC.UL, 16);
				r = MulAcc4(acc, a, b, K == kMSub, en, sticky);
			}

			const v4u out = Flags(r, en, sticky, VU0.macflag, VU0.statusflag);
			// fd 0 is the interpreter's scratch vector (RDzero): never read.
			if (ToAcc || fd != 0)
			{
				u32* const d = ToAcc ? VU0.ACC.UL : VU0.VF[fd].UL;
				v4u old;
				std::memcpy(&old, d, 16);
				const v4u merged = (out & en) | (old & ~en);
				std::memcpy(d, &merged, 16);
			}

			// SYNCMSFLAGS
			VU0.VI[REG_STATUS_FLAG].UL = (VU0.VI[REG_STATUS_FLAG].UL & 0xFF0) | (VU0.statusflag & 0xFCF);
			VU0.VI[REG_MAC_FLAG].UL = VU0.macflag;
			return true;
		}

		// Indexed like Int_COP2SPECIAL1PrintTable (and SPECIAL2, whose FMAC rows
		// sit at the same indices).
		template <bool ToAcc>
		struct Table
		{
			VuMacroFn fn[0x30] = {};
			constexpr Table()
			{
				fn[0x00] = VuMacro<kAdd, kX, ToAcc>;  fn[0x01] = VuMacro<kAdd, kY, ToAcc>;
				fn[0x02] = VuMacro<kAdd, kZ, ToAcc>;  fn[0x03] = VuMacro<kAdd, kW, ToAcc>;
				fn[0x04] = VuMacro<kSub, kX, ToAcc>;  fn[0x05] = VuMacro<kSub, kY, ToAcc>;
				fn[0x06] = VuMacro<kSub, kZ, ToAcc>;  fn[0x07] = VuMacro<kSub, kW, ToAcc>;
				fn[0x08] = VuMacro<kMAdd, kX, ToAcc>; fn[0x09] = VuMacro<kMAdd, kY, ToAcc>;
				fn[0x0A] = VuMacro<kMAdd, kZ, ToAcc>; fn[0x0B] = VuMacro<kMAdd, kW, ToAcc>;
				fn[0x0C] = VuMacro<kMSub, kX, ToAcc>; fn[0x0D] = VuMacro<kMSub, kY, ToAcc>;
				fn[0x0E] = VuMacro<kMSub, kZ, ToAcc>; fn[0x0F] = VuMacro<kMSub, kW, ToAcc>;
				fn[0x18] = VuMacro<kMul, kX, ToAcc>;  fn[0x19] = VuMacro<kMul, kY, ToAcc>;
				fn[0x1A] = VuMacro<kMul, kZ, ToAcc>;  fn[0x1B] = VuMacro<kMul, kW, ToAcc>;
				fn[0x1C] = VuMacro<kMul, kQ, ToAcc>;  fn[0x1E] = VuMacro<kMul, kI, ToAcc>;
				fn[0x20] = VuMacro<kAdd, kQ, ToAcc>;  fn[0x21] = VuMacro<kMAdd, kQ, ToAcc>;
				fn[0x22] = VuMacro<kAdd, kI, ToAcc>;  fn[0x23] = VuMacro<kMAdd, kI, ToAcc>;
				fn[0x24] = VuMacro<kSub, kQ, ToAcc>;  fn[0x25] = VuMacro<kMSub, kQ, ToAcc>;
				fn[0x26] = VuMacro<kSub, kI, ToAcc>;  fn[0x27] = VuMacro<kMSub, kI, ToAcc>;
				fn[0x28] = VuMacro<kAdd, kVec, ToAcc>;  fn[0x29] = VuMacro<kMAdd, kVec, ToAcc>;
				fn[0x2A] = VuMacro<kMul, kVec, ToAcc>;  fn[0x2C] = VuMacro<kSub, kVec, ToAcc>;
				fn[0x2D] = VuMacro<kMSub, kVec, ToAcc>;
			}
		};

		constexpr Table<false> s_fd;
		constexpr Table<true> s_acc;

		// The EE<->VU0 transfers, as VU0.cpp has them once vu0Sync and the
		// interlock wait find VU0 idle (they return at once then).
		EE2_KEEPREGS bool Qmfc2(u32 code)
		{
			if (VU0.VI[REG_VPU_STAT].UL & 1)
				return false;
			cpuRegs.code = code;
			const u32 rt = (code >> 16) & 31, fs = (code >> 11) & 31;
			if (rt != 0)
				cpuRegs.GPR.r[rt].UQ = VU0.VF[fs].UQ;
			return true;
		}

		EE2_KEEPREGS bool Qmtc2(u32 code)
		{
			if (VU0.VI[REG_VPU_STAT].UL & 1)
				return false;
			cpuRegs.code = code;
			const u32 rt = (code >> 16) & 31, fs = (code >> 11) & 31;
			if (fs != 0)
				VU0.VF[fs].UQ = cpuRegs.GPR.r[rt].UQ;
			return true;
		}

		EE2_KEEPREGS bool Cfc2(u32 code)
		{
			if (VU0.VI[REG_VPU_STAT].UL & 1)
				return false;
			cpuRegs.code = code;
			const u32 rt = (code >> 16) & 31, fs = (code >> 11) & 31;
			if (rt == 0)
				return true;
			if (fs == REG_R)
				cpuRegs.GPR.r[rt].UL[0] = VU0.VI[REG_R].UL & 0x7FFFFF;
			else
			{
				cpuRegs.GPR.r[rt].UL[0] = VU0.VI[fs].UL;
				cpuRegs.GPR.r[rt].UL[1] = (VU0.VI[fs].UL & 0x80000000) ? 0xffffffff : 0;
			}
			return true;
		}

		// LQC2/SQC2 where the vtlb maps the line straight to memory; anything
		// else (MMIO, a TLB miss and its exception) is the handler's.
		template <bool Store>
		EE2_KEEPREGS bool Xqc2(u32 code)
		{
			if (VU0.VI[REG_VPU_STAT].UL & 1)
				return false;
			const u32 rs = (code >> 21) & 31, ft = (code >> 16) & 31;
			// Unaligned as given: vtlb_memRead128/Write128 do not mask it either.
			const u32 addr = cpuRegs.GPR.r[rs].UL[0] + static_cast<s16>(code);
			const auto e = vtlb_private::vtlbdata.vmap[addr >> 12];
			if (e.isHandler(addr))
				return false;
			cpuRegs.code = code;
			void* const host = reinterpret_cast<void*>(e.assumePtr(addr));
			if (Store)
				std::memcpy(host, &VU0.VF[ft], 16);
			else if (ft != 0)
				std::memcpy(&VU0.VF[ft], host, 16);
			return true;
		}
		// COP1 ADD.S SUB.S MUL.S: lane 0 of the same four-lane model, which
		// gives the word and the O/U that raiseOrClearOU reports (FPU.cpp).
		void FpuResult(const Res1& r)
		{
			const u32 fd = (cpuRegs.code >> 6) & 31;
			fpuRegs.fpr[fd].SetWord(r.bits);
			u32 c = fpuRegs.fprc[31] & ~(0x00008000u | 0x00004000u); // O U
			if (r.ovf)
				c |= 0x00008000u | 0x00000010u; // O SO
			else if (r.unf)
				c |= 0x00004000u | 0x00000008u; // U SU
			fpuRegs.fprc[31] = c;
		}


		template <bool Sub>
		EE2_KEEPREGS void FpuAddSub()
		{
			const u32 code = cpuRegs.code;
			const u32 fs = fpuRegs.fpr[(code >> 11) & 31].Word(), ft = fpuRegs.fpr[(code >> 16) & 31].Word();
			FpuResult(AddSub1(fs, ft, Sub));
		}

		EE2_KEEPREGS void FpuMul()
		{
			const u32 code = cpuRegs.code;
			const u32 fs = fpuRegs.fpr[(code >> 11) & 31].Word(), ft = fpuRegs.fpr[(code >> 16) & 31].Word();
			FpuResult(Mul1(fs, ft));
		}

		// C.cond.S compares eeToDouble values: in sign-magnitude order, with
		// exponent 0 a (signed, equal) zero. As integers that is this key.
		__fi s32 FpuKey(u32 x)
		{
			if (((x >> 23) & 0xFF) == 0)
				return 0;
			const s32 mag = static_cast<s32>(x & 0x7FFFFFFF);
			return (x & 0x80000000) ? -mag : mag;
		}

		template <int Cond> // 0 EQ, 1 LT, 2 LE
		EE2_KEEPREGS void FpuCompare()
		{
			const u32 code = cpuRegs.code;
			const s32 a = FpuKey(fpuRegs.fpr[(code >> 11) & 31].Word());
			const s32 b = FpuKey(fpuRegs.fpr[(code >> 16) & 31].Word());
			const bool c = Cond == 0 ? a == b : Cond == 1 ? a < b : a <= b;
			fpuRegs.fprc[31] = c ? (fpuRegs.fprc[31] | 0x00800000u) : (fpuRegs.fprc[31] & ~0x00800000u);
		}
	} // namespace

	FpuFastFn LookupFpuFast(u32 code)
	{
		if ((code >> 26) != 0x11 || ((code >> 21) & 31) != 0x10) // COP1 .S
			return nullptr;
		switch (code & 63)
		{
			case 0x00: return FpuAddSub<false>;
			case 0x01: return FpuAddSub<true>;
			case 0x02: return FpuMul;
			case 0x32: return FpuCompare<0>;
			case 0x34: return FpuCompare<1>;
			case 0x36: return FpuCompare<2>;
			default: return nullptr;
		}
	}

	VuMacroFn LookupVuMacro(u32 code)
	{
		const u32 op = code >> 26;
		if (op == 0x36 || op == 0x3E) // LQC2 SQC2
		{
			if (!CHECK_EEREC && CHECK_CACHE)
				return nullptr; // the interpreter's data cache model owns memory
			return op == 0x36 ? Xqc2<false> : Xqc2<true>;
		}
		if (op != 0x12)
			return nullptr;
		if (!((code >> 25) & 1))
		{
			switch ((code >> 21) & 31)
			{
				case 1: return Qmfc2;
				case 2: return Cfc2;
				case 5: return Qmtc2;
				default: return nullptr;
			}
		}
		const u32 funct = code & 63;
		if (funct < 0x3C)
			return funct < 0x30 ? s_fd.fn[funct] : nullptr;
		const u32 idx = (code & 3) | ((code >> 4) & 0x7C);
		return idx < 0x30 ? s_acc.fn[idx] : nullptr;
	}

	bool DecodeFmac(u32 code, int& kind, int& src, bool& to_acc)
	{
		if ((code >> 26) != 0x12 || !((code >> 25) & 1))
			return false;
		const u32 funct = code & 63;
		u32 idx;
		if (funct < 0x30)
			idx = funct, to_acc = false;
		else if (funct >= 0x3C)
			idx = (code & 3) | ((code >> 4) & 0x7C), to_acc = true;
		else
			return false;
		// The rows of Table above.
		if (idx < 0x10)
		{
			static constexpr int k[4] = {kAdd, kSub, kMAdd, kMSub};
			kind = k[idx >> 2];
			src = static_cast<int>(idx & 3);
			return true;
		}
		if (idx >= 0x18 && idx <= 0x1B)
		{
			kind = kMul;
			src = static_cast<int>(idx & 3);
			return true;
		}
		switch (idx)
		{
			case 0x1C: kind = kMul; src = kQ; return true;
			case 0x1E: kind = kMul; src = kI; return true;
			case 0x20: kind = kAdd; src = kQ; return true;
			case 0x21: kind = kMAdd; src = kQ; return true;
			case 0x22: kind = kAdd; src = kI; return true;
			case 0x23: kind = kMAdd; src = kI; return true;
			case 0x24: kind = kSub; src = kQ; return true;
			case 0x25: kind = kMSub; src = kQ; return true;
			case 0x26: kind = kSub; src = kI; return true;
			case 0x27: kind = kMSub; src = kI; return true;
			case 0x28: kind = kAdd; src = kVec; return true;
			case 0x29: kind = kMAdd; src = kVec; return true;
			case 0x2A: kind = kMul; src = kVec; return true;
			case 0x2C: kind = kSub; src = kVec; return true;
			case 0x2D: kind = kMSub; src = kVec; return true;
			case 0x2E: kind = to_acc ? kMul : kMSub; src = kOp; return true; // OPMULA, OPMSUB
			default: return false;
		}
	}

	// The whole operation again through the model's four-lane form, for the
	// in-line code whose quick test found a lane it cannot vouch for. Gives
	// what that code gives on its common path: the words to store (overflow
	// saturated), each lane's flags as nibbles at bits 0 (Z) 4 (S) 8 (U) 12 (O),
	// and the product sticky in the same layout (MADD/MSUB, else 0).
	void EE2_KEEPREGS KeepRun(void (*fn)())
	{
		fn();
	}

	void VuCatchUp()
	{
		if (!(VU0.VI[REG_VPU_STAT].UL & 1))
			return;
		const s64 behind = static_cast<s64>(cpuRegs.cycle - VU0.cycle);
		if (behind >= 0)
			CpuVU0->Execute(static_cast<s32>(behind));
	}

	void EE2_KEEPREGS VuFmacFix(u32 code)
	{
		int kind = 0, src = 0;
		bool to_acc = false;
		DecodeFmac(code, kind, src, to_acc);
		auto& t = g_ee2Ctx.vtmp;
		v4u a, b, acc;
		std::memcpy(&a, t[0], 16);
		std::memcpy(&b, t[1], 16);
		std::memcpy(&acc, t[2], 16);
		const v4u en = (v4u)((Splat((code >> 21) & 15) & v4u{8, 4, 2, 1}) != 0u);
		v4u sticky = Splat(0);
		Res r;
		if (kind == kAdd || kind == kSub)
			r = AddSub4(a, b, kind == kSub, en);
		else if (kind == kMul)
			r = Mul4(a, b, en);
		else
			r = MulAcc4(acc, a, b, kind == kMSub, en, sticky);
		const v4u s = r.bits & 0x80000000u;
		const v4u o = r.ovf;
		const v4u u = r.unf & ~o;
		const v4u z = ~o & (r.unf | (v4u)((r.bits & 0x7FFFFFFFu) == 0u));
		const v4u nib = (z & 1u) | (s >> 27) | (u & 0x100u) | (o & 0x1000u);
		const v4u out = (r.bits & ~o) | ((s | 0x7FFFFFFFu) & o);
		// ProductSticky's ZSUO bits 0-3 to the nibble layout.
		const v4u st = (sticky & 1u) | ((sticky & 2u) << 3) | ((sticky & 4u) << 6) | ((sticky & 8u) << 9);
		std::memcpy(t[3], &out, 16);
		std::memcpy(t[4], &nib, 16);
		std::memcpy(t[5], &st, 16);
	}
} // namespace ee2
