// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

// EE2: the VU0 macro-mode FMAC arithmetic (ADD/SUB/MUL/MADD/MSUB and their
// broadcast and accumulator forms), four lanes at a time.
//
// The semantics are EeFpuModel's (FPU.cpp) exactly, bit for bit, results and
// flags. The interpreter calls the model once per lane through a function call
// each; here the common case runs as vector code:
//
//   * an EE single is widened to a double by integer ops (exponent 0 is a
//     signed zero, exponent 255 an ordinary binade), so every operand converts
//     exactly, whatever FPCR says about denormals;
//   * the adder's guard mask is a per-lane variable shift;
//   * sums and products are exact in double (48 bits at most), and the one
//     rounding is the double->single narrowing, under the same FPCR the scalar
//     model rounds under;
//   * the multiplier's truncated Booth array is evaluated for all four lanes,
//     only when some lane's low product bits make the defect possible.
//
// A lane whose exact value leaves [2^-126, 2^126) (and is not zero) is the
// scalar model's: saturation, the exponent-255 binade, flushed denormals.
//
// Written with the compiler's generic vector types: NEON on arm64, and the
// same source builds on a PC for the equivalence test (tests/ee2vumath).
//
// Before including, EeFpuModel::{Result, Accumulate, AddSub, Mul} must be
// declared (EeFpuModel.h in the emulator).

#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace Ee2VuMath
{
	typedef uint32_t v4u __attribute__((vector_size(16)));
	typedef int32_t v4s __attribute__((vector_size(16)));
	typedef uint32_t v2u __attribute__((vector_size(8)));
	typedef int32_t v2s __attribute__((vector_size(8)));
	typedef uint64_t v2q __attribute__((vector_size(16)));
	typedef int64_t v2sq __attribute__((vector_size(16)));
	typedef double v2d __attribute__((vector_size(16)));
	typedef float v2f __attribute__((vector_size(8)));
	typedef float v4f __attribute__((vector_size(16)));

	// Per lane: the word, and all-ones masks for the O and U the model reports.
	struct Res
	{
		v4u bits;
		v4u ovf;
		v4u unf;
	};

	static inline v4u Splat(uint32_t x) { return v4u{x, x, x, x}; }

	// The rare lanes (the scalar model, the Booth array) go out of line, and
	// under a convention that leaves the caller's registers alone, so the
	// common path's frame is not built for them: without it every caller
	// saves x9-x15 (the JIT keeps guest registers there across its VU calls)
	// and the vector registers the array needs, on every call.
#if defined(__clang__)
#define EE2VM_COLD __attribute__((noinline, cold, preserve_most))
#else
#define EE2VM_COLD __attribute__((noinline, cold))
#endif

	static inline bool Any(v4u m)
	{
#if defined(__aarch64__)
		return vmaxvq_u32((uint32x4_t)m) != 0;
#else
		return (m[0] | m[1] | m[2] | m[3]) != 0;
#endif
	}

	static inline v2u Lo(v4u x) { return __builtin_shufflevector(x, x, 0, 1); }
	static inline v2u Hi(v4u x) { return __builtin_shufflevector(x, x, 2, 3); }

	static inline v4u Exp(v4u x) { return (x >> 23) & 0xFFu; }

	// eeToDouble's reading of exponent 0: a signed zero, whatever the mantissa.
	static inline v4u Clean(v4u x) { return x & ~((v4u)(Exp(x) == 0u) & 0x7FFFFFFFu); }

	// A single-precision result the model would give unchanged: exponent 1..253
	// (so the exact value is a normal below 2^127, nowhere near the EE's top
	// binade or its saturation) and not the smallest normal (which a host may
	// reach by rounding up from below, where the model flushes).
	static inline v4u Normal(v4u r)
	{
		return (v4u)((Exp(r) - 1u) < 253u) & (v4u)((r & 0x7FFFFFFFu) != 0x00800000u);
	}

	static inline v4u Join(v2u lo, v2u hi) { return __builtin_shufflevector(lo, hi, 0, 1, 2, 3); }

	// fpuGuardMask: the smaller operand loses its low (|diff| - 1) mantissa
	// bits, everything but its sign past 24.
	static inline void GuardMask(v4u& a, v4u& b)
	{
		const v4s diff = (v4s)((a >> 23) & 0xFF) - (v4s)((b >> 23) & 0xFF);
		const v4s nd = -diff;
		v4s cb = diff - 1, ca = nd - 1;
		cb = (v4s)((v4u)cb & (v4u)(cb > 0));
		ca = (v4s)((v4u)ca & (v4u)(ca > 0));
		cb = (v4s)((v4u)cb & (v4u)(cb <= 24)) | (v4s)(Splat(24) & ~(v4u)(cb <= 24));
		ca = (v4s)((v4u)ca & (v4u)(ca <= 24)) | (v4s)(Splat(24) & ~(v4u)(ca <= 24));
		const v4u farb = (v4u)(diff >= 25), fara = (v4u)(nd >= 25);
		const v4u mb = (Splat(0xFFFFFFFFu) << (v4u)cb & ~farb) | (Splat(0x80000000u) & farb);
		const v4u ma = (Splat(0xFFFFFFFFu) << (v4u)ca & ~fara) | (Splat(0x80000000u) & fara);
		a &= ma;
		b &= mb;
	}

	static inline void FromModel(Res& r, int i, const EeFpuModel::Result& s)
	{
		r.bits[i] = s.bits;
		r.ovf[i] = s.overflow ? ~0u : 0u;
		r.unf[i] = s.underflow ? ~0u : 0u;
	}

	EE2VM_COLD static Res AddSubOdd(Res r, v4u a, v4u b, bool issub, v4u odd)
	{
		for (int i = 0; i < 4; i++)
			if (odd[i])
				FromModel(r, i, EeFpuModel::AddSub(a[i], b[i], issub));
		return r;
	}

	// EeFpuModel::AddSub on four lanes. `want` limits the scalar fallbacks to
	// the lanes the caller keeps.
	static inline Res AddSub4(v4u a, v4u b, bool issub, v4u want)
	{
		// The guard mask makes the sum exact in 48 bits, so the host's single
		// add (correctly rounded under the same FPCR) is the model's one
		// rounding, wherever the result is an ordinary normal.
		v4u ma = a, mb = b;
		GuardMask(ma, mb);
		ma = Clean(ma);
		mb = Clean(mb);
		if (issub)
			mb ^= 0x80000000u;
		Res r;
		r.bits = (v4u)((v4f)ma + (v4f)mb);
		r.ovf = Splat(0);
		r.unf = Splat(0);
		// An exact zero (x + -x, or two zeros) takes its sign by the same IEEE
		// rule in single as in the model's double; any other zero or tiny
		// result is a flush the model reports, so it is the model's.
		const v4u exact_zero = (v4u)((ma ^ mb) == 0x80000000u) | (v4u)(((ma | mb) & 0x7FFFFFFFu) == 0u);
		const v4u in_range = (v4u)(Exp(ma) != 255u) & (v4u)(Exp(mb) != 255u);
		const v4u plain = in_range & (Normal(r.bits) | exact_zero);
		const v4u odd = want & ~plain;
		if (__builtin_expect(Any(odd), 0))
			r = AddSubOdd(r, a, b, issub, odd);
		return r;
	}

	// eeBoothPartial / eeBoothCorrection / eeCarrySaveAdd, per lane.
	template <int Bit>
	static inline v4u BoothWindow(v4u b)
	{
		return (Bit ? (b >> (Bit * 2 - 1)) : (b << 1)) & 7u;
	}

	template <int Bit>
	static inline v4u BoothPartial(v4u a, v4u b)
	{
		const v4u win = BoothWindow<Bit>(b);
		v4u x = a << (Bit * 2);
		x += x & (v4u)((win == 3u) | (win == 4u));
		const v4u neg = (v4u)((win >= 4u) & (win <= 6u));
		x ^= neg & (0u - (1u << (Bit * 2)));
		return x & (v4u)((win >= 1u) & (win <= 6u));
	}

	template <int Bit>
	static inline v4u BoothCorrection(v4u b)
	{
		const v4u win = BoothWindow<Bit>(b);
		return (v4u)((win >= 4u) & (win <= 6u)) & (1u << (Bit * 2));
	}

	static inline v4u CarrySave(v4u a, v4u b, v4u c, v4u& carry)
	{
		const v4u u = a ^ b;
		carry = ((u & c) | (a & b)) << 1;
		return u ^ c;
	}

	// Bit 15 of what eeMulArray subtracts: the lanes whose truncated array
	// comes up 2^15 short of the exact product.
	static inline v4u MulArrayShort(v4u a, v4u b)
	{
		const v4u p0 = BoothPartial<0>(a, b), p1 = BoothPartial<1>(a, b);
		const v4u p2 = BoothPartial<2>(a, b), p3 = BoothPartial<3>(a, b);
		const v4u p4 = BoothPartial<4>(a, b), p5 = BoothPartial<5>(a, b);
		const v4u p6 = BoothPartial<6>(a, b), p7 = BoothPartial<7>(a, b);
		v4u c0, c1, c2, c3, c4, c5;
		const v4u s0 = CarrySave(p1, p2, p3, c0);
		const v4u s1 = CarrySave(p4 & ~0x7ffu, p5 & ~0xfffu, p6, c1);
		const v4u hi1 = c1 | BoothCorrection<6>(b) | (p5 & 0x800u);
		const v4u row7 = p7 | ((p5 & 0x400u) + BoothCorrection<5>(b));
		const v4u s2 = CarrySave(p0, s0, c0, c2);
		const v4u s3 = CarrySave(row7, s1, hi1, c3);
		const v4u s4 = CarrySave(c2, s3, c3, c4);
		const v4u s5 = CarrySave(s2, s4, c4, c5);
		const v4u lo = s5 & ~0x7fffu;
		const v4u hi = (c5 + BoothCorrection<7>(b)) & ~0x7fffu;
		return ((lo + hi) ^ (a * b)) & 0x8000u;
	}

	// The lanes whose low product bits leave room for the array's borrow to
	// reach the last place: (prod & ((1 << k) - 1)) < 0x8000, k = 24 when the
	// 48-bit significand product reaches 2^47, else 23. Bits 15..k-1 of the
	// product must be clear; they are in its low word, and bit 47 is bit 16 of
	// prod >> 31.
	static inline v4u LowTailSmall(v4u a, v4u b)
	{
		const v4u lo = a * b;
#if defined(__aarch64__)
		const v4u hi = (v4u)vqdmulhq_s32((int32x4_t)a, (int32x4_t)b); // (2ab) >> 32, a and b below 2^24
#else
		v4u hi;
		for (int i = 0; i < 4; i++)
			hi[i] = static_cast<uint32_t>((static_cast<uint64_t>(a[i]) * b[i]) >> 31);
#endif
		const v4u mask = 0x7F8000u | (((hi >> 16) & 1u) << 23);
		return (v4u)((lo & mask) == 0u);
	}

	// Mul4's rare lanes: `tight` may come up short in the array (they are
	// ordinary normals), `odd` are the model's.
	EE2VM_COLD static Res MulSlow(Res r, v4u fs, v4u ft, v4u tight, v4u odd)
	{
		if (Any(tight))
		{
			const v4u a = (fs & 0x7FFFFFu) | 0x800000u;
			const v4u b = (ft & 0x7FFFFFu) | 0x800000u;
			r.bits += tight & (v4u)(MulArrayShort(a, b) != 0u); // -1 where short
		}
		for (int i = 0; i < 4; i++)
			if (odd[i])
				FromModel(r, i, EeFpuModel::Mul(fs[i], ft[i]));
		return r;
	}

	// EeFpuModel::Mul on four lanes.
	static inline Res Mul4(v4u fs, v4u ft, v4u want)
	{
		// 24 x 24 bits is exact in 48, so the host's single multiply
		// (correctly rounded under the same FPCR) is the model's rounding
		// wherever the result is an ordinary normal; a zero operand gives the
		// signed zero the model gives.
		const v4u ea = Exp(fs), eb = Exp(ft);
		Res r;
		r.bits = (v4u)((v4f)Clean(fs) * (v4f)Clean(ft));
		r.ovf = Splat(0);
		r.unf = Splat(0);
		const v4u in_range = (v4u)(ea != 255u) & (v4u)(eb != 255u);
		const v4u normal = in_range & Normal(r.bits);
		const v4u plain = normal | (in_range & ((v4u)(ea == 0u) | (v4u)(eb == 0u)));

		// eeMulRound: the defect applies to a normal result other than the
		// smallest normal (a decrement there would leave the normals).
		// A multiplier (ft) whose significand ends in 16 or more zeros never
		// comes up short: checked exhaustively against eeMulArray over every
		// fs significand (tests/ee2vumath/tz.cpp; 15 zeros is not enough, and
		// zeros in fs do not help).
		const v4u cand = normal & want & (v4u)((ft & 0xFFFFu) != 0u);
		const v4u tight = cand & LowTailSmall((fs & 0x7FFFFFu) | 0x800000u, (ft & 0x7FFFFFu) | 0x800000u);
		const v4u odd = want & ~plain;
		if (__builtin_expect(Any(tight | odd), 0))
			r = MulSlow(r, fs, ft, tight, odd);
		return r;
	}

	// vuProductSticky: the product stage's ZSUO in VU_STAT_UPDATE's order.
	// The same fast lanes for one value (COP1 ADD.S SUB.S MUL.S), in plain
	// scalar code: what Mul4/AddSub4 give on lane 0.
	struct Res1
	{
		uint32_t bits;
		bool ovf, unf;
	};
	static inline uint32_t Exp1(uint32_t x) { return (x >> 23) & 0xFF; }
	static inline uint32_t Clean1(uint32_t x) { return Exp1(x) == 0 ? (x & 0x80000000u) : x; }
	static inline bool Normal1(uint32_t r) { return Exp1(r) - 1u < 253u && (r & 0x7FFFFFFFu) != 0x00800000u; }
	static inline uint32_t FAdd1(uint32_t a, uint32_t b)
	{
		float x, y;
		std::memcpy(&x, &a, 4);
		std::memcpy(&y, &b, 4);
		const float z = x + y;
		uint32_t r;
		std::memcpy(&r, &z, 4);
		return r;
	}
	static inline uint32_t FMul1(uint32_t a, uint32_t b)
	{
		float x, y;
		std::memcpy(&x, &a, 4);
		std::memcpy(&y, &b, 4);
		const float z = x * y;
		uint32_t r;
		std::memcpy(&r, &z, 4);
		return r;
	}
	static inline Res1 FromModel1(const EeFpuModel::Result& s) { return {s.bits, s.overflow, s.underflow}; }
	EE2VM_COLD static Res1 MulModel1(uint32_t fs, uint32_t ft) { return FromModel1(EeFpuModel::Mul(fs, ft)); }
	EE2VM_COLD static Res1 AddSubModel1(uint32_t a, uint32_t b, bool issub) { return FromModel1(EeFpuModel::AddSub(a, b, issub)); }

	static inline Res1 Mul1(uint32_t fs, uint32_t ft)
	{
		const uint32_t ea = Exp1(fs), eb = Exp1(ft);
		if (__builtin_expect(ea == 255 || eb == 255, 0))
			return MulModel1(fs, ft);
		const uint32_t r = FMul1(Clean1(fs), Clean1(ft));
		if (Normal1(r))
		{
			if (ft & 0xFFFFu) // else never short (see Mul4)
			{
				const uint64_t prod = static_cast<uint64_t>((fs & 0x7FFFFFu) | 0x800000u) * ((ft & 0x7FFFFFu) | 0x800000u);
				const uint32_t mask = 0x7F8000u | (static_cast<uint32_t>(prod >> 47) << 23);
				if (__builtin_expect((static_cast<uint32_t>(prod) & mask) == 0, 0))
					return MulModel1(fs, ft); // the array may come up short
			}
			return {r, false, false};
		}
		if (ea == 0 || eb == 0)
			return {r, false, false};
		return MulModel1(fs, ft);
	}

	static inline Res1 AddSub1(uint32_t a, uint32_t b, bool issub)
	{
		const int32_t diff = static_cast<int32_t>(Exp1(a)) - static_cast<int32_t>(Exp1(b));
		uint32_t ma = a, mb = b;
		if (diff >= 25)
			mb &= 0x80000000u;
		else if (diff > 1)
			mb &= ~0u << (diff - 1);
		if (-diff >= 25)
			ma &= 0x80000000u;
		else if (-diff > 1)
			ma &= ~0u << (-diff - 1);
		ma = Clean1(ma);
		mb = Clean1(mb);
		if (issub)
			mb ^= 0x80000000u;
		const uint32_t r = FAdd1(ma, mb);
		const bool exact_zero = (ma ^ mb) == 0x80000000u || ((ma | mb) & 0x7FFFFFFFu) == 0;
		if (Exp1(ma) != 255 && Exp1(mb) != 255 && (Normal1(r) || exact_zero))
			return {r, false, false};
		return AddSubModel1(a, b, issub);
	}

	static inline v4u ProductSticky(const Res& p)
	{
		const v4u sign = (p.bits >> 30) & 2u;
		const v4u zero = (v4u)((p.bits & 0x7FFFFFFFu) == 0u) & 1u;
		const v4u plain = sign | zero;
		const v4u under = sign | 5u;
		const v4u over = sign | 8u;
		return (over & p.ovf) | (under & p.unf & ~p.ovf) | (plain & ~p.ovf & ~p.unf);
	}

	// EeFpuModel::MulAccumulate on four lanes; `sticky` gets each lane's
	// product sticky.
	static inline Res MulAcc4(v4u acc, v4u fs, v4u ft, bool issub, v4u want, v4u& sticky)
	{
		const Res p = Mul4(fs, ft, want);
		sticky = ProductSticky(p);
		Res r = AddSub4(acc, p.bits, issub, want & ~p.ovf);
		if (__builtin_expect(Any(want & p.ovf), 0))
		{
			// An overflowing product ends the instruction: it is the result.
			const v4u o = p.ovf;
			r.bits = (r.bits & ~o) | ((p.bits ^ (issub ? 0x80000000u : 0u)) & o);
			r.ovf = (r.ovf & ~o) | (p.ovf & o);
			r.unf = (r.unf & ~o) | (p.unf & o);
		}
		return r;
	}

	// VU_MAC_UPDATE for the lanes in `en` (x is lane 0) and VU_MACx_CLEAR for
	// the rest, then VU_STAT_UPDATE. Returns the words to store; sets the two
	// flag words.
	static inline v4u Flags(const Res& r, v4u en, v4u sticky, uint32_t& macflag, uint32_t& statusflag)
	{
		const v4u s = r.bits & 0x80000000u;
		const v4u o = r.ovf;
		const v4u u = r.unf & ~o;
		const v4u z = ~o & (r.unf | (v4u)((r.bits & 0x7FFFFFFFu) == 0u));
		const v4u nib = ((z & 1u) | ((s >> 31) << 4) | (u & 0x100u) | (o & 0x1000u)) & en;
		const v4u sh = nib << v4u{3, 2, 1, 0};
		const uint32_t mac = sh[0] | sh[1] | sh[2] | sh[3];
		macflag = (macflag & ~0xFFFFu) | mac;

		uint32_t newflag = 0;
		if (mac & 0x000F) newflag = 0x1;
		if (mac & 0x00F0) newflag |= 0x2;
		if (mac & 0x0F00) newflag |= 0x4;
		if (mac & 0xF000) newflag |= 0x8;
		const v4u st = sticky & en;
		const uint32_t extra = st[0] | st[1] | st[2] | st[3];
		statusflag = (statusflag & 0xFC0) | newflag | ((newflag | extra) << 6);

		return (r.bits & ~o) | ((s | 0x7FFFFFFFu) & o);
	}
} // namespace Ee2VuMath
