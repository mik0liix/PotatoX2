// Equivalence test: Ee2VuMath (four-lane) against the scalar EeFpuModel and VU
// flag code it replaces, taken verbatim from the emulator by extract.py.
//
//   python extract.py <repo> ref.inc
//   clang++ -O2 -std=c++20 -ffp-contract=off -I../../pcsx2/ee2 test.cpp -o t && ./t [millions]

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <xmmintrin.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
#define EEFPU_MODEL_CALL
#define __ri inline
#define __fi inline

namespace EeFpuModel
{
	struct Result
	{
		u32 bits;
		bool overflow;
		bool underflow;
	};
	struct Accumulate
	{
		Result product;
		Result result;
	};
} // namespace EeFpuModel

struct MockVU
{
	u32 macflag;
	u32 statusflag;
};

#include "ref.inc"

#include "Ee2VuMath.h"

using namespace Ee2VuMath;

enum Kind { ADD, SUB, MUL, MADD, MSUB };

static void RefOp(Kind k, u32 en, const u32* fs, const u32* ft, const u32* acc, MockVU& vu, u32* dst)
{
	u32 sticky = 0;
	for (int i = 0; i < 4; i++)
	{
		const int shift = 3 - i;
		if (!((en >> (3 - i)) & 1))
		{
			vu.macflag &= ~(0x1111 << shift);
			continue;
		}
		EeFpuModel::Result r;
		u32 ms = 0;
		switch (k)
		{
			case ADD: r = EeFpuModel::AddSub(fs[i], ft[i], false); break;
			case SUB: r = EeFpuModel::AddSub(fs[i], ft[i], true); break;
			case MUL: r = EeFpuModel::Mul(fs[i], ft[i]); break;
			default:
			{
				const EeFpuModel::Accumulate a = EeFpuModel::MulAccumulate(acc[i], fs[i], ft[i], k == MSUB);
				r = a.result;
				ms = vuProductSticky(a.product);
			}
		}
		dst[i] = VU_MAC_UPDATE(shift, &vu, r.bits, r.overflow, r.underflow);
		sticky |= ms;
	}
	VU_STAT_UPDATE(&vu, sticky);
}

static void VecOp(Kind k, u32 en, const u32* fs, const u32* ft, const u32* acc, MockVU& vu, u32* dst)
{
	v4u a, b, c;
	std::memcpy(&a, fs, 16);
	std::memcpy(&b, ft, 16);
	std::memcpy(&c, acc, 16);
	const v4u want = (v4u)((Splat(en) & v4u{8, 4, 2, 1}) != 0u);
	v4u st = Splat(0);
	Res r;
	switch (k)
	{
		case ADD: r = AddSub4(a, b, false, want); break;
		case SUB: r = AddSub4(a, b, true, want); break;
		case MUL: r = Mul4(a, b, want); break;
		default: r = MulAcc4(c, a, b, k == MSUB, want, st); break;
	}
	const v4u out = Flags(r, want, st, vu.macflag, vu.statusflag);
	for (int i = 0; i < 4; i++)
		if (want[i])
			dst[i] = out[i];
}

static u64 s_rng = 0x9E3779B97F4A7C15ull;
static u32 Rand()
{
	s_rng ^= s_rng << 13;
	s_rng ^= s_rng >> 7;
	s_rng ^= s_rng << 17;
	return (u32)(s_rng >> 16);
}

static float BitsF(u32 b) { float f; std::memcpy(&f, &b, 4); return f; }
static u32 FBits(float f) { u32 b; std::memcpy(&b, &f, 4); return b; }

// Operands the way game code has them, plus the edges.
static u32 Value(u32 near)
{
	static const u32 edge[] = {0, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x00800000u, 0x80800000u, 0x7F800000u,
		0x7F7FFFFFu, 0x00000001u, 0x007FFFFFu, 0x3F800000u, 0xBF800000u, 0x3F000000u, 0x40000000u, 0x7F000000u,
		0x01000000u, 0x00FFFFFFu, 0x7E800000u, 0x5E800000u, 0x20800000u};
	switch (Rand() % 10)
	{
		case 0: return Rand();
		case 1: return edge[Rand() % (sizeof(edge) / 4)] ^ (Rand() & 1 ? 0 : (Rand() & 3));
		case 2: // small numbers, fractions
			return FBits((float)((int)(Rand() % 2001) - 1000) / (float)(1u << (Rand() % 12)));
		case 3: // typical magnitude, random mantissa
			return (Rand() & 0x80000000u) | ((100 + Rand() % 55) << 23) | (Rand() & 0x7FFFFF);
		case 4: // trailing zeros in the mantissa
			return (Rand() & 0x80000000u) | ((110 + Rand() % 35) << 23) | (Rand() & 0x7FFFFF & (0xFFFFFFFFu << (Rand() % 24)));
		case 5: // close to the other operand: cancellation, guard masking
			return (near ^ (Rand() & 1 ? 0x80000000u : 0)) + (Rand() % 64) - 32;
		case 6: // a few exponents apart from the other operand
			return (near & 0x807FFFFFu) | ((((near >> 23) & 0xFF) + (Rand() % 60) - 30) & 0xFF) << 23 ^ (Rand() & 0xFFF);
		case 7: // extremes of the exponent range
			return (Rand() & 0x807FFFFFu) | ((Rand() & 1 ? Rand() % 8 : 248 + Rand() % 8) << 23);
		case 8: // around 2^-63 / 2^63 (products land at the range ends)
			return (Rand() & 0x807FFFFFu) | ((Rand() & 1 ? 60 + Rand() % 8 : 188 + Rand() % 8) << 23);
		default:
			return FBits(BitsF(near) * (float)(Rand() % 7 + 1) * 0.25f);
	}
}

int main(int argc, char** argv)
{
	const long millions = argc > 1 ? atol(argv[1]) : 4;
	static const char* kname[] = {"ADD", "SUB", "MUL", "MADD", "MSUB"};
	static const int round[] = {FE_TOWARDZERO, FE_TONEAREST};
	long fails = 0;
	for (int mode = 0; mode < 4; mode++)
	{
		fesetround(round[mode & 1]);
		_mm_setcsr((_mm_getcsr() & ~0x8040u) | ((mode & 2) ? 0u : 0x8040u)); // FTZ+DAZ unless mode&2
		for (int k = ADD; k <= MSUB; k++)
		{
			long bad = 0;
			for (long n = 0; n < millions * 1000000 / 4; n++)
			{
				u32 fs[4], ft[4], acc[4];
				for (int i = 0; i < 4; i++)
				{
					fs[i] = Value(Rand());
					ft[i] = Value(fs[i]);
					acc[i] = Value(Rand() & 1 ? fs[i] : ft[i]);
				}
				if (Rand() % 16 == 0) // products at the bottom of the normals: mantissa product just past 2^47
				{
					for (int i = 0; i < 4; i++)
					{
						const u32 a = 0x800000u | (Rand() & 0x7FFFFF);
						const u32 b = (u32)(((1ull << 47) + a - 1 + (Rand() % 4) * a) / a);
						if (b > 0xFFFFFF)
							continue;
						const u32 ea = 1 + Rand() % 126, eb = 127 - ea + (Rand() % 3) - 1;
						fs[i] = (Rand() & 0x80000000u) | (ea << 23) | (a & 0x7FFFFF);
						ft[i] = (Rand() & 0x80000000u) | ((eb & 0xFF) << 23) | (b & 0x7FFFFF);
					}
				}
				if (Rand() % 3 == 0) // broadcast
					for (int i = 1; i < 4; i++)
						ft[i] = ft[0];
				if (k >= MADD && Rand() % 3 == 0) // accumulate against the product
				{
					for (int i = 0; i < 4; i++)
						acc[i] = EeFpuModel::Mul(fs[i], ft[i]).bits ^ (Rand() & 1 ? 0x80000000u : 0) ^ (Rand() % 4);
				}
				const u32 en = Rand() & 15 ? 15 : Rand() & 15;
				MockVU rv{Rand() & 0xFFFF, Rand() & 0xFFF}, vv = rv;
				u32 rd[4] = {1, 2, 3, 4}, vd[4] = {1, 2, 3, 4};
				if (k <= MUL)
					for (int i = 0; i < 4; i++)
					{
						const EeFpuModel::Result m = k == MUL ? EeFpuModel::Mul(fs[i], ft[i]) : EeFpuModel::AddSub(fs[i], ft[i], k == SUB);
						const Res1 s = k == MUL ? Mul1(fs[i], ft[i]) : AddSub1(fs[i], ft[i], k == SUB);
						if (s.bits != m.bits || s.ovf != m.overflow || s.unf != m.underflow)
							if (bad++ < 5)
								printf("%s1 mode %d: %08x %08x ref %08x %d%d got %08x %d%d\n", kname[k], mode, fs[i], ft[i], m.bits, m.overflow, m.underflow, s.bits, s.ovf, s.unf);
					}
				RefOp((Kind)k, en, fs, ft, acc, rv, rd);
				VecOp((Kind)k, en, fs, ft, acc, vv, vd);
				if (std::memcmp(rd, vd, 16) || rv.macflag != vv.macflag || rv.statusflag != vv.statusflag)
				{
					if (bad++ < 5)
						printf("%s mode %d en %x: fs %08x %08x %08x %08x ft %08x %08x %08x %08x acc %08x %08x %08x %08x\n"
							   "   ref %08x %08x %08x %08x mac %04x st %03x | vec %08x %08x %08x %08x mac %04x st %03x\n",
							kname[k], mode, en, fs[0], fs[1], fs[2], fs[3], ft[0], ft[1], ft[2], ft[3], acc[0], acc[1], acc[2],
							acc[3], rd[0], rd[1], rd[2], rd[3], rv.macflag, rv.statusflag, vd[0], vd[1], vd[2], vd[3],
							vv.macflag, vv.statusflag);
				}
			}
			printf("mode %d %-4s: %ld mismatches\n", mode, kname[k], bad);
			fails += bad;
		}
	}
	printf(fails ? "FAIL\n" : "PASS\n");
	return fails != 0;
}
