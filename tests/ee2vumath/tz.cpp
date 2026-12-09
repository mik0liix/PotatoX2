// Exhaustive: for which trailing-zero counts t of one operand's 24-bit significand can the
// truncated Booth array (eeMulArray, from ref.inc) never move the product's last place?
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
typedef uint32_t u32; typedef int32_t s32; typedef uint64_t u64; typedef uint8_t u8;
#define EEFPU_MODEL_CALL
#define __ri inline
#define __fi inline
namespace EeFpuModel { struct Result { u32 bits; bool overflow, underflow; }; struct Accumulate { Result product, result; }; }
struct MockVU { u32 macflag, statusflag; };
#include "ref.inc"
using namespace COP1;
static bool Defect(u32 a, u32 b) // significands with the implicit bit
{
	const u64 prod = (u64)a * b;
	const int k = (prod >> 47) ? 24 : 23;
	if ((prod & ((1ull << k) - 1)) >= 0x8000u) return false;
	return (prod >> k) != (eeMulArray(a, b) >> k);
}
int main(int argc, char** argv)
{
	for (int t = 16; t >= 8; t--)
	{
		long db = 0, da = 0; // defects with ft (b) having >= t zeros, with fs (a) having them
		for (u32 hi = 0; hi < (1u << (23 - t)); hi++)
		{
			const u32 z = 0x800000u | (hi << t);
			for (u32 m = 0; m < (1u << 23); m++)
			{
				const u32 x = 0x800000u | m;
				db += Defect(x, z);
				da += Defect(z, x);
			}
		}
		printf("t=%2d  ft-zeros defects %ld   fs-zeros defects %ld\n", t, db, da);
		fflush(stdout);
	}
}
