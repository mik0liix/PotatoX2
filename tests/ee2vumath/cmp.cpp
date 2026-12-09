// C.EQ/LT/LE.S: Ee2Vu.cpp's integer key against eeToDouble ordering.
#include <cstdint>
#include <cstdio>
#include <cstring>
typedef uint32_t u32; typedef int32_t s32; typedef uint64_t u64;
static double eeToDouble(u32 f) { const u32 exp = (f >> 23) & 0xFF; u64 bits = (u64)(f & 0x80000000u) << 32;
	if (exp) { bits |= ((u64)exp + (1023 - 127)) << 52; bits |= (u64)(f & 0x7FFFFFu) << 29; } double d; memcpy(&d, &bits, 8); return d; }
static s32 FpuKey(u32 x) { if (((x >> 23) & 0xFF) == 0) return 0; const s32 mag = (s32)(x & 0x7FFFFFFF); return (x & 0x80000000) ? -mag : mag; }
static u64 s = 88172645463325252ull; static u32 R() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (u32)(s >> 11); }
static u32 V() { static const u32 e[] = {0, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7F800000u, 0xFF800000u, 1, 0x80000001u, 0x00800000u, 0x80800000u, 0x007FFFFFu};
	switch (R() % 4) { case 0: return e[R() % 11]; case 1: return R(); case 2: return (R() & 0x807FFFFFu) | ((R() % 3) << 23); default: return (R() & 0x807FFFFFu) | ((253 + R() % 3) << 23); } }
int main() { long bad = 0; for (long n = 0; n < 50000000; n++) { u32 a = V(), b = R() & 1 ? V() : (a ^ (R() & 3)) ^ (R() & 1 ? 0x80000000u : 0);
	double x = eeToDouble(a), y = eeToDouble(b); s32 p = FpuKey(a), q = FpuKey(b);
	if ((x == y) != (p == q) || (x < y) != (p < q) || (x <= y) != (p <= q)) { if (bad++ < 5) printf("%08x %08x\n", a, b); } }
	printf(bad ? "FAIL %ld\n" : "PASS\n", bad); return bad != 0; }
